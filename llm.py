import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-3-flash-preview")
# Image QA makes 1-3 calls per scene; quotas are per model, so running it on a separate
# model keeps it from using up the daily free-tier requests that script/scene/bible need
QA_MODEL = os.getenv("GEMINI_QA_MODEL", "gemini-3.1-flash-lite")
# Used when the main model is overloaded (503). Defaults to the QA model: different capacity pool
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", QA_MODEL)

# Errors that will never succeed on retry - fail immediately instead of burning time/credits
NON_RETRYABLE_MARKERS = ("quota_exceeded", "invalid_api_key", "401", "403", "unauthorized", "404 not_found")


class DailyQuotaExceeded(RuntimeError):
    """The model's per-day request quota is used up; retrying before it resets is pointless."""


def _daily_quota_error(message: str):
    if "resource_exhausted" not in message.lower() or "perday" not in message.lower():
        return None
    model = re.search(r"model: ([\w.-]+)", message)
    wait = re.search(r"retry in ((?:\d+h)?(?:\d+m)?)", message)
    return DailyQuotaExceeded(
        f"Gemini daily free-tier quota used up for {model.group(1) if model else 'this model'}"
        + (f" - resets in about {wait.group(1)}" if wait and wait.group(1) else "")
        + ". Wait for the reset, enable billing on the Gemini API key, or set GEMINI_TEXT_MODEL in .env to another model."
    )


def get_client() -> genai.Client:
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def with_retries(fn, attempts: int = 3, base_delay: float = 3.0, label: str = "call"):
    """Runs fn(), retrying with exponential backoff on transient errors.
    Re-raises the last error (with context) if every attempt fails."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            last_error = e
            quota_error = _daily_quota_error(str(e))
            if quota_error:
                raise quota_error from e
            message = str(e).lower()
            if any(marker in message for marker in NON_RETRYABLE_MARKERS):
                raise
            if attempt < attempts:
                delay = base_delay * (2 ** (attempt - 1))
                print(f"{label} failed (attempt {attempt}/{attempts}): {e} - retrying in {delay:.0f}s")
                time.sleep(delay)
    raise RuntimeError(f"{label} failed after {attempts} attempts: {last_error}") from last_error


def _overloaded(error: Exception) -> bool:
    message = str(error).lower()
    return "503" in message or "unavailable" in message or "overloaded" in message


def with_fallback(run, model: str, label: str):
    """run(model) with retries; if the model stays overloaded (503), runs once more on the
    fallback model. A slightly weaker answer beats a failed stage."""
    try:
        return run(model)
    except RuntimeError as e:
        if model == FALLBACK_MODEL or not _overloaded(e):
            raise
        print(f"{label}: {model} is overloaded - falling back to {FALLBACK_MODEL}")
        return run(FALLBACK_MODEL)


def generate_text(prompt, system_instruction: str, label: str = "Gemini text") -> str:
    client = get_client()

    def run(model):
        def call():
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system_instruction),
            )
            if not response.text:
                raise RuntimeError("empty response")
            return response.text
        return with_retries(call, label=label)

    return with_fallback(run, TEXT_MODEL, label)


def generate_structured(contents, system_instruction: str, schema, label: str = "Gemini JSON",
                        model: str = TEXT_MODEL, attempts: int = 3, base_delay: float = 3.0):
    """Calls Gemini with a response schema (a pydantic model or list[model]) and returns
    the parsed result as plain Python dicts/lists."""
    client = get_client()
    return with_fallback(lambda m: _structured_once(client, m, contents, system_instruction, schema,
                                                    label, attempts, base_delay), model, label)


def _structured_once(client, model, contents, system_instruction, schema, label, attempts, base_delay):
    def call():
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
        parsed = response.parsed
        if parsed is None:
            raise RuntimeError(f"response did not match schema: {(response.text or '')[:300]}")
        if isinstance(parsed, list):
            return [p.model_dump() for p in parsed]
        return parsed.model_dump()

    return with_retries(call, attempts=attempts, base_delay=base_delay, label=label)
