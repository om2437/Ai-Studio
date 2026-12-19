import hashlib
import os
import shutil
import time
import streamlit as st
from script_generator import generate_script, romanize_script, revise_script
from character_bible import STYLE_PRESETS
from languages import LANGUAGES, DEFAULT_LANGUAGE, language_name
from narration_generator import list_voices, voice_for, project_voice
from pipeline import (create_project, run_pipeline, load_state, save_state, approve_images, redo_image,
                      list_project_dirs, list_versions)
from editor import create_version, describe_summary, revoice_version
from thumbnail import make_thumbnail
from youtube_meta import generate_youtube_meta
from runner import start_run, run_state
from image_generator import image_stats
from db import init_db, save_project, list_projects

st.set_page_config(page_title="Documentary Studio", page_icon="🎬", layout="wide")
init_db()

st.markdown("""
<style>
.app-title { font-size: 1.55rem; font-weight: 650; color: #1F2328; margin-bottom: 0; }
.app-sub { color: #6B6F76; font-size: 0.95rem; margin: 2px 0 10px; }
.steps { display: flex; gap: 8px; flex-wrap: wrap; margin: 6px 0 18px; }
.step { padding: 3px 12px; border-radius: 999px; font-size: 0.85rem;
        color: #8A8F98; border: 1px solid #E2E1DC; background: #FFFFFF; }
.step.active { color: #3D5A80; border-color: #3D5A80; font-weight: 600; }
.step.done { color: #4E7A5F; border-color: #CFE0D4; background: #F3F8F4; }
div[data-testid="stImage"] img { border-radius: 10px; }
section[data-testid="stSidebar"] .stButton button { justify-content: flex-start; text-align: left; border-radius: 8px; }
section[data-testid="stSidebar"] .stButton button p { text-align: left; }
</style>
""", unsafe_allow_html=True)

PREVIEW_COUNT = 3
STUDIO_KEYS = ["script", "script_editor", "script_prev", "refining", "refine_note", "topic", "style_choice", "language", "voice_id",
               "approved_script", "project_root", "project_dir", "pipeline_outcome", "viewing_old"]


def header(title: str, sub: str = ""):
    st.markdown(f'<div class="app-title">{title}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="app-sub">{sub}</div>', unsafe_allow_html=True)


def steps(current: int):
    labels = ["Script", "Review images", "Video"]
    html = "".join(
        f'<span class="step {"done" if i < current else "active" if i == current else ""}">'
        f'{"✓ " if i < current else ""}{label}</span>'
        for i, label in enumerate(labels)
    )
    st.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)


def qa_badge(entry: dict) -> str:
    qa = entry.get("qa") or {}
    if entry.get("version"):
        return "redone"
    if qa.get("match") is True:
        return "✓ checked"
    if qa.get("match") is False:
        return "⚠ flagged"
    return "not checked"


def scene_items(state: dict) -> list:
    """(scene, image entry) pairs for every scene that has an image, in scene order."""
    images = state.get("images", {})
    return [(s, images[s["scene_id"]]) for s in state.get("scenes", [])
            if (images.get(s["scene_id"]) or {}).get("path") and os.path.exists(images[s["scene_id"]]["path"])]


def card_grid(items: list, ncols: int, render):
    for row_start in range(0, len(items), ncols):
        cols = st.columns(ncols)
        for col, item in zip(cols, items[row_start:row_start + ncols]):
            with col:
                render(item)


def preview_then_all(items: list, render, ncols: int = 4):
    """A few small thumbnails up front; the rest tucked in an expander so the page stays light."""
    if not items:
        st.caption("No images yet.")
        return
    card_grid(items[:PREVIEW_COUNT], ncols, render)
    if len(items) > PREVIEW_COUNT:
        with st.expander(f"See all {len(items)} images"):
            card_grid(items[PREVIEW_COUNT:], ncols, render)


def thumb(item, new_ids=()):
    scene, entry = item
    st.image(entry["path"], width="stretch")
    badge = "**new**" if scene["scene_id"] in new_ids else qa_badge(entry)
    st.caption(f"**Scene {scene['scene_id']}** · {badge}", help=scene.get("visual_description"))


def roman_for(script: str, project_dir: str = None) -> str:
    """The script in English letters, cached per script text (and in project.json) so toggling
    back and forth doesn't spend Gemini quota again."""
    digest = hashlib.sha1(script.encode("utf-8")).hexdigest()
    cache = st.session_state.setdefault("romanized", {})
    if digest in cache:
        return cache[digest]
    state = load_state(project_dir) if project_dir else None
    if state and state.get("script_roman_hash") == digest:
        cache[digest] = state["script_roman"]
        return cache[digest]
    try:
        with st.spinner("Converting to English letters..."):
            cache[digest] = romanize_script(script)
    except Exception as e:
        # Not cached, so toggling again retries
        return f"_English-letter version isn't available right now - try again in a minute._\n\n`{str(e)[:200]}`"
    if state:
        state["script_roman"], state["script_roman_hash"] = cache[digest], digest
        save_state(project_dir, state)
    return cache[digest]


def project_status(state: dict) -> str:
    if state.get("result") and os.path.exists(state["result"]["video"]):
        return "Video ready"
    if state.get("edit_summary") and not _edit_started(state):
        return "Edit planned"
    if state.get("images"):
        return "In progress" if state.get("images_approved") else "Review images"
    return "Script only"


def reset_studio():
    for key in STUDIO_KEYS:
        st.session_state.pop(key, None)


def open_project(root: str):
    open_version(root, list_versions(root)[-1])


def open_version(root: str, project_dir: str):
    state = load_state(project_dir)
    reset_studio()
    st.session_state.update({
        "project_root": root,
        "project_dir": project_dir,
        "topic": state["topic"],
        "style_choice": state["style_choice"],
        "approved_script": state["script"],
        "language": state.get("language", DEFAULT_LANGUAGE),
    })
    status = project_status(state)
    run, run_status = run_state(project_dir)
    if run == "running":
        return  # the project page shows the live run
    if status == "Video ready":
        st.session_state["pipeline_outcome"] = {"ok": True, "result": state["result"]}
    elif status == "Review images":
        st.session_state["pipeline_outcome"] = {"ok": False, "stage": "review", "review": True}
    elif run == "failed":
        st.session_state["pipeline_outcome"] = run_status["outcome"]


def run_and_store(project_dir: str):
    """Starts (or resumes) the pipeline in a background process. The page then only watches it,
    so switching projects, refreshing or closing the tab doesn't stop the run."""
    st.session_state.pop("pipeline_outcome", None)
    start_run(project_dir)


@st.fragment(run_every=2)
def run_monitor(project_dir: str):
    run, status = run_state(project_dir)
    if run != "running":
        if run in ("done", "failed", "review"):
            st.session_state["pipeline_outcome"] = status["outcome"]
        st.rerun(scope="app")
    lines = status.get("log") or ["Starting..."]
    elapsed = int(time.time() - status.get("started", time.time()))
    st.subheader("Working on it...")
    st.caption(f"Running in the background for {elapsed // 60}m {elapsed % 60:02d}s. "
               "You can switch projects or close this tab - it keeps going.")
    progress = status.get("progress")
    if progress:
        st.progress(progress["done"] / max(progress["total"], 1),
                    text=f"{lines[-1]} {progress['stage']} {progress['done']}/{progress['total']}")
    else:
        st.info(lines[-1])
    with st.expander("Log"):
        st.code("\n".join(lines[-30:]), language=None, wrap_lines=True)


# ---------------------------------------------------------------- Sidebar

def sidebar():
    st.sidebar.markdown("### Documentary Studio")
    st.sidebar.button("+ New project", on_click=reset_studio, width="stretch")
    st.sidebar.caption("Projects")
    current = st.session_state.get("project_root")
    for project_dir in list_project_dirs():
        try:
            state = load_state(list_versions(project_dir)[-1])
        except Exception:
            continue
        stamp = os.path.basename(project_dir).split("_")[0]
        date = f"{stamp[6:8]}/{stamp[4:6]}/{stamp[:4]}" if len(stamp) >= 8 else stamp
        label = "Running" if run_state(list_versions(project_dir)[-1])[0] == "running" else project_status(state)
        st.sidebar.button(
            f"{state['topic'].title()} · {label}",
            key=f"open_{project_dir}", help=f"Created {date}", width="stretch",
            type="primary" if project_dir == current else "secondary",
            on_click=open_project, args=(project_dir,),
        )

    older = [p for p in list_projects()
             if not os.path.abspath(p["video_path"]).startswith(os.path.abspath("projects"))
             and os.path.exists(p["video_path"])]
    if older:
        with st.sidebar.expander("Older videos"):
            for p in older:
                if st.button(f"{p['topic']} · {p['created_at'][:10]}", key=f"old_{p['id']}", width="stretch"):
                    reset_studio()
                    st.session_state["viewing_old"] = p


# ---------------------------------------------------------------- Dialogs

@st.dialog("Gallery", width="large")
def gallery_dialog(project_dir: str):
    items = scene_items(load_state(project_dir))
    st.caption(f"{len(items)} images · hover a caption to see what the scene should show")
    card_grid(items, 4, thumb)


@st.dialog("Script", width="large")
def script_dialog(project_dir: str):
    state = load_state(project_dir)
    script = state["script"]
    # An English script is already in English letters
    english = state.get("language", DEFAULT_LANGUAGE) == "hi" and st.toggle("English letters")
    text = roman_for(script, project_dir) if english else script
    st.container(height=520, border=True).markdown(text)


# ---------------------------------------------------------------- New project

@st.cache_data(ttl=3600, show_spinner=False)
def cached_voices() -> list:
    return list_voices()


def voice_name(voice_id: str) -> str:
    try:
        voice = next((v for v in cached_voices() if v["id"] == voice_id), None)
    except Exception:
        voice = None
    return voice["name"].split(" - ")[0] if voice else "default voice"


def voice_picker(language: str):
    """Voice choice for the narration, with a preview. Only voices made for the chosen
    language are offered - a voice from another language reads it with a foreign accent."""
    try:
        voices = cached_voices()
    except Exception as e:
        st.caption(f"Couldn't load your ElevenLabs voices ({str(e)[:80]}) - the default voice will be used.")
        return None
    matching = [v for v in voices if v["language"] == language] or voices
    by_id = {v["id"]: v for v in sorted(matching, key=lambda v: v["name"])}
    ids = list(by_id)
    default_id = voice_for(language)

    def label(voice_id):
        v = by_id[voice_id]
        lang = LANGUAGES.get(v["language"], {}).get("name", v["language"].upper())
        tags = " · ".join(t for t in (lang, v["gender"], v["accent"], v["age"]) if t)
        return f"{v['name'].split(' - ')[0]} — {tags}"

    voice_id = st.selectbox("Voice", ids, index=ids.index(default_id) if default_id in ids else 0,
                            format_func=label, key=f"voice_{language}")
    if by_id[voice_id]["preview_url"]:
        st.audio(by_id[voice_id]["preview_url"])
    return voice_id


def rewrite_script():
    note = st.session_state.get("refine_note", "").strip()
    if not note:
        return
    try:
        revised = revise_script(st.session_state["script"], note, st.session_state.get("language", DEFAULT_LANGUAGE))
    except Exception as e:
        st.session_state["script_error"] = f"Rewrite failed: {e}"
        return
    st.session_state["script_prev"] = st.session_state["script"]
    st.session_state["script"] = st.session_state["script_editor"] = revised
    st.session_state["refining"] = False
    st.session_state["refine_note"] = ""


def undo_rewrite():
    st.session_state["script"] = st.session_state["script_editor"] = st.session_state.pop("script_prev")


def new_project_page():
    header("New documentary", "Pick a topic and style. You'll approve the script, then review the images before anything is narrated.")
    steps(0)

    left, right = st.columns([3, 2], gap="large")
    with left:
        topic = st.text_input("Topic", placeholder="e.g. The rise of Infosys")
        angle = st.text_area("Your angle (optional)", height=90,
                             placeholder="e.g. Focus on the founders' early struggles and keep a positive tone")
    with right:
        language = st.radio("Language", list(LANGUAGES), format_func=language_name, horizontal=True)
        voice_id = voice_picker(language)
        duration = st.slider("Length (minutes)", 3, 6, 4)
        style_choice = st.selectbox("Visual style", options=list(STYLE_PRESETS.keys()),
                                    format_func=lambda k: k.replace("_", " ").title())
        st.caption(STYLE_PRESETS[style_choice]["description"])

    if st.button("Write script", type="primary"):
        if topic:
            try:
                with st.spinner("Writing your script..."):
                    script = generate_script(topic, duration, angle, language)
            except Exception as e:
                st.error(f"Script generation failed: {e}")
                st.stop()
            st.session_state.update({"script": script, "script_editor": script, "topic": topic,
                                     "style_choice": style_choice, "language": language,
                                     "voice_id": voice_id})
            st.session_state.pop("script_prev", None)
        else:
            st.warning("Enter a topic first.")

    if "script" not in st.session_state:
        return

    st.divider()
    title, toggle = st.columns([4, 1], vertical_alignment="center")
    title.subheader("Script")
    english = st.session_state.get("language", DEFAULT_LANGUAGE) == "hi" and toggle.toggle(
        "English letters", help="Same Hindi words written in English letters (read-only). Nothing is translated.")

    if error := st.session_state.pop("script_error", None):
        st.error(error)

    if english:
        st.container(height=420, border=True).markdown(roman_for(st.session_state["script"]))
        st.caption("Switch English letters off to edit.")
    else:
        st.session_state.setdefault("script_editor", st.session_state["script"])
        st.session_state["script"] = st.text_area("Script", key="script_editor", height=420,
                                                  label_visibility="collapsed")

    approve, refine, undo, _ = st.columns([2, 2, 2, 3])
    if approve.button("Approve & draw images", type="primary", width="stretch"):
        st.session_state["approved_script"] = st.session_state["script"]
        st.session_state["project_dir"] = create_project(
            st.session_state["topic"], st.session_state["style_choice"], st.session_state["script"],
            st.session_state.get("language", DEFAULT_LANGUAGE), st.session_state.get("voice_id"))
        run_and_store(st.session_state["project_dir"])
        st.rerun()
    if refine.button("Refine with AI", width="stretch"):
        st.session_state["refining"] = not st.session_state.get("refining", False)
        st.rerun()
    if "script_prev" in st.session_state:
        undo.button("Undo last rewrite", on_click=undo_rewrite, width="stretch")

    if st.session_state.get("refining"):
        with st.container(border=True):
            st.text_area("What should change?", key="refine_note", height=90,
                         placeholder="e.g. Spend more time on how Gmail changed email, and make the ending hopeful")
            st.button("Rewrite script", type="primary", on_click=rewrite_script)
            st.caption("Uses your edited script as the starting point. Each rewrite uses one Gemini request.")


# ---------------------------------------------------------------- Open project

def review_screen(project_dir: str):
    state = load_state(project_dir)
    new_ids = set((state.get("edit_summary") or {}).get("new_image_scenes", []))
    # In an edited version, the freshly drawn scenes are the ones worth looking at first
    items = sorted(scene_items(state), key=lambda it: it[0]["scene_id"] not in new_ids)
    flagged = [s["scene_id"] for s, e in items if (e.get("qa") or {}).get("match") is False]

    st.subheader("Review images")
    st.caption("Nothing is narrated or rendered until you continue. Hover a caption to see what the scene "
               "should show. Redoing an image costs about 0.005 pollen.")
    stats = image_stats(state.get("images", {}))
    if stats["first_pass_rate"] is not None:
        cols = st.columns(4)
        cols[0].metric("Passed first try", f"{stats['first_pass_rate']:.0%}")
        cols[1].metric("Fixed by retry", stats["fixed_by_retry"])
        cols[2].metric("Still flagged", stats["flagged"])
        cols[3].metric("Redone by you", stats["user_redone"])
    if flagged:
        st.warning(f"The automatic check flagged scenes {flagged} - worth a closer look.")

    def review_card(item):
        scene, entry = item
        thumb(item, new_ids)
        with st.popover("Redo", width="stretch"):
            note = st.text_input("What should change? (optional)", key=f"note_{scene['scene_id']}",
                                 placeholder="Say what you want, not what to avoid: e.g. a plain blank screen, make him younger",
                                 help="Image models draw whatever you name - 'no people' often adds people. "
                                      "Describe what should be there instead.")
            if st.button("Make a new image", key=f"redo_{scene['scene_id']}", type="primary"):
                with st.spinner("Drawing a new version..."):
                    try:
                        redo_image(project_dir, scene["scene_id"], note)
                    except Exception as e:
                        st.error(str(e))
                        return
                st.rerun()

    preview_then_all(items, review_card)

    st.write("")
    if st.button("Approve images - narrate & render the video", type="primary"):
        approve_images(project_dir)
        run_and_store(project_dir)
        st.rerun()


def failure_panel(outcome: dict, project_dir: str):
    st.error(f"Stopped at the **{outcome['stage']}** stage. No video was produced, so nothing incomplete was shipped.")
    for group, errors in outcome["errors"].items():
        if not errors:
            continue
        if isinstance(errors, dict):
            st.write(f"**{group}**")
            for sid, message in errors.items():
                st.caption(f"Scene {sid}: {message}")
        else:
            st.caption(f"{group}: {errors}")
    st.caption("Finished images and narration are kept, so a retry only redoes what failed.")
    if st.button("Retry failed steps", type="primary"):
        run_and_store(project_dir)
        st.rerun()


def done_panel(outcome: dict, project_dir: str):
    result = outcome["result"]
    st.success(f"Your documentary is ready ({result['duration'] / 60:.1f} min).")
    st.video(result["video"])

    c1, c2, _ = st.columns([1, 1, 3])
    with open(result["video"], "rb") as f:
        c1.download_button("Download video", f, file_name="documentary.mp4", width="stretch")
    with open(result["srt"], "rb") as f:
        c2.download_button("Download captions", f, file_name="captions.srt", width="stretch")

    st.subheader("Images")
    preview_then_all(scene_items(load_state(project_dir)), thumb)

    thumbnail_section(project_dir)
    youtube_section(project_dir)

    st.divider()
    st.subheader("Edit this video")
    st.caption("Describe the change. Only the scenes it affects are rewritten, redrawn or re-recorded, "
               "and the result is saved as a new version - this one stays as it is.")
    note = st.text_area("What should change?", key="edit_note", height=100,
                        placeholder="e.g. Talk more about Google's impact, its products and the good it has done")
    style_col, button_col = st.columns([2, 1], vertical_alignment="bottom")
    current_style = load_state(project_dir)["style_choice"]
    style = style_col.selectbox("Visual style", ["keep"] + [k for k in STYLE_PRESETS if k != current_style],
                                format_func=lambda k: "Keep current style" if k == "keep" else k.replace("_", " ").title())
    if button_col.button("Plan changes", type="primary", width="stretch"):
        root = st.session_state.get("project_root", project_dir)
        try:
            with st.spinner("Planning the changes..."):
                new_dir = create_version(root, project_dir, note, None if style == "keep" else style)
        except Exception as e:
            st.error(f"Couldn't plan the edit: {e}")
            return
        open_version(root, new_dir)
        st.rerun()

    with st.expander("Re-voice with a new script (keep every image)"):
        st.caption("Paste a new script. It is split across the existing scenes in order and narrated again - "
                   "no new images, so it only costs narration. Saved as a new version.")
        new_script = st.text_area("New script", key="revoice_script", height=220)
        if st.button("Plan re-voice", type="primary"):
            root = st.session_state.get("project_root", project_dir)
            try:
                with st.spinner("Fitting the new script onto the scenes..."):
                    new_dir = revoice_version(root, project_dir, new_script)
            except Exception as e:
                st.error(f"Couldn't re-voice: {e}")
                return
            open_version(root, new_dir)
            st.rerun()


def thumbnail_section(project_dir: str):
    st.divider()
    st.subheader("Recommended thumbnail")
    state = load_state(project_dir)
    thumb = state.get("thumbnail")
    has_thumb = bool(thumb and os.path.exists(thumb["path"]))

    if has_thumb:
        st.image(thumb["path"], width=640)
        download, again, _ = st.columns([1, 1, 2])
        with open(thumb["path"], "rb") as f:
            download.download_button("Download thumbnail", f, file_name="thumbnail.jpg", mime="image/jpeg",
                                     width="stretch")
        clicked = again.button("Make another", width="stretch", help="New design - about 0.005 pollen")
    else:
        st.caption("A ready-to-upload YouTube thumbnail made from this video's key moment.")
        clicked = st.button("Create thumbnail", help="About 0.005 pollen")

    if clicked:
        attempt = thumb["attempt"] + 1 if thumb else 0
        try:
            with st.spinner("Designing a thumbnail..."):
                state["thumbnail"] = make_thumbnail(state, os.path.join(project_dir, "out"), attempt)
        except Exception as e:
            st.error(f"Couldn't make a thumbnail: {e}")
            return
        save_state(project_dir, state)
        st.rerun()


def youtube_section(project_dir: str):
    st.divider()
    st.subheader("YouTube title & description")
    state = load_state(project_dir)
    meta = state.get("youtube")

    if meta:
        st.caption("Three title options, each with a different hook. Copy one with the icon on the right.")
        for title in meta["titles"]:
            st.code(title, language=None, wrap_lines=True)
        st.markdown("**Description** (chapters included)")
        st.code(meta["description"], language=None, wrap_lines=True)
        with st.expander("Tags"):
            st.code(meta["tags"], language=None, wrap_lines=True)
    else:
        st.caption("Click-worthy titles, a description with chapters, hashtags and tags, written from this video.")

    footer = st.text_area("Add to the end of every description (optional)", value=state.get("youtube_footer", ""),
                          key=f"youtube_footer_{project_dir}", height=80,
                          placeholder="e.g. links, credits, 'Subscribe for more documentaries'")
    if st.button("Write new options" if meta else "Write title & description"):
        state["youtube_footer"] = footer
        try:
            with st.spinner("Writing the title and description..."):
                state["youtube"] = generate_youtube_meta(state, footer)
        except Exception as e:
            st.error(f"Couldn't write the title and description: {e}")
            return
        save_state(project_dir, state)
        st.rerun()


def versions_menu(root: str, project_dir: str):
    with st.popover("Versions", width="stretch"):
        for v in reversed(list_versions(root)):
            vs = load_state(v)
            number = vs.get("version", 1)
            prompt = vs.get("edit_instruction") or "Original"
            label = f"v{number} · {project_status(vs)} — {prompt[:60]}"
            st.button(label, key=f"ver_{v}", width="stretch", disabled=v == project_dir,
                      help=vs.get("created_at"), on_click=open_version, args=(root, v))


def edit_preview(state: dict, root: str, project_dir: str):
    """Before an edit spends any credits: what it will change, with run / discard."""
    st.subheader(f"Edit plan for v{state['version']}")
    st.write(f"“{state['edit_instruction']}”" if state.get("edit_instruction") else "Style change")
    st.info(describe_summary(state["edit_summary"]))
    st.caption("Unchanged scenes reuse their existing images and narration. Read the new script with the Script button.")
    run, discard, _ = st.columns([1, 1, 3])
    if run.button("Run this edit", type="primary", width="stretch"):
        run_and_store(project_dir)
        st.rerun()
    if discard.button("Discard", width="stretch"):
        # Only an unrun edit folder under versions/ can be thrown away
        if os.path.dirname(os.path.abspath(project_dir)) == os.path.abspath(os.path.join(root, "versions")):
            shutil.rmtree(project_dir)
        open_project(root)
        st.rerun()


def project_page(project_dir: str):
    state = load_state(project_dir)
    root = st.session_state.get("project_root", project_dir)
    versions = list_versions(root)
    outcome = st.session_state.get("pipeline_outcome")

    title, script_col, gallery_col, versions_col = st.columns([5, 1, 1, 1], vertical_alignment="center")
    with title:
        version_note = f" · v{state.get('version', 1)} of {len(versions)}" if len(versions) > 1 else ""
        language = state.get("language", DEFAULT_LANGUAGE)
        header(state["topic"].title(), f"{language_name(language)} · "
                                       f"{voice_name(project_voice(state))} voice · "
                                       f"{state['style_choice'].replace('_', ' ').title()} · "
                                       f"{len(state.get('scenes', []))} scenes · {project_status(state)}{version_note}")
    if script_col.button("Script", width="stretch"):
        script_dialog(project_dir)
    if gallery_col.button("Gallery", width="stretch", disabled=not scene_items(state)):
        gallery_dialog(project_dir)
    if len(versions) > 1:
        with versions_col:
            versions_menu(root, project_dir)

    run = run_state(project_dir)[0]
    if run == "running":
        steps(2 if state.get("images_approved") else 1)
        run_monitor(project_dir)
        return

    if outcome is None and project_status(state) == "Edit planned":
        steps(0)
        edit_preview(state, root, project_dir)
    elif outcome is None:
        steps(1)
        st.subheader("Continue this project")
        if run == "interrupted":
            st.warning("The last run was cut off (the app was closed or restarted).")
        st.caption("Finished images, narration and clips are reused - only the missing parts are made.")
        if st.button("Continue", type="primary"):
            run_and_store(project_dir)
            st.rerun()
    elif outcome.get("review"):
        steps(1)
        review_screen(project_dir)
    elif not outcome["ok"]:
        steps(1)
        failure_panel(outcome, project_dir)
    else:
        steps(3)
        done_panel(outcome, project_dir)


def _edit_started(state: dict) -> bool:
    """True once any planned image or narration for this edit has been generated."""
    summary = state["edit_summary"]
    return any(i in state.get("images", {}) for i in summary["new_image_scenes"]) or         any(i in state.get("narration", {}) for i in summary["new_audio_scenes"])


sidebar()
if old := st.session_state.get("viewing_old"):
    header(old["topic"], f"Created {old['created_at']}")
    st.video(old["video_path"])
elif st.session_state.get("project_dir"):
    project_page(st.session_state["project_dir"])
else:
    new_project_page()
