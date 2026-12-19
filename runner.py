"""Runs a project's pipeline in its own background process.

The web page only starts a run and watches it: switching projects, refreshing or closing the tab
no longer stops anything. Progress is written to run.json in the project folder, which any page
(or a later app session) can read. One run per project: run.lock is held by the worker.

    python runner.py <project_dir>      # what start_run() launches
"""
import json
import os
import subprocess
import sys
import threading
import time
import traceback

STATUS_FILE = "run.json"
LOCK_FILE = "run.lock"
LOG_FILE = "run.log"
HEARTBEAT_SECONDS = 5
# A "running" status whose heartbeat is older than this belongs to a process that died
STALE_SECONDS = 30
MAX_LOG_LINES = 200
ROOT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- Status file

def read_status(project_dir: str):
    path = os.path.join(project_dir, STATUS_FILE)
    for _ in range(3):  # the worker may be mid-replace; a moment later the file is whole
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.1)
    return None


def _write_status(project_dir: str, status: dict):
    path = os.path.join(project_dir, STATUS_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=1, default=str)
    for attempt in range(10):  # Windows briefly locks a file being read or scanned
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.2)


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def run_state(project_dir: str) -> tuple:
    """(state, status) where state is None (never run here), "running", "interrupted"
    (the process died mid-run), "done", "review" or "failed"."""
    status = read_status(project_dir)
    if not status:
        return None, None
    if status["state"] == "running":
        fresh = time.time() - status.get("heartbeat", 0) < STALE_SECONDS
        return ("running" if fresh and _pid_alive(status.get("pid")) else "interrupted"), status
    return status["state"], status


def is_running(project_dir: str) -> bool:
    return run_state(project_dir)[0] == "running"


# ---------------------------------------------------------------- Starting a run

def start_run(project_dir: str) -> bool:
    """Starts the pipeline for a project in a background process. Returns False if it's
    already running."""
    if is_running(project_dir):
        return False
    kwargs = {}
    if os.name == "nt":
        # A hidden console the worker and its ffmpeg calls share (no windows popping up), and its
        # own process group so Ctrl+C in the app's terminal doesn't stop it
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    with open(os.path.join(project_dir, LOG_FILE), "a", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-u", os.path.join(ROOT, "runner.py"), project_dir],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                **kwargs)
    # Written right away so the page shows "running" before the worker has even imported anything
    # (unless the worker was quicker and already wrote its own)
    current = read_status(project_dir)
    if current and current.get("pid") == proc.pid:
        return True
    now = time.time()
    _write_status(project_dir, {"state": "running", "pid": proc.pid, "started": now, "heartbeat": now,
                                "progress": None, "log": ["Starting..."], "outcome": None})
    return True


# ---------------------------------------------------------------- The worker

def _acquire_lock(project_dir: str) -> bool:
    path = os.path.join(project_dir, LOCK_FILE)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                with open(path) as f:
                    holder = int(f.read().strip() or 0)
            except (OSError, ValueError):
                holder = 0
            if _pid_alive(holder) and holder != os.getpid():
                return False
            os.remove(path)  # left behind by a run that died
    return False


def work(project_dir: str):
    if not _acquire_lock(project_dir):
        print(f"Another run already holds {LOCK_FILE} - exiting")
        return

    # Imported here so starting a run from the page stays instant
    from pipeline import run_pipeline, load_state
    from db import init_db, save_project

    lock = threading.Lock()
    status = {"state": "running", "pid": os.getpid(), "started": time.time(), "heartbeat": time.time(),
              "progress": None, "log": [], "outcome": None}
    stop = threading.Event()

    def write():
        with lock:
            status["heartbeat"] = time.time()
            _write_status(project_dir, status)

    def heartbeat():
        while not stop.wait(HEARTBEAT_SECONDS):
            write()

    def log(message):
        print(message, flush=True)
        with lock:
            status["log"] = (status["log"] + [str(message)])[-MAX_LOG_LINES:]
            status["progress"] = None  # a new stage starts; its counter comes with its first scene
        write()

    def progress(stage, done, total):
        with lock:
            status["progress"] = {"stage": stage, "done": done, "total": total}
        write()

    write()
    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        outcome = run_pipeline(project_dir, log=log, progress=progress)
    except Exception as e:
        traceback.print_exc()
        outcome = {"ok": False, "stage": "pipeline", "errors": {"exception": str(e)}}

    if outcome["ok"]:
        try:
            state = load_state(project_dir)
            init_db()
            save_project(state["topic"], state["script"], outcome["result"]["video"], outcome["result"]["srt"])
        except Exception as e:
            print(f"Couldn't record the video in the project list: {e}")

    stop.set()
    with lock:
        status.update(state="done" if outcome["ok"] else "review" if outcome.get("review") else "failed",
                      outcome=outcome, finished=time.time(), progress=None)
    write()
    try:
        os.remove(os.path.join(project_dir, LOCK_FILE))
    except OSError:
        pass


if __name__ == "__main__":
    work(sys.argv[1])
