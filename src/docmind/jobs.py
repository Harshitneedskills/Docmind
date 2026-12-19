"""Tiny in-process background job runner with progress, for long tasks (fetching, tuning, training)."""
import threading
import traceback
import uuid

_JOBS: dict[str, dict] = {}


def start(kind: str, fn, **kwargs) -> str:
    """fn(progress, **kwargs) -> result. `progress(frac, message)` updates the job."""
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "kind": kind, "status": "running", "progress": 0.0, "message": "starting", "result": None, "error": None}
    _JOBS[jid] = job

    def progress(frac: float, message: str = ""):
        job["progress"], job["message"] = round(min(max(frac, 0), 1), 3), message

    def run():
        try:
            job["result"] = fn(progress, **kwargs)
            job["status"], job["progress"], job["message"] = "done", 1.0, "done"
        except Exception as e:  # surface to the UI instead of dying silently
            job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
            job["trace"] = traceback.format_exc()[-1500:]

    threading.Thread(target=run, daemon=True).start()
    return jid


def get(jid: str) -> dict | None:
    j = _JOBS.get(jid)
    return {k: v for k, v in j.items() if k != "trace"} if j else None


def wait(jid: str, timeout: float = 60) -> dict:
    import time
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = get(jid)
        if j and j["status"] != "running":
            return j
        time.sleep(0.05)
    raise TimeoutError(jid)
