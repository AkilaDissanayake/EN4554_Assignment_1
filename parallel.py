"""Run several jobs at the same time on one GPU.

The models here are small, so one job uses only part of a big GPU like an A40.
Running a few jobs side by side finishes the whole list much sooner.

Each job is a shell command. Its output goes to a log file.
A job is skipped if its `done_file` already exists, so a stopped run can resume.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

# Settings that hide harmless messages, so the logs only show real progress and errors.
# - The RunPod disk does not allow changing file permissions, so Hugging Face prints a
#   "Could not set the permissions" warning for every downloaded file. It is harmless.
# - Download progress bars would fill the log files with thousands of lines.
QUIET_ENV = {
    "PYTHONUNBUFFERED": "1",                 # write messages to the log straight away
    "PYTHONWARNINGS": "ignore",              # hide Python library warnings
    "TOKENIZERS_PARALLELISM": "false",       # hide a tokenizer warning about forking
    "TRANSFORMERS_VERBOSITY": "error",       # transformers: errors only
    "HF_HUB_VERBOSITY": "error",             # Hugging Face downloads: errors only
    "DATASETS_VERBOSITY": "error",           # datasets library: errors only
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",     # no download progress bars
    "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
    "PIP_NO_CACHE_DIR": "1",                 # the pip cache folder is not writable on RunPod
    # Lets PyTorch reuse GPU memory better, so several jobs fit on one GPU more reliably.
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def usable_cpus() -> int:
    """How many CPU cores this pod may really use.

    Inside a RunPod container, os.cpu_count() often reports the whole host machine
    (e.g. 128 cores), not the pod's share. The real limit is in the container's
    cgroup settings, so we read that first.
    """
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]   # e.g. "800000 100000"
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())          # older cgroup version
        per = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return max(1, q // per)
    except (OSError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 4


def quiet():
    """Apply QUIET_ENV to this Python process too (call it at the top of a notebook)."""
    import warnings
    for k, v in QUIET_ENV.items():
        os.environ.setdefault(k, v)
    warnings.filterwarnings("ignore")


def _last_line(path: str, n_bytes: int = 4000) -> str:
    """The latest message in a log file, shortened to fit on one line."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - n_bytes))
            text = f.read().decode(errors="ignore")
    except OSError:
        return ""
    # Progress bars overwrite their line with "\r", so treat it as a new line too.
    lines = [l.strip() for l in text.replace("\r", "\n").split("\n") if l.strip()]
    return lines[-1][:110] if lines else ""


def _gpu_memory() -> str:
    """GPU memory in use and how busy the GPU is, read from nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        used, total, util = [x.strip() for x in out.stdout.strip().split("\n")[0].split(",")]
        return f"GPU memory {int(used) / 1024:.1f}/{int(total) / 1024:.0f} GB, busy {util}%"
    except Exception:
        return ""


def _show(text: str):
    """Print the status box. In a notebook, the old box is replaced instead of repeated."""
    try:
        from IPython.display import clear_output
        clear_output(wait=True)
    except ImportError:
        pass
    print(text, flush=True)


def run_jobs(jobs: list[dict], max_parallel: int = 4, log_dir: str = "logs", poll_s: int = 20) -> dict:
    """jobs: list of {"name", "cmd" (list of str), "cwd", "done_file" (optional)}.

    Returns {name: "done" | "skipped" | "failed (code N)"}.
    """
    os.makedirs(log_dir, exist_ok=True)
    # Every job gets the quiet settings (see QUIET_ENV at the top of this file).
    env = {**os.environ, **QUIET_ENV}
    status, queue, running = {}, [], {}
    # Jobs whose done_file exists already finished in an earlier session.
    for j in jobs:
        if j.get("done_file") and os.path.exists(j["done_file"]):
            status[j["name"]] = "skipped"
        else:
            queue.append(j)
    t0 = time.time()
    while queue or running:
        # Start waiting jobs while there is a free slot.
        while queue and len(running) < max_parallel:
            j = queue.pop(0)
            log = os.path.join(log_dir, f"{j['name']}.log")
            fh = open(log, "w")
            proc = subprocess.Popen(j["cmd"], cwd=j.get("cwd"), stdout=fh, stderr=subprocess.STDOUT, env=env)
            running[j["name"]] = (proc, fh, log, time.time())
        # Check which running jobs have finished. Exit code 0 means success.
        for name, (proc, fh, log, start) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                fh.close()
                status[name] = "done" if rc == 0 else f"failed (code {rc}) - see {log}"
                del running[name]
        # Redraw the status box.
        lines = [f"Elapsed {(time.time() - t0) / 60:.1f} min | running {len(running)} | waiting {len(queue)} | "
                 f"finished {len(status)}   {_gpu_memory()}", ""]
        for name, (_, _, log, start) in running.items():
            lines.append(f"  RUNNING {name:28s} {(time.time() - start) / 60:5.1f} min | {_last_line(log)}")
        for name, s in status.items():
            lines.append(f"  {s.split(' ')[0].upper():8s}{name:28s} {s if s.startswith('failed') else ''}")
        _show("\n".join(lines))
        if running:
            time.sleep(poll_s)
    return status


def report(status: dict):
    """Print a short summary of all jobs. Stops with a clear error if any job failed."""
    failed = {k: v for k, v in status.items() if v.startswith("failed")}
    done = sum(v == "done" for v in status.values())
    skipped = sum(v == "skipped" for v in status.values())
    print(f"Jobs: {done} finished now, {skipped} already done earlier, {len(failed)} failed.")
    if failed:
        lines = "\n".join(f"  - {k}: {v}" for k, v in failed.items())
        raise RuntimeError(f"{len(failed)} job(s) failed. Open the log files to see why:\n{lines}")
    print("All jobs finished successfully.")


def python_job(name: str, script: str, args: dict, cwd: str, done_file: str | None = None) -> dict:
    """Describe a job that runs a Python script with --key value arguments.

    e.g. python_job("run1", "train.py", {"seed": 0}, ".") runs: python train.py --seed 0
    """
    cmd = [sys.executable, script] + [x for k, v in args.items() for x in (f"--{k}", str(v))]
    return {"name": name, "cmd": cmd, "cwd": cwd, "done_file": done_file}
