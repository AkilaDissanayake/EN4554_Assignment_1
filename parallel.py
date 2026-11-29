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
    # PYTHONUNBUFFERED makes each job write its messages to the log straight away.
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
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


def python_job(name: str, script: str, args: dict, cwd: str, done_file: str | None = None) -> dict:
    """Describe a job that runs a Python script with --key value arguments.

    e.g. python_job("run1", "train.py", {"seed": 0}, ".") runs: python train.py --seed 0
    """
    cmd = [sys.executable, script] + [x for k, v in args.items() for x in (f"--{k}", str(v))]
    return {"name": name, "cmd": cmd, "cwd": cwd, "done_file": done_file}
