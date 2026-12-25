"""Run GPU experiments in sequence with an independent utilization sampler."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
JOBS = {
    "reproduce": ["reproduce.py", "1c"],
    "primary": ["training.py", "historical", "cifar10", "fashion", "controls"],
    "language": ["language.py"],
    "transfer": ["training.py", "cifar100"],
    "replay": ["replay.py"],
    "stress": ["reproduce.py", "2b", "2c"],
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", choices=JOBS, nargs="+")
    args = parser.parse_args()
    sampler = subprocess.Popen([sys.executable, str(HERE / "telemetry.py"), str(os.getpid())])
    try:
        for job in args.jobs:
            script, *options = JOBS[job]
            print(f"Starting {job}", flush=True)
            subprocess.run([sys.executable, "-u", str(HERE / script), *options], check=True)
            if sampler.poll() is not None:
                raise RuntimeError("Telemetry sampler stopped")
            print(f"Finished {job}", flush=True)
    finally:
        sampler.terminate()
        sampler.wait()
