"""Collect independent nvidia-smi samples while the specified GPU process lives."""
import argparse
import csv
import subprocess
import time

from records import OUT

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pid", type=int)
    pid = parser.parse_args().pid
    query = "timestamp,temperature.gpu,utilization.gpu,memory.used,power.draw"
    path = OUT / "telemetry.csv"
    with path.open("a", newline="") as output:
        writer = csv.writer(output)
        if not path.stat().st_size:
            writer.writerow(["pid", *query.split(",")])
        while str(pid) in subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], text=True
        ):
            line = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits", "-i", "0"],
                text=True,
            )
            writer.writerow([pid, *line.strip().split(", ")])
            output.flush()
            time.sleep(15)
