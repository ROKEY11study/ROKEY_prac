"""Sample Linux RSS and CPU for a preview launch and its child processes."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep


def processes():
    output = subprocess.check_output(["ps", "-e", "-o", "pid=,ppid=,rss="], text=True)
    return {pid: (parent, rss) for pid, parent, rss in (map(int, row.split()) for row in output.splitlines())}


def tree(table, root):
    found = {root}
    while True:
        children = {pid for pid, (parent, _) in table.items() if parent in found}
        if children <= found:
            return found
        found |= children


def ticks(pid):
    # The comm field may contain whitespace and closing parentheses.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[11])+int(fields[12])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pid", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=35.)
    args = parser.parse_args()
    started = previous_time = monotonic()
    previous = {}
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["elapsed_s", "process_count", "rss_mib", "cpu_pct_of_one_core"])
        while monotonic()-started < args.seconds:
            table = processes()
            if args.pid not in table:
                break
            members = tree(table, args.pid)
            current = {}
            for pid in members:
                try:
                    current[pid] = ticks(pid)
                except FileNotFoundError:
                    continue
            now = monotonic()
            if previous:
                used = sum(current[pid]-previous[pid] for pid in current.keys() & previous.keys())
                cpu = 100*used/os.sysconf("SC_CLK_TCK")/(now-previous_time)
                writer.writerow([round(now-started, 3), len(members),
                                 round(sum(table[pid][1] for pid in members)/1024, 2), round(cpu, 2)])
                file.flush()
            previous, previous_time = current, now
            sleep(.5)


if __name__ == "__main__":
    main()
