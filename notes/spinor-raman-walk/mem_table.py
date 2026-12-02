"""The memory arms of step 5, read from their logs: median over the samples of each arm.

Usage: mem_table.py <folder with mem-<tag>-<route>-s<n>.log>
Prints, per cell and route, the cgroup memory.peak after the setup, after the Raman tensors
and after the matrix (median, with the spread and the count), in MiB.
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

rows = defaultdict(lambda: defaultdict(list))
pattern = re.compile(r"after (the setup|the Raman tensors|the matrix), memory\.peak = ([\d.]+) MiB")
for path in sorted(Path(sys.argv[1]).glob("mem-*-s[0-9].log")):
    match = re.match(r"mem-(.+)-(walk1|whole)-s\d\.log", path.name)
    if not match:
        continue
    text = path.read_text()
    if "# exit 0" not in text:
        continue
    for stage, value in pattern.findall(text):
        rows[(match.group(1), match.group(2))][stage].append(float(value))
for (cell, route), stages in sorted(rows.items()):
    parts = []
    for stage in ("the setup", "the Raman tensors", "the matrix"):
        values = stages.get(stage, [])
        if values:
            parts.append(f"{stage}: {statistics.median(values):.1f} "
                         f"(spread {max(values) - min(values):.1f}, n = {len(values)})")
    print(f"{cell:12s} {route:6s} " + "; ".join(parts))
