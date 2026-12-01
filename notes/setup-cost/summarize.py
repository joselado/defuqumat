"""The stage table of a series, as medians over its samples.

    python summarize.py <dir> <tag> [<tag> ...]

Reads ``<dir>/<tag>-<n>.json`` for the counted samples (``n`` a number, the
warm-up ``-w`` left out) and prints, per stage, the median inclusive and
exclusive wall time, and the per-process compile work summed over all stages
(tracing, lowering, backend compile and cache retrieval; every executable was a
cache hit in these runs, so the backend figure is JAX's bookkeeping of a hit).
"""

import glob
import json
import os
import statistics
import sys

directory, tags = sys.argv[1], sys.argv[2:]
for tag in tags:
    files = sorted(f for f in glob.glob(os.path.join(directory, f"{tag}-*.json"))
                   if os.path.basename(f)[len(tag) + 1:-5].isdigit())
    infos = [json.load(open(f)) for f in files]
    if not infos:
        continue
    first = infos[0]
    print(f"== {tag}: {len(infos)} samples, {first['sym']}, nk {first['nk']}, "
          f"npwx {first['npwx']}, ngm {first['ngm']}, cpu {first['affinity']}")
    for key in ("setup_s", "to_first_iteration_s", "first_iteration_after_setup_s"):
        values = [x[key] for x in infos if x.get(key) is not None]
        if values:
            print(f"   {key:32s} median {statistics.median(values):7.2f} s "
                  f"({', '.join(f'{v:.2f}' for v in values)})")
    for i in range(len(first.get("iterations_s", []))):
        values = [x["iterations_s"][i] for x in infos]
        print(f"   iteration {i + 1:<22d} median {statistics.median(values):7.2f} s")
    labels = [r["label"] for r in first["rows"] if "events" not in r]
    print(f"   {'stage':46s} {'incl':>7s} {'excl':>7s} {'trace':>6s} {'lower':>6s} {'cache':>6s} {'#exe':>5s}")
    totals = {"trace": [], "lower": [], "cache_retrieval": [], "backend_compile": []}
    for x in infos:
        for k in totals:
            totals[k].append(sum(r.get(k, 0.0) for r in x["rows"] if "events" not in r))
    for label in labels:
        rows = [next(r for r in x["rows"] if r["label"] == label) for x in infos]
        med = {k: statistics.median(r[k] for r in rows)
               for k in ("inclusive", "exclusive", "trace", "lower", "cache_retrieval")}
        print(f"   {label[:46]:46s} {med['inclusive']:7.2f} {med['exclusive']:7.2f} "
              f"{med['trace']:6.2f} {med['lower']:6.2f} {med['cache_retrieval']:6.2f} "
              f"{rows[0]['compiles']:5d}")
    print("   whole run, compile work: " + ", ".join(
        f"{k} {statistics.median(v):.2f} s" for k, v in totals.items()))
