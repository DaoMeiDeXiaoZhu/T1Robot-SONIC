"""Summarize the motion-level QC data; never changes the training split."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", type=Path, default=Path("datasets/retargeted"))
    p.add_argument(
        "--strict",
        action="store_true",
        help="Return nonzero if any T1 clip is held for review, invalid or unpaired",
    )
    a = p.parse_args()
    from retarget.labels import metric, units

    output = a.folder / "quality.csv"
    if not (a.folder / "quality").is_dir():
        p.error("请先执行重定向")
    counts = Counter()
    errors = Counter()
    totals = Counter()
    keys = [
        "key",
        "split",
        "frames30",
        "frames50",
        "limit_excess",
        "limits",
        "speed",
        "jumps",
        "reversals",
        "acceleration",
        "peak_degree",
        "max_slip_cm",
        "added_slip_cm",
        "penetration_mm",
        "lost_flight",
    ]
    columns = [
        f"{name}_{u}_{stage}"
        for name, u in zip(metric, units)
        for stage in ["初始", "精修"]
    ]
    with output.with_suffix(".csv.part").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(keys + ["持续超差"] + columns)
        for path in sorted((a.folder / "quality").glob("*.json")):
            r = json.loads(path.read_text())
            issues = r.get("exceeds_20pct", [])
            errors.update(issues)
            counts[r["split"]] += 1
            for k in ["jumps", "speed", "limits", "lost_flight", "acceleration"]:
                totals[k] += r.get(k, 0)
            w.writerow(
                [r.get(k, "") for k in keys]
                + ["|".join(issues)]
                + [v for n in metric for v in r.get("metrics", {}).get(n, ["", ""])]
            )
    if not counts:
        raise SystemExit("空目录")
    output.with_suffix(".csv.part").replace(output)
    print("动作分区", dict(counts))
    if "custom" not in counts:
        print("越线计数", dict(totals))
        print("持续超差的动作数", errors.most_common())
    print(output)
    if a.strict and any(counts[k] for k in ["review", "missing", "invalid", "timing"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
