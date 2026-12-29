"""Single source of motion IDs for both the sampler tests and nominal evaluation."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/t1/launch.json").read_text())
DATA = ROOT / CFG["data"]


def inventory():
    bank = {}
    with (DATA.parent / "pairs.tsv").open() as f:
        for full, split, n, count in list(csv.reader(f, delimiter="\t"))[1:]:
            if split == "missing":
                continue
            key = full[7:-10]
            if key in bank or not full.endswith("_keypoints"):
                raise ValueError(full)
            path = DATA / split / full[:6] / (key + ".pkl")
            bank[key] = [split, int(n), int(count), full, str(path)]
    return bank


def selection(bank, split):
    group = "val" if split == "panel" else split
    ids = [k for k, v in bank.items() if v[0] == group]
    if not ids:
        raise SystemExit(f"{group} 分区为空，请准备更多配对数据")
    if split == "panel":
        import random

        ids = random.Random(9857).sample(sorted(ids), min(96, len(ids)))
    return sorted(ids, key=lambda k: (-bank[k][2], k))
