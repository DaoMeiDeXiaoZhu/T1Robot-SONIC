"""Unit test using the actual unmodified library sampling methods, without launching another simulator."""

import ast, json
from pathlib import Path
import torch, numpy as np
from training.sampler import install

src = Path("engine/gear_sonic/utils/motion_lib/motion_lib_base.py").read_text()
base = next(
    v
    for v in ast.parse(src).body
    if isinstance(v, ast.ClassDef) and v.name == "MotionLibBase"
)
names = [
    "init_adaptive_sampling",
    "update_adaptive_sampling_motion_frames",
    "update_adaptive_sampling_motion_sequences",
    "update_adaptive_sampling_probabilities",
    "sample_motion_ids_and_time_steps",
]
base.body = [v for v in base.body if isinstance(v, ast.FunctionDef) and v.name in names]
exec(compile(ast.Module([base], type_ignores=[]), "motion_lib_base.py", "exec"))
MotionLibBase = globals()["MotionLibBase"]
torch.manual_seed(9857)
from training.bank import inventory

bank = inventory()
d = {k: dict(fps=30, length=v[1]) for k, v in bank.items() if v[0] == "train"}
m = MotionLibBase()
m._device = "cpu"
m.target_fps = 50
m._motion_data_keys = np.array(list(d))
m._motion_data_load = d
m._num_unique_motions = len(m._motion_data_keys)
m.adaptive_sampling_cfg = dict(
    bin_size=50, sequence_length_agnostic=True, pre_failure_sample_window=200
)
m.init_adaptive_sampling()
fail = json.load(open("datasets/failed_train.json"))
install(MotionLibBase, fail)
m.update_adaptive_sampling_motion_sequences()
for _ in range(3):
    m._curr_motion_ids = torch.multinomial(m._sampling_prob, 1024, replacement=True)
    m._motion_num_frames = m.adp_samp_num_frames[m._curr_motion_ids]
    m.update_adaptive_sampling_motion_frames()
    for n in [1, 512, 2048, 4096] * 5:
        i, t = m.sample_motion_ids_and_time_steps(n)
        assert ((t >= 0) & (t < m._motion_num_frames[i])).all()
    print(m.focus_stats.tolist())
t, h, _, _ = m.focus_stats.tolist()
assert 0.54 < h / t < 0.56
print("OK", t, h, h / t)
