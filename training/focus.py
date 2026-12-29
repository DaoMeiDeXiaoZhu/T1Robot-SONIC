from training.smooth import SmoothT1
from training.stage3 import Stage, atomic
from gear_sonic.utils.motion_lib.motion_lib_base import MotionLibBase
from training.sampler import install
from pathlib import Path
import json, os


class Focus(SmoothT1):
    def __init__(self, **kw):
        super().__init__(**kw)
        if os.getenv("T1_FOCUS"):
            install(MotionLibBase, json.load(open(os.environ["T1_FOCUS"])))


class Monitor(Stage):
    def on_step_end(self, args, state, control, **kw):
        super().on_step_end(args, state, control, **kw)
        if self.start is not None and (
            state.global_step % 25 == 0 or not hasattr(self, "once")
        ):
            lib = kw["env"]._motion_lib
            self.once = True
            total, hard, window, start = lib.focus_stats.tolist()
            assert total > 0 and 0 < hard < total, (total, hard)
            ac = kw["accelerator"]
            atomic(
                self.out / f"sampler{ac.process_index}.json",
                dict(
                    step=state.global_step,
                    total=total,
                    hard=hard,
                    fraction=hard / total,
                    pre=window,
                    zero=start,
                ),
            )
