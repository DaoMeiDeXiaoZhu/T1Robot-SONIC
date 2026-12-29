import os, time, json, torch, numpy as np
from pathlib import Path
from gear_sonic.utils.motion_lib.motion_lib_base import MotionLibBase, MotionlibMode
from gear_sonic.trl.callbacks.im_eval_callback import ImEvalCallback
from evaluation.fixed import Fixed
from training.bank import inventory

seq = json.load(open(os.environ["FOCUS_LIST"]))
db = inventory()


def ordered(self, motion_file):
    self.mode = MotionlibMode.directory
    self._motion_data_load = {
        k: dict(path=db[k][4], length=db[k][1], fps=30) for k in seq
    }
    self._motion_data_list = np.array(list(self._motion_data_load.values()))
    self._motion_data_keys = np.array(seq)
    self._num_unique_motions = len(seq)
    assert len(self._motion_data_load) == len(seq)
    print("ORDERED", len(seq), seq[:2])


MotionLibBase.load_data = ordered


class Scan(ImEvalCallback):
    def _post_eval_env_step(self, s):
        # Same early termination / time-out test as ImEvalCallback, without retaining hundreds of GB of pose arrays.
        m = self.env._motion_lib
        start = self.env.start_idx
        count = min(len(seq) - start, self.env.num_envs)
        if self.curr_steps == 0:
            ids = m._curr_motion_ids[self.env.motion_ids[:count]]
            assert ids.tolist() == list(range(start, start + count))
            self.lengths = m.get_motion_num_steps(self.env.motion_ids)[:count].clone()
            self.hit = torch.zeros_like(self.lengths)
            self.e = torch.zeros(count, device=self.env.device)
            self.dt0 = time.time()
            self.high = int(self.lengths.max())
            assert self.lengths.min() > 0
            if start == 0:
                r = self.env.motion_command.robot
                mass = r.root_physx_view.get_masses()
                torch.testing.assert_close(
                    mass, r.data.default_mass.cpu(), atol=1.0e-5, rtol=1.0e-5
                )
                assert len(m.smpl_data_keys) == len(seq)
                print(
                    "NOMINAL",
                    len(seq),
                    "T1",
                    mass[0].sum().item(),
                    self.env.num_envs,
                    "dt",
                    self.env.env.step_dt,
                )
            print(
                "BATCH", start, count, self.high, self.lengths.sum().item(), flush=True
            )
        died = s["dones"]
        died[s["extras"]["time_outs"]] = False
        active = (self.hit == 0) & (self.curr_steps < self.lengths)
        err = (
            (
                self.env.motion_command.robot_joint_pos[:count]
                - self.env.motion_command.joint_pos[:count]
            )
            .square()
            .mean(-1)
        )
        self.e += torch.where(active, err, 0.0)
        self.curr_steps += 1
        self.hit[active & died[:count].bool()] = self.curr_steps
        if self.curr_steps % 100 == 0:
            print(
                "STEP",
                self.curr_steps,
                self.high,
                (self.hit != 0).sum().item(),
                round(time.time() - self.dt0, 1),
                flush=True,
            )
        if self.curr_steps < self.high and (
            self.curr_steps % 20
            or ((self.hit == 0) & (self.curr_steps < self.lengths)).any()
        ):
            return s
        lens = self.lengths.tolist()
        hit = self.hit.tolist()
        rms = (
            (self.e / torch.where(self.hit > 0, self.hit, self.lengths))
            .sqrt()
            .rad2deg()
            .tolist()
        )
        rows = {
            k: [int(L), int(h), round(float(v), 6)]
            for k, L, h, v in zip(seq[start : start + count], lens, hit, rms)
        }
        p = Path(self.output_dir) / ("batch_%06d.json" % start)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, allow_nan=False))
        tmp.replace(p)
        print("SAVED", p, len(rows), sum(x > 0 for x in hit), flush=True)
        self.env_eval_loop_idx += 1
        if start + count == len(seq):
            s["end_eval"] = True
            return s
        self.env.forward_motion_samples(self.args.global_rank, self.args.world_size)
        s["obs"] = self.env.reset_all(global_rank=self.args.global_rank)
        self.model.policy.init_rollout()
        s["dones"] = torch.zeros(self.env.num_envs, device=self.env.device)
        self.curr_steps = 0
        return self._pre_eval_env_step(s)

    def _post_evaluate_policy(self, s):
        return {"complete": True, "count": len(seq)}
