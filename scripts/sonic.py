"""Portable entry point. GPU jobs only run when --execute is explicit."""

import argparse
import fcntl
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from training.bank import ROOT, CFG, DATA, inventory, selection

RUNS = ROOT / "runs"
SMPL = ROOT / CFG["smpl"]
FAIL = ROOT / CFG["failures"]
REWARD = ROOT / CFG["reward"]
PY = sys.executable


def read(path):
    return json.loads(path.read_text())


def require(path):
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"缺少文件 {path}")
    return path


def checkpoint(label):
    if label in map(str, CFG["steps"]):
        folder = ROOT / "checkpoints" / label
        path = folder / f"model_step_{int(label):06d}.pt"
    elif re.fullmatch(r"[a-z0-9_]+/(half|last)", label):
        folder = RUNS / label.split("/")[0]
        path = RUNS / (label + ".pt")
        require(path.with_name(path.stem + "_saved.json"))
    else:
        raise SystemExit("请给出登记的步数或 新实验名/half、实验名/last")
    require(folder / "config.yaml")
    return require(path)


def status():
    print("T1 SONIC · 9857 · 新作业")
    if (RUNS / "STOP").exists():
        print("训练暂停标志已设置")
    jobs = sorted(RUNS.glob("*/job.json"), key=lambda p: p.stat().st_mtime)
    if not jobs:
        print("统一入口尚无新作业")
    for path in jobs[-8:]:
        job = read(path)
        d = path.parent
        flag = d / "exit.json"
        text = ""
        if (d / "progress.json").exists():
            info = read(d / "progress.json")
            end = datetime.fromtimestamp(info["deadline"], ZoneInfo("Asia/Shanghai"))
            text = f"{info['status']}  step {info['step']}  {info['percent']:.1f}%  预计截止 {end:%m-%d %H:%M} UTC+8"
        if flag.exists():
            text += f"  退出码 {read(flag)['code']}"
        elif not Path(f"/proc/{job['pid']}").exists():
            text += "  进程已退出，未记录退出码"
        print(d.name, job["action"], text or "进程存在，等待结果")


def verify_weights():
    import hashlib

    folder = ROOT / "checkpoints/9857"
    for line in require(folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        with require(folder / name).open("rb") as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
            if h.hexdigest() != digest:
                raise SystemExit(
                    f"{name} 校验失败。若为 Git LFS 指针请运行 git lfs pull"
                )


def check():
    import torch, joblib

    verify_weights()
    model = torch.load(
        checkpoint("9857"), map_location="cpu", mmap=True, weights_only=False
    )
    assert model["state"].global_step == 9857
    for name in ("policy_state_dict", "value_state_dict"):
        print(name, len(model[name]))
    for f in [
        "assets/t1/urdf/sonic.urdf",
        "assets/t1/mjcf/sonic.xml",
        "engine/gear_sonic/train_agent_trl.py",
        "engine/gear_sonic/eval_agent_trl.py",
    ]:
        require(ROOT / f)
    bank = inventory()
    train = joblib.load(require(DATA / "train/metadata.pkl"))
    assert set(train) == {k for k, r in bank.items() if r[0] == "train"}
    families = {}
    for k, r in bank.items():
        require(Path(r[4]))
        require(SMPL / (k + ".pkl"))
        assert families.setdefault(k.removesuffix("_M"), r[0]) == r[0]
    print("配对检查通过", dict(Counter(r[0] for r in bank.values())))
    if FAIL.is_file():
        validate_failures(bank)
        if len(train) > 1000:
            subprocess.run([PY, "-B", "scripts/check_sampler.py"], check=True)


def validate_failures(bank):
    failed = read(require(FAIL))
    train = {k for k, r in bank.items() if r[0] == "train"}
    if not (
        0 < len(failed) < len(train)
        and set(failed) <= train
        and all(isinstance(n, int) and n > 0 for n in failed.values())
    ):
        raise SystemExit("失败集必须是当前训练集的非空真子集，帧编号从 1 开始")


def launch(args):
    train = args.action == "train"
    if not re.fullmatch("[a-z0-9_]+", args.name):
        raise SystemExit("实验名仅允许小写字母、数字和下划线")
    if train:
        if not re.fullmatch(r"[0-9]+(,[0-9]+)*", args.gpus) or args.envs < 1:
            raise SystemExit("请设置有效 GPU 列表和每卡环境数")
        devices = list(map(int, args.gpus.split(",")))
    else:
        devices = [args.gpu]
    world = len(devices)
    if len(set(devices)) != world or min(devices) < 0:
        raise SystemExit("GPU 编号错误或重复")
    if args.source == "9857":
        verify_weights()
    source = checkpoint(args.source)
    out = RUNS / args.name
    if out.exists() or out.is_symlink():
        raise SystemExit(f"拒绝覆盖已有实验 {out}")
    print("并行环境总数", world * args.envs) if train else None
    env = os.environ.copy()
    motion = "manager_env.commands.motion"
    lib = motion + ".motion_lib_cfg"
    cmd = [PY, "-m"]
    if train:
        if not math.isfinite(args.hours) or args.hours * 3600 < 1:
            raise SystemExit("请指定有效训练小时数")
        if args.execute:
            require(DATA / "train/metadata.pkl")
            require(DATA.parent / "pairs.tsv")
        env["T1_WORLD_SIZE"] = str(world)
        resume = "/" in args.source
        env.update(
            STAGE_OUT=str(out),
            BUDGET_SECONDS=str(int(args.hours * 3600)),
            T1_COST=str(require(REWARD)),
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        focus = args.mode == "focus"
        if focus:
            validate_failures(inventory())
            env["T1_FOCUS"] = str(require(FAIL))
        target = "training.focus.Focus" if focus else "training.smooth.SmoothT1"
        callback = "training.focus.Monitor" if focus else "training.stage3.Stage"
        cmd += [
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={world}",
            "--module",
            "gear_sonic.train_agent_trl",
            "+exp=" + CFG["official"],
            f"+checkpoint={out}/parent.pt",
            f"++resume={str(resume).lower()}",
            f"num_envs={args.envs}",
            "headless=True",
            "use_wandb=False",
            f"num_gpus={world}",
            f"multi_gpu={world > 1}",
            f"experiment_dir={out}",
            f"manager_env._target_={target}",
            f"++{lib}.motion_file={DATA}/train",
            f"{lib}.asset.assetFileName=sonic.xml",
            "++callbacks.model_save.save_last_frequency=100",
            "++callbacks.model_save.save_frequency=10000",
            "+callbacks.stage._target_=" + callback,
        ]
        if focus:
            cmd += ["++callbacks.im_resample.motion_resample_frequency=125"]
    else:
        ids = selection(inventory(), args.split)
        env.update(FOCUS_LIST=str(out / "ids.json"), T1_CACHE_GROUP=f"eval{args.gpu}")
        cmd += [
            "gear_sonic.eval_agent_trl",
            f"+checkpoint={source}",
            "+headless=True",
            "++manager_env._target_=evaluation.scan.Fixed",
            "++eval_callbacks=im_eval",
            "++run_eval_loop=False",
            "++callbacks.im_eval._target_=evaluation.scan.Scan",
            f"++num_envs={min(len(ids), args.batch)}",
            "+manager_env/terminations=tracking/eval",
            f"++{lib}.motion_file={DATA}",
            f"++{motion}.randomize_wrist_poses=false",
            f"++{motion}.teleop_sample_prob_when_smpl=0.0",
            f"++{motion}.cat_upper_body_poses=false",
            f"++{motion}.freeze_frame_aug=false",
            "++use_encoder=smpl",
            f"++eval_output_dir={out}",
            "++use_wandb=false",
            f"++{lib}.adaptive_sampling.enable=false",
            "++exp_base=sonic_v1_1",
        ]
    cmd += [
        f"hydra.run.dir={out}",
        f"++{lib}.smpl_motion_file={SMPL}",
        f"++{lib}.multi_thread=false",
        f"++{motion}.debug_vis=false",
        f"++{lib}.asset.assetRoot={ROOT}/assets/t1/mjcf/",
    ]
    print("来源", source, "GPU", devices, "输出", out)
    print(shlex.join(cmd))
    if not args.execute:
        print("仅预览，未启动")
        return
    require(ROOT / "engine/gear_sonic/train_agent_trl.py")
    RUNS.mkdir(exist_ok=True)
    if not train and args.batch < 1:
        raise SystemExit("batch 应为正数")
    with (RUNS / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("已有作业持锁")
        if train and (RUNS / "STOP").exists():
            raise SystemExit("存在 runs/STOP，保持暂停")
        if shutil.disk_usage(RUNS).free < 22 * 2**30:
            raise SystemExit("输出盘可用空间低于 22 GiB")
        uuids = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                ",".join(map(str, devices)),
                "--query-gpu=uuid",
                "--format=csv,noheader",
            ],
            text=True,
        ).split()
        assert len(set(uuids)) == len(devices) and all(
            u.startswith("GPU-") for u in uuids
        )
        env.update(
            CUDA_VISIBLE_DEVICES=",".join(uuids), NVIDIA_VISIBLE_DEVICES=",".join(uuids)
        )
        out.mkdir()
        if not train:
            # Keep engine exports away from the immutable release checkpoint.
            import shutil as sh

            sh.copyfile(source.parent / "config.yaml", out / "config.yaml")
            (out / source.name).symlink_to(source.resolve())
            cmd[cmd.index(f"+checkpoint={source}")] = f"+checkpoint={out / source.name}"
        if train:
            (out / "parent.pt").symlink_to(source.resolve())
        else:
            (out / "ids.json").write_text(json.dumps(ids))
        job = dict(
            vars(args),
            pid=os.getpid(),
            command=cmd,
            devices=uuids,
            launch=CFG,
            reward=read(REWARD) if train else None,
        )
        (out / "job.json").write_text(json.dumps(job, indent=2))
        print("日志", out / "run.log")
        with (out / "run.log").open("w") as log:
            result = subprocess.run(
                cmd,
                cwd=ROOT / "engine",
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
            )
        code = result.returncode
        if not train and not code:
            rows = {}
            for file in out.rglob("batch_*.json"):
                rows.update(read(file))
            if set(rows) != set(ids):
                code = 2
                print("评估输出不完整，请检查日志")
            else:
                passed = sum(v[1] == 0 for v in rows.values())
                summary = dict(passed=passed, total=len(rows), rate=passed / len(rows))
                (out / "summary.json").write_text(json.dumps(summary))
                print(summary)
                if args.split == "train":
                    fail = {k: v[1] for k, v in rows.items() if v[1] > 0}
                    (out / "failed_train.json").write_text(json.dumps(fail, indent=2))
        (out / "exit.json").write_text(json.dumps(dict(code=code)))
        raise SystemExit(code)


def main():
    parser = argparse.ArgumentParser(description="T1 SONIC · 训练与标称评估")
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("status", help="查看进度")
    subs.add_parser("check", help="CPU 权重、数据、采样检查")
    for action in ["train", "eval"]:
        p = subs.add_parser(
            action, help="多卡微调" if action == "train" else "单卡评估"
        )
        p.add_argument(
            "--name", default=action + datetime.now().strftime("_%Y%m%d_%H%M%S")
        )
        p.add_argument("--from", dest="source", default=CFG["checkpoint"])
        opts = p.add_mutually_exclusive_group()
        opts.add_argument("--execute", action="store_true", help="实际启动，默认只预览")
        opts.add_argument("--dry-run", action="store_true")
        if action == "train":
            p.add_argument("--hours", type=float, default=6)
            p.add_argument("--gpus", default="0")
            p.add_argument("--envs", type=int, default=CFG["envs_per_gpu"])
            p.add_argument("--mode", choices=["focus", "full"], default="full")
        else:
            p.add_argument(
                "--split", choices=["panel", "train", "val", "test"], default="panel"
            )
            p.add_argument("--gpu", type=int, default=0)
            p.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    if args.action == "status":
        status()
    elif args.action == "check":
        check()
    else:
        launch(args)


if __name__ == "__main__":
    main()
