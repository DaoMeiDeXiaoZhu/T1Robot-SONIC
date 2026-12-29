"""SOMA Uniform -> per-robot MotionLib -> filtered paired training inputs."""

import argparse, fcntl, hashlib, json, math, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "datasets"


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(data)
    temp.replace(path)


def save(path, data):
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pkl.part")
    joblib.dump(data, temp, compress=1)
    temp.replace(path)


def family(key):
    return key.removesuffix("_M")


def holdout():
    cfg = ROOT / "configs/official"
    h = (
        (cfg / "history_test.txt").read_text().splitlines()
        + (cfg / "history_hold.txt").read_text().splitlines()
        + list(json.loads((cfg / "history_jump.json").read_text()))
        + [
            "220713_idle_loop_005__A023_keypoints",
            "210531_walk_forward_amateur_001__A001_keypoints",
        ]
    )
    return {family(k[7:-10]) for k in h}


def split(name, hold):
    key = family(name)
    x = int(hashlib.sha256(("v11/" + key).encode()).hexdigest()[:8], 16) % 1000
    return (
        "historical"
        if key in hold
        else "test"
        if x < 10
        else "val"
        if x < 20
        else "train"
    )


def pair(root, stem, name, m, hold):
    import joblib, numpy as np

    side = DS / "smpl_filtered" / (name + ".pkl")
    if not side.is_file():
        return "missing", 0
    h = joblib.load(side)
    n = len(m["dof"])
    t = len(h["smpl_joints"])
    if not (
        h["fps"] == 50
        and t == math.ceil(((n - 1) / 30) / 0.02)
        and len(h.get("original_pose_aa", range(n))) == n
    ):
        return "timing", t
    for f, shape in [
        ("pose_aa", (t, 72)),
        ("transl", (t, 3)),
        ("smpl_joints", (t, 24, 3)),
    ]:
        if h[f].shape != shape or not np.isfinite(h[f]).all():
            return "invalid", t
    group = split(name, hold)
    keys = ("root_trans_offset", "pose_aa", "dof", "root_rot", "smpl_joints", "fps")
    doc = {k: m[k] for k in keys}
    path = root / "paired" / group / stem[:6] / (name + ".pkl")
    save(path, {name: doc})
    read = joblib.load(path)[name]
    assert all(np.array_equal(read[k], doc[k]) for k in doc)
    return group, t


def process(f, root, hold, robot, solve, extract, signature):
    import joblib, numpy as np

    name = f.stem
    stem = f.parent.name + "_" + name + "_keypoints"
    qfile = root / "quality" / (stem + ".json")
    motion = root / "motionlib" / (stem + ".pkl")
    side = DS / "smpl_filtered" / (name + ".pkl")
    fingerprint = [
        signature,
        f.stat().st_size,
        f.stat().st_mtime_ns,
        side.stat().st_mtime_ns if side.exists() else 0,
    ]
    group = None
    if qfile.is_file() and motion.is_file():
        rec = json.loads(qfile.read_text())
        if rec["fingerprint"] == fingerprint:
            group = rec["split"]
            if (
                group not in ("train", "val", "test", "historical")
                or (root / "paired" / group / stem[:6] / (name + ".pkl")).exists()
            ):
                return
        if rec["fingerprint"][:3] != fingerprint[:3]:
            raise RuntimeError(f"{stem} 输入或配置已改变，请另选输出目录")
        if group in ("train", "val", "test", "historical"):
            raise RuntimeError("配对已改变，请另选输出目录")
        m = joblib.load(motion)
    else:
        z, ok, reason = extract(f)
        m, excess = solve(z)
        if robot["profile"] == "t1":
            from .optimize import optimize

            measures = optimize(z, m)
        else:
            measures = {
                "peak_degree": float(
                    np.rad2deg(np.abs(np.diff(m["dof"], axis=0)).max(initial=0))
                )
            }
        for k in ["dof", "pose_aa", "root_rot", "root_trans_offset"]:
            if not np.isfinite(m[k]).all():
                raise ValueError(k)
        save(motion, m)
        check = joblib.load(motion)
        assert all(np.array_equal(check[k], v) for k, v in m.items())
        rec = dict(
            key=stem,
            frames30=len(m["dof"]),
            source_ok=bool(ok),
            reason=reason,
            limit_excess=excess,
            **measures,
        )
    rec.update(fingerprint=fingerprint, frames50=0, split="review")
    if robot["profile"] == "generic":
        rec["split"] = "custom"
    elif (
        rec["source_ok"]
        and rec["limit_excess"] <= 0.01
        and not any(
            rec[k]
            for k in [
                "limits",
                "speed",
                "jumps",
                "reversals",
                "acceleration",
                "lost_flight",
            ]
        )
        and rec["added_slip_cm"] <= 5.0001
    ):
        rec["split"], rec["frames50"] = pair(root, stem, name, m, hold)
    atomic(qfile, json.dumps(rec, ensure_ascii=False, allow_nan=False))


def index(out):
    from collections import Counter

    meta = {}
    counts = Counter()
    families = {}
    lines = ["key\tsplit\tframes30\tframes50"]
    for p in sorted((out / "quality").glob("*.json")):
        r = json.loads(p.read_text())
        k, g, n, t = (r[x] for x in ["key", "split", "frames30", "frames50"])
        counts[g] += 1
        if not (out / "motionlib" / (k + ".pkl")).is_file():
            raise FileNotFoundError(k)
        if g not in ("train", "val", "test", "historical"):
            continue
        key = k[7:-10]
        if families.setdefault(family(key), g) != g:
            raise ValueError("mirror split mismatch " + key)
        if g == "train":
            meta[key] = dict(length=n, fps=30.0)
        lines.append(f"{k}\t{g}\t{n}\t{t}")
    if meta:
        folder = out / "paired/train"
        paths = [p.stem for p in folder.glob("*/*.pkl")]
        if len(paths) != len(meta) or set(paths) != set(meta):
            raise ValueError("训练目录存在未登记文件，请使用独立输出目录")
        save(folder / "metadata.pkl", meta)
    atomic(out / "pairs.tsv", "\n".join(lines) + "\n")
    atomic(out / "summary.json", json.dumps(counts, indent=2))
    print("运动质量与分区", dict(counts), flush=True)
    return counts


def worker(batch, profile, out, signature):
    from .initial import setup
    from .keypoints import extract

    config = json.loads(profile.read_text())
    solve = setup(config)
    hold = holdout()
    errors = []
    start = time.monotonic()
    for i, line in enumerate(batch.read_text().splitlines(), 1):
        try:
            process(Path(line), out, hold, config, solve, extract, signature)
        except Exception as exc:
            import traceback

            errors.append([line, traceback.format_exc()])
            print(line, exc, file=sys.stderr)
        if i % 25 == 0:
            print(batch.stem, i, round(time.monotonic() - start, 2), "s", flush=True)
    atomic(batch.with_suffix(".errors.json"), json.dumps(errors, ensure_ascii=False))
    if errors:
        raise SystemExit(
            f"{len(errors)} 段失败，详见 {batch.with_suffix('.errors.json')}"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=DS / "soma_uniform/bvh")
    p.add_argument("--output", type=Path)
    p.add_argument("--robot", type=Path, default=ROOT / "configs/robots/t1.json")
    p.add_argument("--limit", type=int)
    p.add_argument("--gpus", default="0", help="物理 GPU 编号列表或 cpu")
    p.add_argument("--cuda-kernels", action="store_true", help="使用 nvcc 编译精修核")
    p.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    a = p.parse_args()
    cfg = json.loads(a.robot.read_text())
    ident = cfg["id"]
    if not re.fullmatch("[a-z][a-z0-9_-]*", ident) or cfg["profile"] not in (
        "t1",
        "generic",
    ):
        p.error("invalid robot profile")
    if (ident == "t1") != (cfg["profile"] == "t1"):
        p.error("t1 is reserved")
    if ident == "t1" and cfg != json.loads(
        (ROOT / "configs/robots/t1.json").read_text()
    ):
        p.error("定制机器人请使用 generic")
    root = (
        a.output or (DS / "retargeted" if ident == "t1" else DS / "custom" / ident)
    ).resolve()
    if a.worker:
        return worker(Path(a.worker[0]), a.robot, root, a.worker[1])
    if ident != "t1" and root == (DS / "retargeted").resolve():
        p.error("自定义机器人请使用独立目录")
    gpu = a.gpus.split(",")
    if a.gpus != "cpu" and (
        not all(x.isdigit() for x in gpu) or len(set(gpu)) != len(gpu)
    ):
        p.error("invalid devices")
    if a.gpus == "cpu" and a.cuda_kernels:
        p.error("CPU 模式无法启用 CUDA 内核")
    if a.limit is not None and a.limit < 1:
        p.error("--limit 必须为正数")
    files = sorted(a.input.resolve().glob("*/*.bvh"))[: a.limit]
    if not files:
        p.error("找不到 bvh/六位日期/*.bvh")
    seen = set()
    for f in files:
        if (
            not re.fullmatch("[0-9]{6}", f.parent.name)
            or f.stem in seen
            or "\n" in str(f)
            or "\t" in str(f)
        ):
            p.error(f"格式错误或同名冲突 {f}")
        seen.add(f.stem)
    digest = hashlib.sha256(a.robot.read_bytes() + (ROOT / cfg["urdf"]).read_bytes())
    for path in sorted((ROOT / "retarget").rglob("*")):
        if path.suffix in (".py", ".cu", ".cc", ".json"):
            digest.update(path.read_bytes())
    sig = digest.hexdigest()
    work = root / "tasks"
    work.mkdir(parents=True, exist_ok=True)
    with (work / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = work / "manifest"
        descriptor = sig + "\n" + "\n".join(str(f) for f in files)
        if manifest.exists() and manifest.read_text() != descriptor:
            p.error("输出目录包含其他任务。小批量与全库请分开指定 --output")
        atomic(manifest, descriptor)
        procs = []
        for i, dev in enumerate(gpu[: len(files)]):
            part = work / f"part{i}.txt"
            atomic(part, "\n".join(map(str, files[i :: len(gpu)])))
            env = os.environ.copy()
            env.update(
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
                CUDA_VISIBLE_DEVICES="" if dev == "cpu" else dev,
                JAX_PLATFORMS="cpu" if dev == "cpu" else "cuda",
                T1_KERNEL="cuda" if a.cuda_kernels else "cpu",
                XLA_PYTHON_CLIENT_PREALLOCATE="false",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            )
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "retarget.pipeline",
                        "--output",
                        str(root),
                        "--robot",
                        str(a.robot.resolve()),
                        "--worker",
                        str(part),
                        sig,
                    ],
                    env=env,
                    pass_fds=(lock.fileno(),),
                )
            )
        status = [x.wait() for x in procs]
        if any(status):
            raise SystemExit(
                "重定向未完成，请检查 tasks/*.errors.json 后重试，不生成部分训练索引"
            )
        counts = index(root)
        if sum(counts.values()) != len(files):
            raise RuntimeError("输出数异常")
        if not counts["train"] and ident == "t1":
            print("无可训练配对，请检查 SMPL、动作分区及质量筛查")


if __name__ == "__main__":
    main()
