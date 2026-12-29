"""Download the two original distributions, or extract existing local archives."""

import argparse, json, shutil, tarfile, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / "datasets"


def unpack(stream, top, ext):
    # Only write ordinary files under the chosen local directory.
    with tarfile.open(fileobj=stream, mode="r|*", bufsize=1024 * 1024) as src:
        n = 0
        for m in src:
            p = Path(m.name)
            if m.isdir():
                continue
            if (
                not m.isfile()
                or p.is_absolute()
                or ".." in p.parts
                or p.parts[0] != top
            ):
                raise ValueError(m.name)
            if p.suffix.lower() != ext:
                continue
            dst = folder / p
            if not dst.resolve().is_relative_to(folder.resolve()):
                raise ValueError(p)
            if not dst.exists():
                dst.parent.mkdir(exist_ok=True, parents=True)
                tmp = dst.with_suffix(ext + ".part")
                with src.extractfile(m) as fin, tmp.open("wb") as fout:
                    shutil.copyfileobj(fin, fout)
                if tmp.stat().st_size != m.size:
                    raise OSError(dst)
                tmp.replace(dst)
            elif dst.stat().st_size != m.size:
                raise ValueError(f"Existing file size mismatch {dst}")
            n += 1
            if n % 5000 == 0:
                print(top, n, flush=True)
        if not n:
            raise ValueError("No motion files found")
        print(top, n)
    while stream.read(1024 * 1024):
        pass


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--local", action="store_true")
    a.add_argument("--only", choices=["soma", "smpl", "both"], default="both")
    args = a.parse_args()
    dst = folder / "archives"
    dst.mkdir(exist_ok=True, parents=True)
    if not args.local:
        from huggingface_hub import hf_hub_download
    if args.only != "smpl":
        name = "soma_uniform.tar.gz"
        if not args.local:
            hf_hub_download(
                "bones-studio/seed", name, repo_type="dataset", local_dir=dst
            )
        with (dst / name).open("rb") as f:
            unpack(f, "soma_uniform", ".bvh")
    if args.only != "soma":
        rev = json.loads((ROOT / "configs/t1/launch.json").read_text())["hf"]
        names = ["bones_seed_smpl/bones_seed_smpl.tar.part_a" + c for c in "abcdefg"]
        if not args.local:
            for name in names:
                hf_hub_download("nvidia/GEAR-SONIC", name, revision=rev, local_dir=dst)
        files = [dst / p for p in names]
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(path)
        with subprocess.Popen(
            ["cat", *map(str, files)], stdout=subprocess.PIPE
        ) as proc:
            with proc.stdout as f:
                unpack(f, "smpl_filtered", ".pkl")
            if proc.wait():
                raise OSError("Could not read SMPL parts")


if __name__ == "__main__":
    main()
