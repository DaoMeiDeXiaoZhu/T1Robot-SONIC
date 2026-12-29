"""Offline validation of the distribution. Python standard library only."""

from pathlib import Path
from xml.etree import ElementTree as ET
import ast, hashlib, json

root = Path(__file__).resolve().parents[1]
a = root / "assets/t1"
mapping = json.loads((a / "mapping.json").read_text())
motors = json.loads((a / "motor_config_manifest.json").read_text())["joints"]
assert len(motors) == len(mapping["isaac_order"]) == 29
assert [row["g1_joint"] for row in motors] == mapping["motion_order"]
for file in (
    "urdf/retarget.urdf",
    "urdf/sonic.urdf",
    "urdf/T1_l3_hand.urdf",
    "mjcf/sonic.xml",
    "mjcf/T1_sonic_skeleton.xml",
):
    path = a / file
    model = ET.parse(path)
    for mesh in model.findall(".//mesh"):
        if mesh.get("filename"):
            assert (path.parent / mesh.get("filename")).is_file(), mesh.attrib
        if mesh.get("file"):
            assert (
                path.parent / model.find("compiler").get("meshdir") / mesh.get("file")
            ).is_file(), mesh.attrib
    if file.endswith(".urdf"):
        names = {
            j.get("name") for j in model.findall("joint") if j.get("type") != "fixed"
        }
        assert names == {
            m["g1_joint" if file == "urdf/sonic.urdf" else "t1_joint"] for m in motors
        }
        if "retarget" in file:
            links = {j.get("name") for j in model.findall("link")}
            c = json.loads((root / "configs/robots/t1.json").read_text())
            assert set(c["links"].values()) | {c["torso"]} <= links
for folder in ["scripts", "tests", "retarget", "training", "evaluation"]:
    for f in (root / folder).rglob("*.py"):
        ast.parse(f.read_text(), filename=str(f))
folder = root / "checkpoints/9857"
for row in (folder / "SHA256SUMS").read_text().splitlines():
    digest, name = row.split()
    h = hashlib.sha256()
    with (folder / name).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise SystemExit(f"{name} 校验失败，请检查 Git LFS 下载")
print("T1 29 DOF · assets, mapping, Python syntax, checkpoint and config OK")
