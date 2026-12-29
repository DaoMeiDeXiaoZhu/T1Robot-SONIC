import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
xml = ET.parse(ROOT / "assets/t1/urdf/sonic.urdf")
mapping = json.load(open(ROOT / "assets/t1/mapping.json"))["joints"]
off = json.load(open(HERE / "offsets.json"))
sides = ["left", "right"]
links = [
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
]
parse = lambda s: np.fromstring(s, sep=" ")


def joint(n):
    j = xml.find('.//joint[@name="' + n + '_joint"]')
    p = j.find("origin")
    return (
        parse(p.get("xyz")),
        Rotation.from_euler("xyz", parse(p.get("rpy"))).as_matrix(),
        parse(j.find("axis").get("xyz")),
    )


def stack(x):
    return np.stack(x, axis=0)


chain = [list(map(stack, zip(*[joint(s + "_" + n) for s in sides]))) for n in links]


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-10)


def dot(x, y):
    return np.sum(x * y, axis=-1)


def angle(x, y):
    return np.rad2deg(np.arccos(np.clip(dot(unit(x), unit(y)), -1, 1)))


def mv(a, v):
    return (a @ v[..., None])[..., 0]


def unpack(q):
    n = len(q)
    p = 0
    rot = np.eye(3)
    for j, (xyz, r, ax) in enumerate(chain):
        p = p + mv(rot, xyz)
        t = (
            Rotation.from_rotvec((q[:, :, j, None] * ax).reshape(-1, 3))
            .as_matrix()
            .reshape(n, 2, 3, 3)
        )
        rot = rot @ r @ t
        if j == 1:
            sh = p
        if j == 3:
            e = p
            er = rot
    return e - sh, p - e, er, rot


def kp(k, p):
    z = np.load(p / (k + ".npy"), allow_pickle=True).item()
    P = z["positions"].astype("d")
    O = z["orientations"].astype("d")
    assert abs(z["fps"] - 30) < 0.01 and np.isfinite(P).all() and np.isfinite(O).all()
    return P, O


# Raw BVH +X left, -X right. Index side of the palm from root offsets in the uniform rig.
flip = np.array([1.0, -1.0])[:, None]
down = Rotation.from_euler("x", -90, degrees=True).as_matrix()
OHand = stack([off["LeftHand"], off["RightHand"]])
OFore = stack([off["LeftForeArm"], off["RightForeArm"]])
cross0 = np.array(
    [
        [0, 2.352677 + 1.525436, 0.137192 - 0.575687],
        [0, -2.337550 - 1.503904, -0.127667 + 0.605270],
    ]
)
radial = unit(cross0)


def calc(P, O, q):
    L = unit(P[:, 9] - P[:, 10])
    up = (P[:, 9] + P[:, 10] - P[:, 1] - P[:, 2]) * 0.5
    F = unit(np.cross(L, up))
    U = np.cross(F, L)
    assert norm(U).min() > 0.99
    body = np.stack([F, L, U], 1)[:, None]
    hu = mv(body, P[:, 11:13] - P[:, 9:11])
    hf = mv(body, P[:, 13:15] - P[:, 11:13])
    wh = body @ O[:, 13:15] @ down.T @ OHand
    eh = body @ O[:, 11:13] @ down.T @ OFore
    hx = wh[..., 0] * flip
    hz = mv(wh, radial)
    hy = np.cross(hz, hx)
    palm = np.stack([hx, hy, hz], -1)
    ru, rf, re, rw = unpack(q)
    h_bend = angle(eh[..., 0] * flip, hx)
    r_bend = angle(re[..., 0], rw[..., 0])
    hreach = unit(hu) * norm(ru)[..., None] + unit(hf) * norm(rf)[..., None]
    orient = np.rad2deg(np.arccos(np.clip(((palm * rw).sum((-2, -1)) - 1) / 2, -1, 1)))
    vals = np.stack(
        [
            angle(hu, ru),
            angle(hf, rf),
            abs(angle(hu, hf) - angle(ru, rf)),
            100 * norm(hreach - ru - rf),
            abs(h_bend - r_bend),
            angle(hx, rw[..., 0]),
            orient,
            h_bend,
            r_bend,
        ],
        -1,
    )
    assert np.isfinite(vals).all()
    return vals


mot = json.load(open(ROOT / "assets/t1/motor_config_manifest.json"))["joints"]
names = [a["t1_joint"] for a in mot]
jn = [mapping[x][:-6] for x in names]
leg = [list(map(stack, zip(*[joint(jn[j + b]) for b in [0, 6]]))) for j in range(6)]
waist = [joint(jn[j]) for j in range(12, 15)]
axes = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=float)


def tr(x):
    return x.swapaxes(-1, -2)


def rot(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(v.shape + (3,))


def gap(a, b):
    return np.rad2deg(np.arccos(np.clip(((a * b).sum((-2, -1)) - 1) * 0.5, -1, 1)))


def expand(a):
    return np.repeat(a[:, None], 2, axis=1)


def cm(x):
    return norm(x) * 100


def fk(q, root):
    n = len(q)
    Q = q[:, :12].reshape(-1, 2, 6)
    m = root[:, None]
    p = 0
    for j, (xyz, r, axis) in enumerate(leg):
        p = p + mv(m, xyz)
        m = m @ r @ rot(Q[:, :, j, None] * axis)
        if j == 0:
            hip = p
        if j == 2:
            thigh = m
        if j == 3:
            knee = p
            shin = m
    tor = root
    for j, (xyz, r, axis) in enumerate(waist):
        tor = tor @ r @ rot(q[:, 12 + j, None] * axis)
    return hip, knee, p, thigh, shin, m, tor


def evaluate(P, O, q, qr, trans):
    root = Rotation.from_quat(qr).as_matrix()
    hip, knee, ank, thigh, shin, feet, tor = fk(q, root)
    armq = q[:, 15:].reshape(-1, 2, 7)
    prior = calc(P, O, armq)
    ru, rf, re, rw = unpack(armq)
    L = unit(P[:, 9] - P[:, 10])
    up = P[:, 9] + P[:, 10] - P[:, 1] - P[:, 2]
    F = unit(np.cross(L, up))
    U = np.cross(F, L)
    ht = np.stack([F, L, U], 2)
    hp = O[:, 0] @ axes
    hh = P[:, 1:3]
    hk = P[:, 3:5]
    ha = P[:, 5:7] + O[:, 5:7, :, 1] * 0.05
    hf = O[:, 5:7] @ axes
    hu = hk - hh
    hl = ha - hk
    u = knee - hip
    l = ank - knee
    ku = unit(hu) * norm(u)[..., None]
    kl = unit(hl) * norm(l)[..., None]
    rs = P[:, 11:13] - P[:, 9:11]
    rb = P[:, 13:15] - P[:, 11:13]
    target_arm = unit(rs) * norm(ru)[..., None] + unit(rb) * norm(rf)[..., None]
    hu0 = unit(mv(tr(ht)[:, None], rs))
    target_upper = unit(rs) * norm(ru)[..., None]
    wh = O[:, 13:15] @ down.T @ OHand
    hx = wh[..., 0] * flip
    hz = mv(wh, radial)
    hy = np.cross(hz, hx)
    palm = np.stack([hx, hy, hz], -1)
    hleg = O[:, 1:3] @ axes
    hshin = O[:, 3:5] @ axes
    # Explicit PyRoki target positions including branch-specific upper-body scale.
    pelvis = P[:, 0] - 0.07 * O[:, 0, :, 1]
    upper = pelvis[:, None] * 0.85 + (P[:, 9:15] - pelvis[:, None]) * np.array(
        [0.85, 0.85, 0.75]
    )
    base = np.zeros_like(trans)
    rr = root
    for j, (xyz, r, axis) in enumerate(waist):
        base += mv(rr, xyz)
        rr = rr @ r @ rot(q[:, 12 + j, None] * axis)
    rp = trans[:, None] + base[:, None] + mv(tor[:, None], chain[0][0])
    sr = rp + mv(
        tor[:, None] @ chain[0][1] @ rot(armq[:, :, 0, None] * chain[0][2]), chain[1][0]
    )
    er = sr + mv(tor[:, None], ru)
    wr = er + mv(tor[:, None], rf)
    extra = np.stack(
        [
            cm(hu0 * norm(ru)[..., None] - ru),
            angle(hu, u),
            angle(hl, l),
            abs(angle(hu, hl) - angle(u, l)),
            cm(ku - u),
            cm(ku + kl - u - l),
            angle(hf[..., 0], feet[..., 0]),
            gap(hf, feet),
            gap(tr(hp)[:, None] @ hleg, tr(root)[:, None] @ thigh),
            gap(tr(hshin) @ hf, tr(shin) @ feet),
            expand(gap(hp, root)),
            expand(gap(ht, tor)),
            expand(gap(tr(hp) @ ht, tr(root) @ tor)),
            cm(target_arm - mv(tor[:, None], ru + rf)),
            gap(palm, tor[:, None] @ rw),
            cm(target_upper - mv(tor[:, None], ru)),
            cm(P[:, 5:7] * 0.85 - trans[:, None] - ank),
            expand(cm((P[:, 0] - 0.07 * O[:, 0, :, 1]) * 0.85 - trans)),
            angle(mv(tr(hp)[:, None], hu), mv(tr(root)[:, None], u)),
            angle(mv(tr(hp)[:, None], hl), mv(tr(root)[:, None], l)),
            cm(upper[:, 4:6] - wr),
            cm(upper[:, 2:4] - er),
            cm(hk * 0.85 - trans[:, None] - knee),
            cm(upper[:, :2] - rp),
            cm((P[:, 5:7] - pelvis[:, None]) * 0.85 - ank),
            cm((upper[:, 4:6] - pelvis[:, None] * 0.85) - (wr - trans[:, None])),
        ],
        -1,
    )
    out = np.concatenate((prior[:, :, :7], extra), 2)
    assert np.isfinite(out).all()
    return np.rint(out * 100).astype("i4")


thr = (
    np.array(
        [
            30,
            30,
            30,
            10,
            20,
            30,
            45,
            10,
            30,
            30,
            30,
            10,
            10,
            30,
            45,
            45,
            45,
            30,
            30,
            30,
            10,
            45,
            10,
            10,
            10,
            30,
            30,
            10,
            10,
            10,
            10,
            10,
            10,
        ]
    )
    * 100
)
