"""MuJoCo collision, midpoint and foot displacement checks."""

from .arms import ct, gaussian_filter1d, hi, library, lo, measure, ptr, th, vel
from .kinematics import ROOT, Rotation, calc, mapping, mot, mv, names, norm, np
from . import arms as run
from scipy.ndimage import maximum_filter1d, binary_dilation
from scipy.fft import dct, idct
import mujoco as mj
from xml.etree import ElementTree as ET

tree = ET.parse(ROOT / "assets/t1/urdf/sonic.urdf")
c = tree.find("mujoco/compiler")
c.set("meshdir", str(ROOT / "assets/t1/meshes"))
c.set("discardvisual", "true")
c.set("fusestatic", "true")
t = tree.getroot()
t.insert(1, ET.Element("link", {"name": "world"}))
j = ET.SubElement(t, "joint", name="root", type="floating")
ET.SubElement(j, "parent", link="world")
ET.SubElement(j, "child", link="pelvis")
model = mj.MjModel.from_xml_string(ET.tostring(t, encoding="unicode"))
assert [model.joint(i + 1).name for i in range(29)] == [mapping[k] for k in names]
assert model.nq == 36 and model.nbody == 31 and model.ngeom == 46
lib = library("motion")
lib.scan.argtypes = [ptr, ct.c_int, ptr, ptr]
lib.scan.restype = None


def scan(q):
    q = np.ascontiguousarray(q, dtype="d")
    assert q.shape == (len(q), 29)
    o = np.zeros((len(q), 6))
    lib.scan(model._address, len(q), q.ctypes.data, o.ctypes.data)
    return o


def jump(q):
    v = abs(np.diff(q, axis=0)).max(axis=0, initial=0)
    spike = abs(np.diff(q, n=2, axis=0)).max(axis=0, initial=0) * 0.5
    return np.rad2deg(np.stack([v, spike]))


fixlib = library("patch")
fixlib.correct.argtypes = [ptr, ct.c_int, ptr, ptr, ptr, ct.c_int] + [ct.c_double] * 5
fixlib.correct.restype = None


def fix(q, x, loops=4, sigma=2.4, margin=0.005, wf=3.0, baseline=None):
    x = np.ascontiguousarray(x, dtype="f")
    q = np.ascontiguousarray(q, dtype="d")
    v = q.copy()
    # Initial localized smoothing for outliers, preserving the remainder of each channel.
    for _ in range(18):
        speed = np.abs(np.diff(v[:, 15:], axis=0))
        a = np.abs(np.diff(v[:, 15:], n=2, axis=0))
        mask = (
            np.pad(speed > 0.425, ((0, 1), (0, 0)))
            | np.pad(speed > 0.425, ((1, 0), (0, 0)))
            | np.pad(a > 0.202, ((1, 1), (0, 0)))
        )
        if not mask.any():
            break
        w = np.minimum(1, gaussian_filter1d(mask.astype(float), 1.7, axis=0) * 4)
        v[:, 15:] += w * (
            gaussian_filter1d(v[:, 15:], 1.3, axis=0, mode="nearest") - v[:, 15:]
        )
    ref = v.copy()
    fixlib.correct(
        model._address,
        len(q),
        v.ctypes.data,
        ref.ctypes.data,
        x.ctypes.data,
        loops,
        sigma,
        margin,
        np.deg2rad(24),
        np.deg2rad(10),
        wf,
    )
    from scipy.fft import dct, idct

    if len(q) > 3:
        base = ref if baseline is None else baseline
        delta = v[:, 15:] - base[:, 15:]
        band = np.arange(len(q))[:, None] * 15 / len(q)
        v[:, 15:] = np.clip(
            base[:, 15:]
            + idct(
                dct(delta, axis=0, norm="ortho") / (1 + (band / 3.9) ** 8),
                axis=0,
                norm="ortho",
            ),
            lo.ravel() + 0.0001,
            hi.ravel() - 0.0001,
        )
        for _ in range(16):
            speed = abs(np.diff(v[:, 15:], axis=0))
            a = abs(np.diff(v[:, 15:], n=2, axis=0))
            mask = (
                np.pad(speed > 0.465, ((0, 1), (0, 0)))
                | np.pad(speed > 0.465, ((1, 0), (0, 0)))
                | np.pad(a > 0.206, ((1, 1), (0, 0)))
            )
            if not mask.any():
                break
            w = np.minimum(1, gaussian_filter1d(mask.astype(float), 1.55, axis=0) * 4)
            v[:, 15:] += w * (
                gaussian_filter1d(v[:, 15:], 1.18, axis=0, mode="nearest") - v[:, 15:]
            )
    assert np.isfinite(v).all()
    return v.astype("f").astype("d")


def check(i, q, v):
    assert np.isfinite(v).all() and np.array_equal(q[:, :15], v[:, :15])
    u = v[:, 15:].reshape(-1, 2, 7)
    assert not ((u < lo - 1e-5) | (u > hi + 1e-5)).any()
    assert not (np.abs(np.diff(u, axis=0)) * 30 > vel + 1e-5).any()


def rescan(q, v, x):
    changed = (q != v).any(1)
    y = x.copy()
    if changed.any():
        y[changed] = scan(v[changed])
    return y


def align(i, q, x, P, O, amp):
    r = q[:, 15:].reshape(-1, 2, 7)
    ids = x[:, 2].astype(int)
    involved = np.stack(
        [
            ((ids % 32 >= 17) & (ids % 32 < 24))
            | ((ids // 32 >= 17) & (ids // 32 < 24)),
            ids % 32 >= 24,
        ],
        1,
    )
    w = gaussian_filter1d(involved.astype("d"), 3, axis=0)
    w = np.minimum(1, w * 1.7)
    mode = (w.max(0) > 0).astype(int) * 2
    if not mode.any():
        return q.copy()
    s = run.solve(P, O, r, mode)
    delta = gaussian_filter1d(np.clip(s - r, -0.4, 0.4), 2.5, axis=0, mode="nearest")
    m = q.copy()
    m[:, 15:] += amp * (w[:, :, None] * delta).reshape(-1, 14)
    return m


def ev(v, P, O):
    e = np.rint(calc(P, O, v[:, 15:].reshape(-1, 2, 7)) * 100)
    return np.rint(e.mean(0)).astype(int), (e[:, :, :7] > th).sum(0)


legs = library("legs")
legs.step.argtypes = [ptr, ct.c_int, ptr, ptr]
legs.step.restype = None


def lower(q):
    v = np.ascontiguousarray(q, dtype="d")
    x = np.zeros((len(v), 109))
    legs.step(model._address, len(v), v.ctypes.data, x.ctypes.data)
    pose = x[:, :24].reshape(-1, 2, 12)
    return (
        pose[:, :, :3],
        pose[:, :, 3:].reshape(-1, 2, 3, 3),
        x[:, 24:96].reshape(-1, 2, 6, 6),
        x[:, 96],
        x[:, 97:].reshape(-1, 2, 6),
    )


def diff(r, old):
    return (
        Rotation.from_matrix((r @ old.transpose(0, 1, 3, 2)).reshape(-1, 3, 3))
        .as_rotvec()
        .reshape(-1, 2, 3)
    )


corners = np.array(
    [
        [-0.04, 0.025, -0.04],
        [-0.04, -0.025, -0.04],
        [0.13, 0.035, -0.04],
        [0.13, -0.035, -0.04],
    ]
)


def foot(p, r):
    return p[:, :, None, :] + corners @ r.transpose(0, 1, 3, 2)


def footstats(old, new):
    p, r = old[:2]
    s, t = new[:2]
    d = foot(p, r) - foot(s, t)
    return np.array(
        [
            norm(s - p).max() * 1000,
            norm(diff(r, t)).max() * 180 / np.pi,
            norm(d).max() * 1000,
            abs(d[..., 2]).max() * 1000,
            norm(np.diff(d, axis=0)).max(initial=0) * 1000,
        ]
    )


def legsfix(q):
    orig = lower(q)
    v = q.copy()
    current = orig
    lb = model.jnt_range[1:13, 0]
    ub = model.jnt_range[1:13, 1]
    for n in range(6):
        p, r, j, h, g = current
        err = np.concatenate([p - orig[0], diff(r, orig[1])], 2)
        j[:, :, :, 3:] *= 0.055
        err[:, :, 3:] *= 0.055
        eye = np.eye(6)
        H = j @ j.transpose(0, 1, 3, 2) + 0.024**2 * eye
        inv = np.linalg.inv(H)
        delta = -mv(inv, mv(j, err))
        direction = mv(inv, g)
        scale = np.maximum(0, h + 0.003 - (g * delta).sum((1, 2))) / (
            0.02 + (g * direction).sum((1, 2))
        )
        delta += direction * scale[:, None, None]
        delta = delta.reshape(-1, 12)
        delta *= np.minimum(
            1, 0.095 / np.maximum(np.abs(delta).max(1, keepdims=True), 1e-8)
        )
        delta = gaussian_filter1d(delta, 1.8, axis=0, mode="nearest")
        v[:, :12] = np.clip(
            v[:, :12] + delta,
            np.maximum(lb + 0.00001, q[:, :12] - 0.26),
            np.minimum(ub - 0.00001, q[:, :12] + 0.26),
        )
        current = lower(v)
        if current[3].max() < 0.0002:
            break
    for n in range(2):
        p, r, j = current[:3]
        err = np.concatenate([p - orig[0], diff(r, orig[1])], 2)
        j[:, :, :, 3:] *= 0.052
        err[:, :, 3:] *= 0.052
        correct = -mv(
            np.linalg.inv(j @ j.transpose(0, 1, 3, 2) + 0.045**2 * np.eye(6)),
            mv(j, err),
        ).reshape(-1, 12)
        v[:, :12] = np.clip(v[:, :12] + 0.85 * correct, lb + 0.00001, ub - 0.00001)
        current = lower(v)
    # Scale locally to keep ankle and sole adjustments small.
    for _ in range(2):
        p, r = current[:2]
        d = foot(p, r) - foot(*orig[:2])
        div = np.maximum.reduce(
            [
                np.ones(len(v)),
                norm(d).max((1, 2)) / 0.009,
                abs(d[..., 2]).max((1, 2)) / 0.005,
                norm(diff(r, orig[1])).max(1) / 0.065,
            ]
        )
        from scipy.ndimage import maximum_filter1d

        w = 1 / gaussian_filter1d(maximum_filter1d(div, 7), 1.5)
        v[:, :12] = q[:, :12] + (v[:, :12] - q[:, :12]) * w[:, None]
        current = lower(v)
    return v.astype("f").astype("d")


axes = np.stack([np.fromstring(j["axis"], sep=" ") for j in mot])
L = np.array([j["limit_lower"] for j in mot])
H = np.array([j["limit_upper"] for j in mot])
speed = np.array([j["velocity_limit_sim"] for j in mot])


def anklecheck(d, q, v):
    x = lower(q)
    y = lower(v)
    f = footstats(x, y)
    rot = Rotation.from_quat(d["root_rot"]).as_matrix()
    s = (
        foot(*x[:2]) @ rot[:, None].transpose(0, 1, 3, 2)
        + d["root_trans_offset"][:, None, None, :]
    )
    t = (
        foot(*y[:2]) @ rot[:, None].transpose(0, 1, 3, 2)
        + d["root_trans_offset"][:, None, None, :]
    )
    low = s[..., 2] < 0.035
    z = np.abs(t[..., 2] - s[..., 2])[low].max(initial=0) * 1000
    drift = norm(t - s)[low].max(initial=0) * 1000
    return np.r_[f, z, drift]


def patchleg(d, q, x, oldj):
    # No floor/root correction. Change a lower-body trajectory only with a small measured footprint.
    j = oldj[:, :15]
    fast = j[0].max() > 29.95 or j[1].max() > 7
    need = x[:, 1].max() > 1
    unchanged = (q, x, np.zeros(7), 0)
    if not need and not fast:
        return unchanged
    w = q.copy()
    if fast:
        for _ in range(6):
            a = w[:, :15]
            hi = abs(np.diff(a, axis=0)) > 0.51
            sp = abs(np.diff(a, n=2, axis=0)) > 0.239
            mask = (
                np.pad(hi, ((0, 1), (0, 0)))
                | np.pad(hi, ((1, 0), (0, 0)))
                | np.pad(sp, ((1, 1), (0, 0)))
            )
            if not mask.any():
                break
            a += np.minimum(
                1, gaussian_filter1d(mask.astype(float), 1.1, axis=0) * 3
            ) * (gaussian_filter1d(a, 0.75, axis=0, mode="nearest") - a)
    if need:
        w = legsfix(w)
    for scale in [1, 0.60, 0.3]:
        v = (q + scale * (w - q)).astype("f").astype("d")
        f = anklecheck(d, q, v)
        if (f > np.array([6, 3.8, 9.2, 5.2, 3.5, 3, 7])).any():
            continue
        if (np.abs(v[:, :15] - q[:, :15]) > 0.23).any():
            continue
        if (np.abs(np.diff(v[:, :15], axis=0)) * 30 > speed[:15] + 1e-5).any():
            continue
        if (jump(v)[:, :15].max(1) > np.maximum(j.max(1), [28, 6.5]) + 0.001).any():
            continue
        y = rescan(q, v, x)
        if (y[:, :2].max(0) > x[:, :2].max(0) + 0.05).any():
            continue
        if ((y[:, :2] > 5).sum(0) > (x[:, :2] > 5).sum(0)).any():
            continue
        if (
            np.maximum(y[:, :2] - 1, 0).sum(0)
            > np.maximum(x[:, :2] - 1, 0).sum(0) + 0.1
        ).any():
            continue
        if (
            not fast
            and np.maximum(x[:, 1] - 1, 0).sum() - np.maximum(y[:, 1] - 1, 0).sum()
            < 0.5
        ):
            continue
        return v, y, f, 1
    return unchanged


def candidate(q, anchor, tol):
    w = q.copy()
    n = len(q)
    for j in range(15):
        s = w[:, j]
        if np.max(abs(np.diff(s)), initial=0) <= np.deg2rad(30) and np.max(
            abs(np.diff(s, n=2)), initial=0
        ) <= np.deg2rad(12):
            continue
        for k in range(120):
            grad = 0.0
            for h in range(2):
                diff = np.diff(s)
                c = diff - np.clip(diff, -np.deg2rad(29.85), np.deg2rad(29.85))
                c[1 - h :: 2] = 0
                grad = max(grad, abs(c).max(initial=0))
                s[:-1] += 0.5 * c
                s[1:] -= 0.5 * c
            for h in range(3):
                diff = np.diff(s, n=2)
                c = diff - np.clip(diff, -np.deg2rad(11.85), np.deg2rad(11.85))
                c[np.arange(len(c)) % 3 != h] = 0
                grad = max(grad, abs(c).max(initial=0))
                s[:-2] -= c / 6
                s[1:-1] += c / 3
                s[2:] -= c / 6
            s[:] = np.clip(s, L[j] + 1e-6, H[j] - 1e-6)
            if grad < 1e-7:
                break
    if tol > 0:
        old = lower(anchor)
        lock = np.abs(w[:, :12] - q[:, :12]) > 1e-5
        for _ in range(4):
            p, r, m, _, _ = lower(w)
            err = np.concatenate([p - old[0], diffrot(r, old[1]) * 0.07], 2)
            m[:, :, :, 3:] *= 0.07
            m[lock.reshape(-1, 2, 6)] = 0
            d = -mv(
                np.linalg.inv(m @ m.transpose(0, 1, 3, 2) + tol**2 * np.eye(6)),
                mv(m, err),
            ).reshape(-1, 12)
            w[:, :12] = np.clip(
                w[:, :12] + np.clip(d, -0.025, 0.025), L[:12] + 1e-6, H[:12] - 1e-6
            )
    return w.astype("f").astype("d")


diffrot = diff


def assess(anchor, q, d):
    x = scan(q)
    for tol in [0, 0.08, 0.02]:
        v = candidate(q, anchor, tol)
        if not np.array_equal(v[:, 15:], q[:, 15:]):
            raise ValueError("arms")
        if np.any(jump(v)[:, :15].max(1) > [30, 6]):
            continue
        if np.any(abs(v[:, :15] - anchor[:, :15]) > 0.23):
            continue
        if np.any(abs(np.diff(v, axis=0)) * 30 > speed + 1e-5):
            continue
        f = anklecheck(d, anchor, v)
        if (f > np.array([6, 3.8, 9.2, 5.2, 3.5, 3, 7])).any():
            continue
        y = rescan(q, v, x)
        if (y[:, :2].max(0) > x[:, :2].max(0) + 0.05).any():
            continue
        if ((y[:, :2] > 5).sum(0) > (x[:, :2] > 5).sum(0)).any():
            continue
        if (
            np.maximum(y[:, :2] - 1, 0).sum(0)
            > np.maximum(x[:, :2] - 1, 0).sum(0) + 0.1
        ).any():
            continue
        return v, y, f


def finish(v, x, sigma=1.65, amp=0.13):
    v = np.ascontiguousarray(v, dtype="d")
    w = v.copy()
    m = np.ascontiguousarray(x, dtype="f")
    # sparse passes on a small neighborhood of each penetration
    w0 = v.copy()
    fixlib.correct(
        model._address,
        len(w),
        w.ctypes.data,
        w0.ctypes.data,
        m.ctypes.data,
        4,
        sigma,
        0.006,
        np.deg2rad(26.8),
        np.deg2rad(11.7),
        3.5,
    )
    delta = np.clip(w[:, 15:] - v[:, 15:], -amp, amp)
    band = np.arange(len(w))[:, None] * 15 / len(w)
    dz = idct(
        dct(delta, axis=0, norm="ortho") / (1 + (band / 4.75) ** 8),
        axis=0,
        norm="ortho",
    )
    mask = maximum_filter1d((x[:, 0] > 0.12).astype("d"), 13)
    dz *= gaussian_filter1d(mask, 1.6)[:, None]
    w[:, 15:] = np.clip(v[:, 15:] + dz, lo.ravel() + 0.00001, hi.ravel() - 0.00001)
    return w.astype("f").astype("d")


def refine(P, O, v, x, oldavg, oldc):
    w = finish(v, x)
    j = jump(w)
    if j[0, 15:].max() > 27 or j[1, 15:].max() > 6:
        return None
    y = rescan(v, w, x)
    if (
        y[:, 0].max() > x[:, 0].max() + 0.001
        or (y[:, 0] > 5).sum() > (x[:, 0] > 5).sum()
    ):
        return None
    if np.maximum(y[:, 0] - 2, 0).sum() > np.maximum(x[:, 0] - 2, 0).sum() * 0.84:
        return None
    a, c = ev(w, P, O)
    if ((c * 5 >= len(w)) & ~(oldc * 5 >= len(w))).any():
        return None
    if (a[:, 3] > oldavg[:, 3] + 75).any() or (a[:, 6] > oldavg[:, 6] + 350).any():
        return None
    if measure(w[:, 15:].reshape(-1, 2, 7))[:, 2].max() > max(
        0.05, measure(v[:, 15:].reshape(-1, 2, 7))[:, 2].max() * 1.1
    ):
        return None
    check(0, v, w)
    return w, y, a, c, j


def inter(q):
    return (q[1:] + q[:-1]) * 0.5


def bridge(P, O, q, x, oldc, olda):
    r = inter(q)
    y = scan(r)
    if y[:, 0].max() <= 5 or x[:, 0].max() >= 15:
        return q
    active = binary_dilation(y[:, 0] > 4, iterations=6)
    u = np.empty((len(q) * 2 - 1, 29))
    u[::2] = q
    u[1::2] = r
    z = np.zeros((len(u), 6), dtype="f")
    z[::2] = x
    z[1::2] = y
    z[1::2][~active] = 0
    z[::2][~np.r_[active, False] & ~np.r_[False, active]] = 0
    w = u.copy()
    fixlib.correct(
        model._address,
        len(w),
        w.ctypes.data,
        u.ctypes.data,
        z.ctypes.data,
        5,
        3.2,
        0.006,
        np.deg2rad(26.9),
        np.deg2rad(11.6),
        3.6,
    )
    delta = (w - u)[:, 15:]
    delta = gaussian_filter1d(np.clip(delta, -0.17, 0.17), 1.6, axis=0, mode="nearest")[
        ::2
    ]
    for scale in [1.25, 0.7]:
        v = q.copy()
        v[:, 15:] = np.clip(
            q[:, 15:] + delta * scale, lo.ravel() + 0.00001, hi.ravel() - 0.00001
        ).astype("f")
        j = jump(v)
        if j[0, 15:].max() > 27.5 or j[1, 15:].max() > 6:
            continue
        b = rescan(q, v, x)
        e = rescan(r, inter(v), y)
        if (b[:, 0] > 5).sum() > (x[:, 0] > 5).sum() or b[:, 0].max() > max(
            4.95, x[:, 0].max()
        ):
            continue
        if e[:, 0].max() > y[:, 0].max() or (e[:, 0] > 5).sum() > (y[:, 0] > 5).sum():
            continue
        if np.maximum(e[:, 0] - 3, 0).sum() >= 0.75 * np.maximum(y[:, 0] - 3, 0).sum():
            continue
        a, c = ev(v, P, O)
        if (
            ((c * 5 >= len(v)) & ~(oldc * 5 >= len(v))).any()
            or (a[:, 3] > olda[:, 3] + 55).any()
            or (a[:, 6] > olda[:, 6] + 250).any()
        ):
            continue
        dyn = measure(v[:, 15:].reshape(-1, 2, 7))
        if dyn[:, 2].max() > max(
            0.055, measure(q[:, 15:].reshape(-1, 2, 7))[:, 2].max() * 1.15
        ):
            continue
        check(0, q, v)

        return v
    return q


def patch(P, O, q, d):
    q = np.ascontiguousarray(q, dtype="d")
    i = 0
    x = scan(q).astype("f")
    oldj = jump(q)
    oa, oc = ev(q, P, O)
    fast = oldj[0, 15:].max() > 25 or oldj[1, 15:].max() > 6
    v = q
    y = x
    a = oa
    c = oc
    j = oldj
    state = 0
    if x[:, 0].max() > 0.12 or fast:
        m = align(i, q, x, P, O, 0.77)
        v = fix(m, x, 5, 2.9, 0.005, 3.0, q if not fast else None)
        y = rescan(q, v, x)
        a, c = ev(v, P, O)
        j = jump(v)
        state = 1

        def poor():
            return (
                y[:, 0].max() > x[:, 0].max() + 1
                or (y[:, 0] > 5).sum() > (x[:, 0] > 5).sum()
                or np.maximum(y[:, 0] - 2, 0).sum()
                > np.maximum(x[:, 0] - 2, 0).sum() + 0.01
                or ((c * 5 >= len(q)).any() and not (oc * 5 >= len(q)).any())
                or (a[:, 3] > oa[:, 3] + 200).any()
                or (a[:, 6] > oa[:, 6] + 1000).any()
                or j[0, 15:].max() > 29
                or j[1, 15:].max() > 6.1
            )

        if poor() and x[:, 0].max() > 2:
            # A different wrist weight can accommodate constrained shoulder/elbow poses.
            tmp = (v, a, c, j, y)
            v = fix(q + 0.45 * (m - q), x, 6, 2.4, 0.006, 5.0, q if not fast else None)
            y = rescan(q, v, x)
            a, c = ev(v, P, O)
            j = jump(v)
            if poor():
                v, a, c, j, y = tmp
            else:
                state = 5
        if poor():
            # Find a smaller correction respecting the old tracking classification.
            state = 2
            center = fix(q, x, 0, 2.6, 0.005, 3.0) if fast else q
            original = v
            for scale in [0.84, 0.6, 0.35, 0.15]:
                v2 = (center + scale * (original - center)).astype("f").astype("d")
                a2, c2 = ev(v2, P, O)
                if not (oc * 5 >= len(q)).any() and (c2 * 5 >= len(q)).any():
                    continue
                v = v2
                a = a2
                c = c2
                j = jump(v)
                y = rescan(q, v, x)
                if not poor():
                    break
            if poor():
                if fast:
                    v = fix(q, x, 0, 2.6, 0.005, 3.0)
                    y = rescan(q, v, x)
                    a, c = ev(v, P, O)
                    j = jump(v)
                    state = 3
                else:
                    v = q
                    y = x
                    a = oa
                    c = oc
                    j = oldj
                    state = 4
        check(i, q, v)

    v, y, _, _ = patchleg(d, v, y, oldj)
    if y[:, 0].max() > 2:
        trial = refine(P, O, v, y, a, c)
        if trial is not None:
            v, y, a, c, j = trial
    if (jump(v)[:, :15].max(1) > [30, 6]).any():
        sol = assess(q, v, d)
        if sol is not None:
            v, y, _ = sol
    from .constraints import polish

    return polish(bridge(P, O, v, y, c, a), d, P, O, q, oc)
