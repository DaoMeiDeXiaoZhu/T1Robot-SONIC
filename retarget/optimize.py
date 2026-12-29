"""Whole-body joint optimizer and support/flight guards."""

from .kinematics import (
    OFore,
    OHand,
    axes,
    calc,
    down,
    evaluate,
    fk,
    flip,
    jn,
    joint,
    leg,
    mot,
    mv,
    names,
    norm,
    np,
    radial,
    rot,
    thr,
    tr,
    unit,
)
from .native_build import library
from . import arms, contacts
from .labels import metric
import ctypes as ct
from scipy.ndimage import gaussian_filter1d as gf
from scipy.spatial.transform import Rotation as Rot

lo, hi, vel = [
    np.array([m[k] for m in mot])
    for k in ["limit_lower", "limit_upper", "velocity_limit_sim"]
]
aa = np.stack([joint(n)[2] for n in jn])


def model():
    a = []
    for off, l in [(0, 6), (6, 6), (15, 7), (22, 7)]:
        for j in range(7):
            i = off + j
            p, r, u = joint(jn[i]) if j < l else (np.zeros(3), np.eye(3), np.zeros(3))
            a.append(np.r_[p, r.T.ravel(), u, lo[i], hi[i]])
    return np.ascontiguousarray(a, dtype="d")


def init():
    global lib
    lib = library("joint")
    lib.init.argtypes = [ct.c_int, ct.c_void_p]
    lib.fit.argtypes = [ct.c_void_p, ct.c_int]
    lib.init.restype = lib.fit.restype = ct.c_char_p
    m = model()
    err = lib.init(0, m.ctypes.data)
    if err:
        raise ValueError(err)


def solve(a):
    a = np.ascontiguousarray(a, dtype="d")
    assert a.shape[1:] == (2, 29)
    err = lib.fit(a.ctypes.data, len(a) * 2)
    if err:
        raise ValueError(err)
    return a[:, :, 21:28]


def sideflags(e):
    return (e > thr).sum(0) * 5 >= len(e)


def smooth(q, v, l, h, sigma):
    x = q + gf(v - q, sigma, axis=0, mode="nearest")
    x = np.clip(x, l + 1e-5, h - 1e-5)
    for _ in range(48):
        problem = (np.abs(np.diff(x, axis=0)).max(0, initial=0) > 0.505) | (
            np.abs(np.diff(x, 2, axis=0)).max(0, initial=0) > 0.201
        )
        if not problem.any():
            break
        x[:, problem] = gf(x[:, problem], 0.94, axis=0, mode="nearest")
    return x


def slide(p, f, t):
    # Same support point from contact onset. Heel for ankle marker, front for toe.
    pts = p[:, :, None, :] + np.array([[-0.04, 0.0, -0.04], [0.13, 0.0, -0.04]]) @ tr(f)
    a = t.astype(bool)
    j = np.arange(len(a))[:, None, None]
    start = np.maximum.accumulate(np.where(a & ~np.roll(a, 1, axis=0), j, 0), axis=0)
    ends = a & ~np.concatenate([a[1:], np.zeros_like(a[:1])])
    ref = pts[start, np.arange(2)[None, :, None], np.arange(2)]
    r = norm((pts - ref)[..., :2]) * 100 * a
    r = (
        np.maximum.reduceat(
            r.reshape(-1, 4).T.flatten(),
            np.flatnonzero(
                (a & ~np.concatenate([np.zeros_like(a[:1]), a[:-1]]))
                .reshape(-1, 4)
                .T.flatten()
            ),
        )
        if a.any()
        else np.empty(0)
    )
    return r


def ankle_target(cur, goal, t):
    # Blend toward a fixed support centroid in locally stationary reference windows.
    z = goal.copy()
    for s in range(2):
        a = t[:, s].all(1)
        z[a, s, 2] = 0.045
        for b, e in np.flatnonzero(np.diff(np.r_[False, a, False])).reshape(-1, 2):
            if e - b < 3:
                continue
            r = cur[b:e, s, :2]
            center = r.mean(0)
            offset = center - r
            z[b:e, s, :2] = (
                r
                + offset
                * np.minimum(0.9, 0.024 / np.maximum(norm(offset), 1e-8))[:, None]
            )
    return z


def feat(q, qr, t, P, O, tag):
    root = Rot.from_quat(qr).as_matrix()
    hip, knee, ank, thigh, shin, feet, tor = fk(q, root)
    return ank + t[:, None], feet


def measures(p, f, O, t):
    human = O[:, 5:7] @ axes
    h = np.degrees(np.arcsin(human[..., 2, 0].clip(-1, 1)))
    z = np.degrees(np.arcsin(f[..., 2, 0].clip(-1, 1)))
    mask = t.all(2) & (abs(h) <= 5)
    d = abs(z - h)[mask]
    slip = slide(p, f, t)
    return np.array([len(d), d.sum(), (d > 15).sum(), slip.max(initial=0)]), slip


def run(data):
    ns = [len(z[2]) for z in data]
    ends = np.cumsum(ns)
    sl = [slice(b - e, b) for b, e in zip(ends, ns)]
    P, O, q, qr, t, tag = [np.concatenate(v) for v in zip(*data)]
    root = Rot.from_quat(qr).as_matrix()
    hip, knee, ank, thigh, shin, feet, tor = fk(q, root)
    old = evaluate(P, O, q, qr, t)
    flag = np.stack([sideflags(old[s]) for s in sl])
    bodyL = unit(P[:, 9] - P[:, 10])
    up = P[:, 9] + P[:, 10] - P[:, 1] - P[:, 2]
    F = unit(np.cross(bodyL, up))
    body = np.stack([F, bodyL, np.cross(F, bodyL)], 1)
    hpel = O[:, 0] @ axes
    hf = O[:, 5:7] @ axes
    hr = O[:, 1:3] @ axes
    rm = tr(root)[:, None]
    a = mv(rm, unit(P[:, 3:5] - P[:, 1:3]))
    b = mv(rm, unit(P[:, 5:7] + O[:, 5:7, :, 1] * 0.05 - P[:, 3:5]))
    foot = rm @ hf
    ht = tr(hpel)[:, None] @ hr
    aim = np.concatenate(
        [ankle_target(ank[s] + t[s, None], P[s, 5:7] * 0.85, tag[s]) for s in sl]
    )
    stance = tag.all(2) & (abs(hf[..., 2, 0]) < 0.20)
    extreme = np.repeat(
        np.amax(np.stack([old[s, :, 10].mean(0) for s in sl]), axis=-1) > 3800, ns
    )
    severe = (old[:, :, 10] > 5500) | (old[:, :, 15] > 10500)
    mode = stance.astype("d")
    bad = np.repeat(
        np.stack([np.mean(severe[s], axis=0) > 0.24 for s in sl]), ns, axis=0
    )
    mode[bad] += 2
    aim[bad] = P[:, 5:7][bad] * 0.85
    lv = np.concatenate(
        [
            a,
            b,
            foot[..., 0],
            foot[..., 2],
            ht[..., 0],
            ht[..., 1],
            mv(rm, aim - t[:, None]),
            q[:, :12].reshape(-1, 2, 6),
            np.zeros_like(mode[..., None]),
            mode[..., None],
        ],
        2,
    )
    legs = solve(lv)[:, :, :6].reshape(-1, 12)
    new = q.copy()
    for s in sl:
        new[s, :12] = smooth(q[s, :12], legs[s], lo[:12], hi[:12], 1.15)
    # torso target expressed in the robot pelvis frame
    goal = Rot.from_matrix(tr(root) @ tr(body)).as_euler("ZXY")
    delta = (goal - q[:, 12:15] + np.pi) % (2 * np.pi) - np.pi
    for s in sl:
        d = delta[s]
        weight = np.clip((old[s, 0, 18].mean() / 100 - 5) / 45, 0, 0.62)
        if weight > 0:
            new[s, 12:15] = smooth(
                q[s, 12:15],
                q[s, 12:15] + weight * d.clip(-0.65, 0.65),
                lo[12:15],
                hi[12:15],
                1.75,
            )
    ar = q[:, 15:].reshape(-1, 2, 7)
    mask = flag[:, :, :7].any(2)
    ids = np.repeat(mask.any(1), ns)
    if ids.any():
        p = P[ids]
        o = O[ids]
        body1 = body[ids, None]
        hu = mv(body1, p[:, 11:13] - p[:, 9:11])
        hv = mv(body1, p[:, 13:15] - p[:, 11:13])
        wh = body1 @ o[:, 13:15] @ down.T @ OHand
        eh = body1 @ o[:, 11:13] @ down.T @ OFore
        opts = [ar[ids]]
        scores = []
        for opt in [10, 11, 12, 13]:
            arm = np.concatenate(
                [
                    unit(hu),
                    unit(hv),
                    wh[..., 0] * flip,
                    mv(wh, radial),
                    eh[..., 0] * flip,
                    hu,
                    hv,
                    ar[ids],
                    np.full(hu.shape[:2] + (1,), opt),
                ],
                2,
            )
            av = solve(arm)
            opts.append(av)
        active = [(j, s) for j, s in enumerate(sl) if ids[s.start]]
        ss = []
        k = 0
        for j, s in active:
            ss.append(slice(k, k + ns[j]))
            k += ns[j]
        baseerr = None
        for h, v in enumerate(opts):
            if h:
                for u in ss:
                    v[u] = smooth(
                        opts[0][u],
                        v[u],
                        lo[15:].reshape(2, 7),
                        hi[15:].reshape(2, 7),
                        1.6,
                    )
            er = calc(p, o, v)[:, :, :7] / (thr[:7] / 100)
            if h == 0:
                baseerr = er
            subs = []
            for u in ss:
                y = er[u]
                w = np.array([1, 1, 1, 0.9, 0.9, 1, 2.5])
                cost = (y.mean(0) * w).sum(1) + (((y > 1).mean(0) >= 0.2) * w).sum(
                    1
                ) * 1.7
                cost += np.maximum(0.0, y[:, :, 0].mean(0) - 0.57) * 4
                cost += np.abs(np.diff(v[u], axis=0)).max((0, 2), initial=0) * 0.85
                cost += (((y > 1).mean(0) >= 0.2) & ((baseerr[u] > 1).mean(0) < 0.2))[
                    :, :3
                ].sum(1) * 12
                cost += (
                    y[:, :, 0].mean(0)
                    > np.maximum(0.55, baseerr[u, :, 0].mean(0) + 0.035)
                ) * 9
                subs.append(cost)
            scores.append(subs)
        for (j, s), u, win in zip(active, ss, np.argmin(scores, 0)):
            for side, op in enumerate(win):
                if mask[j, side] and op:
                    new[s, 15 + 7 * side : 22 + 7 * side] = opts[op][u, side]
    for s in sl:
        v = new[s]
        if (
            np.max(abs(np.diff(v, axis=0)), initial=0) > np.pi / 6
            or np.max(abs(np.diff(v, 2, axis=0)), initial=0) > np.pi / 15
        ):
            for _ in range(4):
                v[:] = smooth(v, v, lo, hi, 1)
    new = new.astype("f").astype("d")
    assert np.isfinite(new).all()
    fresh = evaluate(P, O, new, qr, t)
    p, f = feat(new, qr, t, P, O, tag)
    outlist = []
    for j, s in enumerate(sl):
        v = new[s]
        x = q[s]
        m0, b0 = measures(ank[s] + t[s, None], feet[s], O[s], tag[s])
        m1, b1 = measures(p[s], f[s], O[s], tag[s])
        outlist.append((v, old[s], fresh[s], np.stack([m0, m1]), b0, b1))
    return outlist


def temporal(q):
    a = np.abs(np.diff(q, axis=0))
    b = np.diff(q, axis=0)
    return np.array(
        [
            (a * 30 > vel + 1e-5).sum(),
            ((q < lo - 0.00001) | (q > hi + 0.00001)).sum(),
            (a > np.pi / 6).sum(),
            ((abs(np.diff(b, axis=0)) > np.pi / 15) & (b[:-1] * b[1:] < 0)).sum(),
            (abs(np.diff(b, axis=0)) > np.pi / 15).sum(),
            np.degrees(a.max(initial=0)),
        ]
    )


def height(p, r):
    corners = np.array(
        [
            [-0.04, 0.025, -0.04],
            [-0.04, -0.025, -0.04],
            [0.13, 0.035, -0.04],
            [0.13, -0.035, -0.04],
        ]
    )
    return (p[:, :, 2] + (r[:, :, 2] @ corners.T).min(2) - 0.005) * 100


def segments(a):
    return np.flatnonzero(np.diff(np.r_[False, a, False])).reshape(-1, 2)


def kine(x, root, t, k):
    a = root
    p = t
    pts = []
    axes1 = []
    for j, (xyz, r, u) in enumerate(leg):
        p = p + mv(a, xyz[k])
        a = a @ r[k]
        pts.append(p)
        axes1.append(mv(a, u[k]))
        a = a @ rot(x[:, j, None] * u[k])
    return p, a, np.stack(pts, 1), np.stack(axes1, 1)


def lock(x, root, t, k, tag, p, f, p0, f0, limit):
    # Stabilize only intervals where the same support point moves >5cm more than the baseline.
    lk = slice(6 * k, 6 * k + 6)
    q = x[:, lk].copy()
    ref = np.zeros((len(q), 2))
    w = np.zeros(len(q))
    off = np.zeros((len(q), 3))
    for c, point in enumerate([[-0.04, 0.0, -0.04], [0.13, 0.0, -0.04]]):
        a = p + mv(f, np.array(point))
        b = p0 + mv(f0, np.array(point))
        for u, v in segments(tag[:, c]):
            if v - u < 2:
                continue
            m = norm(a[u:v, :2] - a[u, :2]).max()
            l = norm(b[u:v, :2] - b[u, :2]).max()
            if m - l < 0.036:
                continue
            cen = np.median(a[u:v, :2], axis=0)
            # Preserve the transverse path up to the original excursion, cap only excess.
            goal = cen + np.minimum(
                0.7, 0.3 * l / np.maximum(norm(a[u:v, :2] - cen), 0.001)
            )[:, None] * (a[u:v, :2] - cen)
            ref[u:v] += goal
            off[u:v] += point
            w[u:v] += 1
    ref /= np.maximum(w[:, None], 1)
    off /= np.maximum(w[:, None], 1)
    if not w.any():
        return q
    v = q.copy()
    for j in range(12):
        r, m, piv, ax = kine(v, root, t, k)
        g = r + mv(m, off)
        J = np.cross(ax, g[:, None] - piv).transpose(0, 2, 1)
        delta = np.c_[ref - g[:, :2], p[:, 2] - r[:, 2]]
        delta[w == 0] = 0
        J[:, 2] = np.cross(ax, r[:, None] - piv)[:, :, 2]
        mat = tr(J) @ J + 0.0012 * np.eye(6) + 0.001 * ax @ tr(ax)
        dr = mv(np.linalg.inv(mat), mv(tr(J), delta) + 0.0009 * (q - v))
        v = np.clip(v + np.clip(dr, -0.19, 0.19), lo[lk] + 1e-4, hi[lk] - 1e-4)
    return smooth(q, v, lo[lk], hi[lk], 0.86)


def byside(p, f, tag, k):
    return slide(
        p[:, k : k + 1].repeat(2, 1),
        f[:, k : k + 1].repeat(2, 1),
        tag[:, k : k + 1].repeat(2, 1),
    )


def protect(P, O, q, qr, t, tag, v):
    p0, f0 = feat(q, qr, t, P, O, tag)
    p, f = feat(v, qr, t, P, O, tag)
    root = Rot.from_quat(qr).as_matrix()
    for side in range(2):
        b = byside(p0, f0, tag, side)
        l = byside(p, f, tag, side)
        if (l - b).max(initial=0) <= 5:
            continue
        lk = slice(side * 6, side * 6 + 6)
        trial = v.copy()
        trial[:, lk] = lock(
            v,
            root,
            t,
            side,
            tag[:, side],
            p[:, side],
            f[:, side],
            p0[:, side],
            f0[:, side],
            5,
        )
        y, z = feat(trial, qr, t, P, O, tag)
        if (byside(y, z, tag, side) - b).max(initial=0) < (l - b).max(
            initial=0
        ) and temporal(trial)[:5].sum() == 0:
            v = trial
            p, f = y, z
    # Retain a prior valid leg if the new IK path has a discontinuous support translation.
    for side in range(2):
        lk = slice(side * 6, side * 6 + 6)
        if (byside(p, f, tag, side) - byside(p0, f0, tag, side)).max(initial=0) > 5:
            v[:, lk] = q[:, lk]
        for a, b in segments(~tag[:, side].any(-1)):
            if a == 0 or b == len(q) or b - a < 3:
                continue
            delta = 0.85 * (P[b, 5 + side, :2] - P[a - 1, 5 + side, :2])
            if norm(delta) < 0.1:
                continue
            axis = unit(delta)
            if (p0[b, side, :2] - p0[a - 1, side, :2]) @ axis > 0.04 and (
                p[b, side, :2] - p[a - 1, side, :2]
            ) @ axis < 0:
                v[:, lk] = q[:, lk]
    v = v.astype("f").astype("d")
    p, f = feat(v, qr, t, P, O, tag)
    # Preserve clearance during short airborne intervals without translating feet in XY.
    h0 = height(p0, f0).min(1)
    h = height(p, f).min(1)
    lift = np.zeros(len(q))
    loss = 0
    for a, b in segments(~tag.any((1, 2))):
        if a == 0 or b == len(q) or b - a < 3 or h0[a:b].max() <= 3:
            continue
        if h[a:b].max() > 0.5:
            continue
        j = a + np.argmax(h[a:b] - 0.15 * abs(np.arange(a, b) - 0.5 * (a + b - 1)))
        amp = min(5.0, max(0.0, min(h0[j], 2.2) - h[j], 1.5 - h[j]))
        span = max(3.0, min(6.0, 0.5 * (b - a) + 1))
        win = 0.5 + 0.5 * np.cos(np.pi * np.clip((np.arange(len(q)) - j) / span, -1, 1))
        lift = np.maximum(lift, amp * win)
        loss += int((h[a:b] + lift[a:b]).max() <= 0.5)
    t2 = t.copy()
    t2[:, 2] += lift * 0.01
    p, f = feat(v, qr, t2, P, O, tag)
    m, s = measures(p, f, O, tag)
    slip = (s - slide(p0, f0, tag)).max(initial=0)

    return v, t2, loss, slip


init()


def optimize(z, d, precorrected=False):
    P = z["positions"].astype("d")
    O = z["orientations"].astype("d")
    tag = np.stack([z["left_foot_contacts"], z["right_foot_contacts"]], 1).astype(int)
    assert d["joint_names"] == names and len(P) == len(d["dof"]) and len(P) >= 3
    q = d["dof"].astype("d")
    qr = d["root_rot"].astype("d")
    t = d["root_trans_offset"].astype("d")
    before = evaluate(P, O, q, qr, t)
    if not precorrected:
        q = contacts.patch(P, O, arms.adjust(P, O, q), d)
    ((v, _, _, _, _, _),) = run([(P, O, q, qr, t, tag)])
    v, t2, loss, slip = protect(P, O, q, qr, t, tag, v)
    d["dof"][:] = v
    d["pose_aa"][:, 1:] = d["dof"][..., None] * aa
    d["root_trans_offset"][:] = t2
    v = d["dof"].astype("d")
    after = evaluate(P, O, v, qr, t2)
    p, f = feat(v, qr, t2, P, O, tag)
    step = temporal(v)
    contact = contacts.scan(v)
    return dict(
        metrics={
            label: [float(np.round(b, 3)), float(np.round(a, 3))]
            for label, b, a in zip(
                metric, before.mean((0, 1)) / 100, after.mean((0, 1)) / 100
            )
        },
        exceeds_20pct=[
            name for name, flag in zip(metric, sideflags(after).any(0)) if flag
        ],
        speed=int(step[0]),
        limits=int(step[1]),
        jumps=int(step[2]),
        reversals=int(step[3]),
        acceleration=int(step[4]),
        peak_degree=float(step[5]),
        lost_flight=int(loss),
        added_slip_cm=float(slip),
        max_slip_cm=float(slide(p, f, tag).max(initial=0)),
        penetration_mm=float(contact[:, :2].max()),
    )
