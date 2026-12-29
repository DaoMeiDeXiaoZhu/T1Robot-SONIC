"""Phase 2. Evaluate constrained updates at original frames and their midpoints."""

from .contacts import (
    np,
    ct,
    ptr,
    library,
    ev,
    model,
    fixlib,
    jump,
    scan,
    measure,
    lo,
    hi,
    th,
    run,
    gaussian_filter1d,
    lower,
    foot,
    Rotation,
    L,
    H,
    speed,
    anklecheck,
    candidate,
)
from .kinematics import unit, mv, norm, unpack


def mid(q):
    return (q[:-1] + q[1:]) * 0.5


def cat(q):
    t = np.empty((len(q) * 2 - 1, 29))
    t[::2] = q
    t[1::2] = mid(q)
    return t


from scipy.fft import dct, idct
from scipy.ndimage import maximum_filter1d

solver = library("constrain")
solver.optimize.argtypes = [ptr, ct.c_int, ptr, ptr, ptr, ct.c_int] + [ct.c_double] * 3
solver.optimize.restype = None


def targets(P, w):
    L = unit(P[:, 9] - P[:, 10])
    up = (P[:, 9] + P[:, 10] - P[:, 1] - P[:, 2]) * 0.5
    F = unit(np.cross(L, up))
    U = np.cross(F, L)
    body = np.stack([F, L, U], 1)[:, None]
    u = unit(mv(body, P[:, 11:13] - P[:, 9:11]))
    f = unit(mv(body, P[:, 13:15] - P[:, 11:13]))
    t = np.concatenate([u, f, w[:, :, None]], 2)
    c = np.empty((len(t) * 2 - 1, 2, 7))
    c[::2] = t
    c[1::2] = mid(t)
    return c


def filter1(z, hz=3.3):
    band = (np.arange(len(z)) * 15 / len(z)).reshape(-1, *([1] * (z.ndim - 1)))
    return idct(
        dct(z, axis=0, norm="ortho") / (1 + (band / hz) ** 8), axis=0, norm="ortho"
    )


def blendmask(i, x):
    ids = x[:, 2].astype(int)
    u = np.stack(
        [
            ((ids % 32 >= 17) & (ids % 32 < 24))
            | ((ids // 32 >= 17) & (ids // 32 < 24)),
            ids % 32 >= 24,
        ],
        1,
    )
    u = u & (x[:, 0:1] > 0.5)
    mask = u[::2].copy()
    mask[:-1] |= u[1::2]
    mask[1:] |= u[1::2]
    mask |= i.max(1) * 5 >= len(mask)
    return gaussian_filter1d(
        maximum_filter1d(mask.astype(float), 11, axis=0), 2.8, axis=0
    )


def start(i, q, po, w):
    r = q[:, 15:].reshape(-1, 2, 7)
    est = run.solve(*po, r, (w.max(0) > 0).astype(int) * 2)
    return (
        gaussian_filter1d(np.clip(est - r, -0.48, 0.48), 2.2, axis=0, mode="nearest")
        * w[:, :, None]
    ).reshape(-1, 14)


def propose(q, dz, t, alpha=0.65, wf=4, thr=0.078, it=8):
    v = q.copy()
    assert q.flags.c_contiguous and t.flags.c_contiguous and q.dtype == np.float64
    v[:, 15:] += alpha * dz
    v[:, 15:] = np.clip(v[:, 15:], lo.ravel() + 0.001, hi.ravel() - 0.001)
    solver.optimize(
        model._address,
        len(v),
        v.ctypes.data,
        q.ctypes.data,
        t.ctypes.data,
        it,
        2.6,
        wf,
        thr,
    )
    v[:, 15:] = np.clip(
        q[:, 15:] + filter1(v[:, 15:] - q[:, 15:], 3.5),
        lo.ravel() + 0.0001,
        hi.ravel() - 0.0001,
    )
    for _ in range(10):
        speed = np.abs(np.diff(v[:, 15:], axis=0))
        a = np.abs(np.diff(v[:, 15:], n=2, axis=0))
        mask = (
            np.pad(speed > 0.475, ((0, 1), (0, 0)))
            | np.pad(speed > 0.475, ((1, 0), (0, 0)))
            | np.pad(a > 0.205, ((1, 1), (0, 0)))
        )
        if not mask.any():
            break
        weight = np.minimum(1, gaussian_filter1d(mask.astype(float), 1.55, axis=0) * 3)
        v[:, 15:] += weight * (
            gaussian_filter1d(v[:, 15:], 1.0, axis=0, mode="nearest") - v[:, 15:]
        )
    return v.astype("f").astype("d")


def countsx(x):
    return np.array(
        [
            x[::2, 0].max(),
            x[1::2, 0].max(initial=0),
            (x[::2, 0] > 5).sum(),
            (x[1::2, 0] > 5).sum(),
            np.maximum(x[:, 0] - 2, 0).sum(),
        ]
    )


def localstep(q, x):
    t = cat(q)
    s = t.copy()
    xc = np.ascontiguousarray(x, dtype="f")
    fixlib.correct(
        model._address,
        len(t),
        s.ctypes.data,
        t.ctypes.data,
        xc.ctypes.data,
        6,
        3.4,
        0.006,
        np.deg2rad(26.8),
        np.deg2rad(11.7),
        3.0,
    )
    y = q.copy()
    y[:, 15:] = np.clip(
        q[:, 15:] + filter1(np.clip(s[::2, 15:] - q[:, 15:], -0.24, 0.24), 3.95),
        lo.ravel() + 0.0001,
        hi.ravel() - 0.0001,
    )
    return y.astype("f").astype("d")


def opt(i, old, q, x, po, armhit, changed):
    w = blendmask(i, x)
    t = targets(po[0], w)
    dz = start(i, q, po, w)
    oc = i
    f0 = oc * 5 >= len(q)
    cx = countsx(x)
    base = measure(q[:, 15:].reshape(-1, 2, 7))
    best = None
    bestgain = 0.0

    def consider(v, tip):
        nonlocal best, bestgain
        j = jump(v)
        if j[0, 15:].max() > 28.8 or j[1, 15:].max() > 6:
            return
        m = measure(v[:, 15:].reshape(-1, 2, 7))
        if (m[:, 2] > np.maximum(0.04, base[:, 2] * 1.12)).any() or (
            m[:, 0] > np.maximum(10, base[:, 0] * 1.5)
        ).any():
            return
        a, c = ev(v, *po)
        f = c * 5 >= len(v)
        if (f & ~f0).any():
            return
        # preserve prior tracking, always require crossing the threshold back for known regressions
        if changed and f.any():
            return
        if (a[:, 3] > old[:, 3] + 190).any() or (a[:, 6] > old[:, 6] + 950).any():
            return
        y = scan(cat(v))
        cy = countsx(y)
        if (
            (cy[2:4] > cx[2:4]).any()
            or (cy[:2] > np.maximum(4.99, cx[:2] + 0.15)).any()
            or cy[4] > cx[4] + 0.1
        ):
            return
        if (y[::2, :2] > 5).any(1).sum() > (x[::2, :2] > 5).any(1).sum() or (
            y[1::2, :2] > 5
        ).any(1).sum() > (x[1::2, :2] > 5).any(1).sum():
            return
        gain = (cx[4] - cy[4]) / max(1, cx[4]) + (cx[2:4] - cy[2:4]).sum() / max(
            1, cx[2:4].sum()
        )
        if gain < 0.15 and not (f0.any() and (not f.any() or f.sum() < f0.sum())):
            return
        gain += (
            float(f0.any() and not f.any()) * 3
            + float(cx[:2].max() > 5 and cy[:2].max() <= 5) * 3
        )
        gain += np.clip(((old[:, :7] - a[:, :7]) / th).sum(), -2, 2) * 0.04
        if gain > bestgain:
            bestgain = gain
            best = v, y, a, c, j, m, tip

    def finished():
        return (
            best is not None
            and best[1][:, 0].max() <= 5
            and not (best[3] * 5 >= len(q)).any()
        )

    if armhit and cx[2:4].sum() < 0.18 * len(x) and not changed:
        consider(localstep(q, x), 1)
        if finished():
            return best
    if not armhit:
        for g in [0.85, 0.45, 1.25]:
            y = q.copy()
            y[:, 15:] = np.clip(
                q[:, 15:] + g * filter1(dz), lo.ravel() + 0.001, hi.ravel() - 0.001
            )
            consider(y.astype("f").astype("d"), 2)
            if finished():
                return best
        if best is None and not changed:
            return None
    for num, par in enumerate([(0.81, 3.0, 0.081, 7), (0.26, 8.0, 0.087, 7)]):
        v = propose(q, dz, t, *par)
        for s in [1.0, 0.84, 0.58, 0.32] if num == 0 else [1.0, 0.7, 0.4]:
            consider(
                v if s == 1.0 else (q + (v - q) * s).astype("f").astype("d"), num + 3
            )
            if finished():
                return best
        if bestgain > 1.65:
            break
    return best


gpu = run.configure("shift")


def make_shift(q, s):
    qa = q[:, 15:].reshape(-1, 2, 7)
    u, v, re, rw = unpack(qa)
    a = np.ascontiguousarray(
        np.concatenate(
            [
                unit(u) + s * 2.45,
                unit(v) + s * 2.55,
                rw[..., 0],
                rw[..., 2],
                re[..., 0],
                qa,
                np.where(norm(s) > 0.0001, 2.0, 0.0)[:, :, None],
            ],
            2,
        )
    )
    assert a.shape == (len(q), 2, 23)
    err = gpu.fit(a.ctypes.data, 2 * len(q))
    if err:
        raise ValueError(err)
    changed = a[:, :, 15:22]
    result = q.copy()
    result[:, 15:] = np.clip(
        q[:, 15:] + filter1(np.clip((changed - qa).reshape(-1, 14), -0.55, 0.55), 2.45),
        lo.ravel() + 0.0001,
        hi.ravel() - 0.0001,
    )
    return result.astype("f").astype("d")


def shift(q, x):
    ids = x[:, 2].astype(int)
    inten = x[:, 0] / 1000
    hand = (ids % 32 >= 17) & (ids // 32 < 17)
    mask = np.stack([hand & (ids % 32 < 24), hand & (ids % 32 >= 24)], 1)
    depth = mask * (inten[:, None] + 0.005)
    dep = np.minimum(
        0.11, gaussian_filter1d(maximum_filter1d(depth, 11, axis=0), 5, axis=0)[::2]
    )
    return dep[:, :, None] * np.array([1.0, 0.0, 0.0])


def search(i, q, x, po):
    s = shift(q, x)
    cx = countsx(x)
    best = None
    gain = 0
    for scale in [1.08, 0.8, 0.5, 0.32, 1.42]:
        v = make_shift(q, s * scale)
        j = jump(v)
        if j[0, 15:].max() > 29 or j[1, 15:].max() > 6:
            continue
        a, c = ev(v, *po)
        old = i[0]
        if ((c * 5 >= len(q)) & ~(i[1] * 5 >= len(q))).any():
            continue
        if (a[:, 3] > old[:, 3] + 230).any() or (a[:, 6] > old[:, 6] + 600).any():
            continue
        m = measure(v[:, 15:].reshape(-1, 2, 7))
        if (
            m[:, 0] > np.maximum(9, measure(q[:, 15:].reshape(-1, 2, 7))[:, 0] * 1.5)
        ).any():
            continue
        y = scan(cat(v))
        cy = countsx(y)
        if (cy[:2] > np.maximum(4.99, cx[:2] + 0.05)).any() or (
            cy[2:4] > cx[2:4]
        ).any():
            continue
        if (y[::2, :2] > 5).any(1).sum() > (x[::2, :2] > 5).any(1).sum() or (
            y[1::2, :2] > 5
        ).any(1).sum() > (x[1::2, :2] > 5).any(1).sum():
            continue
        g = (cx[4] - cy[4]) / max(1, cx[4]) + (cx[2:4] - cy[2:4]).sum() / max(
            1, cx[2:4].sum()
        )
        if g > 0.18 and g > gain:
            best = v, y, a, c, j, m, scale
            gain = g
            if cy[:2].max() <= 5:
                break
    return best


def subsolve(q, d, j0, side, at):
    import osqp, scipy.sparse as sp

    # Solve over one local interval. Keep boundary frames fixed to preserve speed/curvature at joins.
    nt = len(q)
    a = max(0, int(at.min()) - 10)
    b = min(nt, int(at.max()) + 12)
    n = b - a
    sl = slice(6 * side, 6 * side + 6)
    p0 = q[a:b, sl]
    X = q[a:b].copy()
    p, r, J, _, _ = lower(X)
    orig = foot(p, r)[:, side]
    R = Rotation.from_quat(d["root_rot"][a:b]).as_matrix()
    pts = orig @ R.transpose(0, 2, 1) + d["root_trans_offset"][a:b, None, :]
    contact = pts[:, :, 2] < 0.035
    v = X.copy()
    D = sp.eye(n * 6, format="csc")
    D1 = (D[6:] - D[:-6]).tocsc()
    D2 = (D1[6:] - D1[:-6]).tocsc()

    def diffrot2(a, b):
        return Rotation.from_matrix(a @ b.transpose(0, 2, 1)).as_rotvec()

    def jac(v):
        p1, r1, j, _, _ = lower(v)
        world = foot(p1, r1)[:, side]
        diff = ((world - orig) @ R.transpose(0, 2, 1)).reshape(-1)
        dp = j[:, side, :, None, :3] + np.cross(
            j[:, side, :, None, 3:], (world - p1[:, side, None, :])[:, None, :, :]
        )
        dp = dp @ R[:, None, :, :].transpose(0, 1, 3, 2)
        G = sp.block_diag(dp.reshape(n, 6, -1).transpose(0, 2, 1), format="csc")
        W = sp.block_diag(j[:, side, :, 3:].transpose(0, 2, 1), format="csc")
        actual = diffrot2(r1[:, side], r[:, side]).ravel()
        return diff, G, W, actual

    v0 = p0.ravel()
    fix = np.zeros((n, 6))
    fix[:2] = 1
    fix[-2:] = 1
    lb = np.tile(L[sl], n) - v0
    ub = np.tile(H[sl], n) - v0
    lb = np.maximum(lb, -0.21)
    ub = np.minimum(ub, 0.21)
    lb[fix.ravel() > 0] = 0
    ub[fix.ravel() > 0] = 0
    # Keep all four sole markers close to the original path and constrain their velocities.
    F = sp.eye(n * 12, format="csc")
    FD = F[12:] - F[:-12]
    for it in range(8):
        u = (v[:, sl] - p0).ravel()
        res, G, W, actual = jac(v)
        g0 = res - G @ u
        scale = np.ones((n, 4, 3))
        scale[:, :, 2] = np.where(contact, 2.0, 1.0)
        wt = sp.diags(scale.ravel())
        fg = FD @ G
        P = D + 1.8 * D1.T @ D1 + 10 * D2.T @ D2 + 200 * G.T @ wt @ G + 70 * fg.T @ fg
        c = 200 * G.T @ wt @ g0 + 70 * fg.T @ (FD @ g0)
        V = np.deg2rad(29.93)
        A = np.deg2rad(11.96)
        bar = np.ones((n, 4, 3)) * 0.0065
        bar[:, :, 2] = np.where(contact, 0.00294, 0.005)
        import itertools

        dirs = np.array(
            [
                t
                for t in itertools.product([-1.0, 0.0, 1.0], repeat=3)
                if any(t) and next(j for j in t if j) > 0
            ]
        )
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        proj = sp.kron(sp.eye((n - 1) * 4), dirs, format="csc")
        fv = (
            proj
            @ FD
            @ sp.block_diag(np.repeat(R.transpose(0, 2, 1), 4, axis=0))
            @ sp.block_diag(np.repeat(R.transpose(0, 2, 1), 4, axis=0))
        )
        Hproj = sp.kron(sp.eye(n), dirs, format="csc")
        Arot = Hproj @ W
        zrot = Hproj @ (actual - W @ u)
        constr = sp.vstack([D, D1, D2, G, fv @ G, Arot], format="csc")
        l = np.r_[
            lb,
            -V - D1 @ v0,
            -A - D2 @ v0,
            -bar.ravel() - g0,
            -0.00329 - fv @ g0,
            -0.062 - zrot,
        ]
        u1 = np.r_[
            ub,
            V - D1 @ v0,
            A - D2 @ v0,
            bar.ravel() - g0,
            0.00329 - fv @ g0,
            0.062 - zrot,
        ]
        obj = osqp.OSQP()
        obj.setup(
            P=sp.triu(P, format="csc"),
            q=c,
            A=constr,
            l=l,
            u=u1,
            verbose=False,
            max_iter=5000,
            eps_abs=0.000004,
            eps_rel=0.00001,
        )
        z = obj.solve()
        if z.info.status_val not in (1, 2):
            return None
        v[:, sl] = p0 + z.x.reshape(n, 6)
    s = q.copy()
    s[a:b, sl] = v[:, sl]
    return s.astype("f").astype("d")


def polish(q, d, P, O, anchor, original_counts):
    q = np.ascontiguousarray(q, dtype="d")
    x = scan(cat(q))
    po = P, O
    old, oc = ev(q, P, O)
    hit = x[:, 0].max() > 5
    bad = (oc * 5 >= len(q)).any()
    changed = bad and not (original_counts * 5 >= len(q)).any()
    opts = []
    if hit or bad:
        trial = opt(oc, old.astype(float), q, x, po, hit, changed)
        if trial is not None:
            opts.append(trial[0])
        if hit and trial is None and x[:, 0].max() > 15:
            alt = search((old, oc), q, x, po)
            if alt is not None:
                opts.append(alt[0])
    j0 = jump(q)
    if (j0[:, :15].max(1) > [30, 6]).any():
        v = q.copy()
        for side in range(2):
            w = v[:, side * 6 : side * 6 + 6]
            at = np.r_[
                np.where((abs(np.diff(w, axis=0)) > np.pi / 6).any(1))[0],
                np.where((abs(np.diff(w, n=2, axis=0)) > np.pi / 15).any(1))[0],
            ]
            if len(at):
                fixed = subsolve(v, d, j0, side, at)
                if fixed is not None:
                    v = fixed
        if (j0[:, 12:15].max(1) > [30, 6]).any():
            v = candidate(v, q, 0)
        opts.append(v)
        if len(opts) > 1:
            combined = opts[0].copy()
            combined[:, :15] = v[:, :15]
            opts.append(combined)
    best = q
    score = float("inf")
    for v in opts:
        value = validate(oc, d, q, v, po, x, anchor)
        if value is not None and value < score:
            best = v
            score = value
    return best


def validate(i, d, q, v, p, x, anchor):
    assert v.shape == q.shape and np.isfinite(v).all()
    if ((v < L - 1e-5) | (v > H + 1e-5)).any() or (
        np.abs(np.diff(v, axis=0)) * 30 > speed + 1e-5
    ).any():
        return
    j = jump(v)
    if (j.max(1) > np.maximum([30.0, 6.0], jump(q).max(1) + 0.00001)).any():
        return
    if not np.array_equal(v[:, :15], q[:, :15]):
        p0 = anklecheck(d, anchor, v)
        if (p0 > np.array([6, 3.8, 9.2, 5.2, 3.5, 3, 7])).any():
            return
    a, c = ev(v, *p)
    if ((c * 5 >= len(v)) & ~(i * 5 >= len(v))).any():
        return
    z = scan(cat(v))
    for mask in [slice(0, None, 2), slice(1, None, 2)]:
        b = x[mask, :2]
        u = z[mask, :2]
        if ((u > 5).sum(0) > (b > 5).sum(0)).any() or (u > 5).any(1).sum() > (
            b > 5
        ).any(1).sum():
            return
        if (u.max(0, initial=0) > np.maximum(4.99, b.max(0, initial=0) + 0.16)).any():
            return
    m = measure(v[:, 15:].reshape(-1, 2, 7))
    if np.abs(v - q).max() < 1e-6:
        return
    scorev = (
        (z[:, :2] > 5).any(1).sum() / len(z)
        + np.maximum(z[:, :2] - 2, 0).sum() / len(z) / 100
        + 3 * int((c * 5 >= len(v)).any())
        + 5 * int((j.max(1) > [30, 6]).any())
        + 0.003 * a[:, 3].mean() / 100
        + 0.001 * a[:, 6].mean() / 100
    )
    return scorev
