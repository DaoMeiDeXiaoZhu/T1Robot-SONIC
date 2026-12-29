"""Per-clip version of the wrist and arm correction passes."""

import ctypes as ct
from scipy.ndimage import gaussian_filter1d
from .kinematics import (
    OFore,
    OHand,
    calc,
    chain,
    down,
    flip,
    mot,
    mv,
    np,
    radial,
    thr,
    unit,
)
from .native_build import library

th = thr[:7]


def param(name):
    return np.array([x[name] for x in mot[15:]]).reshape(2, 7)


lo, hi, vel = map(param, ("limit_lower", "limit_upper", "velocity_limit_sim"))
ax = np.stack([t[2] for t in chain], 1)
assert np.array_equal(ax, np.tile(np.eye(3)[[1, 0, 2, 1, 0, 1, 2]], (2, 1, 1)))
model = np.ascontiguousarray(
    np.stack(
        [
            np.concatenate(
                [
                    p,
                    r.transpose(0, 2, 1).reshape(2, 9),
                    a,
                    lo[:, i, None],
                    hi[:, i, None],
                ],
                1,
            )
            for i, (p, r, a) in enumerate(chain)
        ],
        1,
    )
)
ptr = ct.c_void_p


def configure(which):
    lib = library(which)
    lib.init.argtypes = [ct.c_int, ptr]
    lib.fit.argtypes = [ptr, ct.c_int]
    lib.init.restype = lib.fit.restype = ct.c_char_p
    err = lib.init(0, model.ctypes.data)
    if err:
        raise ValueError(err)
    return lib


lib = configure("solve")
reach = configure("reach")


def solve(P, O, q, mode, lib=lib):
    L = unit(P[:, 9] - P[:, 10])
    up = (P[:, 9] + P[:, 10] - P[:, 1] - P[:, 2]) * 0.5
    F = unit(np.cross(L, up))
    U = np.cross(F, L)
    body = np.stack([F, L, U], 1)[:, None]
    hu = mv(body, P[:, 11:13] - P[:, 9:11])
    hf = mv(body, P[:, 13:15] - P[:, 11:13])
    wh = body @ O[:, 13:15] @ down.T @ OHand
    eh = body @ O[:, 11:13] @ down.T @ OFore
    a = np.ascontiguousarray(
        np.concatenate(
            [
                unit(hu),
                unit(hf),
                wh[..., 0] * flip,
                mv(wh, radial),
                eh[..., 0] * flip,
                q,
                np.broadcast_to(mode[None, :, None], q.shape[:2] + (1,)),
            ],
            2,
        )
    )
    assert a.shape == (len(q), 2, 23) and a.dtype == np.float64
    err = lib.fit(a.ctypes.data, 2 * len(q))
    if err:
        raise ValueError(err)
    return a[:, :, 15:22]


def measure(q):
    if len(q) < 3:
        return np.zeros((2, 3))
    # Remove endpoint discontinuities with an even extension. High band > 6 Hz, RMS degrees per joint.
    from scipy.fft import dct

    spec = dct(q, axis=0, norm="ortho")
    high = (
        np.sqrt((spec[int(len(q) * 0.4) + 1 :] ** 2).sum(axis=0).mean(axis=1) / len(q))
        * 180
        / np.pi
    )
    return np.stack(
        [
            np.sqrt(np.mean(np.diff(q, n=2, axis=0) ** 2, axis=(0, 2))) * 900,
            np.abs(np.diff(q, axis=0)).max(axis=(0, 2)) * 30,
            high,
        ],
        1,
    )


def correct(P, O, q, mode, flags, avg, counts):
    movable = (mode[:, None] == 2) | ((mode[:, None] == 1) & (np.arange(7) >= 4))
    est = solve(P, O, q, mode)
    old = measure(q)

    def smooth(s):
        tmp = gaussian_filter1d(est, s, axis=0, mode="nearest")
        from scipy.fft import dct, idct

        freq = np.arange(len(q)) * (15 / len(q))
        tmp = idct(
            dct(tmp, axis=0, norm="ortho") / (1 + (freq[:, None, None] / 5.75) ** 10),
            axis=0,
            norm="ortho",
        )
        tmp = np.clip(tmp, lo + 0.008, hi - 0.008)
        return np.where(movable, tmp, q).astype("f").astype("d")

    res = smooth(1.55)
    for sigma in [1.95, 2.45, 3.05, 3.8]:
        rough = ((np.abs(np.diff(res, axis=0)) * 30 > vel * 0.9) & movable).any(
            (0, 2)
        ) | (measure(res)[:, 0] > np.maximum(7, old[:, 0] * 1.55))
        rough |= measure(res)[:, 2] > np.maximum(0.035, old[:, 2] * 1.08)
        if not rough.any():
            break
        res[:, rough] = smooth(sigma)[:, rough]
    assert np.isfinite(res).all()
    v = np.rint(calc(P, O, res) * 100).astype("i4")
    c = (v[:, :, :7] > th).sum(0)
    a = np.rint(v.mean(0)).astype(int)
    new = c * 5 >= len(q)
    # Avoid trading one failing metric for another, or degrading reach to fix rotation.
    bad = (new & ~flags).any(1)
    bad |= a[:, 3] > avg[:, 3] + 120
    bad |= ((a[:, :7] - avg[:, :7]) / th).sum(1) > -0.025
    bad |= (((res < lo) | (res > hi)) & movable).any((0, 2)) | (
        (np.abs(np.diff(res, axis=0)) * 30 > vel) & movable
    ).any((0, 2))
    bad |= measure(res)[:, 0] > np.maximum(10, old[:, 0] * 1.7)
    bad |= measure(res)[:, 2] > np.maximum(0.06, old[:, 2] * 1.12)
    accept = (mode > 0) & ~bad
    res[:, ~accept] = q[:, ~accept]
    a[~accept] = avg[~accept]
    c[~accept] = counts[~accept]
    return res, accept, a, c, old, measure(res)


def adjust(P, O, all_q):
    q = all_q[:, 15:].reshape(-1, 2, 7)
    err = np.rint(calc(P, O, q) * 100)
    avg = np.rint(err.mean(0)).astype(int)
    counts = (err[:, :, :7] > th).sum(0)
    flags = counts * 5 >= len(q)
    mode = np.where(flags[:, :4].any(1), 2, flags[:, 4:].any(1).astype(int))
    if not mode.any():
        return all_q.copy()
    u, _, newavg, nc, _, _ = correct(P, O, q, mode, flags, avg, counts)
    w = (nc * 5 >= len(q)).any(1)
    res = u
    if w.any():
        res = refine(P, O, q, mode, w, u, avg, newavg, nc)
    out = all_q.copy()
    out[:, 15:] = res.reshape(len(q), 14)
    return out


def refine(P, O, q, mode, w, u, avg, newavg, nc):
    solver = solve
    from scipy.fft import dct, idct

    mov = (mode[:, None] == 2) | ((mode[:, None] == 1) & (np.arange(7) >= 4))
    first = solver(P, O, q, mode)
    mid = gaussian_filter1d(first, 2.0, axis=0, mode="nearest")
    reachsol = solver(P, O, 0.92 * mid + 0.08 * q, mode, reach)
    a = newavg.astype(int)
    c = nc.copy()
    res = u.copy()
    pick = np.zeros(2, bool)
    b = measure(q)
    freq = np.arange(len(q)) * (15 / len(q))
    for cand, hz, factor in [
        (first, 3.4, 0.65),
        (reachsol, 3.5, 0.8),
        (first, 4.1, 1),
        (reachsol, 3.6, 1),
        (reachsol, 2.65, 0.95),
    ]:
        sm = idct(
            dct(cand, axis=0, norm="ortho") / (1 + (freq[:, None, None] / hz) ** 6),
            axis=0,
            norm="ortho",
        )
        x = (
            np.where(
                mov, np.clip(sm * factor + (1 - factor) * q, lo + 0.008, hi - 0.008), q
            )
            .astype("f")
            .astype("d")
        )
        dyn = measure(x)
        valid = (
            w
            & (dyn[:, 0] <= np.maximum(10, b[:, 0] * 1.7))
            & (dyn[:, 2] <= np.maximum(0.06, b[:, 2] * 1.12))
        )
        valid &= ~((np.abs(np.diff(x, axis=0)) * 30 > vel) & mov).any((0, 2))
        if not valid.any():
            continue
        e = np.rint(calc(P, O, x) * 100)
        ta = np.rint(e.mean(0)).astype(int)
        tc = (e[:, :, :7] > th).sum(0)
        f = tc * 5 >= len(q)
        prev = c * 5 >= len(q)
        gain = ((a[:, :7] - ta[:, :7]) / th).sum(1)
        better = (
            valid
            & ~(f & ~prev).any(1)
            & (gain > 0.025)
            & (ta[:, 3] <= newavg[:, 3] + 80)
            & (ta[:, 3] <= avg[:, 3] + 120)
        )
        better &= (f.sum(1) < prev.sum(1)) | ((tc.sum(1) < c.sum(1)) & (gain > 0.1))
        better &= ta[:, 6] <= newavg[:, 6] + 300
        a[better] = ta[better]
        c[better] = tc[better]
        res[:, better] = x[:, better]
        pick |= better
    return res
