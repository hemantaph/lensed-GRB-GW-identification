"""Run from this directory with python analysis.py. All rates in counts/s/detector."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
from pathlib import Path
import numpy as np, json, csv, sys
from scipy.special import logsumexp
from scipy.optimize import minimize
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent
NODES = [6, 8, 12, 16, 24, 32, 48, 96]


def simulate():
    rng = np.random.default_rng(185)
    dt = 0.032
    delay = 12.0
    nd = 4
    shift = 3
    ratio = 0.62
    out = dict(dt=dt, delay=delay, ndet=nd)
    # FRED shape, peak-normalized. Generate fine-bin means by temporal oversampling.
    for case in ["copy", "different"]:
        rng = np.random.default_rng(185)
        for i in range(2):
            for prefix, t, w in [
                ("off", np.r_[np.arange(-15, -1, 0.25), np.arange(8, 22, 0.25)], 0.25),
                ("on", (np.arange(-12, 204) + 0.5) * dt, dt),
            ]:
                base = np.array([340.0, 180.0]) * (1 + 0.002 * t[:, None])
                rates = base.copy()
                if prefix == "on":
                    for j in [0, 1]:
                        u = (
                            t[:, None]
                            + w * ((np.arange(32) + 0.5) / 32 - 0.5)
                            - 1.05
                            - i * shift * dt
                            - 0.09 * (1 - j)
                        )
                        a, b = 0.44, [0.81, 0.49][j]
                        if case == "different" and i:
                            b *= 1.9
                        u = np.maximum(u, 1e-9)
                        rates[:, j] += (
                            [350.0, 410.0][j]
                            * (ratio**i)
                            * np.exp(2 * np.sqrt(a / b) - a / u - u / b).mean(1)
                        )
                out[prefix + str(i)] = np.c_[
                    t + i * delay, np.full(len(t), nd * w), rng.poisson(rates * nd * w)
                ]
        np.savez(ROOT / "data" / ("sim_" + case + ".npz"), **out)


def background(on, off, j):
    # positive straight line through rates at the ends of the full interval
    a, b = off[:, 0].min(), off[:, 0].max()

    def basis(t):
        x = (t - a) / (b - a)
        return np.c_[1 - x, x]

    X = basis(off[:, 0])
    y = off[:, 2 + j]
    e = off[:, 1]

    def fun(p):
        r = X @ p
        return (e @ r - y @ np.log(r)), X.T @ (e - y / r)

    res = minimize(
        fun,
        np.repeat(y.sum() / e.sum(), 2),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.001, None)] * 2,
        options={"ftol": 1e-14, "gtol": 1e-9},
    )
    assert res.success or np.linalg.norm(res.jac) < 0.001
    p = res.x
    cov = np.linalg.inv(X.T @ ((e / (X @ p))[:, None] * X))
    Y = basis(on[:, 0])
    rate = Y @ p
    assert rate.min() > 0
    mu = e * (X @ p)
    return (
        rate,
        np.sqrt((Y @ cov * Y).sum(1)),
        float(np.sum((y - mu) ** 2 / mu) / (len(y) - 2)),
    )


def prior(n, x):
    # Proper discrete Markov prior with soft boundary penalty and normalized rows
    logT = (
        -0.5 * ((x[:, None] - x[None, :]) / (34 / np.sqrt(n))) ** 2
        - 0.5 * (x[None, :] / 24) ** 2
    )
    logT -= logsumexp(logT, axis=1, keepdims=True)
    init = -0.5 * (x / 10) ** 2
    init -= logsumexp(init)
    return init, logT


def evidence_edges(on, rate, j, n, h, r, shifts):
    # Rows are independent delay values, columns are possible height pairs.
    # All components are log-likelihood ratios to a common fitted background.
    m = 192 // n
    assert m % 2 == 0
    y = on[:, j + 2]
    e = on[:, 1]
    center = (rate.min() + rate.max()) / 2
    delta = (rate - center) / center
    # Expand log(1+delta/(1+s/center)) around the central background.
    # Track remainder analytically, requiring absolute error < 1e-7 on the window.
    eps = max(abs(delta))
    order = 1
    while y.sum() * eps ** (order + 1) / ((order + 1) * (1 - eps)) > 1e-7:
        order += 1
    starts = 12 + shifts

    def part(st, num, z):
        iy = starts[:, None, None] + np.array(st)[None, :, None] + np.arange(num)
        yy = y[iy]
        ee = e[iy]
        dd = delta[iy]
        # z is the bin-averaged source rate. Log background terms included exactly.
        z = r * z
        g = 1 / (1 + z / center)
        L = (
            yy @ np.log1p(z / center)
            - ee @ z
            - (yy * np.log1p(dd)).sum(-1, keepdims=True)
        )
        power = g
        for k in range(1, order + 1):
            L += ((-1) ** (k + 1) / k) * ((yy * dd**k) @ power)
            power = power * g
        return L

    u = (np.arange(m)[:, None] + 0.5) / m
    mat = part(
        m // 2 + m * np.arange(n - 1),
        m,
        (1 - u) * np.repeat(h, len(h)) + u * np.tile(h, len(h)),
    )
    half = (np.arange(m // 2)[:, None] + 0.5) / (m // 2)
    first = part([0], m // 2, half * h)[:, 0, :]
    last = part([192 - m // 2], m // 2, (1 - half) * h)[:, 0, :]
    return first, mat.reshape(len(shifts), n - 1, len(h), len(h)), last


def forward(edges, pri):
    # rescale after every segment to keep the finite sums stable
    a, T = pri
    first, segments, last = edges
    v = first + a
    for sc in segments.transpose(1, 0, 2, 3):
        w = v[:, :, None] + T + sc
        mx = w.max(axis=1)
        v = mx + np.log(np.exp(w - mx[:, None, :]).sum(axis=1))
    return logsumexp(v + last, axis=1)


def add(pair1, pair2):
    return tuple(x + y for x, y in zip(pair1, pair2))


def modal_path(edges, pri):
    # most probable height vector conditional on fixed n, shift and r
    init, T = pri
    first, segments, last = edges
    v = first[0] + init
    path = []
    for sc in segments[0]:
        w = v[:, None] + T + sc
        path.append(w.argmax(0))
        v = w.max(0)
    idx = [int((v + last[0]).argmax())]
    for p in path[::-1]:
        idx.append(int(p[idx[-1]]))
    return np.array(idx[::-1])


def run(k, H=49, R=41, stride=1, out="base", bg=0):
    data = dict(
        np.load(
            ROOT / ("wide_data" if out.startswith("wide") else "data") / (k + ".npz")
        )
    )
    dest = ROOT / out
    dest.mkdir(exist_ok=True)
    dt = float(data["dt"])
    delay = float(data["delay"])
    obs = [data["on" + str(i)] for i in range(2)]

    x = np.linspace(0, 72, H)
    h = x * x
    rs = np.geomspace(0.1, 2, R)
    sh = np.arange(-12, 13, stride)
    zero = np.array([0])
    logmean = lambda z, axis: logsumexp(z, axis=axis) - np.log(z.shape[axis])

    # trapezoidal weights on log r and residual delay
    def weights(g):
        w = np.ones(len(g))
        w[[0, -1]] = 0.5
        return np.log(w / w.sum())

    wr = weights(rs)
    ws = weights(sh)
    grids = []
    backs = []
    offs = []
    noise = []
    for j in [0, 1]:
        fits = [background(obs[i], data["off" + str(i)], j) for i in range(2)]
        backs.append([f[0] + bg * f[1] for f in fits])
        offs.append([f[2] for f in fits])
        noise.append([f[1] for f in fits])
        arr = []
        for n in NODES:
            pri = prior(n, x)
            a = evidence_edges(obs[0], backs[j][0], j, n, h, 1, zero)
            b = evidence_edges(obs[1], backs[j][1], j, n, h, 1, sh)
            z1 = forward(a, pri)[0]
            z2 = forward(b, pri)
            zL = np.stack(
                [
                    forward(
                        add(a, evidence_edges(obs[1], backs[j][1], j, n, h, r, sh)), pri
                    )
                    for r in rs
                ]
            )
            arr.append((z1, z2, zL))
        grids.append([np.stack(z) for z in zip(*arr)])
    # Independent n per band. The same offset must apply to both bands of episode 2 under either model.
    z1 = sum(logmean(g[0], 0) for g in grids)
    z2s = sum(logmean(g[1], 0) for g in grids)
    zLs = sum(logmean(g[2], 0) for g in grids)
    zL = logsumexp(zLs + wr[:, None] + ws)
    z2 = logsumexp(z2s + ws)
    im, js = np.unravel_index(zLs.argmax(), zLs.shape)
    ju = z2s.argmax()
    post = np.exp(zLs + wr[:, None] + ws - zL)
    info = dict(
        event=k,
        dt=dt,
        lnL_rel=zL,
        lnU_rel=z1 + z2,
        lnB=zL - z1 - z2,
        delay=delay + dt * sh[js],
        r=rs[im],
        rmean=rs @ post.sum(1),
        edgeLag=post[:, [0, -1]].sum(),
        edgeR=post[[0, -1]].sum(),
        maxOff=max(np.ravel(offs)),
    )
    fits = np.zeros((2, 2, 2, 216))
    nn = []
    maxheight = 0
    for j, (z_1, z_2, z_l) in enumerate(grids):
        ns = [
            NODES[z_l[:, im, js].argmax()],
            NODES[z_1.argmax()],
            NODES[z_2[:, ju].argmax()],
        ]
        nn += ns
        for runid, n in enumerate(ns):
            pri = prior(n, x)
            s = sh[js] if runid == 0 else sh[ju]
            r = rs[im] if runid == 0 else 1
            a = evidence_edges(obs[0], backs[j][0], j, n, h, 1, zero)
            b = evidence_edges(obs[1], backs[j][1], j, n, h, r, np.array([s]))
            ab = [add(a, b), a, b][runid]
            ids = modal_path(ab, pri)
            maxheight = max(maxheight, float(x[ids].max()))
            for i in ([0, 1] if runid == 0 else [runid - 1]):
                xx = np.r_[0, (np.arange(n) + 0.5) * 192 / n, 192] + 12 + i * s
                fits[int(runid != 0), j, i] = np.interp(
                    np.arange(216) + 0.5, xx, np.r_[0, h[ids], 0]
                ) * (r**i)
    info["nodes"] = " ".join(map(str, nn))
    info["max_x"] = maxheight
    np.savez(
        dest / (k + ".npz"),
        fits=fits,
        back=backs,
        berr=noise,
        offchi=offs,
        sh=sh,
        rs=rs,
        post=post,
        znL=[g[2] for g in grids],
        zn1=[g[0] for g in grids],
        zn2=[g[1] for g in grids],
    )
    (dest / (k + ".json")).write_text(json.dumps(info, indent=2))
    print(
        out,
        k,
        round(info["lnB"], 3),
        round(info["delay"], 4),
        round(info["r"], 3),
        info["nodes"],
        round(info["maxOff"], 2),
        info["edgeLag"],
        flush=True,
    )
    return info


if __name__ == "__main__":
    import concurrent.futures

    simulate()
    cases = sorted(
        p.stem
        for p in (
            ROOT
            / (
                "wide_data"
                if len(sys.argv) > 4 and sys.argv[4].startswith("wide")
                else "data"
            )
        ).glob("*.npz")
    )
    args = (
        [int(z) for z in sys.argv[1:4]]
        + sys.argv[4:5]
        + [float(z) for z in sys.argv[5:6]]
    )
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        futures = [pool.submit(run, k, *args) for k in cases]
        for f in futures:
            f.result()
