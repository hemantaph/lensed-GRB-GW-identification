"""Independent evidence check by enumerating a small spline model."""

from analysis import *
import itertools

n = 6
x = np.array([0.0, 5.0, 10.0])
h = x**2
pr = prior(n, x)
r = 0.615
f = np.load(ROOT / "data/081126A.npz")
for j in (0, 1):
    obs = [f["on0"], f["on1"]]
    bs = [background(y, f["off" + str(i)], j)[0] for i, y in enumerate(obs)]
    for shift in (-11, 0, 4):
        a = evidence_edges(obs[0], bs[0], j, n, h, 1, np.array([0]))
        b = evidence_edges(obs[1], bs[1], j, n, h, r, np.array([shift]))
        ab = add(a, b)
        F = forward(ab, pr)[0]
        vals = []
        pvals = []
        for ids in itertools.product(range(3), repeat=n):
            lp = pr[0][ids[0]] + sum(pr[1][i, k] for i, k in zip(ids, ids[1:]))
            pvals.append(lp)
            for i in [0, 1]:
                xx = np.r_[0, (np.arange(n) + 0.5) * 192 / n, 192] + 12 + i * shift
                s = np.interp(np.arange(216) + 0.5, xx, np.r_[0, h[list(ids)], 0]) * (
                    r**i
                )
                e = obs[i][:, 1]
                cnt = obs[i][:, 2 + j]
                lp += np.sum(cnt * np.log1p(s / bs[i]) - e * s)
            vals.append(lp)
        assert abs(logsumexp(pvals)) < 1e-9
        assert abs(logsumexp(vals) - F) < 3e-7
        assert (
            abs(max(vals) - vals[np.ravel_multi_index(modal_path(ab, pr), [3] * n)])
            < 3e-7
        )
        print(j, shift, "log evidence error", abs(logsumexp(vals) - F))
for k in (ROOT / "data").glob("*.npz"):
    f = np.load(k)
    for i in [0, 1]:
        for j in [0, 1]:
            assert (f["on" + str(i)][:, 1] > 0).all()
            c = f["on" + str(i)][:, 2 + j]
            assert (c == np.floor(c)).all()
print("Checks passed")
