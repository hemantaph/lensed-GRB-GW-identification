"""Delay and ratio grids, plus optional reweighting with selected population densities.
The scan is local. Supplying full-search densities requires adequate coverage under BOTH models.
"""

from diagnostics import (
    load_case,
    ROOT,
    logsumexp,
    np,
    json,
    csv,
    plt,
    PdfPages,
    label,
    teal,
    ink,
    orange,
)
from scipy.stats import gaussian_kde
from pathlib import Path


def grids(k):
    data, z, info = load_case(k, ROOT / "widefine")
    t = float(data["delay"]) + z["sh"] * float(data["dt"])
    y = np.log(z["rs"])

    def mean_n(a):
        return (logsumexp(a, axis=1) - np.log(a.shape[1])).sum(axis=0)

    L = mean_n(z["znL"])  # shape (number of log ratios, number of lags)
    U = mean_n(z["zn1"]) + mean_n(z["zn2"])
    return t, y, L, U, info


def logweights(x):
    w = np.diff(x)
    if not np.all(w > 0):
        raise ValueError("Grid must increase")
    return np.log((np.r_[0, w] + np.r_[w, 0]) / 2)


def combine(case, log_lens, log_unlensed, log_sky_bf=0.0, local=True):
    """log_lens(t,y) returns log density per second per unit ln r. log_unlensed(t) is per second.
    local=True conditions both densities on the local grid and drops global time probability.
    local=False assumes the supplied densities already include consistent selection normalizations.
    A scalar sky factor must be independent and free of timing or photon double counting.
    """
    t, y, L, U, inf = grids(case)
    tt, yy = np.meshgrid(t, y)
    wl = log_lens(tt, yy) + logweights(t)[None, :] + logweights(y)[:, None]
    wu = log_unlensed(t) + logweights(t)
    massL = logsumexp(wl)
    massU = logsumexp(wu)
    if not np.isfinite([massL, massU]).all():
        raise ValueError("No valid population support")
    if local:
        wl = wl - massL
        wu = wu - massU
    zl = logsumexp(L + wl)
    zu = logsumexp(U + wu)
    post = np.exp(L + wl - zl)
    return dict(
        lnB=zl - zu + float(log_sky_bf),
        posterior=post,
        mean_delay=float((post * tt).sum()),
        mean_r=float((post * np.exp(yy)).sum()),
        log_grid_mass_L=massL,
        log_grid_mass_U=massU,
        edge_L=float(post[:, [0, -1]].sum()),
        edge_U=float(np.exp(U + wu - zu)[[0, -1]].sum()),
    )


def ler_pairs(source):
    """Exactly two detected images, time-ordered. LeR time_delays must be in seconds."""
    sim = (
        json.loads(Path(source).read_text())
        if isinstance(source, (str, Path))
        else source
    )
    p = np.asarray(sim["pdet_net"], float)
    if p.ndim != 2 or np.any(np.isfinite(p) & (p != 0) & (p != 1)):
        raise ValueError(
            "Use realized binary image detections or build weighted pairs separately"
        )
    m = p == 1
    two = m.sum(axis=1) == 2

    def pairs(key):
        a = np.asarray(sim[key], float)
        if a.shape != p.shape:
            raise ValueError("Image columns must be aligned")
        return a[two][m[two]].reshape(-1, 2)

    t = pairs("time_delays")
    mu = np.abs(pairs("magnifications"))
    ix = t.argsort(axis=1)
    t = np.take_along_axis(t, ix, axis=1)
    mu = np.take_along_axis(mu, ix, axis=1)
    if np.any(~np.isfinite(t + mu)) or np.any(mu <= 0) or np.any(t[:, 0] == t[:, 1]):
        raise ValueError("Invalid selected pair")
    return t[:, 1] - t[:, 0], mu[:, 1] / mu[:, 0]


def lens_density(delay_s, ratio, bw_factor=2.0, weights=None):
    """Correlated log KDE. No observing-window taper, hard cuts or renormalization added here."""
    dt = np.asarray(delay_s)
    r = np.asarray(ratio)
    if np.any(dt <= 0) or np.any(r <= 0):
        raise ValueError("Positive delays and ratios required")
    kernel = gaussian_kde(
        np.vstack([np.log(dt / 86400.0), np.log(r)]),
        bw_method=lambda obj: bw_factor * obj.scotts_factor(),
        weights=weights,
    )

    def log_lens(t, y):
        t, y = np.broadcast_arrays(t, y)
        if t.min() < dt.min() or t.max() > dt.max():
            raise ValueError(
                "Delay grid beyond simulated delay range. Check population and selection."
            )
        pts = np.vstack([np.log(t.ravel() / 86400.0), y.ravel()])
        return kernel.logpdf(pts).reshape(t.shape) - np.log(t)

    return log_lens


def test():
    sim = dict(
        pdet_net=[[1, 0, 1], [1, 1, 1], [1, 1, 0]],
        time_delays=[[8.0, 1.0, 2.0], [3.0, 2.0, 1.0], [0.0, 3.0, 8.0]],
        magnifications=[[-1, 0, 4], [1, 2, 3], [-2, 3, 5]],
    )
    dt, r = ler_pairs(sim)
    np.testing.assert_allclose(dt, [6, 3])
    np.testing.assert_allclose(r, [0.25, 1.5])
    rnd = np.random.default_rng(211)
    x = rnd.normal(np.log(12.0), 0.31, 600)
    yy = -0.51 - 0.4 * (x - np.log(12.0)) + rnd.normal(0, 0.15, len(x))
    f = lens_density(np.exp(x), np.exp(yy))
    out = combine("sim_copy", f, lambda t: np.zeros_like(t))
    assert np.isfinite(out["lnB"]) and abs(out["posterior"].sum() - 1) < 1.0e-10
    print("Synthetic KDE interface check passed")


if __name__ == "__main__":
    test()
    out = ROOT / "plots_widefine"
    cases = [row["event"] for row in csv.DictReader(open(out / "results.csv"))]
    with PdfPages(out / "Delay_ratio.pdf") as pdf, open(
        out / "delay.csv", "w", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "delay_mode_joint",
                "r_mode_joint",
                "delay_05",
                "delay_50",
                "delay_95",
                "r_05",
                "r_50",
                "r_95",
                "lag_edge_mass",
                "ratio_edge_mass",
            ]
        )
        for k in cases:
            t, y, L, U, info = grids(k)
            d = combine(k, lambda a, b: 0.0, lambda a: 0.0)
            np.testing.assert_allclose(d["lnB"], info["lnB"], rtol=0, atol=1e-8)
            p = d["posterior"]
            r = np.exp(y)

            def q(g, m):
                return g[np.searchsorted(m.cumsum(), [0.05, 0.5, 0.95])]

            a = q(t, p.sum(0))
            b = q(r, p.sum(1))
            w.writerow(
                [k, info["delay"], info["r"], *a, *b, info["edgeLag"], info["edgeR"]]
            )
            fig, ax = plt.subplots(
                1, 2, figsize=(11, 5.9), gridspec_kw=dict(width_ratios=[1.15, 1])
            )
            fig.subplots_adjust(
                left=0.085, right=0.97, wspace=0.32, top=0.773, bottom=0.23
            )
            fig.text(
                0.071,
                0.92,
                label(k) + "     /     Alignment under lensing",
                fontsize=16,
                weight="bold",
            )
            fig.text(
                0.071,
                0.855,
                "The ratio and the delay vary together. Each point averages over the two bands’ spline profiles and node counts.",
                fontsize=10,
            )
            i0 = max(0, np.searchsorted(r, b[0]) - 6)
            i1 = min(len(r), np.searchsorted(r, b[2]) + 7)
            ax[0].grid(False)
            ax[0].pcolormesh(
                t,
                r[i0:i1],
                np.maximum(L - L.max(), -15)[i0:i1],
                cmap="viridis",
                vmin=-15,
                vmax=0,
                shading="nearest",
            )
            ax[0].plot(info["delay"], info["r"], "+", c="white", ms=12, mew=1.5)
            ax[0].set_title("Relative log likelihood, clipped at −15", loc="left")
            ax[0].set_ylabel("Ratio   /   episode 2 to episode 1")
            ax[1].plot(t, p.sum(0), ".-", color=teal)
            ax[1].axvline(
                t[len(t) // 2], ls=":", c=orange, lw=1.6, label="Search centre"
            )
            ax[1].set_title("Delay after averaging over ratio", loc="left")
            ax[1].set_ylabel("Probability mass per grid point")
            ax[1].legend(frameon=False)
            for aa in ax:
                aa.set_xlabel("Delay (s)")
                aa.locator_params(axis="x", nbins=5)
                aa.ticklabel_format(axis="x", useOffset=False)
            fig.text(
                0.075,
                0.095,
                f'Joint mode (+)    {info["delay"]:.3f} s,    r = {info["r"]:.3f}         |         Central 90% grid intervals    {a[0]:.3f} to {a[-1]:.3f} s,    r = {b[0]:.3f} to {b[-1]:.3f}',
                fontsize=10,
            )
            fig.text(
                0.075,
                0.045,
                "Local pilot priors. A single occupied bin indicates limited numerical resolution. These intervals are conditional on the shared model.",
                fontsize=8.8,
            )
            pdf.savefig(fig)
            fig.savefig(out / ("delay_" + k + ".png"), dpi=120)
            plt.close(fig)
