"""Poisson replications and node-count diagnostics. Run after the main analyses."""

from figures import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

blue = "#3d60a5"


def current(k, run):
    return ROOT / "fine" if k.startswith("sim") else run


def datafile(k, run):
    return (
        ROOT
        / ("wide_data" if current(k, run).name.startswith("wide") else "data")
        / (k + ".npz")
    )


def load_case(k, run):
    d = current(k, run)
    return (
        np.load(datafile(k, run)),
        np.load(d / (k + ".npz")),
        json.loads((d / (k + ".json")).read_text()),
    )


def rep(k, run, folder, pdf, N=5000):
    data, z, inf = load_case(k, run)
    rng = np.random.default_rng(971 + sum(map(ord, k)))
    r = inf["r"]
    shift = round((inf["delay"] - float(data["delay"])) / inf["dt"])
    idx = np.arange(192) + 12
    ix = [idx, idx + shift]
    t = data["on0"][idx, 0]
    e = np.array([data["on" + str(i)][ix[i], 1] for i in [0, 1]])
    fig, axes = plt.subplots(
        3, 2, figsize=(11.5, 8.6), sharex=True, sharey="col", layout=None
    )
    fig.subplots_adjust(
        left=0.095, right=0.975, top=0.835, bottom=0.15, hspace=0.31, wspace=0.16
    )
    fig.text(0.072, 0.946, label(k), fontsize=17, weight="bold")
    fig.text(
        0.072,
        0.9,
        f'One shared fit, independent photon draws     |     Delay {inf["delay"]:.3f} s     |     Ratio {r:.3f}     |     {1000*inf["dt"]:g} ms bins',
        fontsize=11,
    )
    scores = []
    for j in [0, 1]:
        b = np.array([z["back"][j, i, ix[i]] for i in [0, 1]])
        y = np.array([data["on" + str(i)][ix[i], 2 + j] for i in [0, 1]])
        s = z["fits"][0, j, 0, idx]
        assert np.allclose(s * r, z["fits"][0, j, 1, idx + shift])
        mu = e * (b + np.array([s, r * s]))
        draw = rng.poisson(mu, (N, 2, len(t)))
        factor = np.array([r, 1])[:, None]
        obs = (y / e - b) * factor
        fake = (draw / e - b) * factor
        low, high = np.quantile(fake[:, 1], [0.025, 0.975], axis=0)

        # Maximum absolute standardized difference over all overlapping 4-bin sums.
        def window(x):
            return sliding_window_view(x, 4, axis=-1).sum(-1)

        scale = np.sqrt(window((mu * (factor / e) ** 2).sum(0)))

        def score(x):
            return np.max(np.abs(window(x[..., 1, :] - x[..., 0, :])) / scale, axis=-1)

        actual = score(obs)
        ref = score(fake)
        scores.append(
            [
                k,
                ["soft", "hard"][j],
                actual,
                *np.quantile(ref, [0.5, 0.95, 0.99]),
                int((ref >= actual).sum()),
                N,
            ]
        )
        for aidx, vals in enumerate([obs, fake[0], fake[1]]):
            ax = axes[aidx, j]
            ax.fill_between(t, low, high, color="#c5d0da", alpha=0.47, step="mid")
            for i, col in enumerate([blue, orange]):
                ax.step(t, vals[i], where="mid", lw=0.86, color=col)
            ax.plot(t, r * s, lw=1.9, color=ink)
            if j == 0:
                ax.set_ylabel("Rate / detector")
            band = ["Soft", "Hard"][j]
            ax.set_title(
                band
                + "   /   "
                + ["Observed pair", "Poisson draw 1", "Poisson draw 2"][aidx],
                loc="left",
            )
            if aidx == 2:
                ax.set_xlabel("Time in episode 1 (s)")
            ax.set_xlim(t[0], t[-1])
    fig.legend(
        handles=[
            Line2D([], [], color=blue, label="Episode 1 × r"),
            Line2D([], [], color=orange, label="Episode 2 aligned"),
            Line2D([], [], color=ink, lw=2, label="Shared expected rate"),
            Patch(facecolor="#dce2e8", label="Episode 2 pointwise 95% range"),
        ],
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0.076, 0.043),
        frameon=False,
    )
    fig.text(
        0.085,
        0.022,
        f"Net rates in counts/s per detector. The band uses {N:,} simulations at the fixed shared fit. It is not a simultaneous acceptance region.",
        fontsize=8.6,
    )
    pdf.savefig(fig)
    fig.savefig(folder / ("noise_" + k + ".png"), dpi=130)
    plt.close(fig)
    return scores


def control(k, run, pdf):
    d, z, inf = load_case(k, run)
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.6))
    fig.subplots_adjust(
        top=0.815, left=0.09, right=0.97, bottom=0.16, hspace=0.33, wspace=0.18
    )
    fig.text(
        0.07,
        0.935,
        label(k) + "     /     Background check",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.07,
        0.885,
        "Off-source residuals in disjoint control intervals. The dashed line traces the fitted background across the episode.",
        fontsize=10,
    )
    for j in range(2):
        for i in range(2):
            ax = axs[j, i]
            on = d[f"on{i}"]
            off = d[f"off{i}"]
            ob = z["back"][j, i]
            tt = on[:, 0]
            t = off[:, 0]
            fit = np.polyfit(tt, ob, 1)
            mu = np.polyval(fit, t) * off[:, 1]
            y = off[:, 2 + j]
            x = (y - mu) / np.sqrt(mu)
            ax.axvspan(tt[0] - inf["dt"] / 2, tt[-1] + inf["dt"] / 2, color="#e2f1ef")
            ax.axhline(0, c=ink, linestyle="--", lw=1)
            ax.scatter(t, x, s=6, c=blue)
            ax.set_title(
                f'{"Soft" if j==0 else "Hard"}   /   Episode {i+1}      Pearson sum / dof = {z["offchi"][j,i]:.2f}',
                loc="left",
            )
            if not i:
                ax.set_ylabel("Pearson residual")
            if j:
                ax.set_xlabel("Time since trigger (s)")
    fig.text(
        0.089,
        0.063,
        "Blue dots mark off-source bins. Green shading marks the fixed data window. Blank regions are excluded from this background fit.",
        fontsize=9,
    )
    pdf.savefig(fig)
    plt.close(fig)


def average(z, ns, thin=1):
    def wt(n):
        w = np.ones(n)
        w[[0, -1]] = 0.5
        return np.log(w / w.sum())

    def avg(x):
        return (logsumexp(x[:, :ns], axis=1) - np.log(ns)).sum(0)

    a = avg(z["zn1"])
    b = avg(z["zn2"])[::thin]
    c = avg(z["znL"])[:, ::thin]
    w = wt(len(b))
    return logsumexp(c + wt(len(c))[:, None] + w) - a - logsumexp(b + w)


def nodediag(k, run, pdf):
    d, z, info = load_case(k, run)

    def w(n):
        a = np.ones(n)
        a[[0, -1]] = 0.5
        return np.log(a / a.sum())

    ws = w(len(z["sh"]))
    wr = w(len(z["rs"]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.8))
    fig.subplots_adjust(top=0.765, bottom=0.215, left=0.09, right=0.97, wspace=0.19)
    fig.text(
        0.07, 0.923, label(k) + "     /     Node count", fontsize=16, weight="bold"
    )
    fig.text(
        0.07,
        0.852,
        "Each curve is relative to its own maximum. Other node counts and shared parameters are averaged over their priors.",
        fontsize=10,
    )
    for j, ax in enumerate(axes):
        a = z["zn1"][j]
        b = logsumexp(z["zn2"][j] + ws + logsumexp(z["zn2"][1 - j], axis=0), axis=-1)
        c = logsumexp(
            z["znL"][j] + ws + wr[:, None] + logsumexp(z["znL"][1 - j], axis=0),
            axis=(1, 2),
        )
        for v, name, col in [
            (c, "Shared spline", teal),
            (a, "Independent 1", orange),
            (b, "Independent 2", blue),
        ]:
            ax.plot(np.arange(len(v)), v - v.max(), ".-", label=name, c=col, ms=9)
        ax.set_xticks(np.arange(len(a)), NODES)
        ax.set_xlabel("Number of free nodes")
        ax.set_title(["Soft", "Hard"][j], loc="left")
        if not j:
            ax.set_ylabel("Relative log evidence")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.08, 0.045),
        ncol=3,
        frameon=False,
    )
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    run = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "widefine")
    folder = ROOT / ("plots_" + run.name)
    folder.mkdir(exist_ok=True)
    cases = ["sim_copy", "sim_different"] + sorted(
        p.stem for p in run.glob("[012]*.json")
    )
    scores = []
    sens = []
    with PdfPages(folder / "Noise_and_nodes.pdf") as pdf:
        for k in cases:
            scores.extend(rep(k, run, folder, pdf))
        for k in cases[2:]:
            control(k, run, pdf)
        for k in cases:
            nodediag(k, run, pdf)
            d, z, inf = load_case(k, run)
            assert abs(average(z, 8) - inf["lnB"]) < 1e-7

            def value(f):
                return json.loads((ROOT / f / (k + ".json")).read_text())["lnB"]

            sens.append(
                [
                    k,
                    inf["lnB"],
                    value("base" if k.startswith("sim") else "wide"),
                    value("fine"),
                    average(z, 7),
                    average(z, 8, 2),
                ]
            )
    for name, keys, rows in [
        (
            "noise",
            [
                "case",
                "band",
                "observed",
                "q50",
                "q95",
                "q99",
                "at_least_observed",
                "draws",
            ],
            scores,
        ),
        (
            "sensitivity",
            [
                "case",
                "main",
                "coarser_grid",
                "alternate_windows_and_bins",
                "n_max48",
                "double_lag_step",
            ],
            sens,
        ),
    ]:
        with open(folder / (name + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            w.writerows(rows)
