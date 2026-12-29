"""Hold the shared source shape fixed and vary photon statistics."""

from diagnostics import *


def counts_plot():
    data, z, inf = load_case("sim_copy", ROOT / "fine")
    r = inf["r"]
    shift = round((inf["delay"] - float(data["delay"])) / inf["dt"])
    idx = np.arange(192) + 12
    ix = [idx, idx + shift]
    t = data["on0"][idx, 0]
    e = np.array([data["on" + str(i)][ix[i], 1] for i in [0, 1]])
    j = 0
    b = np.array([z["back"][j, i, ix[i]] for i in [0, 1]])
    f = z["fits"][0, j, 0, idx]
    s = np.array([f, r * f])
    mu = e * (b + s)
    rng = np.random.default_rng(415)
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.45), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.822, bottom=0.155, left=0.096, right=0.974, hspace=0.34)
    fig.text(
        0.065, 0.938, "How photon noise changes a pulse", weight="bold", fontsize=18
    )
    fig.text(
        0.065,
        0.89,
        "Same fitted soft-band signal, aligned in time and scaled to episode 2. Only the collecting exposure changes.",
        fontsize=10.3,
    )
    for p, (ax, fraction) in enumerate(zip(axes, [None, 1.0, 0.1])):
        if fraction:
            draws = rng.poisson(mu * fraction, (5000, 2, len(t)))
            vals = (draws / (e * fraction) - b) * np.array([r, 1])[:, None]
            low, high = np.quantile(vals[:, 1], [0.025, 0.975], axis=0)
            ax.fill_between(t, low, high, step="mid", color="#e1e8ed")
            for i, cc in enumerate([blue, orange]):
                ax.step(t, vals[0, i], where="mid", c=cc, lw=1.05)
            subtitle = f"{fraction:.0%} exposure   /   expected episode 2 source counts = {sum(e[1]*s[1])*fraction:,.0f}"
        else:
            ax.plot(t, r * f, c=blue, lw=4)
            ax.plot(t, s[1], lw=2, c=orange, ls="--")
            subtitle = "Before sampling   /   exact overlap"
        ax.set_title(subtitle, loc="left")
        if fraction:
            ax.plot(t, s[1], color=ink, lw=1.9)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylabel("Net rate")
    axes[-1].set_xlabel("Aligned time (s)")
    fig.legend(
        handles=[
            Line2D([], [], color=blue, label="Episode 1 × r"),
            Line2D([], [], color=orange, label="Episode 2"),
            Line2D([], [], color=ink, label="Shared mean"),
            Patch(facecolor="#e1e8ed", label="Episode 2 pointwise 95% range"),
        ],
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0.075, 0.04),
        frameon=False,
    )
    fig.text(
        0.085,
        0.019,
        "Rates in counts/s per detector. The shaded region uses 5,000 Poisson draws of source plus background. The background mean is subtracted for display.",
        fontsize=8.2,
    )
    fig.savefig(ROOT / "Photon_noise.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    counts_plot()
