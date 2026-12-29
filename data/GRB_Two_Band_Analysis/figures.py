from analysis import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.special import xlogy

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#afbdc4",
        "text.color": "#183345",
        "axes.labelcolor": "#183345",
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.grid": True,
        "grid.color": "#e3ebee",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    }
)
teal = "#007974"
orange = "#be5226"
gray = "#8194a2"
ink = "#183345"


def label(k):
    return {
        "sim_copy": "Simulation   /   Lensed FRED pair",
        "sim_different": "Simulation   /   Broader second pulse",
    }.get(k, "GRB " + k)


def plot(k, run, folder, pdf):
    if k.startswith("sim") and run.name.startswith("wide"):
        run = ROOT / ("fine" if run.name == "widefine" else "base")
    info = json.loads((run / (k + ".json")).read_text())
    z = np.load(run / (k + ".npz"))
    obs = np.load(
        ROOT / ("wide_data" if run.name.startswith("wide") else "data") / (k + ".npz")
    )
    fig, axes = plt.subplots(
        4, 2, figsize=(11.5, 8.65), height_ratios=[1, 0.38, 1, 0.38]
    )
    fig.subplots_adjust(
        hspace=0.44, wspace=0.17, left=0.08, right=0.98, top=0.844, bottom=0.11
    )
    fig.text(0.08, 0.951, label(k), weight="bold", fontsize=17)
    fig.text(
        0.08,
        0.91,
        rf'$\ln B_{{L/U}}$ = {info["lnB"]:+.2f}      |      Shared fit    $\Delta t$ = {info["delay"]:.3f} s,    $r$ = {info["r"]:.3f}      |      {info["dt"]*1000:g} ms data bins',
        fontsize=11,
    )
    for i in range(2):
        Y = obs["on" + str(i)]
        t = Y[:, 0]
        e = Y[:, 1]
        for j in range(2):
            ax = axes[j * 2, i]
            ar = axes[j * 2 + 1, i]
            b = z["back"][j, i] * e
            y = Y[:, 2 + j]
            s = z["fits"][:, j, i] * e
            ax.step(
                t,
                y - b,
                where="mid",
                lw=0.77,
                color=gray,
                label="Observed minus fitted background",
            )
            ax.plot(t, s[1], lw=1.65, color=orange, label="Independent splines")
            ax.plot(t, s[0], lw=1.6, color=teal, label="Shared spline")
            ax.axhline(0, lw=0.6, color=ink)
            mu = s[0] + b
            dr = np.sign(y - mu) * np.sqrt(
                np.maximum(0, 2 * (xlogy(y, y / mu) - y + mu))
            )
            ar.axhspan(-2, 2, color=teal, alpha=0.08)
            ar.axhline(0, color=ink, lw=0.5)
            ar.plot(t, dr, color=teal, lw=0.78)
            ar.set_ylim(-max(4, abs(dr).max() * 1.05), max(4, abs(dr).max() * 1.05))
            if i == 0:
                ax.set_ylabel("Net counts / bin")
                ar.set_ylabel("Residual")
            if j == 1:
                ar.set_xlabel(
                    "Time from trigger (s)"
                    if not k.startswith("sim")
                    else "Simulation time (s)"
                )
            ax.set_title(
                ("Soft   C1 + C2" if j == 0 else "Hard   C3 + C4")
                + f"      /      Episode {i+1}",
                loc="left",
            )
            ax.set_xticklabels([])
            for a in [ax, ar]:
                a.set_xlim(t[0] - 0.5 * info["dt"], t[-1] + 0.5 * info["dt"])
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0.07, 0.037),
        frameon=False,
    )
    fig.text(
        0.08,
        0.021,
        "Curves show conditional posterior modes. Residuals use the shared model and Poisson deviance. Shading marks ±2 as a visual guide.",
        fontsize=8.6,
    )
    pdf.savefig(fig)
    fig.savefig(folder / (k + ".png"), dpi=145)
    plt.close(fig)


def summary(cases, rows, folder, pdf):
    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.subplots_adjust(left=0.245, right=0.96, top=0.805, bottom=0.15)
    fig.text(
        0.055, 0.929, "Two-band GRB light-curve comparison", fontsize=17, weight="bold"
    )
    fig.text(
        0.055,
        0.867,
        "Negative favours independent profiles. Positive favours a shared profile. Values condition on the fitted backgrounds.",
        fontsize=10,
    )
    vals = [row["lnB"] for row in rows]
    ax.barh(
        np.arange(len(cases)),
        vals,
        color=[teal if x > 0 else orange for x in vals],
        height=0.59,
    )
    ax.set_yticks(
        np.arange(len(cases)),
        ["Simulated copy", "Simulated mismatch"] + ["GRB " + k for k in cases[2:]],
    )
    ax.invert_yaxis()
    ax.axvline(0, c=ink, lw=1)
    ax.axhline(1.5, color=gray, lw=0.7)
    for j, x in enumerate(vals):
        ax.text(
            x + np.sign(x) * 2,
            j,
            f"{x:+.1f}",
            va="center",
            ha="left" if x > 0 else "right",
            fontsize=10,
            weight="bold",
        )
    ax.set_xlim(min(vals) - 26, max(vals) + 20)
    ax.set_xlabel("Natural logarithm of the light-curve Bayes factor, ln B(L/U)")
    pdf.savefig(fig)
    fig.savefig(folder / "summary.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    run = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "base")
    folder = ROOT / ("plots_" + run.name)
    folder.mkdir(exist_ok=True)
    cases = (
        ["sim_copy", "sim_different"]
        + sorted(p.stem for p in run.glob("0*.json"))
        + sorted(p.stem for p in run.glob("[12]*.json"))
    )
    rows = [
        json.loads(
            (
                (
                    ROOT / ("fine" if run.name == "widefine" else "base")
                    if k.startswith("sim") and run.name.startswith("wide")
                    else run
                )
                / (k + ".json")
            ).read_text()
        )
        for k in cases
    ]
    with open(folder / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with PdfPages(folder / "GRB_Fits.pdf") as pdf:
        summary(cases, rows, folder, pdf)
        for k in cases:
            plot(k, run, folder, pdf)
