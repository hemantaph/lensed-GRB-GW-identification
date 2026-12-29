"""Show how maximizing node counts and alignment differs from averaging them."""

from population import *


def compare(k):
    t, y, L, U, info = grids(k)
    data, z, _ = load_case(k, ROOT / "widefine")
    wy = logweights(y) - np.log(y[-1] - y[0])
    wt = logweights(t) - np.log(t[-1] - t[0])
    ld = logsumexp(L + wy[:, None], axis=0)
    # Maximize over a pair of node counts only AFTER integrating the common log ratio.
    s, h = z["znL"]
    fixed = logsumexp(s[:, None] + h[None, :] + wy[None, None, :, None], axis=2)
    pos = np.unravel_index(fixed.argmax(), fixed.shape)
    independent = z["zn1"].max(axis=1).sum() + z["zn2"].max(axis=1).sum(axis=0)
    prof = fixed[pos] - independent.max()
    nn = [6, 8, 12, 16, 24, 32, 48, 96]
    marginal = logsumexp(ld + wt) - logsumexp(U + wt)
    assert abs(marginal - info["lnB"]) < 1e-7
    wU = np.exp(U + wt - logsumexp(U + wt))
    assert abs(logsumexp(ld - U + np.log(wU)) - marginal) < 1e-7
    np.savetxt(
        ROOT / "plots_widefine" / ("conditional_" + k + ".csv"),
        np.c_[t, ld, U, ld - U, wU],
        delimiter=",",
        header="offset_anchor_s,lnL_avg,lnU_avg,lnB_fixed_anchor,posterior_mass_U",
        comments="",
    )
    return [
        k,
        marginal,
        prof,
        t[pos[-1]],
        nn[pos[0]],
        nn[pos[1]],
        t[independent.argmax()],
        wU[0] + wU[-1],
    ]


if __name__ == "__main__":
    out = ROOT / "plots_widefine"
    cases = [row["event"] for row in csv.DictReader(open(out / "results.csv"))]
    with open(out / "profile.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "lnB_marginal",
                "profile_log_score",
                "profile_L_delay",
                "profile_L_n_soft",
                "profile_L_n_hard",
                "profile_U_anchor",
                "U_edge_mass",
            ]
        )
        for k in cases:
            w.writerow(compare(k))
