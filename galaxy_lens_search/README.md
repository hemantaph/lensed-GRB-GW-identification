# Galaxy Lens & Host Galaxy Association Search (Pilot Study)

This directory contains the `lenscat`-based strong gravitational lens search and Bayesian lens/host-galaxy association framework for the top 3 short-GRB lensed pair candidates from `short_grb_node_analysis/`:

1. **GRB090819607 / GRB090924625** ($\Delta t = 36.02\text{ d}$, $B_{\rm sky} = 50.65$, $\mathcal{O}_{U}^{L} = 6.97 \times 10^{-4}$)
2. **GRB231012231 / GRB231024556** ($\Delta t = 12.33\text{ d}$, $B_{\rm sky} = 0.91$, $\mathcal{O}_{U}^{L} = 3.50 \times 10^{-4}$)
3. **GRB150901924 / GRB150923297** ($\Delta t = 21.37\text{ d}$, $B_{\rm sky} = 3.31$, $\mathcal{O}_{U}^{L} = 1.10 \times 10^{-4}$)

## Contents

- `lens_association_lib.py` — Core library: Fermi-GBM HEALPix sky-map loading, 90% overlap & joint sky posterior, `lenscat` crossmatching, `ler` conditional KDE priors (`60_600sigma`, $n_{\rm det}=2$ lensed + powerlaw unlensed), and per-lens, catalog-marginalized, and host-galaxy Bayes factors.
- `run_pilot_search.py` — Executes the pilot search and writes all CSV/JSON tables.
- `plot_pilot_results.py` — Generates diagnostic plots (`fig1`–`fig3`, PNG & PDF).
- `pilot_pair_summary.csv` / `pilot_pair_summary.json` — Pair-level lens counts, top candidates, and catalog-marginalized Bayes factors.
- `lenses_overlap90_<pair>.csv` & `lenses_joint90_<pair>.csv` — Complete ranked `lenscat` tables for each pair.
- `followup_sensitivity_grid.csv` — Conditional `ler` Bayes factors for $z_l$, $\sigma$, $\theta_E$, and host $z_s$ across parameter grids.

## Bayesian Association Formalism

### 1. Per-Lens Association Bayes Factor (Point-Source Counterpart Ranking)
For a cataloged lens $k$ with sky position $\Omega_k$, redshift $z_{l,k}$, and (if measured) velocity dispersion $\sigma_k$, the incremental association Bayes factor (avoiding double-counting $B_{\rm sky}$) is:
$$B_{\rm assoc}^{\rm lens}(k) = B_{\rm sky \mid L}(\Omega_k) \times B_{z_l}(z_{l,k} \mid \Delta t_{\rm obs}) \times B_{\sigma}(\sigma_k \mid \Delta t_{\rm obs})$$
where:
- **Sky factor**: $B_{\rm sky \mid L}(\Omega_k) = \frac{p(\Omega_k \mid d_1)\,p(\Omega_k \mid d_2)}{B_{\rm sky}} = 4\pi\,p_{\rm joint}(\Omega_k \mid d_1, d_2, H_L)$, normalized such that $\frac{1}{4\pi}\int B_{\rm sky\mid L}(\Omega)\,d\Omega = 1$.
- **Lens-redshift factor**: $B_{z_l}(z_l \mid \Delta t_{\rm obs}) = \frac{p_{\rm ler}(z_l \mid \Delta t_{\rm obs}, H_L)}{p_{\rm lenscat}(z_l)}$ (set to $1$ if $z_l$ is unmeasured; $0$ for unphysical $z_l < 0.02$).
- **Velocity-dispersion / size factor**: $B_{\sigma}^{\rm field}(\sigma \mid \Delta t_{\rm obs}) = \frac{p_{\rm ler}(\sigma \mid \Delta t_{\rm obs}, H_L)}{p_{\rm bg}^{\rm field}(\sigma)}$ against the `ler` field early-type galaxy VDF ($\alpha=0.94, \beta=1.85, \sigma_*=113.78\text{ km s}^{-1}$), or $B_{\sigma}^{\rm cat}(\sigma \mid \Delta t_{\rm obs}) = \frac{p_{\rm ler}(\sigma \mid \Delta t_{\rm obs}, H_L)}{p_{\rm ler}(\sigma \mid H_L)}$ against an unrelated strong lens (set to $1$ for `lenscat` entries without $\sigma$).

### 2. Catalog-Marginalized Incremental Lens Bayes Factor
Accounting for all $N_{\rm cat}$ galaxy lenses in `lenscat` and catalog completeness $f_{\rm cat} \in [0, 1]$ (typically $f_{\rm cat} \sim 10^{-3}\text{--}10^{-2}$ for `lenscat` over the full sky):
$$\mathcal{B}_{\rm lens}^{\rm cat}(f_{\rm cat}) = (1 - f_{\rm cat}) + f_{\rm cat}\,\overline{B}_{\rm assoc}, \qquad \overline{B}_{\rm assoc} = \frac{1}{N_{\rm cat}} \sum_{k=1}^{N_{\rm cat}} B_{\rm assoc}^{\rm lens}(k).$$
This multiplies $\mathcal{O}_{U}^{L}(\text{time, sky, light curve})$ without double-counting $B_{\rm sky}$.

### 3. Host-Galaxy Association Bayes Factor
For a candidate host galaxy at $(\Omega_h, z_h)$:
$$B_{\rm assoc}^{\rm host}(\Omega_h, z_h \mid \Delta t_{\rm obs}) = B_{\rm sky \mid L}(\Omega_h) \times \frac{p_{\rm ler}(z_s = z_h \mid \Delta t_{\rm obs}, H_L)}{p_{\rm ler}(z_s = z_h \mid H_U)}.$$
Because lensed detectable short GRBs have higher source redshifts (median $z_s \approx 1.7$) than unlensed detectable short GRBs (median $z_s \approx 0.64$), a high-$z$ host ($z_h \gtrsim 1.5$) strongly favors $H_L$ ($B_{z_s}^{\rm host} \sim 5\text{--}13$), while a low-$z$ host ($z_h \lesssim 0.4$) disfavors $H_L$ ($B_{z_s}^{\rm host} \lesssim 0.2$).

## Reproducing

```bash
PYTHONPATH="" /Users/phurailatpamhemantakumar/anaconda3/envs/ler/bin/python galaxy_lens_search/run_pilot_search.py
PYTHONPATH="" /Users/phurailatpamhemantakumar/anaconda3/envs/ler/bin/python galaxy_lens_search/plot_pilot_results.py
```
