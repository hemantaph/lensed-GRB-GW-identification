# Galaxy-Cluster Lensing Priors and Recomputed $\mathcal{B}^{\mathrm{L}}_{\mathrm{U}}$ for Single-Trigger Short GRBs

This directory compiles galaxy-cluster and galaxy-group strong-lensing time-delay ($\Delta t$) and relative magnification ($r = |\mu_2/\mu_1|$) distributions from recent astrophysical lensing literature and public multi-scale halo mock catalogs, and recomputes the lensing Bayes factor $\mathcal{B}^{\mathrm{L}}_{\mathrm{U,\Omega,\Delta t,LC}}$ and implied posterior odds $\mathcal{O}^{\mathrm{L}}_{\mathrm{U,\Omega,\Delta t,LC}}$ for all **61 single-trigger (distinct-trigger) Fermi/GBM short-GRB pairs** analyzed in [`short_grb_node_analysis/`](../short_grb_node_analysis/).

---

## 1. Literature Survey of Cluster Time-Delay and Magnification-Ratio Distributions

Papers retrieved via arXiv (`literature-search-arxiv`) and stored in `papers/`:

1. **Shan, Wang, Mao, Yang & Zumalacárregui (2026)**, *"Gravitational lensing of gravitational waves by galaxy clusters"*, [`arXiv:2609.16891`](https://arxiv.org/abs/2609.16891) (`papers/2609.16891_Shan2026.pdf`)
   - Composite cluster population ($10^{14}\text{--}10^{15.2}\,M_\odot$) with eNFW dark-matter halo + Hernquist BCG + intracluster light + subhalos + satellite galaxies.
   - **Full unbiased cluster sample:** median $\Delta t \simeq 76\,\mathrm{d}$ (peak $\sim 110\,\mathrm{d}$); broadened magnification-ratio distribution relative to galaxies due to member-galaxy perturbations.
   - **Flux/SNR-selected (detected) cluster pairs:** median $\Delta t \simeq 15.4\,\mathrm{d}$ (vs. $0.24\,\mathrm{d}$ for galaxies in their setup), with $9.1\%$ having $\Delta t > 1\,\mathrm{yr}$ and $3.3\%$ having $\Delta t > 1000\,\mathrm{d}$, extending down to $\sim 0.01\,\mathrm{d}$ via fold caustics and cluster substructure. Detected relative magnifications closely resemble galaxy-scale lenses. Pure clusters contribute $\sim 10\text{--}20\%$ of the total strong-lensing rate.

2. **Li, Liao, Sun, Yang, Ding, Biesiada & Liu (2026)**, *ApJS* 284, 56, *"Mock Catalogs of Strongly Lensed Gravitational Waves via A Halo Model Approach with Ground-based Detectors"*, [`arXiv:2603.09289`](https://arxiv.org/abs/2603.09289) (`papers/2603.09289_Li2026.pdf`)
   - Public `GW-LMC` (`SL-Hammocks`) composite halo mock catalogs downloaded into `gw_lmc_data/` (`AnySNR1__BBH_ETCE_Any_Detected_SNR1_*`), covering galaxies ($83.5\%$), groups ($15\%$), and clusters ($1.5\%$, $>10''$) with subhalos and external shear.
   - Filtering `AnySNR1` to $M_{\mathrm{halo}} \ge 10^{13}\,M_\odot$ (2,541 pairs, $\mathrm{ESS}=454.1$) and $M_{\mathrm{halo}} \ge 10^{14}\,M_\odot$ (305 pairs, $\mathrm{ESS}=62.2$) and weighting each pair by exact $z$-marginalized Fermi/GBM two-image short-GRB detectability $P_{\mathrm{det},2}(\mu_{\min})$ (Pracchia & Salafia 2026 power-law QUSJ model via `data/grb_pdet.py` and `data/grb_redshift.py`) yields direct nonparametric 2D $(\ln\Delta t, \ln r)$ KDEs.

3. **Vujeva, Ezquiaga, Lo & Chan (2025)**, *PRD* 112, 063044, *"Effects of Galaxy Cluster Structure on Lensed Gravitational Waves"*, [`arXiv:2501.02096`](https://arxiv.org/abs/2501.02096) (`papers/2501.02096_Vujeva2025.pdf`)
   - Realistic HST+MUSE `LENSTOOL` reconstructions of massive clusters (Abell 2390, Abell 370, El Gordo; $M \sim 10^{15}\,M_\odot$, $\sigma_v \approx 1880\text{--}1980\,\mathrm{km\,s^{-1}}$).
   - Substructure shortens delays relative to single-SIS models (detected pairs span $\sim 10^{-2}\text{--}10\,\mathrm{yr}$, peaking at $\sim 0.3\text{--}3\,\mathrm{yr}$, modeled with median $180\,\mathrm{d}$) and broadens relative magnifications ($\mu_r \in [1, 5]$, concentrated in $[1, 2.5]$), while lowering realistic cluster detection rates by $\sim 10\times$ relative to single-SIS.

4. **Chen, Xie, Lu et al. (2024)**, *ApJ* 977, 64, *"Detection Rate of Galaxy Cluster Lensed Stellar Binary Black Hole Mergers..."*, [`arXiv:2410.20701`](https://arxiv.org/abs/2410.20701) (`papers/2410.20701_Chen2024.pdf`)
   - CosmoDC2 halo lensing optical depths: combined groups + clusters ($10^{13}\text{--}10^{15}\,M_\odot$) reach an optical depth comparable to galaxies ($\sim 0.8\times$), with groups ($10^{13}\text{--}10^{14}\,M_\odot$) outnumbering pure clusters ($10^{14}\text{--}10^{15}\,M_\odot$) by $1.5\text{--}4\times$.

5. **Smith, Robertson et al. (2023)**, *MNRAS* 520, 702, [`arXiv:2204.12977`](https://arxiv.org/abs/2204.12977) (`papers/2204.12977_Smith2023.pdf`)
   - Calibrates cluster lensing scaling laws ($\Delta t \propto \mu_p^{-1}$ near pseudo-caustics, $\Delta t \propto \mu_p^{-3}$ near fold caustics) to 79 observed clusters (median $\theta_{\mathrm{E}} = 10''$, $\kappa_{\mathrm{E}} = 0.8$, $\eta_{\mathrm{E}} = 0.5$ at $z_l = 0.375, z_s = 1.6$).

6. **Additional methodological references downloaded for context:**
   - Barsode, Maity & Ajith (2026), [`arXiv:2607.08466`](https://arxiv.org/abs/2607.08466) and *ApJ* 998, 294, [`arXiv:2510.23238`](https://arxiv.org/abs/2510.23238)
   - More & More (2022), *MNRAS* 515, 1044, [`arXiv:2111.03091`](https://arxiv.org/abs/2111.03091)

---

## 2. Summary of Lensing Population Models (`cluster_models_summary.csv`)

| Model | $\Delta t_{10\%}$ (d) | $\Delta t_{\mathrm{med}}$ (d) | $\Delta t_{90\%}$ (d) | $P(\Delta t \le 61.7\,\mathrm{d})$ | $P(\Delta t > 1\,\mathrm{yr})$ | $r_{\mathrm{med}}$ | $r_{90\%}$ | $\rho_{\ln\Delta t,\ln r}$ | Assumed $R_{\mathrm{L2}}^{\mathrm{cl}}/R_{\mathrm{L2}}^{\mathrm{gal}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Galaxy_LeR` ($\sigma\in[60,600]\,\mathrm{km\,s^{-1}}$) | 0.0015 | 0.75 | 45.0 | 91.9% | 0.0% | 0.95 | 1.74 | $-0.13$ | 1.00 |
| `Shan2026_Cluster_Det` | 0.74 | 15.4 | 321.9 | 72.1% | 9.1% | 0.87 | 2.10 | $-0.15$ | 0.20 |
| `Shan2026_Cluster_Full` | 4.83 | 76.0 | 1195.2 | 46.1% | 23.3% | 0.87 | 3.14 | $-0.10$ | 0.20 |
| `GWLMC_GrpClust_GRB` ($\ge 10^{13}\,M_\odot$) | 0.38 | 77.5 | 842.6 | 46.1% | 20.7% | 0.96 | 1.87 | $-0.15$ | 0.80 |
| `GWLMC_Cluster_GRB` ($\ge 10^{14}\,M_\odot$) | 0.26 | 172.9 | 3374.6 | 43.4% | 43.0% | 1.00 | 2.09 | $+0.08$ | 0.20 |
| `Vujeva2025_MassiveCl` ($\sim 10^{15}\,M_\odot$) | 26.33 | 180.0 | 1230.6 | 23.8% | 31.9% | 1.00 | 2.97 | $0.00$ | 0.10 |

---

## 3. Recomputation Methodology & Baseline Verification

1. **Exact Galaxy Baseline Verification:** Using the extended galaxy-scale `LeR` simulation (`n_lensed_param_detectable_powerlaw_60_600sigma.json`) and the 1-year observing baseline ($T = 365.25\,\mathrm{d}$, $\Pi_{\mathrm{U}}^{\mathrm{L}} = 2.071 \times 10^{-6}$) from `short_grb_node_analysis/audit_odds.py`, `recompute_cluster_blu.py` reproduces every pair in `short_grb_node_analysis/joint_odds_verified.csv` to machine precision:
   - $\max|\Delta \mathcal{B}_{\mathrm{U},\Delta t}^{\mathrm{L}}| / \mathcal{B}_{\mathrm{U},\Delta t}^{\mathrm{L}} = 2.65 \times 10^{-15}$
   - $\max|\Delta \mathcal{O}_{\mathrm{U}}^{\mathrm{L}}| / \mathcal{O}_{\mathrm{U}}^{\mathrm{L}} = 1.26 \times 10^{-14}$
2. **Time-Delay Bayes Factor ($\mathcal{B}_{\mathrm{U},\Delta t}^{\mathrm{L}}$):** Recomputed analytically for all 61 pairs under both:
   - the paper's **1-year normalization** ($T = 365.25\,\mathrm{d}$, `BLU_time_1yr`), and
   - a **10-year normalization** ($T = 3652.5\,\mathrm{d}$, `BLU_time_10yr`), appropriate for multi-year cluster time delays.
3. **Light-Curve Bayes Factor ($\mathcal{B}_{\mathrm{U,LC}}^{\mathrm{L}}$):** Reweighted from the verified joint node-model $\mathcal{B}_{\mathrm{U,LC}}^{\mathrm{L,gal}}$ via importance/Laplace prior-ratio reweighting of the conditional magnification-ratio prior $p_{\mathrm{L}}(\ln r \mid \Delta t)$ on $r \in [0.05, 5.0]$ around each pair's MAP ratio $r_{\mathrm{MAP}}$. Because cluster and galaxy $r$ distributions overlap strongly around $r \sim 0.3\text{--}2$, the light-curve reweighting factor is modest ($0.54\text{--}1.35\times$ across the top 5 pairs).
4. **Posterior Odds ($\mathcal{O}_{\mathrm{U}}^{\mathrm{L}}$):** Because $I_{\mathrm{L}}(T)/I_{\mathrm{U}}(T)$ cancels algebraically between $\Pi_{\mathrm{U}}^{\mathrm{L}}(T)$ and $\mathcal{B}_{\mathrm{U},\Delta t}^{\mathrm{L}}(T)$, the posterior odds
   $$\mathcal{O}^{\mathrm{L}}_{\mathrm{U}} = \frac{365.25\,R_{\mathrm{L2}}}{R_{\mathrm{U}}^2}\,f_{\mathrm{L}}(\Delta t)\,\mathcal{B}^{\mathrm{L}}_{\mathrm{U},\Omega}\,\mathcal{B}^{\mathrm{L}}_{\mathrm{U,LC}}$$
   are strictly independent of the normalization baseline $T$.

---

## 4. Key Findings Across All 61 Single-Trigger Short-GRB Pairs

- **Substantial boost to $\mathcal{B}^{\mathrm{L}}_{\mathrm{U}}$ for $\Delta t \in [10, 60]\,\mathrm{d}$:** Across the 61 screened pairs ($\Delta t = 2.9\text{--}59.7\,\mathrm{d}$), cluster and group+cluster delay densities $f_{\mathrm{L}}(\Delta t)$ exceed the galaxy-scale prior by a median factor of $1.23\text{--}2.53\times$. Under the 1-year baseline, the number of pairs with $\mathcal{B}^{\mathrm{L}}_{\mathrm{U},\Delta t} > 1$ increases from **11/61** (galaxy) to **27–60/61** (cluster models).
- **Top candidate (`GRB140511095 / GRB140619490`, $\Delta t = 39.40\,\mathrm{d}$, $r_{\mathrm{MAP}} = 0.583$, $\mathcal{B}_{\mathrm{sky}} = 5.76$):**

| Model | $f_{\mathrm{L}}/f_{\mathrm{L,gal}}$ | $\mathcal{B}_{\Delta t}$ (1 yr) | $\mathcal{B}_{\Delta t}$ (10 yr) | LC reweight | $\mathcal{B}^{\mathrm{L}}_{\mathrm{U,tot}}$ (1 yr) | $\mathcal{B}^{\mathrm{L}}_{\mathrm{U,tot}}$ (10 yr) | $\mathcal{O}^{\mathrm{L}}_{\mathrm{U}}$ | $P_{\mathrm{lens}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Galaxy_LeR` | 1.00 | 0.334 | 3.09 | 1.00 | $1.85 \times 10^5$ | $1.71 \times 10^6$ | 0.383 | 27.7% |
| `Shan2026_Cluster_Det` | 2.40 | 0.897 | 7.54 | 1.14 | $5.68 \times 10^5$ | $4.77 \times 10^6$ | 0.211 | 17.4% |
| `Shan2026_Cluster_Full` | 2.74 | 1.359 | 9.25 | 0.86 | $6.46 \times 10^5$ | $4.39 \times 10^6$ | 0.180 | 15.2% |
| `GWLMC_GrpClust_GRB` | 2.01 | 0.988 | 6.96 | 0.96 | $5.28 \times 10^5$ | $3.72 \times 10^6$ | 0.594 | 37.3% |
| `GWLMC_Cluster_GRB` | 1.32 | 0.751 | 5.38 | 0.90 | $3.75 \times 10^5$ | $2.69 \times 10^6$ | 0.091 | 8.3% |
| `Vujeva2025_MassiveCl` | 2.46 | 1.637 | 8.46 | 0.89 | $8.04 \times 10^5$ | $4.15 \times 10^6$ | 0.084 | 7.7% |

- **Physical interpretation of $\mathcal{B}^{\mathrm{L}}_{\mathrm{U}}$ vs. $\mathcal{O}^{\mathrm{L}}_{\mathrm{U}}$:**
  - Under every cluster model, the total Bayes factor $\mathcal{B}^{\mathrm{L}}_{\mathrm{U,\Omega,\Delta t,LC}}$ of `GRB140511095 / GRB140619490` increases by **$2.0\text{--}4.3\times$** (reaching $3.75\times 10^5$ to $8.04\times 10^5$ on the 1-yr baseline, and $2.69\times 10^6$ to $4.77\times 10^6$ on the 10-yr baseline).
  - For standalone pure-cluster models ($R_{\mathrm{L2}}^{\mathrm{cl}}/R_{\mathrm{L2}}^{\mathrm{gal}} \approx 0.1\text{--}0.2$), the lower intrinsic cluster lensing rate offsets the $2\text{--}4\times$ Bayes-factor gain, yielding standalone $\mathcal{O}^{\mathrm{L}}_{\mathrm{U}} \approx 0.08\text{--}0.21$ ($P_{\mathrm{lens}} \approx 7.7\text{--}17.4\%$).
  - However, because galaxy and cluster lensing are **mutually exclusive physical channels** of the composite lensing hypothesis ($\mathcal{O}^{\mathrm{L,tot}}_{\mathrm{U}} = \mathcal{O}^{\mathrm{L,gal}}_{\mathrm{U}} + \mathcal{O}^{\mathrm{L,cl}}_{\mathrm{U}}$), adding pure clusters (`Shan2026_Cluster_Det`) to the galaxy baseline raises `GRB140511095 / GRB140619490` from $\mathcal{O}^{\mathrm{L}}_{\mathrm{U}} = 0.383$ ($27.7\%$) to **$\mathcal{O}^{\mathrm{L,tot}}_{\mathrm{U}} = 0.594$ ($37.3\%$)**, and the standalone group+cluster channel (`GWLMC_GrpClust_GRB`, $M_{\mathrm{halo}} \ge 10^{13}\,M_\odot$, rate ratio $0.8$) reaches $\mathcal{O}^{\mathrm{L}}_{\mathrm{U}} = 0.594$ ($37.3\%$).
  - **No single-trigger pair exceeds $\mathcal{O}^{\mathrm{L}}_{\mathrm{U}} = 1$** under any individual galaxy or cluster model. All remaining 60 pairs stay below $\mathcal{O}^{\mathrm{L}}_{\mathrm{U}} \le 0.040$ ($P_{\mathrm{lens}} \le 3.8\%$).
- **Important selection caveat:** The 61 pairs were screened using the galaxy-scale 90th-percentile delay cut ($\Delta t \le 61.7\,\mathrm{d}$), which excludes **28–76%** of predicted cluster-lensed pairs (and 9–43% have $\Delta t > 1\,\mathrm{yr}$). A dedicated cluster-lensing search of Fermi/GBM should therefore extend the catalog time-delay screen to multi-year separations ($\Delta t \sim 1\text{--}10\,\mathrm{yr}$).

---

## 5. Directory Contents & Reproduction

- `recompute_cluster_blu.py` — End-to-end script constructing all 6 models, verifying the galaxy baseline, recomputing $\mathcal{B}^{\mathrm{L}}_{\mathrm{U}}$ and $\mathcal{O}^{\mathrm{L}}_{\mathrm{U}}$ for all 61 pairs, and plotting figures.
- `cluster_models_summary.csv` — Quantiles, tail fractions, correlations, and prior odds for all 6 models.
- `single_trigger_cluster_BLU_all61.csv` — Full recomputed table ($61 \times 6 = 366$ rows) with 1-yr and 10-yr $\mathcal{B}_{\Delta t}$, LC reweighting factors, total $\mathcal{B}^{\mathrm{L}}_{\mathrm{U}}$, $\mathcal{O}^{\mathrm{L}}_{\mathrm{U}}$, and $P_{\mathrm{lens}}$.
- `top5_cluster_vs_galaxy_comparison.csv` — Focused comparison for the top 5 single-trigger short-GRB pairs.
- `model_max_summary.csv` — Per-model maxima and summary counts across the 61 pairs.
- `fig_cluster_distributions.pdf` / `.png` — Time-delay and magnification-ratio distributions across all 6 models.
- `fig_cluster_blu_comparison.pdf` / `.png` — Top-5 pair comparison of $\mathcal{B}^{\mathrm{L}}_{\mathrm{U,\Omega,\Delta t,LC}}$ and $\mathcal{O}^{\mathrm{L}}_{\mathrm{U,\Omega,\Delta t,LC}}$.
- `papers/` — Downloaded arXiv PDFs of the 8 surveyed cluster-lensing papers.
- `gw_lmc_data/` — Public `GW-LMC` (`SL-Hammocks`, Li et al. 2026) mock catalog CSVs.

Re-run with:
```bash
/Users/phurailatpamhemantakumar/anaconda3/envs/ler/bin/python recompute_cluster_blu.py
```
