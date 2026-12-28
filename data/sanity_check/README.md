# Millilensing Sanity Checks: $\chi^2$ Light-Curve & Hardness-Ratio Reproductions

This directory reproduces the **$\chi^2$ light-curve similarity test** and **hardness-ratio comparison** for the six *Fermi*/GBM within-trigger millilensing candidates (`GRB081122A`, `GRB081126A`, `GRB090717A`, `GRB110517B`, `GRB200716C`, `GRB210812A`) from:

1. **Mukherjee & Nemiroff (2024, MNRAS 527, L132; online Oct 2023)** — GRB 090717A & GRB 200716C (`../reference_paper/Mukherjee_et_al_2023a.pdf`)
2. **Mukherjee & Nemiroff (2024, MNRAS 529, L83; online Dec 2023)** — GRB 081122A, GRB 081126A, GRB 110517B, GRB 210812A (`../reference_paper/Mukherjee_et_al_2023b.pdf`)
3. **Zhao et al. (2025, ApJ 992, 78)** — All six *Fermi*/GBM candidates (`../reference_paper/Zhao_et_al_2025.pdf`)

---

## Directory Contents

| File | Purpose |
|---|---|
| `grb_lensing_tests.py` | Shared, paper-agnostic helper module (TTE loading/download, CTIME & keV band selection, weighted polynomial background fitting, Eq. (1) $\chi^2$, microsecond alignment, FWHM & threshold windows, ratio error propagation). |
| `mukherjee_chi2.ipynb` | Reproduces the Mukherjee & Nemiroff (2023/2024) light-curve $\chi^2$ similarity test (both direct evaluation at published parameters and full from-scratch alignment + FWHM pipeline). |
| `mukherjee_hardness.ipynb` | Reproduces the Mukherjee & Nemiroff (2023/2024) per-channel hardness similarity test ($r_c$ vs $r_{\rm all}$ across GBM CTIME channels). |
| `zhao_chi2.ipynb` | Reproduces the Zhao et al. (2025, Sec. 4.1.3 & Fig. 2) light-curve $\chi^2$ test using the brightest NaI detector and Table 1 pulse windows. |
| `zhao_hardness.ipynb` | Reproduces the Zhao et al. (2025, Sec. 4.2.4, Table 1 & Fig. 7) photon-count hardness ratio ($\mathrm{HR}_{\rm count}$) and 3-band raw count ratios ($P_2/P_1$). |
| `combined_sanity_check.ipynb` | **Recommended unified ("best of both") pipeline:** sums all bright NaI detectors, uses a fixed pre-specified binning rule (`0.256 s` long / `0.008 s` short, no per-burst tuning), aligns $(t_{\rm offset}, r_{\rm echo})$ to $10\,\mu\mathrm{s}$, evaluates $\chi^2$ on **both** the FWHM core and full aligned episode ($\mathrm{dof}=N-2$), and runs **both** CTIME $r_c$ and background-subtracted $\mathrm{HR}_{\rm count}$ / 3-band net ratios on the same aligned windows. |

---

## Data Storage & How to Run

* **Data directory**: Raw *Fermi*/GBM TTE and CTIME files are read from
  `/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data/multi_peak_grbs/`
  (override with the environment variable `MULTI_PEAK_DATA_DIR`). Missing TTE files are downloaded automatically from NASA HEASARC into the corresponding `bn*/` folder.
* **Outputs**: Each notebook writes CSV comparison tables and PNG figures into
  `<DATA_DIR>/sanity_check/mukherjee/` and `<DATA_DIR>/sanity_check/zhao/`.
* **Kernel**: Select the `ler` Jupyter kernel and run each notebook top to bottom.

---

## Key Methodological Details (Why Earlier Attempts Failed to Reproduce)

Inspecting the published papers, figures, and numbers revealed several critical details that are easy to miss if only the text is skimmed:

### 1. Mukherjee & Nemiroff (2023/2024)
* **$\chi^2$ formula (Eq. 1)**: Uses background-subtracted net counts $P_i = G_i - B_i$ and background counts $B_i$:
  $$\chi^2 = \sum_t \frac{(r_{\rm echo} P_1 - P_2)^2}{r_{\rm echo}^2 P_1 + P_2 + B_1 + B_2}, \qquad \mathrm{dof} = N_{\rm bins} - 1, \qquad \sigma = \Phi^{-1}(1 - p/2).$$
  Note that $\mathrm{dof} = N_{\rm bins} - 1$ (confirmed by GRB 210812A, which has only $N_{\rm bins} = 2$ core bins and $\sigma = 0.89$).
* **Outermost FWHM (Jia & Qin 2005)**: For multi-peaked pulses (`GRB081122A`, `GRB090717A`, `GRB110517B`), the FWHM window spans from the *first* bin $\ge \max/2$ to the *last* bin $\ge \max/2$ inside Pulse 1 rather than stopping at an internal dip between sub-peaks.
* **GRB 081126A Table 2 typo**: Table 2 of `slad202` prints $t_{\rm lp1} = -2.048\,$s (identical to $t_{\rm hp1}$ in the same row), which yields only $2.22\sigma$. Figure 2 of the same paper plots `ST`–`ET` at $[0.0,\, 4.096]\,$s — the actual FWHM of Pulse 1 — which yields **$3.16\sigma$** (published: **$3.08\sigma$**).
* **GRB 090717A cubic background**: Fitting the 3rd-degree polynomial over the full pre- and post-burst TTE baseline `[(-28, -3), (70, 250)]` s reproduces the arch-shaped $r_c$ profile of Fig. 4 and gives **$1.87\sigma$** (published: **$1.76\sigma$**).

### 2. Zhao et al. (2025)
* **Single brightest NaI detector**: Although Section 2 describes using all triggered NaI + brightest BGO detectors for the *3ML spectral fits*, the count-based temporal and hardness diagnostics (Fig. 2, Sec. 4.1.3 $\chi^2$, Table 1 $\mathrm{HR}_{\rm count}$, and Fig. 7 raw 3-band ratios) use the **single brightest NaI detector** (`n0` for 081122A/081126A/200716C, `n9` for 090717A, `n8` for 110517B, `na` for 210812A). This is confirmed simultaneously by:
  1. Exact match to Fig. 2 background (~1000–1200 counts/s) and peak count rates for all 6 GRBs.
  2. Exact match (to 2 decimal places) to Fig. 7's 3-band raw count ratios $P_2/P_1$ for `GRB081122A`, `GRB090717A`, and `GRB110517B` (and within 0.01–0.04 for `GRB200716C` and `GRB210812A`).
  3. Close match to all 12 $\mathrm{HR}_{\rm count}$ values in Table 1.
* **Fixed Table 1 windows & $\mathrm{dof} = N_{\rm bins} - 1$**: All four non-saturated published $p$-values in Sec. 4.1.3 match `chi2.sf(chi2, N - 1)` to 4 decimal places where $N = \lfloor (t_{\rm end} - t_{\rm start}) / \Delta t \rfloor$ (`N = 70, 93, 218, 35` $\Rightarrow$ `dof = 69, 92, 217, 34`). Pulse 1 and Pulse 2 are compared directly on the Table 1 windows with $r_{\rm echo}$ optimized (no sub-bin time-offset shift).

---

## Summary of Reproduced vs Published Results

### Mukherjee & Nemiroff (2023/2024)

| GRB | LC $\sigma$ (at pub params) | LC $\sigma$ (from-scratch pipeline) | LC $\sigma$ (Published) | HR $\sigma$ (Repro) | HR $\sigma$ (Published) |
|---|---:|---:|---:|---:|---:|
| `GRB081122A` | 4.84 | 4.82 | **4.81** | 2.69 | **1.76** |
| `GRB081126A` | 3.16 | 2.90 | **3.08** | 0.45 | **0.23** |
| `GRB090717A` | 6.45 | 5.47 | **5.84** | 1.87 | **1.76** |
| `GRB110517B` | 8.53 | 8.40 | **8.45** | 0.02 | **0.09** |
| `GRB200716C` | 10.37 | 9.02 | **9.35** | 0.56 | **consistent** |
| `GRB210812A` | 0.73 | 0.78 | **0.89** | 1.30 | **0.45** |

### Zhao et al. (2025)

| GRB | Det | $\chi^2$ (Repro) | $\chi^2$ (Pub) | $p$ (Repro) | $p$ (Pub) | $\mathrm{HR}_1$ (Repro / Pub) | $\mathrm{HR}_2$ (Repro / Pub) |
|---|---|---:|---:|---:|---:|---|---|
| `GRB081122A` | `n0` | 115.53 | **118.39** | 0.0004 | **0.0002** | $1.26\pm0.10$ / **$1.23\pm0.09$** | $0.92\pm0.14$ / **$0.90\pm0.13$** |
| `GRB081126A` | `n0` | 122.90 | **121.98** | 0.0174 | **0.0199** | $1.49\pm0.21$ / **$1.27\pm0.13$** | $1.27\pm0.20$ / **$1.19\pm0.16$** |
| `GRB090717A` | `n9` | 253.57 | **265.66** | 0.0448 | **0.0135** | $0.75\pm0.04$ / **$0.76\pm0.04$** | $0.85\pm0.07$ / **$0.86\pm0.06$** |
| `GRB110517B` | `n8` | 284.71 | **283.32** | $<10^{-5}$ | **0.00001** | $0.86\pm0.06$ / **$0.93\pm0.07$** | $0.86\pm0.06$ / **$0.88\pm0.07$** |
| `GRB200716C` | `n0` | 297.14 | **292.83** | $<10^{-5}$ | **0.00001** | $1.63\pm0.11$ / **$1.62\pm0.11$** | $1.37\pm0.13$ / **$1.38\pm0.12$** |
| `GRB210812A` | `na` | 30.15 | **31.66** | 0.6571 | **0.5828** | $1.59\pm0.26$ / **$1.41\pm0.20$** | $0.64\pm0.21$ / **$0.67\pm0.19$** |
