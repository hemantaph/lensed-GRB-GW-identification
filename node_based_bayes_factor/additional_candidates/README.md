# Additional Millilensing & Multi-Episode GRB Candidates

Companion to `../six_candidates/` using the identical physical node-spline model (`common.py`,
sharing `short_grb_node_analysis/short_grb_lib.py` and `six_candidates/{fitting,odds,sky}.py`).

## Included Systems

1. **GRB 950830 (`CGRO/BATSE` trigger `3770`)** — Paynter et al. (2021); Mukherjee & Nemiroff (2024a).
   Single-trigger subsecond (~0.40 s) millilensing candidate analyzed from BATSE TTE photon arrivals
   (LADs 5, 6, 7) + bracketed BFITS background using the automatic `select_window` (`[-0.080, +0.208] s`,
   width `288 ms`), normalized to exact *Fermi*/GBM NaI-equivalent collecting area (`2025 / 126 = 16.07x`)
   so rates sit in the calibrated GBM prior regime (`sigma_x = 24`). Verified with 20 paired copy vs real
   short-GRB donor FAR controls (`GRB950830_false_alarms.csv`, `0/20` false alarms in both integrated
   and multiband fits under NaI-eq, vs `10–25%` false-positive rate above 0 under unscaled LAD `1x`).
2. **GRB 201104A (`Fermi/GBM` `bn201104001`)** — Wang et al. (2022, `arXiv:2205.02982`).
   Single-trigger "repetitive" burst with three episodes (`a`, `b`, `c`; official BCAT NaI detectors
   `n3, n4, n6, n7, n8`) and episode-level GDT-Fermi DoL sky maps.
3. **GRB 220627A (`Fermi/GBM` `bn220627890` & `bn220627901`)** — Huang et al. (2022, `arXiv:2208.14333`);
   de Wet et al. (2023); Levan et al. (2025, `arXiv:2503.19977` Table 1). Double-trigger ~956 s
   lensing candidate (classified as ultra-long GRB via *Fermi*-LAT), analyzed with official BCAT NaI
   TTE data and GBM HEALPix sky maps (`B_sky = 65.45`).
4. **GRB 250702D / 250702B / 250702E (`Fermi/GBM` `bn250702548 / 581 / 682`)** — GCN 40931;
   Neights et al. (2025). Repeating transient across three triggers (~2.8–11.5 ks); all three
   chronological pairs (`D→B`, `B→E`, `D→E`) analyzed with TTE on-source counts, tight locally
   bracketed CTIME backgrounds, and official GBM HEALPix sky maps.

## Summary Results (Additional Candidates)

| Event | Type | $\Delta t$ (s) | $r$ | $\mathcal B_\Omega$ | $\ln \mathcal B_{\rm morph}$ | $\ln \mathcal B_{\rm col}$ | $\ln \mathcal B_{\rm LC,joint}$ | $\ln \mathcal B_{\rm LC,3band}$ | $\mathcal O^{\rm L}_{\rm U,joint}$ (ref) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GRB950830` | single-trigger | 0.400 | 0.701 | — | -2.58 | +1.74 | -0.84 | +10.38 | — |
| `GRB201104A_ab` | single-trigger | 2.772 | 0.603 | 125.51 | -85.99 | +1.60 | -84.39 | -76.77 | 3.96e-35 |
| `GRB201104A_bc` | single-trigger | 3.136 | 0.603 | 59.14 | -13.65 | +3.12 | -10.53 | -6.99 | 0.001656 |
| `GRB201104A_ac` | single-trigger | 6.194 | 0.331 | 228.09 | -64.13 | +2.72 | -61.41 | -63.17 | 1.94e-26 |
| `GRB220627A` | double-trigger | 895.825 | 0.354 | 65.45 | -618.52 | -20.25 | -638.77 | -746.78 | 8.43e-277 |
| `GRB250702D_B` | repeated-trigger | 2890.116 | 3.540 | 28.49 | -235.44 | -11.30 | -246.74 | -253.45 | 2.63e-109 |
| `GRB250702B_E` | repeated-trigger | 8696.634 | 0.561 | 111.30 | -587.96 | -18.11 | -606.07 | -762.37 | 7.03e-264 |
| `GRB250702D_E` | repeated-trigger | 11643.518 | 2.812 | 29.59 | -179.39 | -0.82 | -180.21 | -247.77 | 1.21e-80 |

> **Caveats:** Reference $\mathcal O^{\rm L}_{\rm U}$ uses the 1-year LeR galaxy-scale short-GRB
> population model against independent bursts ($H_U$), matching `../six_candidates/` and
> `data/multi_peak_grbs/grb_multi_peak_posterior_odds.ipynb`. For single-trigger episodes and
> repeated triggers from one transient, the physical alternative is intrinsic recurrence ($H_R$);
> light-curve Bayes factors ($\ln\mathcal B_{\rm morph}, \ln\mathcal B_{\rm col}, \ln\mathcal B_{\rm LC}$)
> are the primary diagnostic. BATSE 3770 has no comparable HEALPix sky map.

## Aligned Light Curves & Controls

![GRB950830](results/light_curves/GRB950830.png)
![GRB950830_controls](results/light_curves/GRB950830_controls.png)
![GRB201104A_ab](results/light_curves/GRB201104A_ab.png)
![GRB201104A_bc](results/light_curves/GRB201104A_bc.png)
![GRB201104A_ac](results/light_curves/GRB201104A_ac.png)
![GRB220627A](results/light_curves/GRB220627A.png)
![GRB250702D_B](results/light_curves/GRB250702D_B.png)
![GRB250702B_E](results/light_curves/GRB250702B_E.png)
![GRB250702D_E](results/light_curves/GRB250702D_E.png)
