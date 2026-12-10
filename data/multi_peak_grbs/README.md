# Multi-peak and repeated-trigger GRB sample

This is a supplementary sample for within-trigger pulse comparisons and repeated
GBM triggers. It is separate from the paper's catalogue-wide search, which pairs
independently triggered short GRBs and computes sky/time posterior odds.

`catalogue.csv` has one row per trigger. It includes historically proposed
within-trigger lensing candidates and the three Fermi/GBM triggers associated
with GRB 250702B. These are targets for re-analysis, not confirmed lensed
events:

- The six Fermi/GBM candidates in Zhao et al. (2025,
  [arXiv:2508.21413](https://arxiv.org/abs/2508.21413)) were re-evaluated there;
  the authors report significant inconsistencies with lensing for each.
- Fermi/GBM Circular [40931](https://gcn.nasa.gov/circulars/40931) associates
  triggers 250702D, 250702B, and 250702E with one repeating transient over
  about 11.5 ks. It identifies 250702C as an unrelated burst and says the
  physical origin of the repeating transient is uncertain. Thus B/D/E are
  grouped under `system=GRB250702B`; they should not be treated as established
  lens images.

The GBM/BATSE products are stored outside the repository at
`/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data/multi_peak_grbs/`.
`files.csv` is the download manifest: `file` is relative to that directory,
`archive_url` is the source, and `bytes` and `sha256` identify the fetched file.
It includes GBM burst-catalogue (BCAT) files and time-tagged event (TTE) data;
the six benchmark triggers also have TRIGDAT files, and the July 2025 triggers
have CTIME spectra. BATSE TTE files are included for GRB 950830.

`sky_maps.csv` records the coverage of archived, trigger-level localization
maps. Official GBM HEALPix probability maps are included for GRB 200716C,
GRB 210812A, and the 250702B/D/E triggers. The archived GBM quicklook products
for the 2008-2011 events do not include HEALPix/locprob maps, and no comparable
HEALPix map was found for BATSE trigger 3770.

The six Fermi events in Zhao et al. (2025) now have episode-level DoL maps,
generated from the published source intervals and detector-specific linear
background fits. The official GDT-Fermi DoL implementation used 50-300 keV
counts, the TRIGDAT spacecraft history, `scat_opt=1`, the HITL systematic
convolution, and Earth masking. `localize_episodes.py` reproduces the run;
`episode_maps.csv` records the source/background intervals, best-fit centers,
statistical error radii, inputs, and checksums. These are count-derived maps,
not synthetic maps from reported coordinates and error radii. The rows in
`sky_maps.csv` continue to describe archived trigger-level maps only.

The episode best-fit centers are not all mutually consistent. In particular,
the two DoL centers are separated by about 15 degrees for GRB 200716C and
95 degrees for GRB 210812A. Treat those episode maps as diagnostic results that
need further quality review, not as evidence for or against lensing. The
reported DoL error radius is statistical; the FITS map also includes the
HITL systematic model.

`olu_time_sky_fluence.ipynb` evaluates the six published within-trigger pairs'
episode-map sky factors and a time-sky OLU using the existing LeR model. These
OLU values are explicitly legacy-model references only: the existing framework
compares independently triggered bursts and does not provide lens-versus-
recurrence odds for intra-trigger episodes. Its optional fluence calculation
requires measured episode-level 50-300 keV fluences and uncertainties in
`episode_fluences_50_300keV.csv`; whole-trigger catalogue fluences are not used.
The notebook also verifies the GBM TTE products and derives 64 ms, 50-300 keV
detector-count light curves for the nine Fermi/GBM triggers in the catalogue.
It plots the top five pairs by that reference-only ranking and writes the
curves and figures under the external data directory's `lightcurves/` folder.
These are count rates, not response-corrected fluxes; the BATSE event remains a
separate instrument product.

`grb_fredx_lightcurve_bayes_factor_olu.ipynb` adds single-pulse FRED-X
maximum-likelihood fits for the six published GBM pairs. The fit-only cell can
be run without repeating the evidence integrations. It saves fit parameters,
per-bin model curves, metadata, and diagnostic plots in `fredx_results/`.
These fits are not posterior samples or evidence values. The saved
`fredx_bayes_factors_olu.csv` currently has failed convergence flags, so those
Bayes factors remain provisional and should not be interpreted.
The notebook's final summary cell writes `fredx_final_summary.csv` from these
cached values without rerunning the integrations. Its time-sky-LC OLU comes
from the joint time-delay/magnification and light-curve calculation; do not
multiply it by the separate timing BF again. The same-trigger results remain
out-of-domain references, not lens-versus-recurrence odds.

For triggers grouped under the same `system`, an analysis may reuse another
trigger's map if a trigger-specific map is missing, recording which trigger
supplied the shared map. Do not treat a shared map as an independent
localization. All three 250702B/D/E triggers currently have their own maps, so
no fallback is needed; the single-trigger legacy entries have no same-system
map to reuse.
