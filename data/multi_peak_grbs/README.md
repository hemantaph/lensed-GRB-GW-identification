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
the July 2025 triggers also have CTIME spectra. BATSE TTE files are included for
GRB 950830.
