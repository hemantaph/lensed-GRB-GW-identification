# Compact merger candidates · Fermi/GBM prompt morphology

Each panel shows one burst on its own trigger clock. The sample comprises four GBM bursts with published kilonova interpretations. The evidence for each association differs. This is a visual comparison, with no progenitor classification from pulse morphology.

| Burst | GBM trigger | Published counterpart interpretation |
|---|---|---|
| GRB 150101B | bn150101641 | [Proposed blue kilonova and off-axis jet](https://www.nature.com/articles/s41467-018-06558-7) |
| GRB 160821B | bn160821937 | [Afterglow and kilonova modelling](https://arxiv.org/abs/1905.01290) |
| GRB 211211A | bn211211549 | [Kilonova following a long-duration burst](https://www.nature.com/articles/s41586-022-05390-w) |
| GRB 230307A | bn230307656 | [JWST observations of heavy-element production](https://www.nature.com/articles/s41586-023-06759-1) |

![GBM light curves](morphology.png)

[Executed notebook](morphology.ipynb)

Use the **ler** kernel from this directory. Missing GBM files are downloaded from NASA HEASARC into `gbm_data/`. The setup below gives the manually selected windows and time resolutions. Dashed lines delimit each fit. Time axes and rate scales vary by burst.

**GRB 230307A** — [Fermi reports TTE losses and pulse pile-up](https://fermi.gsfc.nasa.gov/ssc/data/analysis/grb230307a.html). For NaI 10, bins overlapping 2.5–7.5 s contribute zero counts and zero exposure to the likelihood. Neither the data nor the model is shown in the gap. Treat adjacent bins with caution.
