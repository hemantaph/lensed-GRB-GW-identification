# Two episodes within one trigger

[Joint table](results/joint_odds_verified.csv) · [Three-band comparison](results/multiband_comparison.csv) · [Donor controls](results/false_alarms.csv) · [GRB210812A sensitivity](results/GRB210812A_sensitivity.csv)

Run from this directory in the ler environment. The shared window selection and physical node grid come from short_grb_node_analysis/short_grb_lib.py.

1. Run run_fits.py for the full joint and three-band fits, episode localizations and odds.
2. Run run_controls.py for the observed pilot scores and ten copy/donor pairs per candidate. Run check_binning.py and check_210812A.py.
3. Execute each event notebook to inspect the fit, localization and controls. Run comparison.ipynb last to verify and export the tables. Run check_height.py to test the height ceiling for GRB200716C.
4. Inspect results/windows.json and the individual plots below. The start is trigger-relative. The active intervals in the JSON are relative to the respective original search starts. The middle row shows the bin width used for fitting.

The joint light-curve factor uses uniform reference priors. The odds use the population-weighted integral over delay and rate ratio. The observed threshold in the control table uses the pilot grid. A retained subset of size zero gives no information about false alarms.

The results_manual_windows and results_shared_spline folders are historical snapshots. Use results/joint_odds_verified.csv for the current analysis.

![GRB081122A](results/light_curves/GRB081122A.png)

![GRB081126A](results/light_curves/GRB081126A.png)

![GRB090717A](results/light_curves/GRB090717A.png)

![GRB110517B](results/light_curves/GRB110517B.png)

![GRB200716C](results/light_curves/GRB200716C.png)

![GRB210812A](results/light_curves/GRB210812A.png)

