# Two-band GRB light curves

Read GRB_Method.pdf for the derivation. Open GRB_Pilot.ipynb in the extracted folder for the calculations and plots. The notebook reads the saved likelihoods and checks the reported values. Recomputing the full scan is optional.

The document source is GRB_Method.tex. Run pdflatex twice from this folder. The five figures are already in figs/.

## Run locally

Use Python 3.11 or 3.12 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python check.py
jupyter notebook GRB_Pilot.ipynb
```

The arrays in wide_data/ contain the counts used in Table 2. The arrays in data/ are for the alternate windows and the two simulations. In each array the four columns are bin centre (s), summed live time (detector s), raw soft count and raw hard count. on0 and on1 are the first and second episodes. off0 and off1 contain the control intervals for their respective backgrounds. No background has been subtracted from these counts.

## Recreate the results

The following commands rerun the analysis from the prepared arrays. The first three arguments of analysis.py set the number of height states, the number of log ratio grid points and the spacing in fine time bins between trial delays. The fourth names the output directory. A name beginning with wide selects wide_data/. A full run uses four worker processes.

```bash
python analysis.py 49 41 1 wide
python analysis.py 73 81 1 widefine
python recheck.py
python -c "import analysis as a; a.simulate(); [a.run(k,h,r,1,d) for k in ['sim_copy','sim_different'] for h,r,d in [(49,41,'base'),(73,81,'fine')]]"
python figures.py widefine
python diagnostics.py widefine
python profile_score.py
python population.py
python counts_test.py
python illustrations.py
```

The output directory plots_widefine/ contains the three plot collections and numerical tables. Results for the alternate intervals are in fine/ with 49 height states and 41 ratios. This comparison also changes the grid resolution. For sensitivity to the choice of intervals alone at that resolution, compare coarser_grid with alternate_windows_and_bins in sensitivity.csv.

* results.csv gives the two log evidences relative to a common background-only likelihood and their difference lnB. In the nodes column each group of three values gives shared, first independent and second independent node counts, first for the soft band and then for the hard band.
* delay.csv gives the joint mode and the marginal quantiles in seconds and flux ratio under the shared model. An interval of one grid bin indicates limited precision.
* profile.csv compares the log evidence ratio with the difference of the two separately maximised log scores. Each score integrates over heights, and over the common ratio under lensing. It maximises over resolutions and placement. The row with the largest ratio of likelihoods at a common shift would be a different statistic.
* noise.csv compares the maximum absolute difference of aligned rates summed over four adjacent bins, in units of the predicted standard deviation, with 5,000 pairs drawn at the fixed shared fit. These are descriptive checks. They do not incorporate refitting after each realisation.
* population.py checks a synthetic example and exposes an optional function to reweight the likelihood with a joint population density. No population odds are included. The code accepts delays in seconds and estimates the density in log days and natural log ratio. Changing the reference unit inside a logarithm shifts all samples by a constant.
* The residuals in GRB_Fits.pdf are signed Poisson deviance residuals. For an observed count N and expected count m, they equal sign(N-m) times the square root of 2[N log(N/m) - N + m]. At zero counts the log term is defined as zero.

## Optional re-extraction

The original detector files are publicly available from NASA HEASARC. The exact data URLs and checksums for 23 time-tagged event files and their corresponding count histories are in manifest.csv and calibration.csv. To download and extract them, run `python prepare.py`. If the time-tagged event files are already present, pass the containing directory as the first argument. The code reads the energy calibration from each detector separately. It checks that the CTIME boundaries coincide with the finer photon energy boundaries before combining channels. Keep the original data or make a copy before changing any windows.

This revision uses local channels C1+C2 and C3+C4 as defined in Table 1. The fixed energy cuts in the previous pilot and the values calculated with them have been superseded.
