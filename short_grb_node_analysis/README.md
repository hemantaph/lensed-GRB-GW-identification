# Distinct-trigger analysis

[Inspect the 61 light curves](light_curves/README.md) or open [the verified joint table](joint_odds_verified.csv). The physical interval is selected from the two independent profiles. Both bursts use the same bin width, starting at 4 ms and doubling until the source interval fits in 256 bins.

Run in the ler environment from this directory. GRB_SSD_DATA can point to the GRB data directory containing the catalogue, template bank and sky maps.

1. Run run_all_pairs.py and check_binning.py. Inspect all_candidates_joint_fit.ipynb.
2. Execute the five top-ranked notebooks to refine the screening grid. Check their event names against the screening ranks if the sample changes.
3. Execute comparison_summary.ipynb and run audit_odds.py to verify timing, sky, light-curve factors and posterior odds.
4. Run plot_light_curves.py for the complete gallery.

The reference_192_bins and reference_shared_spline folders preserve previous analyses. Their windows and evidence differ from the current ranking.

Appendix C is separate from the ranked sample. Run check_long_pair.py with the long-burst archive mounted to generate long_pair_check.csv. This retains the dedicated 160 ms bins and original interval and uses the same one-year short-GRB population as the two main searches.
