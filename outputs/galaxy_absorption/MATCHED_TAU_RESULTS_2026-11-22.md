# Matched-τ galaxy–QSO forecasts

## Mean-flux matching and controls (tasks #1–4 and #6)

Eight random-sightline files supplied the higher-redshift calibration, with 10,000 sightlines per model at snapshots 086 and 080 (Slurm array 3584562). [Calibration](matched_tau_higher_z/mean_flux_calibration_086_080.json)

For COS LP1, S/N 20 per resolution element, noise seed 42 and a ±300 km/s window, consider the covering fraction above 0.30 Å at 0.5–1 EX0 virial radii. The EX2−EX0 contrast around galaxies exceeded the corresponding random-window contrast by 19.24, 15.09 and 13.29 percentage points at snapshots 090, 086 and 080. The EX3−EX0 differences were −20.45, −22.92 and −19.57 points. The tables include pointwise 95% intervals. [090](matched_tau_z0/random_control/galaxy_random_comparison_matched_z0.csv) · [086](matched_tau_higher_z/random_summary_086/galaxy_random_comparison.csv) · [080](matched_tau_higher_z/random_summary_080/galaxy_random_comparison.csv)

The covering-fraction forecasts give the sample size for 95% exact-binomial power at a nominal 5% false-positive rate. [Paired-halo bootstrap summary](forecast_bootstrap_matched_summary.csv) · [Own-run galaxy-type forecasts](own_run_labels/forecasts_matched_own_labels/forecast_summary.csv)

## Pair classifiers (tasks #5–7)

At the same COS settings, the single-epoch EW classifiers reached 95% balanced accuracy for EX2 at 17, 20 and 29 distinct halos at 090, 086 and 080. EX3 required 29, 24 and 24. EX1 stayed below 95% through the respective holdout limits of 47, 48 and 50 halos. [Single-epoch results](pair_classifier_matched_comparison/classifier_N95_all_epochs.csv)

The pooled classifiers used the center-offset cohort, with 198 training families and 50 held-out families. The EW baseline used full-window EW, EX0 impact parameter in virial-radius units, log halo mass, low-sSFR indicator and shared epoch redshift. The spectral models added six 100 km/s EWs, three flux percentiles and the flux standard deviation. Model selection used four family-grouped training folds.

| Against EX0 | EW N95 | Fixed spectral N95 | Selected spectral N95 | Selected model | Selected single-pair BA | Selected BA at N=50 |
|---|---:|---:|---:|---|---:|---:|
| EX1 | — | — | — | ET_80 | 54.29% | 81.5650% |
| EX2 | 16 | 11 | 10 | HGB_15 | 65.07% | 99.9985% |
| EX3 | 34 | 20 | 17 | ET_30 | 65.16% | 99.8395% |

Classifier N95 is the smallest evaluated N reaching 95% balanced accuracy. Each draw samples N distinct test families uniformly, one retained halo-epoch uniformly per family, and one of its 48 rays uniformly. Matched identities are shared across comparisons. The decision uses the sum of the binary log-probability ratios. A dash means the threshold was unreached through 50 families.

EX2 reached 95.1847% at N=10. The EX3 crossing at N=17 was marginal, at 95.0100%. Their Monte Carlo standard errors were 0.0337 and 0.0338 percentage points across 200,000 draws, conditional on these test families. [Held-out results](pair_classifier_pooled_ew_context/spectral_v1_heldout/aggregation_distinct_families/classifier_N95.csv) · [Accuracy curves](pair_classifier_pooled_ew_context/spectral_v1_heldout/aggregation_distinct_families/accuracy_vs_N.png)
