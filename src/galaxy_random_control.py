"""Compare saved z=0 galaxy absorption with genuine random forest sightlines.

One uniform periodic velocity-window centre per original random sightline is
shared across EX0--EX3. Native tau is unscaled. The existing galaxy LP1 helper,
window integration, S/N settings and noise convention are reused. No spectra
are extracted, and no galaxy measurements or forest ML products are modified.

Save this module in src/ and call run_random_control from 03_experiments.ipynb.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import binom

from .build_cos_features import LP1_LSF_PATH, prepare_lp1_flux
from .galaxy_measurements import rest_ew

MODELS = [f"EX_{i}" for i in range(4)]
METRICS = ["W_r_A", "fc_010", "fc_030"]
KEYS = ["half_window_kms", "condition", "noise_seed"]


def _layout(path):
    """Read the standard fake_spectra saved-file layout, not snapshot headers."""
    with h5py.File(path, "r") as f:
        header = f["Header"].attrs
        z, box, hubble = [float(header[k]) for k in ("redshift", "box", "hubble")]
        shape = f["tau/H/1/1215"].shape
        cofm = np.asarray(f["spectra/cofm"][:], dtype=float)
        axis = f["spectra/axis"][:]
    if not np.isfinite([z, box, hubble]).all() or abs(z) > 1e-6 or box <= 0 or hubble <= 0:
        raise ValueError(f"{path}: expected a finite z=0 saved forest header")
    if len(shape) != 2 or min(shape) < 2 or cofm.shape != (shape[0], 3) or axis.shape != (shape[0],):
        raise ValueError(f"{path}: spectra/geometry dimensions disagree")
    if not np.isfinite(cofm).all() or not np.isin(axis, [1, 2, 3]).all():
        raise ValueError(f"{path}: invalid sightline positions or axes")
    # At z=0, a H(z) / h = 100 km/s/(cMpc/h).
    return dict(shape=shape, cofm=cofm, axis=axis, redshift=z,
                box_ckpch=box, hubble=hubble, vmax_kms=0.1 * box)


def _measure(paths, lsf_path, settings, seed, block_size, *, tau_scales=None):
    layouts = {model: _layout(path) for model, path in paths.items()}
    ref = layouts["EX_0"]
    for model, layout in layouts.items():
        if layout["shape"] != ref["shape"]:
            raise ValueError(f"{model}: random spectra shape differs from EX_0")
        np.testing.assert_array_equal(layout["axis"], ref["axis"])
        np.testing.assert_allclose(layout["cofm"], ref["cofm"], rtol=0, atol=1e-6,
                                   err_msg="Random sightlines must be paired in the same row order")
        for key in ("box_ckpch", "hubble", "vmax_kms"):
            np.testing.assert_allclose(layout[key], ref[key], rtol=1e-8, atol=0)
    n_los, n_pixels = ref["shape"]
    vmax = ref["vmax_kms"]
    centers = np.random.default_rng(seed).uniform(0.0, vmax, size=n_los)
    manifest = pd.DataFrame({"los_id": np.arange(n_los), "axis": ref["axis"],
                             "window_center_kms": centers})
    manifest[["cofm_x_ckpch", "cofm_y_ckpch", "cofm_z_ckpch"]] = ref["cofm"]
    edges = np.linspace(0., vmax, n_pixels + 1)
    frames, lsf_by_model = [], {}
    for number, model in enumerate(MODELS):
        scale = 1.0 if tau_scales is None else float(tau_scales[model])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{model}: invalid tau scale {scale}")
        # Separate streams from galaxy pixels, with the same Gaussian noise law.
        rngs = {s: np.random.default_rng([s, number, 1]) for s in settings["noise_seeds"]}
        with h5py.File(paths[model], "r") as f:
            for start in range(0, n_los, block_size):
                stop = min(start + block_size, n_los)
                tau = np.asarray(f["tau/H/1/1215"][start:stop], dtype=float)
                if not np.isfinite(tau).all() or (tau < 0).any():
                    raise ValueError(f"{model}: nonfinite or negative native tau")
                native = np.exp(-scale * tau)
                lp1, dv_lp1, lsf_meta = prepare_lp1_flux(native, vmax/n_pixels, lsf_path)
                np.testing.assert_allclose(lp1.mean(axis=1), native.mean(axis=1), rtol=0, atol=1e-11)
                expected = settings["lsf_by_model"][model]
                for key in ("lsf_sha256", "lsf_wavelength_A", "lsf_dispersion_A_per_pixel"):
                    if lsf_meta[key] != expected[key]:
                        raise ValueError(f"{model}: LP1 {key} differs from the saved galaxy settings")
                lp1_edges = np.linspace(0., vmax, lp1.shape[1]+1)
                noise = {s: rng.standard_normal(lp1.shape) for s, rng in rngs.items()}
                for width in settings["half_windows_kms"]:
                    v = centers[start:stop]
                    entries = [("native", -1, rest_ew(native, edges, v, width)),
                               ("lp1_clean", -1, rest_ew(lp1, lp1_edges, v, width))]
                    for noise_seed in settings["noise_seeds"]:
                        for snr in settings["snr_resel"]:
                            noisy = lp1 + (np.sqrt(2.)/snr) * noise[noise_seed]
                            entries.append((f"lp1_snr{snr:g}", noise_seed,
                                            rest_ew(noisy, lp1_edges, v, width)))
                    for condition, noise_seed, ew in entries:
                        frames.append(pd.DataFrame({
                            "los_id": np.arange(start, stop), "model": model,
                            "half_window_kms": width, "condition": condition,
                            "noise_seed": noise_seed, "W_r_A": ew,
                            "fc_010": (ew >= .10).astype(float),
                            "fc_030": (ew >= .30).astype(float),
                        }))
                lsf_by_model[model] = {**lsf_meta, "dv_out_kms": dv_lp1, "n_pixels_out": lp1.shape[1]}
        print(f"{model}: measured {n_los:,} paired random windows", flush=True)
    return pd.concat(frames, ignore_index=True), manifest, lsf_by_model, layouts


def _wide(frame, unit, extra=()):
    result = frame.pivot(index=unit, columns=[*extra, *KEYS, "model"], values=METRICS)
    result.columns = result.columns.set_names(["metric", *extra, *KEYS, "model"])
    result = result.sort_index().sort_index(axis=1)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Missing/nonfinite paired measurements; no units may be silently dropped")
    if set(result.columns.get_level_values("model")) != set(MODELS):
        raise ValueError("Expected all four paired models")
    return result


def _bootstrap(wide, n_boot, seed):
    """One draw of whole units shared by all model/setting/metric columns."""
    x = wide.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    n = len(x)
    result = np.empty((n_boot, x.shape[1]))
    for start in range(0, n_boot, 64):
        stop = min(start+64, n_boot)
        counts = rng.multinomial(n, np.full(n, 1./n), size=stop-start)
        result[start:stop] = counts @ x / n
    return result


def _summarize(wide, boot):
    columns = wide.columns
    j = columns.names.index("model")
    reference = []
    for col in columns:
        key = list(col)
        key[j] = "EX_0"
        reference.append(columns.get_loc(tuple(key)))
    mean = wide.to_numpy().mean(axis=0)
    delta_boot = boot - boot[:, reference]
    table = columns.to_frame(index=False)
    table["n_units"] = len(wide)
    table["mean"] = mean
    table["ci_low_mean"], table["ci_high_mean"] = np.quantile(boot, [.025, .975], axis=0)
    table["mean_delta"] = mean - mean[reference]
    table["ci_low_delta"], table["ci_high_delta"] = np.quantile(delta_boot, [.025, .975], axis=0)
    return table, delta_boot


def _galaxy_regions(halo):
    """Retain annuli; add area-weighted disk and outer-region halo averages."""
    if not halo["n_rays"].eq(12).all() or set(halo.b_bin) != set(range(4)):
        raise ValueError("Expected 12 saved galaxy rays in each of four annuli")
    keys = ["group_id_EX0", *KEYS, "model"]
    counts = halo.groupby(keys).size()
    if not counts.eq(4).all():
        raise ValueError("A galaxy/model/setting is missing an annulus")
    frames = [halo.assign(sample=halo.b_bin.map(lambda b: f"annulus_{b}"))]
    for sample, annuli, weights in (("disk_0_1", [0,1,2,3], [1/16,3/16,5/16,7/16]),
                                    ("outer_0.5_1", [2,3], [5/12,7/12])):
        part = halo.loc[halo.b_bin.isin(annuli)].copy()
        weight = part.b_bin.map(dict(zip(annuli, weights))).to_numpy()
        part[METRICS] = part[METRICS].mul(weight, axis=0)
        frames.append(part.groupby(keys, as_index=False)[METRICS].sum().assign(sample=sample))
    return pd.concat(frames, ignore_index=True)


def _compare_galaxies(full_root, random_wide, random_summary, random_boot,
                      n_boot, seed, *, halo_path=None, cohort_path=None):
    halo = pd.read_csv(full_root / "halo_measurements_z0.csv" if halo_path is None else halo_path)
    wide = _wide(_galaxy_regions(halo), "group_id_EX0", extra=("sample",))
    if cohort_path is None:
        cohort_path = full_root / "center_offset_cohort_z0.csv"
    cohort = pd.read_csv(cohort_path, index_col="group_id_EX0")
    if cohort.index.has_duplicates or set(cohort.index) != set(wide.index):
        raise ValueError("Saved offset cohort and galaxy measurements disagree")
    retained = cohort.retained.astype(str).str.lower().map({"true": True, "false": False})
    if retained.isna().any():
        raise ValueError("Invalid retained flags in saved cohort")
    shared = ["metric", *KEYS, "model"]
    rcols = random_wide.columns
    out = []
    for k, (name, ids) in enumerate((("full", wide.index),
                                    ("offset_cut", wide.index[retained.reindex(wide.index)]))):
        if len(ids) < 2:
            raise ValueError(f"Too few galaxies in {name}")
        selected = wide.loc[ids]
        boot = _bootstrap(selected, n_boot, seed + 100 + k)
        summary, delta_boot = _summarize(selected, boot)
        rindex = [rcols.get_loc(tuple(row)) for row in summary[shared].itertuples(index=False, name=None)]
        difference = delta_boot - random_boot[:, rindex]
        summary["cohort"] = name
        summary["random_mean_delta"] = random_summary.mean_delta.to_numpy()[rindex]
        summary["galaxy_minus_random_delta"] = summary.mean_delta - summary.random_mean_delta
        summary["ci_low_contrast"], summary["ci_high_contrast"] = np.quantile(difference, [.025,.975], axis=0)
        out.append(summary)
    return pd.concat(out, ignore_index=True)


def _plot_comparison(galaxy, random, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    select = lambda x: x.loc[x.condition.eq("lp1_snr20") & x.noise_seed.eq(42) & x.half_window_kms.eq(300)]
    g, r = select(galaxy), select(random)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey="row")
    metrics = [("W_r_A", 1., r"$\Delta\langle W_r\rangle$ [Å]"),
               ("fc_030", 100., r"$\Delta f_c(W_r\geq0.30\,\mathrm{\AA})$ [pp]")]
    x = np.arange(4)
    for j, model in enumerate(MODELS[1:]):
        for i, (metric, scale, ylabel) in enumerate(metrics):
            ax = axes[i,j]
            control = r.loc[r.model.eq(model) & r.metric.eq(metric)].iloc[0]
            ax.axhspan(scale*control.ci_low_delta, scale*control.ci_high_delta, color=".5", alpha=.18)
            ax.axhline(scale*control.mean_delta, color=".3", linestyle=":", linewidth=2)
            for cohort, style in (("full", "-"), ("offset_cut", "--")):
                curve = g.loc[g.model.eq(model) & g.metric.eq(metric) & g.cohort.eq(cohort)].set_index("sample").loc[[f"annulus_{b}" for b in range(4)]]
                ax.plot(x, scale*curve.mean_delta, style, color="#0072B2", marker="o" if cohort=="full" else None)
                if cohort == "full":
                    ax.fill_between(x, scale*curve.ci_low_delta, scale*curve.ci_high_delta, color="#0072B2", alpha=.15)
            ax.axhline(0, color=".65", lw=.7)
            ax.grid(axis="y", alpha=.15)
            if i == 0:
                ax.set_title(f"{model} − EX_0")
            if j == 0:
                ax.set_ylabel(ylabel)
            ax.set_xticks(x, ["0–0.25", "0.25–0.5", "0.5–0.75", "0.75–1"])
            if i == 1:
                ax.set_xlabel(r"$b/R_{\mathrm{vir,EX0}}$ annulus")
    fig.suptitle("z ≈ 0 | COS LP1 | S/N 20 per resel | seed 42 | ±300 km/s")
    fig.legend(handles=[Line2D([],[],color="#0072B2",label="Galaxies: full cohort"),
                        Line2D([],[],color="#0072B2",ls="--",label="Galaxies: offset cut"),
                        Line2D([],[],color=".3",ls=":",label="Random sightlines")],
               loc="lower center", bbox_to_anchor=(.5,.05), ncol=3, frameon=False)
    fig.text(.5,.012,"All halo masses/types pooled. Pointwise 95% bootstrap intervals within this box; units: halo / random LOS.",ha="center",fontsize=9)
    fig.tight_layout(rect=[0,.14,1,.94])
    paths = []
    for ext in ("png", "pdf"):
        path = output/f"galaxy_vs_random_lp1_snr20_s42_v300_z0.{ext}"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def run_random_control(code_root, forest_root, n_boot=5000, seed=42, block_size=512):
    """Use original raw forest files; write results under full/random_control/."""
    code_root, forest_root = Path(code_root), Path(forest_root)
    full_root = code_root/"outputs/galaxy_absorption/full"
    output = full_root/"random_control"
    settings = json.loads((full_root/"measurement_settings_z0.json").read_text())
    expected = {"tau_multiplier": 1.0, "flux_clipped": False,
                "independent_noise_between_models": True, "same_standard_noise_across_snr": True,
                "clean_noise_seed": -1, "continuum": "known exactly"}
    for key, value in expected.items():
        if settings[key] != value:
            raise ValueError(f"Unexpected saved galaxy setting {key}: {settings[key]}")
    if settings["noise_sigma_flux"] != "sqrt(2) / SNR_resel" or settings["W_cuts_A"] != [.1,.3]:
        raise ValueError("Saved galaxy noise/covering thresholds differ from this control")
    if n_boot < 2 or block_size < 1:
        raise ValueError("Use n_boot >= 2 and block_size >= 1")
    paths = {m: forest_root/"data/raw"/f"{m.replace('_','')}_spectra.hdf5" for m in MODELS}
    lsf_path = forest_root/LP1_LSF_PATH
    with h5py.File(code_root/"data/galaxy_absorption/spectra/galaxy_full_EX_0_090.hdf5", "r") as f:
        galaxy_vmax = float(f["galaxy_metadata"].attrs["vmax_kms"])
    np.testing.assert_allclose(_layout(paths["EX_0"])["vmax_kms"], galaxy_vmax, rtol=1e-8)
    measured, manifest, lsf, layouts = _measure(paths, lsf_path, settings, seed, block_size)
    wide = _wide(measured, "los_id")
    print("Bootstrapping whole random sightlines and saved galaxy measurements…", flush=True)
    summary, delta_boot = _summarize(wide, _bootstrap(wide, n_boot, seed+1))
    comparison = _compare_galaxies(full_root, wide, summary, delta_boot, n_boot, seed)
    forecasts, forecast_comparison = _forecasts(full_root, summary)
    output.mkdir(parents=True, exist_ok=True)
    measured.to_csv(output/"random_measurements_z0.csv.gz", index=False)
    manifest.to_csv(output/"random_windows_z0.csv", index=False)
    summary.to_csv(output/"random_summary_z0.csv", index=False)
    comparison.to_csv(output/"galaxy_random_comparison_z0.csv", index=False)
    forecasts.to_csv(output/"random_exact_binomial_z0.csv", index=False)
    forecast_comparison.to_csv(output/"galaxy_random_forecast_comparison_z0.csv", index=False)
    figures = _plot_comparison(comparison, summary, output)
    metadata = dict(schema_version=1, redshift=0, tau_multiplier=1.,
        input_files={m:str(p.resolve()) for m,p in paths.items()},
        window_center_seed=seed, windows_per_random_los=1,
        window_selection="Uniform over periodic velocity box; same centre and geometry in all four models",
        n_random_los=len(manifest), vmax_kms=layouts["EX_0"]["vmax_kms"],
        random_geometry_sha256=hashlib.sha256(layouts["EX_0"]["cofm"].tobytes()+layouts["EX_0"]["axis"].tobytes()).hexdigest(),
        galaxy_settings=settings, lsf_by_model=lsf, bootstrap_draws=n_boot,
        bootstrap_seeds=dict(random=seed+1, galaxy_full=seed+100, galaxy_offset_cut=seed+101),
        uncertainty="Pointwise 95% percentile intervals, conditional on this box. Independent resampling of galaxy and random units; not cosmic variance.",
        noise_seeds="Separate conditions, never treated as independent galaxies/sightlines",
        noise_seed_sequence="[noise_seed, model_number, 1]; independent streams from galaxy noise",
        contrast="Signed (model-EX0) galaxy response minus random response; not a detection-efficiency ratio",
        area_weights=dict(disk=[1/16,3/16,5/16,7/16], outer=[5/12,7/12]),
        forecast="Existing one-sided exact binomial test, alpha=.05, empirical probabilities fixed; one window per independent observed random LOS or one sightline per independent observed galaxy. No observing-time comparison.")
    (output/"random_control_settings_z0.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(f"Saved random control in {output}", flush=True)
    return dict(summary=summary, comparison=comparison, forecasts=forecasts,
                forecast_comparison=forecast_comparison, figures=figures, output_dir=output)

def binomial_count_test(n, p0, p1, alpha=0.05):
    """Return rejection cutoff, actual false-positive rate, and power."""
    n = np.atleast_1d(n).astype(int)

    if p1 < p0:
        # Reject for K <= k; choose the largest admissible cutoff.
        k = binom.ppf(alpha, n, p0).astype(int)
        k -= binom.cdf(k, n, p0) > alpha
        k += binom.cdf(k + 1, n, p0) <= alpha
        actual_alpha = binom.cdf(k, n, p0)
        power = binom.cdf(k, n, p1)
    else:
        # Reject for K >= k; choose the smallest admissible cutoff.
        k = binom.isf(alpha, n, p0).astype(int) + 1
        k -= binom.sf(k - 2, n, p0) <= alpha
        k += binom.sf(k - 1, n, p0) > alpha
        actual_alpha = binom.sf(k - 1, n, p0)
        power = binom.sf(k - 1, n, p1)

    return k, actual_alpha, power


def exact_pair_counts(
    p0, p1, alpha=0.05, targets=(0.80, 0.95),
    max_pairs=100_000, batch_size=2048,
):
    """Find the first integer N attaining each requested power."""
    found = {}

    if p1 != p0:
        # Search every integer: discrete-test power need not be monotonic.
        for start in range(1, max_pairs + 1, batch_size):
            n = np.arange(start, min(start + batch_size, max_pairs + 1))
            cutoff, actual_alpha, power = binomial_count_test(
                n, p0, p1, alpha
            )

            for target in targets:
                if target in found:
                    continue

                hit = np.flatnonzero(power >= target)
                if hit.size:
                    j = int(hit[0])
                    k = int(cutoff[j])
                    found[target] = {
                        "target_power": target,
                        "N_pairs": int(n[j]),
                        "critical_count": k,
                        "reject_rule": f"K {'<=' if p1 < p0 else '>='} {k}",
                        "actual_alpha": float(actual_alpha[j]),
                        "achieved_power": float(power[j]),
                        "status": "reached",
                    }

            if len(found) == len(targets):
                break

    return [
        found.get(target, {
            "target_power": target,
            "N_pairs": None,
            "critical_count": None,
            "reject_rule": None,
            "actual_alpha": None,
            "achieved_power": None,
            "status": "same_probability" if p1 == p0 else "not_reached",
        })
        for target in targets
    ]




def _forecasts(full_root, random_summary):
    settings = json.loads((full_root/"forecast_outer_settings_z0.json").read_text())
    for key, value in dict(condition="lp1_snr20", noise_seed=42, half_window_kms=300,
                           covering_threshold_A=.30, false_positive_probability_per_comparison=.05).items():
        if settings[key] != value:
            raise ValueError(f"Saved forecast {key} does not match the control headline")
    selected = random_summary.loc[
        random_summary.condition.eq("lp1_snr20") & random_summary.noise_seed.eq(42)
        & random_summary.half_window_kms.eq(300) & random_summary.metric.eq("fc_030")
    ].set_index("model")
    p0 = float(selected.loc["EX_0", "mean"])
    rows = []
    for model in MODELS[1:]:
        p1 = float(selected.loc[model, "mean"])
        for item in exact_pair_counts(p0, p1):
            rows.append(dict(model=model, p0=p0, p1=p1, n_random_los=int(selected.loc[model,"n_units"]), **item))
    random_forecast = pd.DataFrame(rows)
    random_forecast["N_pairs"] = pd.array(random_forecast.N_pairs, dtype="Int64")
    galaxy = pd.read_csv(full_root/"forecast_outer_exact_binomial_z0.csv")
    fields = ["model", "target_power", "N_pairs", "p0", "p1", "status"]
    paired = galaxy.merge(random_forecast[fields].rename(columns={
        "N_pairs":"N_random_windows", "p0":"random_p0", "p1":"random_p1", "status":"random_status",
    }), on=["model","target_power"], how="left", validate="many_to_one")
    paired = paired.rename(columns={"N_pairs":"N_galaxy_pairs"})
    paired["N_random_over_N_galaxy"] = paired.N_random_windows/paired.N_galaxy_pairs
    return random_forecast, paired

