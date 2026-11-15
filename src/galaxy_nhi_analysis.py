"""Measure and summarize intrinsic NHI from the saved z=0 galaxy spectra.

The primary quantity is the intrinsic profile-weighted column in the same
galaxy-centred velocity window as EW: NHI = K * integral(tau_native dv).
It is not inferred from flux and retains saturated columns. The auxiliary
real-space slab uses colden/H/1, fractional spatial bins, and no peculiar
velocity in its centre. Neither quantity selects bound halo gas.

Original spectra, EW measurements, cohorts and standardization weights are
read only. Outputs go to outputs/galaxy_absorption/full/intrinsic_nhi/.
No snapshot access, fake_spectra extraction or COS processing is needed.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .add_galaxy_nhi_grids import tau_column_factor, window_weights

MODELS = [f"EX_{i}" for i in range(4)]
MASS_BINS = ["11-11.5", "11.5-12", "12-12.5", ">=12.5"]
TYPES = ["low_sSFR", "star-forming"]


def _measure_file(path, model, factor, windows, batch_size=256):
    """Read tau and spatial columns in bounded batches; retain manifest order."""
    with h5py.File(path, "r") as f:
        md = f["galaxy_metadata"]
        rays = pd.read_csv(io.StringIO(md["manifest_csv"].asstr()[()]))
        tau, colden = f["tau/H/1/1215"], f["colden/H/1"]
        if tau.shape != colden.shape or len(rays) != len(tau):
            raise ValueError(f"{path.name}: manifest/tau/column shapes disagree")
        if rays["ray_id"].duplicated().any():
            raise ValueError(f"{path.name}: duplicate ray IDs")
        np.testing.assert_array_equal(rays["ray_id"], md["ray_id"][:])
        if not rays["model"].eq(model).all() or not rays["snapnum"].eq(90).all():
            raise ValueError(f"{path.name}: wrong model or snapshot")
        vmax = float(md.attrs["vmax_kms"])
        velfac = float(md.attrs["velfac_kms_per_ckpch"])
        edges = np.linspace(0., vmax, tau.shape[1]+1)
        dv = np.diff(edges)
        spatial_centres = rays["galaxy_los_ckpch"].to_numpy()*velfac
        velocity_centres = (spatial_centres+rays["galaxy_vlos_kms"].to_numpy()) % vmax
        measurements = {w: np.empty((len(rays), 2)) for w in windows}
        for start in range(0, len(rays), batch_size):
            stop = min(start+batch_size, len(rays))
            local_tau, local_col = tau[start:stop], colden[start:stop]
            if any(not np.isfinite(x).all() or (x < 0).any() for x in (local_tau, local_col)):
                raise ValueError(f"{path.name}: invalid optical depth or spatial column")
            for width in windows:
                weight = np.array([window_weights(edges, vc, width) for vc in velocity_centres[start:stop]])
                measurements[width][start:stop, 0] = factor*np.einsum("ij,ij->i", local_tau, weight)
                weight = np.array([window_weights(edges, vc, width) for vc in spatial_centres[start:stop]])/dv
                measurements[width][start:stop, 1] = np.einsum("ij,ij->i", local_col, weight)
        pieces = []
        for width, columns in measurements.items():
            frame = rays.copy()
            frame["galaxy_velocity_kms"] = velocity_centres
            frame["half_window_kms"] = width
            frame["NHI_window_cm2"] = columns[:, 0]
            frame["NHI_realspace_slab_cm2"] = columns[:, 1]
            # A log profile is undefined for zero columns; never introduce a floor.
            if (columns[:, 0] <= 0).any() or not np.isfinite(columns).all():
                raise ValueError(f"{path.name}: nonpositive/nonfinite window NHI; define censoring before log profiles")
            frame["log10_NHI_window"] = np.log10(columns[:, 0])
            pieces.append(frame)
    print(f"{model}: measured {len(rays):,} rays, {rays['group_id_EX0'].nunique()} halos", flush=True)
    return pd.concat(pieces, ignore_index=True)


def _paired_inputs(measurements, windows):
    """Align by ray ID, then average ray log columns within each halo/annulus."""
    manifests = {
        model: measurements.loc[measurements["model"].eq(model) & measurements["half_window_kms"].eq(windows[0])]
        .set_index("ray_id").sort_index() for model in MODELS
    }
    base = manifests["EX_0"]
    for model, other in manifests.items():
        pd.testing.assert_index_equal(other.index, base.index)
        for key in ("group_id_EX0", "b_bin", "axis", "mass_bin", "type_EX0"):
            np.testing.assert_array_equal(other[key], base[key], err_msg=f"Paired geometry differs: {model}, {key}")
        for key in ("b_over_Rvir_EX0", "M200c_EX0_Msun"):
            np.testing.assert_allclose(other[key], base[key], rtol=1e-8, atol=0.)
    keys = ["group_id_EX0", "model", "half_window_kms", "b_bin"]
    halo = measurements.groupby(keys, observed=True).agg(
        mean_log10_NHI_window=("log10_NHI_window", "mean"),
        mean_NHI_window_cm2=("NHI_window_cm2", "mean"),
        mean_NHI_realspace_slab_cm2=("NHI_realspace_slab_cm2", "mean"),
        n_rays=("ray_id", "size"),
    ).reset_index()
    if not halo["n_rays"].eq(12).all():
        raise ValueError("Expected 12 rays (three axes × four draws) in each halo/annulus")
    columns = pd.MultiIndex.from_product([MODELS, windows, range(4)], names=["model", "half_window_kms", "b_bin"])
    wide = halo.pivot(index="group_id_EX0", columns=columns.names, values="mean_log10_NHI_window").reindex(columns=columns)
    if not np.isfinite(wide.to_numpy()).all():
        raise ValueError("Missing paired halo/model/window/annulus measurements")
    metadata = base.drop_duplicates("group_id_EX0").set_index("group_id_EX0")[
        ["mass_bin", "type_EX0", "M200c_EX0_Msun"]
    ].reindex(wide.index)
    metadata["logM200c"] = np.log10(metadata["M200c_EX0_Msun"])
    return halo, wide, metadata


def _bootstrap_group(wide, ids, rng, n_boot):
    values = wide.loc[ids].to_numpy(dtype=float)
    n = len(values)
    if n < 2:
        raise ValueError("A profile or standardization stratum has fewer than two halos")
    counts = rng.multinomial(n, np.full(n, 1./n), size=n_boot)
    return values.mean(axis=0), counts @ values/n


def _summarize(wide, meta, cohort_table, weights, n_boot, seed):
    """Whole-halo paired bootstrap; fixed original mass weights for both types."""
    if not cohort_table.index.is_unique or set(cohort_table.index) != set(wide.index):
        raise ValueError("Saved centre-offset cohort and NHI halo IDs disagree")
    retained = cohort_table["retained"].astype(str).str.lower()
    if not retained.isin(["true", "false"]).all():
        raise ValueError("Saved retained flags must be true/false")
    for key in ("mass_bin", "type_EX0"):
        np.testing.assert_array_equal(cohort_table.loc[meta.index, key], meta[key])
    target = weights["target_weight"].astype(float)
    if not np.isfinite(target).all() or (target <= 0).any() or not np.isclose(target.sum(), 1.):
        raise ValueError("Invalid saved mass-standardization weights")
    strata = []
    for interval, weight in target.items():
        match = re.fullmatch(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", str(interval))
        if not match:
            raise ValueError(f"Unexpected saved fine-mass interval: {interval}")
        strata.append((float(match[1]), float(match[2]), weight))
    ref_columns = wide.columns.get_indexer([("EX_0", w, b) for _, w, b in wide.columns])
    rng = np.random.default_rng(seed)
    profiles, contrasts = [], []
    cohorts = {"full": wide.index, "offset_cut": retained.index[retained.eq("true")]}

    def result_frame(point, boot, cohort, selection, n):
        delta, delta_boot = point-point[ref_columns], boot-boot[:, ref_columns]
        frame = wide.columns.to_frame(index=False)
        frame["cohort"], frame["selection"], frame["n_halos"] = cohort, selection, n
        frame["mean_log10_NHI"] = point
        frame["ci_low_log10_NHI"], frame["ci_high_log10_NHI"] = np.quantile(boot, [.025, .975], axis=0)
        frame["mean_delta_log10_NHI"] = delta
        frame["ci_low_delta"], frame["ci_high_delta"] = np.quantile(delta_boot, [.025, .975], axis=0)
        return frame, delta, delta_boot

    for cohort, ids in cohorts.items():
        current = meta.loc[ids]
        selections = {"all_halos": current.index}
        selections.update({f"mass_{m}": current.index[current["mass_bin"].eq(m)] for m in MASS_BINS})
        for selection, members in selections.items():
            point, boot = _bootstrap_group(wide, members, rng, n_boot)
            profiles.append(result_frame(point, boot, cohort, selection, len(members))[0])
        type_results = {}
        for kind in TYPES:
            point, boot = np.zeros(wide.shape[1]), np.zeros((n_boot, wide.shape[1]))
            n = 0
            for lower, upper, weight in strata:
                members = current.index[current["type_EX0"].eq(kind) & current["logM200c"].ge(lower) & current["logM200c"].lt(upper)]
                try:
                    p, b = _bootstrap_group(wide, members, rng, n_boot)
                except ValueError as exc:
                    raise ValueError(f"Unsupported {cohort}, {kind}, [{lower}, {upper}) stratum") from exc
                point += weight*p
                boot += weight*b
                n += len(members)
            frame, delta, draws = result_frame(point, boot, cohort, f"std_{kind}", n)
            profiles.append(frame)
            type_results[kind] = (delta, draws, n)
        low, sf = type_results["low_sSFR"], type_results["star-forming"]
        frame = wide.columns.to_frame(index=False)
        frame["cohort"] = cohort
        frame["mean_contrast"] = low[0]-sf[0]
        frame["ci_low"], frame["ci_high"] = np.quantile(low[1]-sf[1], [.025, .975], axis=0)
        frame["n_low_sSFR"], frame["n_star_forming"] = low[2], sf[2]
        contrasts.append(frame)
    return pd.concat(profiles, ignore_index=True), pd.concat(contrasts, ignore_index=True)


def _plot(profiles, contrasts, output, width):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ["#0072B2", "#009E73", "#D55E00", "#CC79A7"]
    x = np.arange(4)
    labels = ["0–0.25", "0.25–0.5", "0.5–0.75", "0.75–1"]
    p = profiles.loc[profiles["half_window_kms"].eq(width)]
    paths = []

    def curve(ax, frame, value, lo, hi, color, cohort, label=None):
        frame = frame.sort_values("b_bin")
        ax.plot(x, frame[value].to_numpy(), color=color, ls="-" if cohort == "full" else "--", marker="o" if cohort == "full" else None, ms=3, label=label)
        if cohort == "full":
            ax.fill_between(x, frame[lo].to_numpy(), frame[hi].to_numpy(), color=color, alpha=.12, linewidth=0)

    def finish(fig, axes, stem, title, handles):
        for ax in np.asarray(axes).ravel():
            ax.set_xticks(x, labels)
            ax.set_xlabel(r"$b/R_{\mathrm{vir,EX0}}$ annulus")
            ax.grid(axis="y", alpha=.15)
        fig.suptitle(f"z ≈ 0 | ±{width:g} km/s | {title}")
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .045), ncol=min(4, len(handles)), frameon=False)
        fig.text(.5, .012, "Bands: pointwise 95% halo-bootstrap intervals within this simulation box. Dashed: offset-cut means.", ha="center", fontsize=9)
        fig.tight_layout(rect=[0, .15, 1, .94])
        for ext in ("png", "pdf"):
            path = output/f"{stem}_v{width:g}_z0.{ext}"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            paths.append(path)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    for mass, ax in zip(MASS_BINS, axes.ravel()):
        for model, color in zip(MODELS, colors):
            for cohort in ("full", "offset_cut"):
                rows = p.loc[p["selection"].eq(f"mass_{mass}") & p["model"].eq(model) & p["cohort"].eq(cohort)]
                curve(ax, rows, "mean_log10_NHI", "ci_low_log10_NHI", "ci_high_log10_NHI", color, cohort)
        ax.set_title(f"EX0 log M200c/Msun: {mass}")
        ax.set_ylabel(r"$\langle\log_{10}(N_{\mathrm{HI}}^{\mathrm{win}}/\mathrm{cm}^{-2})\rangle$")
    finish(fig, axes, "intrinsic_nhi_mass_profiles", "intrinsic window columns", [Line2D([0], [0], color=c, label=m) for c, m in zip(colors, MODELS)])

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for model, ax in zip(MODELS[1:], axes):
        for mass, color in zip(MASS_BINS, colors):
            for cohort in ("full", "offset_cut"):
                rows = p.loc[p["selection"].eq(f"mass_{mass}") & p["model"].eq(model) & p["cohort"].eq(cohort)]
                curve(ax, rows, "mean_delta_log10_NHI", "ci_low_delta", "ci_high_delta", color, cohort)
        ax.axhline(0, color=".4", lw=.8)
        ax.set_title(f"{model} − EX_0")
    axes[0].set_ylabel(r"$\Delta\langle\log_{10}N_{\mathrm{HI}}^{\mathrm{win}}\rangle$ [dex]")
    finish(fig, axes, "intrinsic_nhi_feedback", "paired column response", [Line2D([0], [0], color=c, label=m) for c, m in zip(colors, MASS_BINS)])

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharey="row")
    for j, model in enumerate(MODELS[1:]):
        for kind, color in zip(TYPES, ("#0072B2", "#D55E00")):
            for cohort in ("full", "offset_cut"):
                rows = p.loc[p["selection"].eq(f"std_{kind}") & p["model"].eq(model) & p["cohort"].eq(cohort)]
                curve(axes[0, j], rows, "mean_delta_log10_NHI", "ci_low_delta", "ci_high_delta", color, cohort)
        for cohort in ("full", "offset_cut"):
            rows = contrasts.loc[contrasts["model"].eq(model) & contrasts["cohort"].eq(cohort) & contrasts["half_window_kms"].eq(width)]
            curve(axes[1, j], rows, "mean_contrast", "ci_low", "ci_high", "#59478c", cohort)
        for ax in axes[:, j]:
            ax.axhline(0, color=".4", lw=.8)
        axes[0, j].set_title(f"{model} − EX_0")
    axes[0, 0].set_ylabel("Standardized column response [dex]")
    axes[1, 0].set_ylabel("Response: low-sSFR − star-forming [dex]")
    finish(fig, axes, "intrinsic_nhi_standardized_types", "fixed original mass standardization", [Line2D([0], [0], color=c, label=t) for c, t in zip(("#0072B2", "#D55E00", "#59478c"), (*TYPES, "Type contrast"))])
    return paths


def run_intrinsic_nhi(code_root, *, half_windows=(300., 500.), n_boot=5000, seed=42):
    """Create the full z=0 NHI measurements, paired summaries and three figures.

    Uses the completed viewer grid's recorded atomic constants, the original
    centre-offset cohort and the original fixed standardization weights.
    Figures show the first requested window; both windows are saved in CSVs.
    Re-running replaces only this function's own intrinsic_nhi outputs.
    """
    root = Path(code_root)
    windows = tuple(float(w) for w in half_windows)
    if not windows or len(set(windows)) != len(windows) or not np.isfinite(windows).all() or min(windows) <= 0:
        raise ValueError("Specify distinct, finite, positive half-windows")
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 2:
        raise ValueError("n_boot must be an integer >= 2")
    full = root/"outputs/galaxy_absorption/full"
    output = full/"intrinsic_nhi"
    reference = root/"data/galaxy_absorption/systems/halo_058_EX_0_090.hdf5"
    with h5py.File(reference, "r") as f:
        atomic = f["nhi_grid"].attrs
        wavelength, oscillator = float(atomic["wavelength_A"]), float(atomic["oscillator_strength"])
        factor = tau_column_factor(wavelength, oscillator)
        np.testing.assert_allclose(factor, atomic["tau_to_NHI_factor_cm2_per_kms"], rtol=1e-12)
    frames = []
    for model in MODELS:
        path = root/f"data/galaxy_absorption/spectra/galaxy_full_{model}_090.hdf5"
        frames.append(_measure_file(path, model, factor, windows))
    measurements = pd.concat(frames, ignore_index=True)
    halo, wide, meta = _paired_inputs(measurements, windows)
    cohort_path = full/"center_offset_cohort_z0.csv"
    weight_path = full/"mass_standardized_weights_z0.csv"
    cohort = pd.read_csv(cohort_path, index_col=0)
    weights = pd.read_csv(weight_path, index_col=0)
    profiles, contrasts = _summarize(wide, meta, cohort, weights, n_boot, seed)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame, suffix in (
        ("measurements", measurements, "csv.gz"), ("halo_measurements", halo, "csv"),
        ("profiles", profiles, "csv"), ("type_contrasts", contrasts, "csv"),
    ):
        frame.to_csv(output/f"intrinsic_nhi_{name}_z0.{suffix}", index=False)
    settings = dict(
        snapnum=90, half_windows_kms=windows, models=MODELS, bootstrap_draws=n_boot, bootstrap_seed=seed,
        wavelength_A=wavelength, oscillator_strength=oscillator, tau_to_NHI_factor_cm2_per_kms=factor,
        atomic_reference=str(reference), cohort_file=str(cohort_path), weights_file=str(weight_path),
        window_definition="Intrinsic profile-weighted column: K integral unscaled native tau dv in galaxy velocity window, with periodic fractional pixels",
        slab_definition="Auxiliary Hubble-equivalent real-space slab: colden/H/1 fractional spatial bins; centre excludes galaxy peculiar velocity",
        estimator="Equal-weight halo mean of per-halo/per-annulus ray-mean log10 NHI; NOT log10 of arithmetic mean NHI",
        pairing="Ray IDs checked across models; whole-halo resampling shared across models, windows and annuli",
        standardization="Original fixed target weights; independent within-type/fine-mass-stratum halo draws",
        contrast="low-sSFR model-minus-EX0 response minus star-forming response",
        uncertainty="Pointwise 95% percentile intervals within one box; not cosmic variance",
        original_products_modified=False, flux_inversion=False, tau_scaled=False,
        figures_half_window_kms=windows[0],
    )
    (output/"intrinsic_nhi_settings_z0.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    figures = _plot(profiles, contrasts, output, windows[0])
    print(f"Saved NHI measurements, paired profiles, type contrasts, and three PNG/PDF figures in {output}", flush=True)
    return {"measurements": measurements, "profiles": profiles, "type_contrasts": contrasts,
            "figures": figures, "output_dir": output}
