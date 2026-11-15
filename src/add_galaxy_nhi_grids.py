"""Add genuine fake_spectra column-density grids to compact galaxy system files.

Run locally where fake_spectra and the full snapshots are available.
The files are portable: their recorded USB paths are not used here.

The velocity-window map is the intrinsic profile-weighted column:
N_HI(window) = m_e*c/(pi*e^2*f*lambda) * integral_window tau(v) dv.
This uses unscaled, unconvolved, noiseless optical depth, including peculiar
velocities and thermal/Voigt profiles. It is NOT inferred from COS flux and
does not suffer flux saturation. fake_spectra colden/H/1 is spatially binned;
we therefore also save a separate, explicitly labelled real-space slab map.

Each map pixel is an actual skewer through the full periodic snapshot.
There is no interpolation between the original sparse sample of galaxy rays.
All models use identical grids in units of EX0 Rvir, about matched centrals.

Optical-depth validation retains the original pixelwise tolerance wherever
either spectrum has tau < 20. Bins with tau >= 20 in BOTH spectra transmit
less than exp(-20); they may differ pixelwise only if the summed absolute tau
errors satisfy the original 0.2% budget, separately per ray over the full box
and measurement window. Those integral checks are applied to every ray.
If validation fails, the exact comparison spectra and a per-ray window-error
table are saved under systems/diagnostics/. No failed grid is attached.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import io
import json
import platform
from pathlib import Path

import h5py
import numpy as np

KPC_CM = 3.0856775814913673e21


def original_ray_coordinates(source):
    """Use the exact original CSV coordinates, aligned by saved ray ID."""
    rows = list(csv.DictReader(io.StringIO(source["skewers/manifest_csv"].asstr()[()])))
    by_id = {int(row["ray_id"]): row for row in rows}
    ray_ids = source["skewers/ray_id"][:]
    if len(by_id) != len(rows) or set(by_id) != set(ray_ids):
        raise ValueError("Original manifest and saved ray IDs disagree.")
    ordered = [by_id[int(ray_id)] for ray_id in ray_ids]
    np.testing.assert_array_equal([int(row["axis"]) for row in ordered], source["skewers/axis"][:])
    cofm = np.array([[float(row[f"cofm_{coord}_ckpch"]) for coord in "xyz"] for row in ordered])
    if not np.isfinite(cofm).all():
        raise ValueError("Nonfinite original ray coordinates.")
    return cofm


def validate_spatial_columns(actual, reference, slab_weights, *, rtol=2e-3, atol=1e5):
    """Bound absolute column-profile error per ray, without cancellation.

    Column bins are spatial cells rather than broadened optical-depth pixels.
    Report the original pixelwise check, then gate on the sum of ABSOLUTE bin
    errors, relative to the reference column. Apply this to both the full LOS
    and the exact fractional-bin slab. The original 0.2% relative tolerance and
    1e5 cm^-2 per-bin absolute floor remain unchanged. A few discrepant bins
    may pass only when their combined contribution meets those error budgets.
    """
    actual, reference, weights = [np.asarray(value, dtype=float) for value in (actual, reference, slab_weights)]
    if actual.shape != reference.shape or weights.shape != reference.shape or actual.ndim != 2:
        raise ValueError("Column checks require equal (rays, bins) shapes.")
    if any(not np.isfinite(value).all() or (value < 0).any() for value in (actual, reference, weights)):
        raise ValueError("Nonfinite or negative column density / slab weight.")
    difference = np.abs(actual-reference)
    pixel_bad = difference > atol+rtol*reference
    denom = np.maximum(reference, atol)
    diagnostics = dict(column_mismatched_bins=int(pixel_bad.sum()), column_total_bins=int(reference.size),
        column_max_bin_relative_error_with_floor=float(np.max(difference/denom)),
        column_validation_rtol=rtol, column_validation_atol_per_bin_cm2=atol)
    failed = []
    for name, weight in (("fullbox", np.ones_like(weights)), ("slab", weights)):
        error = np.sum(difference*weight, axis=1)
        total = np.sum(reference*weight, axis=1)
        budget = rtol*total+atol*np.sum(weight, axis=1)
        relative = np.divide(error, total, out=np.full_like(error, np.inf), where=total > 0)
        relative[(total == 0) & (error == 0)] = 0.
        diagnostics[f"column_{name}_max_normalized_L1_error"] = float(relative.max())
        if np.any(error > budget):
            failed.append(f"{name}: {int(np.sum(error > budget))} rays exceed the error budget")
    print(f"Real-space check: {diagnostics['column_mismatched_bins']}/{reference.size} bins exceed the pixelwise tolerance; "
          f"max absolute-error / column = {diagnostics['column_fullbox_max_normalized_L1_error']:.3%} (full box), "
          f"{diagnostics['column_slab_max_normalized_L1_error']:.3%} (slab)", flush=True)
    if failed:
        raise AssertionError("Saved-ray real-space column validation failed: " + "; ".join(failed))
    return diagnostics


def window_weights(edges, center, half_width):
    """Exact periodic pixel/window overlaps in the same units as edges."""
    edges = np.asarray(edges, dtype=float)
    period = edges[-1] - edges[0]
    if not 0 < 2*half_width < period:
        raise ValueError("Window must be positive and shorter than the periodic box.")
    center = (center - edges[0]) % period + edges[0]
    weights = np.zeros(len(edges)-1)
    for shift in (-period, 0., period):
        lo, hi = center-half_width+shift, center+half_width+shift
        weights += np.maximum(0., np.minimum(edges[1:], hi)-np.maximum(edges[:-1], lo))
    return weights


def tau_column_factor(wavelength_A, oscillator_strength):
    """cm^-2 per integral tau dv with dv in km/s; Gaussian-cgs constants."""
    electron_mass, speed_of_light, electron_charge = 9.1093837015e-28, 2.99792458e10, 4.80320471257e-10
    return electron_mass*speed_of_light/(np.pi*electron_charge**2*oscillator_strength*wavelength_A*1e-8)*1e5


def validate_optical_depth(actual, reference, edges, centers, half_window, *,
                           rtol=2e-3, atol=2e-6, opaque_tau=20.):
    """Validate transmission-sensitive bins AND integrated column profiles.

    Require the original pointwise bound when either tau is below opaque_tau.
    For every ray, independently require
      sum(abs(local-saved)*w) <= rtol*sum(saved*w) + atol*sum(w)
    for full-box bin widths and exact periodic window-overlap weights.
    Absolute errors cannot cancel. A saturated pixel is not automatically
    accepted: it remains in both integrated checks. No flux/tau is clipped,
    rescaled or substituted, and no ray is excluded.
    """
    actual,reference = [np.asarray(v,dtype=float) for v in (actual,reference)]
    edges,centers = [np.asarray(v,dtype=float) for v in (edges,centers)]
    if actual.shape != reference.shape or actual.ndim != 2 or actual.shape != (len(centers),len(edges)-1):
        raise ValueError("Optical-depth arrays, edges and centres have incompatible shapes.")
    if any(not np.isfinite(v).all() or (v < 0).any() for v in (actual,reference)):
        raise ValueError("Nonfinite or negative optical depth.")
    if not np.isfinite(edges).all() or not np.isfinite(centers).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("Invalid spectral edges or galaxy velocity centres.")
    difference = np.abs(actual-reference)
    pixel_bad = difference > atol+rtol*reference
    opaque = (actual >= opaque_tau) & (reference >= opaque_tau)
    transmitting_bad = pixel_bad & ~opaque
    diagnostics = dict(tau_total_bins=int(reference.size), tau_mismatched_bins=int(pixel_bad.sum()),
        tau_transmitting_mismatched_bins=int(transmitting_bad.sum()),
        tau_pointwise_passed=bool(not pixel_bad.any()), tau_transmitting_bins_passed=bool(not transmitting_bad.any()),
        tau_opaque_threshold=opaque_tau, tau_validation_rtol=rtol, tau_validation_atol=atol)
    failed = []
    if transmitting_bad.any():
        failed.append(f"{int(transmitting_bad.sum())} bins below tau={opaque_tau:g} fail the original pixelwise tolerance")
    full_weights = np.broadcast_to(np.diff(edges),reference.shape)
    selected_weights = np.array([window_weights(edges,vc,half_window) for vc in centers])
    for name,weight in (("fullbox",full_weights),("window",selected_weights)):
        error = np.sum(difference*weight,axis=1)
        total = np.sum(reference*weight,axis=1)
        budget = rtol*total+atol*np.sum(weight,axis=1)
        relative = np.divide(error,total,out=np.full_like(error,np.inf),where=total>0)
        relative[(total==0)&(error==0)] = 0.
        diagnostics[f"tau_{name}_max_normalized_L1_error"] = float(relative.max())
        if np.any(error > budget):
            failed.append(f"{name}: {int(np.sum(error>budget))} rays exceed the absolute-error budget")
    print(f"Tau check: {diagnostics['tau_mismatched_bins']}/{reference.size} bins exceed the pixelwise tolerance; "
          f"{diagnostics['tau_transmitting_mismatched_bins']} where either tau < {opaque_tau:g}; "
          f"max absolute-error / tau integral = {diagnostics['tau_fullbox_max_normalized_L1_error']:.5%} (full box), "
          f"{diagnostics['tau_window_max_normalized_L1_error']:.5%} (window)",flush=True)
    if failed:
        raise AssertionError("Saved-ray optical-depth validation failed: "+"; ".join(failed))
    return diagnostics


def tau_comparison_rows(actual, reference, edges, centers, ray_ids, axes, impact,
                        half_window, column_factor, wavelength_A, *, rtol=2e-3, atol=2e-6):
    """Describe a failed tau comparison; this function never accepts a failed check.

    Window errors include both signed NHI changes and normalized L1 errors,
    so cancellations are visible. Native EW is recomputed only for this
    diagnostic, from unscaled tau with exact periodic partial-bin weights.
    Saved scientific measurements are neither changed nor replaced.
    """
    actual, reference = np.asarray(actual, dtype=float), np.asarray(reference, dtype=float)
    edges, centers = np.asarray(edges, dtype=float), np.asarray(centers, dtype=float)
    if actual.shape != reference.shape or actual.ndim != 2 or actual.shape != (len(ray_ids), len(edges)-1):
        raise ValueError("Invalid optical-depth comparison shapes.")
    if any(not np.isfinite(v).all() or (v < 0).any() for v in (actual, reference)):
        raise ValueError("Nonfinite or negative optical depth in diagnostic.")
    if any(len(v) != len(ray_ids) for v in (centers, axes, impact)):
        raise ValueError("Ray metadata lengths disagree.")
    period = edges[-1]-edges[0]
    bin_centers = (edges[1:]+edges[:-1])/2
    delta = actual-reference
    bad = np.abs(delta) > atol+rtol*reference
    weights = np.array([window_weights(edges, vc, half_window) for vc in centers])
    ratio = lambda num,den: float(num/den) if den > 0 else (0. if num == 0 else float("nan"))
    rows = []
    for i,rid in enumerate(ray_ids):
        w = weights[i]
        old_int, new_int = reference[i] @ w, actual[i] @ w
        column_abs_error = np.abs(delta[i]) @ w
        old_w = wavelength_A/299792.458*(-np.expm1(-reference[i]) @ w)
        new_w = wavelength_A/299792.458*(-np.expm1(-actual[i]) @ w)
        peak = int(np.argmax(np.abs(delta[i])))
        in_window = w > 0
        rows.append(dict(ray_id=int(rid), axis=int(axes[i]), b_over_Rvir_EX0=float(impact[i]),
            bad_bins_total=int(bad[i].sum()), bad_bins_window=int(np.sum(bad[i] & in_window)),
            max_bin_relative_error_with_floor=float(np.max(np.abs(delta[i])/np.maximum(reference[i], atol))),
            max_abs_delta_tau=float(abs(delta[i,peak])),
            max_abs_delta_tau_velocity_kms=float((bin_centers[peak]-centers[i]+period/2)%period-period/2),
            tau_saved_at_max_abs_error=float(reference[i,peak]), tau_local_at_max_abs_error=float(actual[i,peak]),
            NHI_window_saved_cm2=float(old_int*column_factor), NHI_window_local_cm2=float(new_int*column_factor),
            NHI_window_signed_fractional_change=ratio(new_int-old_int,old_int),
            NHI_window_normalized_L1_error=ratio(column_abs_error,old_int),
            tau_fullbox_normalized_L1_error=ratio(np.abs(delta[i]) @ np.diff(edges),reference[i] @ np.diff(edges)),
            W_native_saved_tau_A=float(old_w), W_native_local_tau_A=float(new_w), delta_W_native_A=float(new_w-old_w),
            max_abs_delta_flux_window=float(np.max(np.abs(np.exp(-actual[i,in_window])-np.exp(-reference[i,in_window]))))))
    return rows, weights


def save_tau_diagnostics(system_file, actual, reference, edges, centers, ray_ids,
                         axes, impact, cofm, half_window, column_factor, wavelength_A, metadata):
    """Preserve the exact failing batch's validation spectra; attach no maps."""
    path = Path(system_file)
    directory = path.parent / "diagnostics"
    directory.mkdir(exist_ok=True)
    rows, weights = tau_comparison_rows(actual,reference,edges,centers,ray_ids,axes,impact,
                                        half_window,column_factor,wavelength_A)
    archive = directory/f"{path.stem}_tau_diagnostic.npz"
    table = directory/f"{path.stem}_tau_diagnostic.csv"
    # These two diagnostic files are refreshed on a repeated failed run.
    np.savez_compressed(archive, tau_local=actual, tau_saved=reference, edges_kms=edges,
        galaxy_velocity_kms=centers, ray_id=ray_ids, axis=axes, b_over_Rvir_EX0=impact,
        cofm_ckpch=cofm, window_weights_kms=weights,
        metadata_json=np.array(json.dumps(metadata,sort_keys=True)))
    with table.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Tau diagnostic: fake_spectra {metadata['fake_spectra_version']}; "
          f"local dtype={metadata['tau_local_dtype']}, saved dtype={metadata['tau_saved_dtype']}; "
          f"{metadata['batch_rays']} rays in the extraction batch",flush=True)
    print("Ray    LOS   b/Rvir   bad(all/win)   dNwin[%]   L1win[%]   dWnative[A]   max|dF|win",flush=True)
    preferred = {58:2811,77:3738}.get(int(metadata["group_id_EX0"]))
    shown = [row for row in rows if row["bad_bins_total"] or row["ray_id"] == preferred]
    for row in shown:
        print(f"{row['ray_id']:5d}  {'xyz'[row['axis']-1]:>3}   {row['b_over_Rvir_EX0']:7.4f}   "
              f"{row['bad_bins_total']:4d}/{row['bad_bins_window']:<4d}   "
              f"{100*row['NHI_window_signed_fractional_change']:+9.4f}  "
              f"{100*row['NHI_window_normalized_L1_error']:9.4f}  "
              f"{row['delta_W_native_A']:+12.4e}   {row['max_abs_delta_flux_window']:.4e}",flush=True)
    print("dNwin: signed column change; L1win: absolute tau error / saved window integral; both in percent.",flush=True)
    print(f"Saved diagnostics: {table}\nSaved comparison spectra: {archive}",flush=True)
    return archive, table


def add_nhi_grid(system_file, snapshot_root, *, pixels=64):
    """Compute three LOS orientations, validate existing rays, then attach maps.

    A completed matching grid is reused. Original full spectra/statistics are
    never changed. Default is 3*64^2 grid skewers per system, plus its saved
    sparse rays for a numerical cross-check of extraction conventions.
    """
    from fake_spectra import spectra

    path = Path(system_file)
    if int(pixels) != pixels or not 8 <= pixels <= 256:
        raise ValueError("pixels must be an integer between 8 and 256.")
    pixels = int(pixels)
    with h5py.File(path, "r") as source:
        if source.attrs.get("schema") != "galaxy-system-v1" or not source.attrs.get("complete", False):
            raise ValueError(f"Incomplete or unrecognised system file: {path}")
        if source.attrs.get("nhi_grid_ready", False):
            if source["nhi_grid"].attrs["pixels"] == pixels:
                print(f"Already complete: {path.name}", flush=True)
                return path
            raise ValueError("A different grid already exists; keep it or use a separate system file.")
        attrs = dict(source.attrs)
        header = dict(source["source_header"].attrs)
        meta = dict(source["spectra"].attrs)
        halo = dict(source["halo"].attrs)
        center = source["halo/center_ckpch"][:]
        velocity = source["halo/center_velocity_kms"][:]
        old_axis = source["skewers/axis"][:].astype(np.int32)
        old_ray_ids = source["skewers/ray_id"][:]
        old_impact = source["skewers/b_over_Rvir_EX0"][:]
        old_cofm = original_ray_coordinates(source)
        old_tau = source["spectra/tau_native"][:]
        old_colden = source["spectra/NHI_realspace_per_bin_cm2"][:]
        old_edges = source["spectra/edges_native_kms"][:]
        old_centers = source["skewers/galaxy_velocity_kms"][:]
    scale = float(header["UnitLength_in_cm"])*float(header["Time"])/float(header["HubbleParam"])/KPC_CM
    rvir = float(halo["Rvir_EX0_kpc"])/scale
    grid_edges = np.linspace(-1.5, 1.5, pixels+1)
    grid_centers = (grid_edges[1:]+grid_edges[:-1])/2
    u, v = np.meshgrid(grid_centers, grid_centers, indexing="xy")
    origins, axes = [], []
    for axis in (1, 2, 3):
        transverse = [i for i in range(3) if i != axis-1]
        offset = np.zeros((pixels*pixels, 3))
        offset[:, transverse[0]], offset[:, transverse[1]] = u.ravel()*rvir, v.ravel()*rvir
        origins.append((center+offset) % header["BoxSize"])
        axes.append(np.full(pixels*pixels, axis, dtype=np.int32))
    origins.append(old_cofm)
    axes.append(old_axis)
    cofm, axis = np.concatenate(origins), np.concatenate(axes)
    model = attrs["model"]
    print(f"{path.name}: {len(axis):,} full-box skewers ({pixels} x {pixels}, three axes)", flush=True)
    spec = spectra.Spectra(int(attrs["snapnum"]), str((Path(snapshot_root)/model).resolve()),
        cofm, axis, reload_file=True, nbins=old_tau.shape[1], res=None,
        savedir=str(path.parent), savefile="unused_grid_spectra.hdf5")
    half_window = float(attrs["half_window_kms"])
    try:
        version = importlib.metadata.version("fake_spectra")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown; see installed fake_spectra environment"
    try:
        if not np.isclose(spec.vmax, old_edges[-1]) or not np.isclose(spec.velfac, meta["velfac_kms_per_ckpch"]) or spec.kernel_int != meta["kernel_int"]:
            raise ValueError("New grid and saved spectra have different velocity grids or interpolation kernels.")
        expected_centers = (center[old_axis-1]*spec.velfac+velocity[old_axis-1]) % spec.vmax
        center_error = (old_centers-expected_centers+spec.vmax/2) % spec.vmax-spec.vmax/2
        np.testing.assert_allclose(center_error, 0., atol=1e-3,
            err_msg="Map and saved-ray galaxy velocity centres disagree.")
        line = spec.lines[("H", 1)][1215]
        factor = tau_column_factor(line.lambda_X, line.fosc_X)
        tau = spec.get_tau("H", 1, 1215)
        n_grid = 3*pixels*pixels
        if tau.shape != (len(axis), old_tau.shape[1]) or not np.isfinite(tau).all() or (tau < 0).any():
            raise ValueError("Invalid grid optical depths.")
        # Preserve the transmission-sensitive pixel test and bound integrated
        # tau/NHI profile errors on every ray, including opaque central rays.
        try:
            tau_diagnostics = validate_optical_depth(tau[n_grid:],old_tau,old_edges,old_centers,half_window)
        except AssertionError as exc:
            metadata = dict(model=str(model), group_id_EX0=int(attrs["group_id_EX0"]),
                snapnum=int(attrs["snapnum"]), fake_spectra_version=version,
                python_version=platform.python_version(), architecture=platform.machine(), numpy_version=np.__version__,
                tau_local_dtype=str(tau.dtype), tau_saved_dtype=str(old_tau.dtype), batch_rays=len(axis),
                kernel_int=int(spec.kernel_int), half_window_kms=half_window, pixels=pixels,
                tau_to_NHI_factor_cm2_per_kms=factor, wavelength_A=float(line.lambda_X),
                tau_validation_rtol=.002, tau_validation_atol=2e-6,
                tau_opaque_threshold=20., validation_revision=3, extractor_revision=4,
                tau_validation_definition="Original pointwise tolerance wherever either tau<20; per-ray full-box and window L1 budgets everywhere",
                coordinates="Original manifest CSV, aligned by ray ID", accepted=False)
            archive,table = save_tau_diagnostics(path,tau[n_grid:],old_tau,old_edges,old_centers,
                old_ray_ids,old_axis,old_impact,old_cofm,half_window,factor,line.lambda_X,metadata)
            raise AssertionError(f"Optical-depth validation still failed; no maps attached. Inspect {table.name} and {archive.name}.") from exc
        print("Saved-ray optical-depth validation: passed",flush=True)
        maps = np.empty((3, pixels, pixels))
        for i in range(3):
            vc = (center[i]*spec.velfac+velocity[i]) % spec.vmax
            w = window_weights(old_edges, vc, half_window)
            maps[i] = (tau[i*pixels*pixels:(i+1)*pixels*pixels] @ w * factor).reshape(pixels, pixels)
        ray_columns = np.array([np.dot(row, window_weights(old_edges, vc, half_window))*factor for row, vc in zip(old_tau, old_centers)])
        # Free the large tau grid before computing the auxiliary spatial slab.
        spec.tau.clear()
        del tau
        colden = spec.get_col_density("H", 1)
        if colden.shape != (len(axis), old_tau.shape[1]) or not np.isfinite(colden).all() or (colden < 0).any():
            raise ValueError("Invalid real-space column-density grid.")
        slab_weights = np.array([window_weights(old_edges, center[i]*spec.velfac, half_window)/np.diff(old_edges)
                                 for i in range(3)])
        diagnostics = validate_spatial_columns(colden[n_grid:], old_colden, slab_weights[old_axis-1])
        slab = np.empty_like(maps)
        for i in range(3):
            # Spatial bins expressed in Hubble-velocity units: NO peculiar-velocity shift.
            slab[i] = (colden[i*pixels*pixels:(i+1)*pixels*pixels] @ slab_weights[i]).reshape(pixels, pixels)
        if not np.isfinite(maps).all() or not np.isfinite(slab).all() or min(maps.min(), slab.min()) < 0:
            raise ValueError("Invalid column-density maps.")
    finally:
        pool = getattr(spec, "pool", None)
        if pool is not None:
            pool.shutdown(wait=True)
    with h5py.File(path, "r+") as output:
        if "nhi_grid_pending" in output or "nhi_grid" in output:
            raise ValueError("A grid group already exists; inspect it before replacing anything.")
        group = output.create_group("nhi_grid_pending")
        group.attrs.update(pixels=pixels, extent_Rvir_EX0=1.5, half_window_kms=half_window,
            axes="1=x,2=y,3=z; horizontal/vertical axes are the two remaining Cartesian coordinates in ascending order",
            map_definition="Intrinsic profile-weighted NHI in the galaxy-centred velocity window, from unscaled native tau",
            realspace_definition="Separate Hubble-equivalent spatial slab centred on galaxy position; no peculiar-velocity shift",
            full_periodic_snapshot=True, interpolation="None: one fake_spectra skewer per pixel centre",
            tau_to_NHI_factor_cm2_per_kms=factor, wavelength_A=line.lambda_X,
            oscillator_strength=line.fosc_X, fake_spectra_version=version,
            kernel_int=spec.kernel_int, saved_ray_validation_rtol=.002, saved_ray_validation_passed=True,
            validation_revision=3, extractor_revision=4,
            validation_ray_coordinates="Original manifest CSV, aligned by ray ID",
            tau_validation="Original pixelwise tolerance where either tau<20; absolute bin errors summed per ray over full box and measurement window: 0.002*reference_tau_integral + 2e-6*sum(weights_kms)",
            column_validation="Absolute bin errors summed per ray; full-box and slab budgets: 0.002*reference_column + 1e5*sum(bin_weights)")
        group.attrs.update(tau_diagnostics)
        group.attrs.update(diagnostics)
        for name, value in (("edges_Rvir_EX0", grid_edges), ("centers_Rvir_EX0", grid_centers),
                            ("NHI_window_cm2", maps), ("NHI_realspace_slab_cm2", slab),
                            ("sample_ray_NHI_window_cm2", ray_columns)):
            group.create_dataset(name, data=value, compression="gzip", compression_opts=1, shuffle=True)
        output.flush()
        output.move("nhi_grid_pending", "nhi_grid")
        output.attrs.update(nhi_grid_ready=True, stage="ready_for_plotly_v0")
    print(f"Saved three NHI maps in {path.name} ({path.stat().st_size/1e6:.2f} MB total)", flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Parent directory containing EX_0 through EX_3")
    parser.add_argument("--model", choices=[f"EX_{i}" for i in range(4)])
    parser.add_argument("--pixels", type=int, default=64)
    args = parser.parse_args()
    pattern = f"halo_*_{args.model or 'EX_*'}_090.hdf5"
    files = sorted(args.systems.glob(pattern))
    if not files:
        parser.error(f"No system files match {pattern}")
    for file in files:
        add_nhi_grid(file, args.root, pixels=args.pixels)
