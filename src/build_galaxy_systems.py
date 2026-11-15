"""Compact z=0 inputs for the requested 3D / NHI-map / spectrum viewer.

Builds one HDF5 per EX0-selected halo per model. Reuses the completed gas
cutouts, the original fake_spectra outputs, the existing spectrum display
cache and the saved EW table. Reads only stars/BHs from the USB snapshots.

Gas-cell centres: r <= 1.5 Rvir_EX0. Real stars: r <= 0.15 Rvir_EX0 and
GFM_StellarFormationTime > 0. BHs: r <= 1.5 Rvir_EX0. No subsampling.
Positions and equivalent-volume cell radii are physical kpc. Velocities are
peculiar velocities relative to the matched central, with the snapshot
particle velocity multiplied by sqrt(a); SubhaloVel is already in km/s.

Gas HI is the snapshot neutral fraction, explicitly labelled. SF temperatures
are saved as effective-EOS values with a separate boolean SF flag. Metallicity
is the dimensionless metal mass fraction (Z/Zsun also provided with Zsun=.0127).

Spectra retain the full periodic box. Native tau and spatially binned NHI are
copied from fake_spectra, whose colden/H/1 bins are NOT redshift-space bins.
The existing display-cache flux/noise arrays are preserved and original saved
EW statistics are copied by ray ID. The .bin is a float32 display cache, not a
replacement for the original science outputs. No old analysis is recomputed.

Dense NHI maps are added by add_galaxy_nhi_grids.py. The nhi_grid_ready=False flag
prevents treating sparse pierce points or a local particle projection as the
requested window-integrated skewer-grid map. Grid extraction adds that group
to these same system files before galaxy_system_viewer.py builds the HTML.

References: https://www.tng-project.org/data/docs/specifications/
https://github.com/sbird/fake_spectra/blob/master/fake_spectra/spectra.py
"""

from __future__ import annotations

import csv
import io
import json
import struct
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

KPC_CM = 3.0856775814913673e21
MSUN_G = 1.989e33  # Matches the snapshot's 1.989e43 g mass unit convention.
PROTON_G = 1.67262192369e-24
BOLTZMANN = 1.380649e-16
GRAVITY = 6.67430e-8


def _relative(position, center, box):
    return (np.asarray(position, dtype=float) - center + box / 2) % box - box / 2


def _put(group, name, values, unit=None, **attrs):
    values = np.asarray(values)
    options = dict(compression="gzip", compression_opts=1, shuffle=True) if values.size and values.ndim else {}
    dataset = group.create_dataset(name, data=values, **options)
    if unit is not None:
        dataset.attrs["unit"] = unit
    dataset.attrs.update(attrs)
    return dataset


def _text(group, name, value):
    return group.create_dataset(name, data=value, dtype=h5py.string_dtype("utf-8"))


def _read_rows(dataset, rows):
    """h5py needs sorted indices; restore the requested ray-ID order afterward."""
    rows = np.asarray(rows, dtype=np.int64)
    order = np.argsort(rows)
    return dataset[rows[order]][np.argsort(order)]


def _read_cache(path, halos):
    with Path(path).open("rb") as stream:
        prefix = stream.read(16)
        if len(prefix) != 16 or prefix[:8] != b"LYACGM01":
            raise ValueError("Expected the existing galaxy spectrum viewer .bin file.")
        size = struct.unpack("<Q", prefix[8:])[0]
        if not 2 <= size <= 128 * 1024**2:
            raise ValueError("Invalid spectrum-cache header length.")
        header = json.loads(stream.read(size))
        stride = int(header["record_floats"]) * 4
        if header["n_rows"] != len(header["rays"]) or Path(path).stat().st_size != 16 + size + stride * header["n_rows"]:
            raise ValueError("Spectrum-cache size disagrees with its index.")
        records, rays = {}, {}
        for row, ray in enumerate(header["rays"]):
            if int(ray["halo"]) not in halos:
                continue
            ray_id = int(ray["id"])
            if ray_id in rays:
                raise ValueError("Duplicate ray ID in the spectrum cache.")
            stream.seek(16 + size + row * stride)
            records[ray_id] = np.frombuffer(stream.read(stride), dtype="<f4").copy()
            rays[ray_id] = ray
    return header, rays, records


def _particle_samples(snapshot, targets, particle_type, units):
    """Scan stars or BHs once per model, extracting both galaxies together."""
    name = f"PartType{particle_type}"
    fields = ["Coordinates", "Velocities", "Masses", "ParticleIDs"]
    if particle_type == 4:
        fields += ["GFM_StellarFormationTime"]
        radius_key = "star_radius_ckpch"
    else:
        fields += ["BH_Mass"]
        radius_key = "gas_radius_ckpch"
    pieces = {halo: {field: [] for field in fields} for halo in targets}
    if name in snapshot:
        source = snapshot[name]
        missing = [field for field in fields if field not in source]
        if missing:
            raise ValueError(f"{name} is missing required fields: {missing}")
        for start in range(0, len(source["Coordinates"]), 262144):
            stop = min(start + 262144, len(source["Coordinates"]))
            xyz = source["Coordinates"][start:stop]
            real_star = source["GFM_StellarFormationTime"][start:stop] > 0 if particle_type == 4 else np.ones(len(xyz), dtype=bool)
            masks, deltas = {}, {}
            for halo, target in targets.items():
                delta = _relative(xyz, target["center"], units["box"])
                keep = real_star & (np.sum(delta**2, axis=1) <= target[radius_key]**2)
                if keep.any():
                    masks[halo], deltas[halo] = keep, delta[keep]
            if not masks:
                continue
            for field in fields:
                values = None if field == "Coordinates" else source[field][start:stop]
                for halo, keep in masks.items():
                    pieces[halo][field].append(deltas[halo] if field == "Coordinates" else values[keep])
    elif int(snapshot["Header"].attrs.get("NumPart_ThisFile", [0]*6)[particle_type]) != 0:
        raise ValueError(f"Header reports {name} particles but their group is absent.")
    result = {}
    for halo, columns in pieces.items():
        arrays = {}
        for field, parts in columns.items():
            shape = (0, 3) if field in ("Coordinates", "Velocities") else (0,)
            arrays[field] = np.concatenate(parts) if parts else np.empty(shape, dtype=np.uint64 if field == "ParticleIDs" else float)
        result[halo] = {
            "position_kpc": arrays["Coordinates"] * units["kpc"],
            "velocity_relative_kms": arrays["Velocities"] * units["velocity"] - targets[halo]["velocity"],
            "dynamical_mass_Msun": arrays["Masses"] * units["mass_Msun"],
            "particle_id": arrays["ParticleIDs"],
        }
        if particle_type == 4:
            result[halo]["formation_scale_factor"] = arrays["GFM_StellarFormationTime"]
        else:
            result[halo]["BH_mass_Msun"] = arrays["BH_Mass"] * units["mass_Msun"]
    return result


def _write_gas(output, source, target, units):
    gas = source["gas"]
    xyz = gas["RelativeCoordinates_ckpch"][:]
    keep = np.sum(xyz**2, axis=1) <= target["gas_radius_ckpch"]**2
    required = ("Masses", "Density", "InternalEnergy", "ElectronAbundance", "StarFormationRate",
                "Velocities", "GFM_Metallicity", "NeutralHydrogenAbundance")
    missing = [field for field in required if field not in gas]
    if missing:
        raise ValueError(f"Gas cutout lacks the requested viewer fields: {missing}")
    read = lambda name: gas[name][:][keep]
    mass, density = read("Masses").astype(float), read("Density").astype(float)
    if (mass <= 0).any() or (density <= 0).any() or not np.isfinite(mass + density).all():
        raise ValueError("Nonpositive/nonfinite gas mass or density prevents cell-radius calculation.")
    xh = gas["GFM_Metals"][:, 0][keep].astype(float) if "GFM_Metals" in gas else np.full(keep.sum(), .76)
    rho = density * units["density"]
    n_h = xh * rho / PROTON_G
    mu = 4 / (1 + 3*xh + 4*xh*read("ElectronAbundance"))
    temperature = (2/3) * read("InternalEnergy") * units["specific_energy"] * mu * PROTON_G / BOLTZMANN
    radius = np.cbrt(3 * mass / density / (4*np.pi)) * units["kpc"]
    group = output.create_group("gas")
    group.attrs.update(selection="Gas-cell centres inside a sphere", subsampled=False,
        neutral_fraction_source="Snapshot NeutralHydrogenAbundance", temperature_model="H/He mean-molecular-weight approximation")
    _put(group, "position_kpc", xyz[keep] * units["kpc"], "physical kpc relative to matched central")
    _put(group, "cell_radius_kpc", radius, "physical kpc", definition="Equivalent-volume sphere: (3 Masses / (4 pi Density))^(1/3)")
    _put(group, "nHI_cm3", n_h * read("NeutralHydrogenAbundance"), "cm^-3", source="snapshot")
    _put(group, "nH_cm3", n_h, "cm^-3")
    _put(group, "temperature_K", temperature, "K", star_forming_interpretation="Effective EOS temperature; consult star_forming flag")
    _put(group, "metal_mass_fraction", read("GFM_Metallicity"), "dimensionless")
    _put(group, "metallicity_solar", read("GFM_Metallicity") / .0127, "Z/Zsun", solar_metal_mass_fraction=.0127)
    _put(group, "velocity_relative_kms", read("Velocities") * units["velocity"] - target["velocity"], "km/s peculiar, relative to central")
    _put(group, "star_forming", read("StarFormationRate") > 0)
    _put(group, "mass_Msun", mass * units["mass_Msun"], "Msun")
    if "ParticleIDs" in gas:
        _put(group, "particle_id", read("ParticleIDs"))
    return int(keep.sum())


def build_galaxy_systems(code_root, snapshot_root, *, halos=(58, 77), half_window_kms=300., snr_resel=20.):
    """Package the current z=0 checkpoint into eight small files; no overwrite.

    Returns the output paths. Only the particle/saved-skewer stage is marked
    complete; the separate dense NHI grid stage remains explicitly absent.
    """
    code_root, snapshot_root = Path(code_root), Path(snapshot_root)
    data_root = code_root / "data/galaxy_absorption"
    full_root = code_root / "outputs/galaxy_absorption/full"
    output_root = data_root / "systems"
    halos = tuple(dict.fromkeys(int(halo) for halo in halos))
    if not halos or not np.isfinite([half_window_kms, snr_resel]).all() or min(half_window_kms, snr_resel) <= 0:
        raise ValueError("Specify halos, a positive half-window and positive S/N.")
    cache_path = full_root / "viewer/galaxy_spectrum_viewer_snap090.bin"
    header, cache_rays, cache_records = _read_cache(cache_path, halos)
    if int(header["snapnum"]) != 90 or header["cos_bins_per_resel"] != 2:
        raise ValueError("This step uses the saved z=0, two-bins-per-resolution-element checkpoint.")
    expected_models = [f"EX_{i}" for i in range(4)]
    if [model["key"] for model in header["models"]] != expected_models:
        raise ValueError("Unexpected model order in the existing spectrum cache.")
    measurements_path = full_root / "measurements_z0.csv.gz"
    saved_frames = []
    for chunk in pd.read_csv(measurements_path, chunksize=100000):
        selected = chunk.loc[chunk["group_id_EX0"].isin(halos)]
        if not selected.empty:
            saved_frames.append(selected)
    if not saved_frames:
        raise ValueError("No saved measurements for the selected halos.")
    measurements = pd.concat(saved_frames, ignore_index=True)
    settings = (full_root / "measurement_settings_z0.json").read_text()
    outputs = [output_root / f"halo_{halo:03d}_{model}_090.hdf5" for model in expected_models for halo in halos]
    existing = [path for path in outputs if path.exists() or path.with_suffix(".hdf5.tmp").exists()]
    if existing:
        raise FileExistsError(f"System file or unfinished temporary file already exists: {existing[0]}")
    output_root.mkdir(parents=True, exist_ok=True)

    for model_number, model_info in enumerate(header["models"]):
        model = model_info["key"]
        cutout_path = data_root / "cutouts" / f"galaxy_cutouts_{model}_090.hdf5"
        snapshot_path = snapshot_root / model / "snapshot_090.hdf5"
        catalog_path = snapshot_root / model / "groups_090.hdf5"
        spectra_path = data_root / "spectra" / f"galaxy_full_{model}_090.hdf5"
        with h5py.File(cutout_path, "r") as cuts, h5py.File(snapshot_path, "r") as snapshot, h5py.File(catalog_path, "r") as catalog, h5py.File(spectra_path, "r") as spectra:
            if not bool(cuts.attrs.get("complete", False)):
                raise ValueError(f"Incomplete gas cutout: {cutout_path}")
            h = cuts["source_header"].attrs
            a, hubble = float(h["Time"]), float(h["HubbleParam"])
            for key in ("Time", "HubbleParam", "BoxSize"):
                if not np.isclose(snapshot["Header"].attrs[key], h[key], rtol=1e-10):
                    raise ValueError(f"Snapshot/cutout header mismatch: {model}, {key}")
            units = dict(box=float(h["BoxSize"]), kpc=float(h["UnitLength_in_cm"])*a/hubble/KPC_CM,
                mass_g=float(h["UnitMass_in_g"])/hubble, mass_Msun=float(h["UnitMass_in_g"])/hubble/MSUN_G,
                density=float(h["UnitMass_in_g"])/float(h["UnitLength_in_cm"])**3*hubble**2/a**3,
                velocity=float(h["UnitVelocity_in_cm_per_s"])/1e5*np.sqrt(a),
                specific_energy=float(h["UnitVelocity_in_cm_per_s"])**2)
            if not np.isclose(a, header["scale_factor"]) or not np.isclose(hubble, header["hubble_param"]):
                raise ValueError("Cutout and spectrum cache cosmologies disagree.")
            targets = {}
            for halo in halos:
                source = cuts[f"halo_{halo}"]
                rvir0 = float(source.attrs["Rvir_EX0_ckpch"])
                if 1.5*rvir0 > float(source.attrs["half_width_ckpch"]):
                    raise ValueError("Existing cutout does not enclose the requested gas sphere.")
                group_id, sub_id = int(source.attrs["group_id_model"]), int(source.attrs["subhalo_id_model"])
                central = source["center_ckpch"][:]
                if not np.allclose(_relative(catalog["Subhalo/SubhaloPos"][sub_id], central, units["box"]), 0, atol=.01):
                    raise ValueError("Catalog central differs from the saved cutout central.")
                reference = header["halos"][str(halo)]
                if (group_id, sub_id) != (reference["groups"][model_number], reference["subhalos"][model_number]):
                    raise ValueError("Cutout and spectrum-cache matched IDs disagree.")
                targets[halo] = dict(center=central, velocity=source["center_velocity_kms"][:],
                    gas_radius_ckpch=1.5*rvir0, star_radius_ckpch=.15*rvir0,
                    group_id=group_id, sub_id=sub_id, rvir0=rvir0)
            print(f"{model}: reading real stars and BHs for {len(halos)} systems...", flush=True)
            stars = _particle_samples(snapshot, targets, 4, units)
            black_holes = _particle_samples(snapshot, targets, 5, units)
            meta = spectra["galaxy_metadata"]
            source_ids = meta["ray_id"][:]
            if len(np.unique(source_ids)) != len(source_ids):
                raise ValueError("Original spectra have duplicate ray IDs.")
            source_row = {int(ray): row for row, ray in enumerate(source_ids)}
            for halo, target in targets.items():
                source = cuts[f"halo_{halo}"]
                manifest = source["manifest_csv"].asstr()[()]
                rows = list(csv.DictReader(io.StringIO(manifest)))
                ray_ids = np.array([int(row["ray_id"]) for row in rows], dtype=np.int64)
                cached_ids = {ray_id for ray_id, ray in cache_rays.items() if int(ray["halo"]) == halo}
                if len(set(ray_ids)) != len(ray_ids) or set(ray_ids) != cached_ids:
                    raise ValueError("Cutout and cache ray IDs disagree.")
                indices = [source_row[int(ray)] for ray in ray_ids]
                raw_records = np.stack([cache_records[int(ray)] for ray in ray_ids])
                galaxy_velocity = np.array([cache_rays[int(ray)]["v"][model_number] for ray in ray_ids])
                stats = measurements.loc[measurements["model"].eq(model) & measurements["group_id_EX0"].eq(halo)]
                ew = {}
                for name, condition, seed in (("native", "native", -1), ("cos_clean", "lp1_clean", -1), ("cos_noisy", f"lp1_snr{snr_resel:g}", int(header["noise_seed"]))):
                    chosen = stats.loc[stats["condition"].eq(condition) & stats["noise_seed"].eq(seed) & stats["half_window_kms"].eq(half_window_kms)]
                    if chosen["ray_id"].duplicated().any() or set(chosen["ray_id"]) != set(ray_ids):
                        raise ValueError(f"Saved statistics do not cover {model}, halo {halo}, {condition}, window {half_window_kms}.")
                    ew[name] = chosen.set_index("ray_id").loc[ray_ids]
                output = output_root / f"halo_{halo:03d}_{model}_090.hdf5"
                temporary = output.with_suffix(".hdf5.tmp")
                with h5py.File(temporary, "x") as out:
                    out.attrs.update(schema="galaxy-system-v1", complete=False, nhi_grid_ready=False,
                        stage="particles_and_saved_skewers", model=model, snapnum=90, group_id_EX0=halo,
                        gas_radius_Rvir_EX0=1.5, star_radius_Rvir_EX0=.15, bh_radius_Rvir_EX0=1.5,
                        half_window_kms=half_window_kms, snr_resel=snr_resel, noise_seed=int(header["noise_seed"]),
                        source_cutout=str(cutout_path.resolve()), source_snapshot=str(snapshot_path.resolve()),
                        source_spectra=str(spectra_path.resolve()), source_display_cache=str(cache_path.resolve()),
                        source_measurements=str(measurements_path.resolve()))
                    out.create_group("source_header").attrs.update(h)
                    halo_meta = out.create_group("halo")
                    halo_meta.attrs.update(source.attrs)
                    mass200 = float(catalog["Group/Group_M_Crit200"][target["group_id"]]) * units["mass_g"]
                    radius200_kpc = float(catalog["Group/Group_R_Crit200"][target["group_id"]]) * units["kpc"]
                    if min(mass200, radius200_kpc) <= 0:
                        raise ValueError("M200c and R200c must be positive for V200.")
                    v200 = np.sqrt(GRAVITY * mass200 / (radius200_kpc*KPC_CM)) / 1e5
                    halo_meta.attrs.update(Rvir_EX0_kpc=target["rvir0"]*units["kpc"],
                        Rvir_model_kpc=float(source.attrs["Rvir_model_ckpch"])*units["kpc"],
                        M200c_model_Msun=mass200/MSUN_G, R200c_model_kpc=radius200_kpc,
                        V200_model_kms=v200, V200_definition="sqrt(G M200c_model / R200c_model)")
                    _put(halo_meta, "center_ckpch", target["center"], "ckpc/h")
                    _put(halo_meta, "center_velocity_kms", target["velocity"], "km/s peculiar")
                    gas_count = _write_gas(out, source, target, units)
                    for name, values in (("stars", stars[halo]), ("black_holes", black_holes[halo])):
                        group = out.create_group(name)
                        group.attrs["selection"] = "Geometric sphere about matched central; not a bound-membership cut"
                        if name == "stars":
                            group.attrs["wind_exclusion"] = "GFM_StellarFormationTime <= 0 excluded"
                        for field, array in values.items():
                            unit = "physical kpc" if field == "position_kpc" else "km/s peculiar relative to central" if field == "velocity_relative_kms" else "Msun" if field.endswith("Msun") else None
                            _put(group, field, array, unit)
                    rays = out.create_group("skewers")
                    _text(rays, "manifest_csv", manifest)
                    _put(rays, "ray_id", ray_ids)
                    axes = np.array([int(row["axis"]) for row in rows])
                    origins = np.array([[float(row[f"cofm_{c}_ckpch"]) for c in "xyz"] for row in rows])
                    offsets = _relative(origins, target["center"], units["box"])
                    np.testing.assert_allclose(offsets[np.arange(len(rows)), axes-1], 0, atol=.01)
                    _put(rays, "axis", axes, "1=x, 2=y, 3=z")
                    _put(rays, "offset_kpc", offsets*units["kpc"], "physical kpc")
                    _put(rays, "b_over_Rvir_EX0", [float(row["b_over_Rvir_EX0"]) for row in rows])
                    _put(rays, "galaxy_velocity_kms", galaxy_velocity, "km/s in original periodic spectral grid")
                    spectral = out.create_group("spectra")
                    spectral.attrs.update(full_periodic_box=True, flux_source="Existing float32 display cache",
                        flux_clipped=False, mean_flux_rescaled=False, sigma_flux=np.sqrt(2)/snr_resel,
                        cache_noise_seed=int(header["noise_seed"]))
                    spectral.attrs.update(meta.attrs)
                    velfac = float(meta.attrs["velfac_kms_per_ckpch"])
                    half_length = half_window_kms / velfac
                    spectral.attrs.update(window_hubble_half_length_cMpc_h=half_length/1000,
                        window_beyond_scene_halfwidth_cMpc_h=max(0., half_length-target["gas_radius_ckpch"])/1000,
                        spatial_window_note="Pure-Hubble equivalent; peculiar velocities change redshift-space membership")
                    _put(spectral, "tau_native", _read_rows(spectra["tau/H/1/1215"], indices), "dimensionless", frame="redshift space")
                    _put(spectral, "NHI_realspace_per_bin_cm2", _read_rows(spectra["colden/H/1"], indices), "cm^-2 per spatial bin", frame="real space; do not use galaxy peculiar velocity to centre these bins")
                    for cache_key, label in (("native", "native"), ("cos", "cos_clean")):
                        description = model_info[cache_key]
                        _put(spectral, f"flux_{label}", raw_records[:, description["offset"]:description["offset"]+description["count"]])
                        _put(spectral, f"edges_{cache_key}_kms", description["edges"], "km/s")
                    off, count = model_info["noise_offset"], model_info["cos"]["count"]
                    noise = raw_records[:, off:off+count]
                    _put(spectral, "unit_noise", noise, "unit standard deviation")
                    _put(spectral, "flux_cos_noisy", spectral["flux_cos_clean"][:].astype(float) + np.sqrt(2)/snr_resel*noise.astype(float))
                    statistics = out.create_group("statistics")
                    statistics.attrs["source"] = "Original saved measurements, copied by ray ID; not recomputed from display cache"
                    for label, frame in ew.items():
                        _put(statistics, f"W_{label}_A", frame["W_r_A"].to_numpy(), "Angstrom")
                        _put(statistics, f"sigma_W_{label}_A", frame["sigma_W_A"].to_numpy(), "Angstrom")
                    _text(statistics, "all_saved_measurements_csv", stats.to_csv(index=False))
                    _text(statistics, "measurement_settings_json", settings)
                    out.attrs["complete"] = True
                temporary.replace(output)
                print(f"{model}, halo {halo}: {gas_count:,} gas cells; {len(stars[halo]['particle_id']):,} real stars; "
                      f"{len(black_holes[halo]['particle_id'])} BHs; {len(ray_ids)} rays; V200={v200:.1f} km/s; "
                      f"{output.stat().st_size/1e6:.2f} MB\nSaved {output}", flush=True)
    return outputs
