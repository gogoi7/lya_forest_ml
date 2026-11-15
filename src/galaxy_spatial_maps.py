"""Physical gas slices through a matched galaxy and one stored sightline.

For notebooks/03_experiments.ipynb; reads extract_galaxy_cutouts.py products.
The two slice axes are the LOS and the transverse direction from the galaxy
to the ray. The galaxy is at (0, 0); the ray is the line y=b/Rvir_EX0.

Each pixel samples the nearest 3-D mesh-generating point: a piecewise-constant
Voronoi slice, without smoothing or projection. Pixels are masked whenever
an omitted point outside the cutout cube could be nearer. Pixel resolution
does not increase the simulation resolution.

Density uses UnitMass/UnitLength**3 * h**2/a**3. Hydrogen mass fractions come
from GFM_Metals[:, 0], falling back to 0.76 if absent. Temperature uses the
usual H/He mean-molecular-weight approximation (neglecting metal corrections),
with that hydrogen fraction and ElectronAbundance. Specific internal energy
is multiplied by UnitVelocity**2, without any additional scale-factor term.
Star-forming cells remain in the geometry and total-H map, but their T and
snapshot-HI values are masked. Zero HI remains a valid zero in the physical
arrays; it is masked in log maps.

These are local number-density slices, NOT projected column densities or
an assignment of absorption to individual cells. Snapshot HI fractions need
not equal the fractions used internally by fake_spectra. Spectra still span
the full periodic box; no spectra or equivalent widths are recomputed here.

References:
https://www.tng-project.org/data/docs/specifications/#parttype0
https://www.tng-project.org/data/docs/faq/#gen6
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree


PROTON_G = 1.67262192369e-24
BOLTZMANN_CGS = 1.380649e-16
KPC_CM = 3.0856775814913673e21

MODELS = (
    ("EX_0", "EX0 | Fiducial TNG"),
    ("EX_1", "EX1 | Extreme AGN"),
    ("EX_2", "EX2 | Extreme stellar winds"),
    ("EX_3", "EX3 | No feedback"),
)
FIELDS = (
    ("nH", r"$\log_{10}[n_{\rm H}\,/\,{\rm cm}^{-3}]$", "viridis"),
    ("temperature", r"$\log_{10}[T\,/\,{\rm K}]$", "magma"),
    ("nHI", r"$\log_{10}[n_{\rm HI,snapshot}\,/\,{\rm cm}^{-3}]$", "cividis"),
)


def physical_gas_fields(header, density, internal_energy, electrons,
                        hydrogen_fraction, neutral_fraction=None):
    """Convert raw snapshot arrays; leave SF masking to the slice renderer."""
    a, h = float(header["Time"]), float(header["HubbleParam"])
    length = float(header["UnitLength_in_cm"])
    mass = float(header["UnitMass_in_g"])
    velocity = float(header["UnitVelocity_in_cm_per_s"])
    if not np.all(np.isfinite([a, h, length, mass, velocity])) or min(
        a, h, length, mass, velocity
    ) <= 0:
        raise ValueError("Snapshot scale factor, h and unit factors must be positive.")

    xh = np.asarray(hydrogen_fraction, dtype=float)
    rho = np.asarray(density, dtype=float) * mass / length**3 * h**2 / a**3
    n_h = xh * rho / PROTON_G
    mu = 4.0 / (1.0 + 3.0 * xh + 4.0 * xh * np.asarray(electrons))
    temperature = (
        (2.0 / 3.0) * np.asarray(internal_energy, dtype=float)
        * velocity**2 * mu * PROTON_G / BOLTZMANN_CGS
    )
    n_hi = (
        np.full_like(n_h, np.nan) if neutral_fraction is None
        else n_h * np.asarray(neutral_fraction, dtype=float)
    )
    return {"nH": n_h, "temperature": temperature, "nHI": n_hi}


def load_gas_cutout(path, halo_id):
    """Load one halo, its embedded ray manifest and a reusable spatial index."""
    path = Path(path)
    with h5py.File(path, "r") as handle:
        if not bool(handle.attrs.get("complete", False)):
            raise ValueError(f"Incomplete cutout: {path}")
        header = dict(handle["source_header"].attrs)
        halo = handle[f"halo_{int(halo_id)}"]
        gas = halo["gas"]
        xyz = gas["RelativeCoordinates_ckpch"][:]
        xh_source = "GFM_Metals[:, 0]" if "GFM_Metals" in gas else "constant 0.76"
        xh = gas["GFM_Metals"][:, 0] if "GFM_Metals" in gas else np.full(len(xyz), 0.76)
        neutral = gas["NeutralHydrogenAbundance"][:] if "NeutralHydrogenAbundance" in gas else None
        values = physical_gas_fields(
            header, gas["Density"][:], gas["InternalEnergy"][:],
            gas["ElectronAbundance"][:], xh, neutral,
        )
        rows = list(csv.DictReader(io.StringIO(halo["manifest_csv"].asstr()[()])))
        rays = {int(row["ray_id"]): row for row in rows}
        if len(rays) != len(rows):
            raise ValueError(f"Duplicate ray IDs in {path}, halo {halo_id}")
        result = {
            "model": str(handle.attrs["model"]), "halo_id": int(halo_id),
            "snapnum": int(handle.attrs["snapnum"]), "header": header,
            "meta": dict(halo.attrs), "center": halo["center_ckpch"][:],
            "rays": rays, "xyz_ckpch": xyz, "values": values,
            "star_forming": gas["StarFormationRate"][:] > 0,
            "hydrogen_fraction_source": xh_source,
            "has_snapshot_HI": neutral is not None,
        }
    if len(xyz) == 0:
        raise ValueError(f"No gas cells in {path}, halo {halo_id}")
    result["tree"] = cKDTree(xyz)
    return result


def sample_ray_slice(cutout, ray_id, *, pixels=320, extent_rvir=1.5):
    """Sample the plane containing both the galaxy and the selected ray.

    Output maps are log10 values with shape (vertical, LOS). Ray lookup is
    by ID, never array row. All lengths on the grid use the EX0 radius.
    """
    pixels = int(pixels)
    if pixels < 8 or not np.isfinite(extent_rvir) or extent_rvir <= 0:
        raise ValueError("Use pixels >= 8 and a positive finite extent_rvir.")
    row = cutout["rays"][int(ray_id)]
    if int(row["group_id_EX0"]) != cutout["halo_id"] or row["model"] != cutout["model"]:
        raise ValueError("Ray manifest does not match the cutout halo/model.")
    axis = int(row["axis"]) - 1
    if axis not in (0, 1, 2):
        raise ValueError("Manifest axis must be 1=x, 2=y or 3=z.")
    box = float(cutout["header"]["BoxSize"])
    origin = np.array([float(row[f"cofm_{c}_ckpch"]) for c in "xyz"])
    transverse = (origin - cutout["center"] + box / 2) % box - box / 2
    if abs(transverse[axis]) > 0.01:
        raise ValueError("Stored ray is not centred along the galaxy's LOS coordinate.")
    transverse[axis] = 0.0
    b = float(np.linalg.norm(transverse))
    if not np.isclose(b, float(row["b_ckpch"]), atol=0.01, rtol=0):
        raise ValueError("Ray offset disagrees with its manifest impact parameter.")
    los = np.eye(3)[axis]
    bhat = transverse / b if b > 0 else np.eye(3)[(axis + 1) % 3]
    rvir = float(cutout["meta"]["Rvir_EX0_ckpch"])
    half_width = float(cutout["meta"]["half_width_ckpch"])
    if extent_rvir * rvir >= half_width:
        raise ValueError("Keep the slice extent strictly inside the cutout half-width.")
    step = 2.0 * extent_rvir / pixels
    coordinate = -extent_rvir + (np.arange(pixels) + 0.5) * step
    xx, yy = np.meshgrid(coordinate, coordinate, indexing="xy")
    points = rvir * (xx.ravel()[:, None] * los + yy.ravel()[:, None] * bhat)
    distance, index = cutout["tree"].query(points)

    # Every omitted mesh point is outside the cube. If our closest included
    # point is nearer than the cube boundary, no omitted point can win.
    boundary_distance = np.min(half_width - np.abs(points), axis=1)
    supported = (boundary_distance > 0) & (distance < boundary_distance)
    star_forming = cutout["star_forming"][index]
    maps = {}
    for field, _, _ in FIELDS:
        values = cutout["values"][field][index]
        keep = supported & np.isfinite(values) & (values > 0)
        if field in ("temperature", "nHI"):
            keep &= ~star_forming
        image = np.full(len(index), np.nan)
        image[keep] = np.log10(values[keep])
        maps[field] = image.reshape(pixels, pixels)

    header = cutout["header"]
    kpc_factor = float(header["UnitLength_in_cm"]) / KPC_CM * float(header["Time"]) / float(header["HubbleParam"])
    return {
        "maps": maps, "ray_id": int(ray_id), "halo_id": cutout["halo_id"],
        "model": cutout["model"], "axis": axis + 1, "b_over_rvir": b / rvir,
        "rvir_kpc": rvir * kpc_factor, "extent_rvir": float(extent_rvir),
        "type_EX0": str(cutout["meta"]["type_EX0"]),
        "logm_EX0": float(np.log10(cutout["meta"]["M200c_EX0_Msun"])),
        "supported_fraction": float(supported.mean()),
        "star_forming_pixels": (supported & star_forming).reshape(pixels, pixels),
        "has_snapshot_HI": cutout["has_snapshot_HI"],
    }


def plot_example_slices(cutout_root, *, examples=((58, 2811), (77, 3738)),
                        snapnum=90, pixels=320, extent_rvir=1.5,
                        output_dir=None, limits=None):
    """Return one 3x4 figure per example, with shared scales across examples.

    ``limits`` optionally maps nH/temperature/nHI to (log_min, log_max).
    Otherwise use pooled 1st/99th pixel percentiles, rounded out to 0.5 dex.
    This is display scaling only. Colorbar extensions mark values beyond it.
    Optional PNG/PDF output contains these spatial diagnostics, not spectra.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.patches import Circle

    cutout_root = Path(cutout_root)
    examples = tuple((int(h), int(r)) for h, r in examples)
    if not examples:
        raise ValueError("Supply at least one (halo_id, ray_id) example.")
    slices = []
    for halo_id, ray_id in examples:
        panels = []
        for model, _ in MODELS:
            path = cutout_root / f"galaxy_cutouts_{model}_{snapnum:03d}.hdf5"
            cutout = load_gas_cutout(path, halo_id)
            if cutout["snapnum"] != snapnum or cutout["model"] != model:
                raise ValueError(f"Snapshot/model mismatch in {path}")
            panel = sample_ray_slice(cutout, ray_id, pixels=pixels, extent_rvir=extent_rvir)
            panels.append(panel)
            print(f"{model}, halo {halo_id}, ray {ray_id}: "
                  f"{100 * panel['supported_fraction']:.1f}% boundary-safe pixels; "
                  f"hydrogen={cutout['hydrogen_fraction_source']}; "
                  f"snapshot HI={'available' if panel['has_snapshot_HI'] else 'absent'}")
        if any(p["axis"] != panels[0]["axis"] or not np.isclose(
            p["b_over_rvir"], panels[0]["b_over_rvir"], atol=1e-5, rtol=0
        ) for p in panels[1:]):
            raise ValueError("Selected models do not describe the same paired ray.")
        slices.append(panels)

    scales = {} if limits is None else dict(limits)
    for field, _, _ in FIELDS:
        values = np.concatenate([p["maps"][field].ravel() for group in slices for p in group])
        values = values[np.isfinite(values)]
        if field not in scales:
            if values.size:
                low, high = np.percentile(values, [1, 99])
                low, high = np.floor(low * 2) / 2, np.ceil(high * 2) / 2
                scales[field] = (low, max(high, low + 0.5))
            else:
                scales[field] = (0.0, 1.0)
        low, high = scales[field]
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError(f"Invalid log color limits for {field}: {scales[field]}")

    figures = []
    for (halo_id, ray_id), panels in zip(examples, slices):
        ref = panels[0]
        fig, axes = plt.subplots(3, 4, figsize=(15.2, 10.5), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.07, right=0.875, bottom=0.105, top=0.875, wspace=0.06, hspace=0.12)
        halo_type = "Low-sSFR" if ref["type_EX0"] == "low_sSFR" else ref["type_EX0"]
        fig.suptitle(
            f"{halo_type} | EX0 halo {halo_id} | ray {ray_id}\n"
            f"log M200c = {ref['logm_EX0']:.3f} | b/Rvir,EX0 = {ref['b_over_rvir']:.4f} | "
            f"LOS = {'xyz'[ref['axis'] - 1]} | Rvir,EX0 = {ref['rvir_kpc']:.1f} physical kpc",
            fontsize=14, y=0.975,
        )
        halo_extent = [-extent_rvir, extent_rvir, -extent_rvir, extent_rvir]
        for row, (field, label, cmap_name) in enumerate(FIELDS):
            cmap = plt.get_cmap(cmap_name).copy()
            cmap.set_bad("#d9dfe3")
            for col, (panel, (_, title)) in enumerate(zip(panels, MODELS)):
                ax = axes[row, col]
                im = ax.imshow(panel["maps"][field], origin="lower", extent=halo_extent,
                               cmap=cmap, vmin=scales[field][0], vmax=scales[field][1],
                               interpolation="nearest", aspect="equal")
                effects = [pe.Stroke(linewidth=2.4, foreground="#17212b", alpha=0.65), pe.Normal()]
                circle = Circle((0, 0), 1, fill=False, edgecolor="white", linewidth=1.1, linestyle=":")
                circle.set_path_effects(effects)
                ax.add_patch(circle)
                line = ax.axhline(panel["b_over_rvir"], color="white", linewidth=1.2, linestyle="--")
                line.set_path_effects(effects)
                ax.plot(0, 0, "+", color="white", markersize=8, markeredgewidth=1.2, path_effects=effects)
                ax.set_xlim(-extent_rvir, extent_rvir)
                ax.set_ylim(-extent_rvir, extent_rvir)
                ax.tick_params(labelsize=9)
                if row == 0:
                    ax.set_title(title, fontsize=11, pad=9)
                if col == 0:
                    ax.set_ylabel(r"Transverse distance / $R_{\rm vir,EX0}$", fontsize=10)
                if row == 2:
                    ax.set_xlabel(r"LOS distance / $R_{\rm vir,EX0}$", fontsize=10)
                if not np.isfinite(panel["maps"][field]).any():
                    ax.text(0.5, 0.5, "No unmasked values", transform=ax.transAxes, ha="center", color="#263747")
            position = axes[row, -1].get_position()
            cax = fig.add_axes([0.895, position.y0, 0.014, position.height])
            cb = fig.colorbar(im, cax=cax, extend="both")
            cb.set_label(label, fontsize=11)
            cb.ax.tick_params(labelsize=9)
        fig.text(0.07, 0.055,
                 "Thin slices through galaxy and ray. Dashed line: sightline; dotted circle: EX0 virial radius; cross: matched central.\n"
                 "Grey: masked star-forming T/HI, invalid log values, or uncertain cutout boundary. Shared scales across models and both examples.",
                 fontsize=9, color="#425563", va="top")
        fig.text(0.07, 0.015, "Local snapshot gas only; the absorption spectra traverse the full periodic box.", fontsize=9, color="#425563")
        if output_dir is not None:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            stem = f"spatial_slices_halo{halo_id}_ray{ray_id}_snap{snapnum:03d}"
            for suffix in ("png", "pdf"):
                path = destination / f"{stem}.{suffix}"
                fig.savefig(path, dpi=170, facecolor="white")
                print("Saved:", path)
        figures.append(fig)
    return figures
