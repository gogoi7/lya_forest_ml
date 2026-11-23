"""Compare independently selected galaxy populations at snapshots 090/086/080.

Reads new saved native spectra in batches, reuses the completed z=0 halo
measurements, and preserves each model's actual snapshot epoch and velocity
conversion. A fixed 1300-A LP1 velocity response is used at all redshifts;
this is a controlled comparison, not a wavelength-dependent COS simulation.
Output pixel count varies to retain approximately 2500/362 km/s sampling.
EX0 mass/type selections are defined anew at each epoch, not progenitor tracks.

Required new local inputs beneath CODE_ROOT:
  data/galaxy_absorption/spectra/galaxy_full_EX_{0..3}_{086,080}.hdf5
  outputs/galaxy_absorption/galaxy_matches_{086,080}.{csv,json}
Existing z=0 measurements, intrinsic-NHI settings, cohort and weights are read
only. Results go to outputs/galaxy_absorption/redshift_evolution/.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .galaxy_measurements import rest_ew
from .galaxy_random_control import exact_pair_counts
from .instrument import apply_cos_lsf, load_cos_lsf, resample_flux, resample_lsf

MODELS = [f"EX_{i}" for i in range(4)]
MASSES = ["11-11.5", "11.5-12", "12-12.5", ">=12.5"]
TYPES = ["low_sSFR", "star-forming"]
EW_METRICS = ["W_r_A", "fc_010", "fc_030"]
KEYS = ["group_id_EX0", "model", "half_window_kms", "b_bin"]
SETTINGS = ["condition", "noise_seed"]
TARGET_DV = 2500.0/362.0


def _weights(edges, centers, half_window):
    period = edges[-1]-edges[0]
    if not 0 < half_window <= period/2:
        raise ValueError("Velocity window must fit within one periodic box")
    c = (np.asarray(centers) % period)[:,None]
    result = np.zeros((len(c),len(edges)-1))
    for shift in (-period,0.,period):
        result += np.maximum(0., np.minimum(edges[1:]+shift,c+half_window)
                             - np.maximum(edges[:-1]+shift,c-half_window))
    return result


def _lp1_setup(lsf_path, saved):
    digest = hashlib.sha256(Path(lsf_path).read_bytes()).hexdigest()
    first = saved["lsf_by_model"]["EX_0"]
    for model in MODELS:
        info = saved["lsf_by_model"][model]
        for key in ("lsf_sha256", "lsf_wavelength_A", "lsf_dispersion_A_per_pixel"):
            if info[key] != first[key]:
                raise ValueError(f"Inconsistent original galaxy LSF setting: {model}, {key}")
    if digest != first["lsf_sha256"]:
        raise ValueError("LSF table differs from the original galaxy analysis")
    wavelengths, kernels = load_cos_lsf(lsf_path)
    where = np.flatnonzero(wavelengths == first["lsf_wavelength_A"])
    if len(where) != 1:
        raise ValueError("Original reference wavelength absent from LSF table")
    dv_lsf = 299792.458 * first["lsf_dispersion_A_per_pixel"] / first["lsf_wavelength_A"]
    return kernels[:,where[0]], float(dv_lsf)


def _forward(native, vmax, template):
    dv = vmax/native.shape[1]
    kernel = resample_lsf(template[0], template[1], dv)
    convolved, _ = apply_cos_lsf(native, dv, kernel)
    nout = max(2, int(np.rint(vmax/TARGET_DV)))
    flux, actual_dv = resample_flux(convolved, dv, nout)
    np.testing.assert_allclose(flux.mean(axis=1),native.mean(axis=1),rtol=0,atol=1e-11)
    return flux, np.linspace(0.,vmax,nout+1), actual_dv


def _read_manifest(f, model, snap):
    md = f["galaxy_metadata"]
    rows = pd.read_csv(io.StringIO(md["manifest_csv"].asstr()[()]))
    tau = f["tau/H/1/1215"]
    if tau.ndim != 2 or len(rows) != len(tau) or f["colden/H/1"].shape != tau.shape:
        raise ValueError(f"{model}/{snap}: incomplete spectra or manifest")
    np.testing.assert_array_equal(rows.ray_id,md["ray_id"][:])
    if rows.ray_id.duplicated().any() or not rows.model.eq(model).all() or not rows.snapnum.eq(snap).all():
        raise ValueError(f"{model}/{snap}: duplicate IDs or wrong model/snapshot")
    if int(md.attrs["snapnum"]) != snap or str(md.attrs["model"]) != model:
        raise ValueError("Spectrum metadata disagrees with requested model/snapshot")
    if not rows.groupby(["group_id_EX0","b_bin","axis"]).size().eq(4).all():
        raise ValueError("Expected four rays per halo/annulus/axis")
    if not rows.groupby("group_id_EX0").size().eq(48).all():
        raise ValueError("Expected 48 rays per halo")
    header = f["Header"].attrs
    z, box, hubble = [float(header[k]) for k in ("redshift","box","hubble")]
    a = 1./(1.+z)
    vmax, velfac = [float(md.attrs[k]) for k in ("vmax_kms","velfac_kms_per_ckpch")]
    if not np.isfinite([z,a,box,hubble,vmax,velfac]).all() or min(a,box,hubble,vmax,velfac) <= 0:
        raise ValueError("Invalid spectrum epoch or velocity conversion")
    np.testing.assert_allclose(vmax,box*velfac,rtol=1e-8,atol=0)
    for field,value in (("scale_factor_model",a),("redshift_model",z)):
        if field in rows:
            np.testing.assert_allclose(rows[field],value,rtol=1e-8,atol=1e-10)
    epoch = dict(snapnum=snap,model=model,redshift=z,scale_factor=a,
                 box_ckpch=box,hubble=hubble,vmax_kms=vmax,velfac_kms_per_ckpch=velfac,
                 n_rays=len(rows),n_halos=rows.group_id_EX0.nunique(),
                 n_pixels_native=tau.shape[1],dv_native_kms=vmax/tau.shape[1])
    return rows, epoch


def _measure_file(path, model, snap, saved, factor, template, block_size, *, tau_scale=1.0):
    if not np.isfinite(tau_scale) or tau_scale <= 0:
        raise ValueError("tau_scale must be finite and positive")
    ew_frames, nhi_frames = [], []
    with h5py.File(path,"r") as f:
        rows, epoch = _read_manifest(f,model,snap)
        vmax = epoch["vmax_kms"]
        tau_set = f["tau/H/1/1215"]
        edges = np.linspace(0.,vmax,tau_set.shape[1]+1)
        centers = (epoch["velfac_kms_per_ckpch"]*rows.galaxy_los_ckpch.to_numpy()
                   + rows.galaxy_vlos_kms.to_numpy()) % vmax
        noise_rng = {s:np.random.default_rng([s,int(model[-1])]) for s in saved["noise_seeds"]}
        for start in range(0,len(rows),block_size):
            stop = min(start+block_size,len(rows))
            tau = np.asarray(tau_set[start:stop],dtype=float)
            if not np.isfinite(tau).all() or (tau < 0).any():
                raise ValueError(f"{model}/{snap}: invalid native optical depths")
            native = np.exp(-tau_scale * tau)
            lp1, lp1_edges, actual_dv = _forward(native,vmax,template)
            noise = {s:rng.standard_normal(lp1.shape) for s,rng in noise_rng.items()}
            base = rows.iloc[start:stop][["ray_id","group_id_EX0","b_bin"]].copy()
            base["model"] = model
            v = centers[start:stop]
            for width in saved["half_windows_kms"]:
                column = factor * np.sum(tau*_weights(edges,v,width),axis=1)
                if not np.isfinite(column).all() or (column <= 0).any():
                    raise ValueError("Window NHI must be positive for the log-column statistic")
                nf = base.copy()
                nf["half_window_kms"] = width
                nf["NHI_window_cm2"], nf["log10_NHI_window"] = column, np.log10(column)
                nhi_frames.append(nf)
                entries = [("native",-1,rest_ew(native,edges,v,width)),
                           ("lp1_clean",-1,rest_ew(lp1,lp1_edges,v,width))]
                for seed in saved["noise_seeds"]:
                    for snr in saved["snr_resel"]:
                        entries.append((f"lp1_snr{snr:g}",seed,
                            rest_ew(lp1+np.sqrt(2.)/snr*noise[seed],lp1_edges,v,width)))
                for condition,seed,ew in entries:
                    frame = base.copy()
                    frame["half_window_kms"], frame["condition"], frame["noise_seed"] = width, condition, seed
                    frame["W_r_A"] = ew
                    frame["covered_010"], frame["covered_030"] = ew >= .1, ew >= .3
                    ew_frames.append(frame)
        epoch.update(n_pixels_lp1=lp1.shape[1],dv_lp1_kms=actual_dv)
    print(f"{snap:03d} {model}: z={epoch['redshift']:.8f}; {len(rows):,} rays; "
          f"{epoch['n_pixels_native']} native → {epoch['n_pixels_lp1']} COS pixels",flush=True)
    ew, nhi = pd.concat(ew_frames,ignore_index=True), pd.concat(nhi_frames,ignore_index=True)
    halo = ew.groupby(KEYS+SETTINGS,observed=True).agg(
        W_r_A=("W_r_A","mean"),fc_010=("covered_010","mean"),
        fc_030=("covered_030","mean"),n_rays=("ray_id","size")).reset_index()
    nhi_halo = nhi.groupby(KEYS,observed=True).agg(
        mean_log10_NHI_window=("log10_NHI_window","mean"),n_rays=("ray_id","size")).reset_index()
    if not halo.n_rays.eq(12).all() or not nhi_halo.n_rays.eq(12).all():
        raise ValueError("Expected 12 rays per halo/annulus")
    return ew,nhi,halo,nhi_halo,rows,epoch


def _pair_and_cohort(manifests, epochs, match_root, snap):
    ref = manifests["EX_0"].set_index("ray_id").sort_index()
    reference_epoch = epochs[0]
    for model,rows in manifests.items():
        other = rows.set_index("ray_id").sort_index()
        pd.testing.assert_index_equal(ref.index,other.index)
        for key in ("group_id_EX0","b_bin","axis","type_EX0","mass_bin"):
            np.testing.assert_array_equal(ref[key],other[key])
        for key in ("b_over_Rvir_EX0","M200c_EX0_Msun","Rvir_EX0_ckpch"):
            np.testing.assert_allclose(ref[key],other[key],rtol=1e-8,atol=0)
    for epoch in epochs:
        for key in ("box_ckpch","hubble"):
            np.testing.assert_allclose(epoch[key],reference_epoch[key],rtol=1e-8,atol=0)
        if abs(epoch["scale_factor"]/reference_epoch["scale_factor"]-1) > .001:
            raise ValueError("Model epochs differ by more than the declared 0.1% guard")
    meta = ref.drop_duplicates("group_id_EX0").set_index("group_id_EX0")[["mass_bin","type_EX0","M200c_EX0_Msun"]]
    meta["logM200c"] = np.log10(meta.M200c_EX0_Msun)
    info = json.loads((match_root/f"galaxy_matches_{snap:03d}.json").read_text())
    if int(info["snapnum"]) != snap or set(info["common_group_ids_EX0"]) != set(meta.index):
        raise ValueError("Extracted halo cohort disagrees with completed matching")
    matches = pd.read_csv(match_root/f"galaxy_matches_{snap:03d}.csv")
    matched = matches.loc[matches.group_id.isin(meta.index) & matches.model.isin(MODELS[1:]) & matches.status.eq("accepted")]
    offsets = matched.pivot(index="group_id",columns="model",values="center_sep_Rvir_EX0").reindex(index=meta.index,columns=MODELS[1:])
    if not np.isfinite(offsets.to_numpy()).all():
        raise ValueError("Missing accepted-match offset")
    for model in MODELS[1:]:
        actual = manifests[model].drop_duplicates("group_id_EX0").set_index("group_id_EX0")
        expected = matched.loc[matched.model.eq(model)].set_index("group_id").loc[actual.index]
        np.testing.assert_array_equal(actual.group_id_model,expected.matched_group_id)
        np.testing.assert_array_equal(actual.subhalo_id_model,expected.matched_subhalo_id)
    meta["retained"] = ~offsets.gt(1.).any(axis=1)
    return meta


def _wide(halo, nhi):
    for frame,grouping in ((halo,KEYS[:3]+SETTINGS),(nhi,KEYS[:3])):
        if not frame.n_rays.eq(12).all() or set(frame.b_bin)!=set(range(4)):
            raise ValueError("Expected 12 rays in each of four saved annuli")
        if not frame.groupby(grouping).size().eq(4).all():
            raise ValueError("A halo/model/setting is missing an annulus")
    ew_long = halo.melt(id_vars=KEYS+SETTINGS,value_vars=EW_METRICS,var_name="metric",value_name="value")
    nhi_long = nhi[KEYS+["mean_log10_NHI_window"]].rename(columns={"mean_log10_NHI_window":"value"})
    nhi_long = nhi_long.assign(condition="intrinsic",noise_seed=-1,metric="log10_NHI_window")
    data = pd.concat([ew_long,nhi_long],ignore_index=True)
    data["region"] = data.b_bin.map(lambda b:f"annulus_{b}")
    outer = data.loc[data.b_bin.isin([2,3])].copy()
    outer["value"] *= outer.b_bin.map({2:5/12,3:7/12})
    grouping = ["group_id_EX0","model","half_window_kms",*SETTINGS,"metric"]
    outer = outer.groupby(grouping,as_index=False).value.sum().assign(region="outer")
    data = pd.concat([data,outer],ignore_index=True)
    names = ["metric","half_window_kms",*SETTINGS,"region","model"]
    result = data.pivot(index="group_id_EX0",columns=names,values="value").sort_index().sort_index(axis=1)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Missing paired halo/model/setting measurements")
    if set(result.columns.get_level_values("model")) != set(MODELS):
        raise ValueError("Expected all four models")
    return result


def _strata(path):
    target = pd.read_csv(path,index_col=0).target_weight.astype(float)
    if not np.isfinite(target).all() or (target<=0).any() or not np.isclose(target.sum(),1.):
        raise ValueError("Invalid fixed original mass weights")
    result = []
    for interval,weight in target.items():
        match = re.fullmatch(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\)",str(interval))
        if not match:
            raise ValueError(f"Unknown saved mass interval: {interval}")
        result.append((float(match[1]),float(match[2]),float(weight)))
    return result


def _summarize(wide, meta, strata, n_boot, seed):
    if set(wide.index) != set(meta.index) or not meta.index.is_unique:
        raise ValueError("Halo measurements and cohort metadata disagree")
    retained = meta.retained.astype(str).str.lower().map({"true":True,"false":False})
    if retained.isna().any():
        raise ValueError("Invalid saved retained flags")
    reference = wide.columns.get_indexer([(*c[:-1],"EX_0") for c in wide.columns])
    if (reference<0).any():
        raise ValueError("A paired statistic lacks its EX0 reference")
    rng = np.random.default_rng(seed)
    profiles, contrasts, support = [], [], []
    def estimate(ids):
        x = wide.loc[ids].to_numpy()
        n = len(x)
        counts = rng.multinomial(n,np.full(n,1./n),size=n_boot)
        return x.mean(axis=0),counts@x/n
    def result(point,boot,cohort,selection,n,status):
        frame = wide.columns.to_frame(index=False)
        frame["cohort"], frame["selection"], frame["n_halos"], frame["status"] = cohort,selection,n,status
        frame["mean"] = point
        frame["ci_low_mean"],frame["ci_high_mean"] = np.quantile(boot,[.025,.975],axis=0)
        delta = point-point[reference]
        draws = boot-boot[:,reference]
        frame["mean_delta"] = delta
        frame["ci_low_delta"],frame["ci_high_delta"] = np.quantile(draws,[.025,.975],axis=0)
        return frame,delta,draws
    for cohort,ids in (("full",wide.index),("offset_cut",wide.index[retained.reindex(wide.index)])):
        current = meta.loc[ids]
        specifications = {"all_halos":[(ids,1.,"all")]}
        specifications.update({f"mass_{mass}":[(current.index[current.mass_bin.eq(mass)],1.,mass)] for mass in MASSES})
        for kind in TYPES:
            specifications[f"std_{kind}"] = [(current.index[current.type_EX0.eq(kind)&current.logM200c.ge(lo)&current.logM200c.lt(hi)],weight,f"[{lo}, {hi})") for lo,hi,weight in strata]
        type_results = {}
        for selection,groups in specifications.items():
            for members,weight,label in groups:
                support.append(dict(cohort=cohort,selection=selection,stratum=label,
                                    n_halos=len(members),target_weight=weight))
            n = sum(len(members) for members,_,_ in groups)
            if any(len(members)<2 for members,_,_ in groups):
                missing = wide.columns.to_frame(index=False)
                missing["cohort"],missing["selection"],missing["n_halos"] = cohort,selection,n
                missing["status"] = "unsupported_stratum_lt2"
                for name in ("mean","ci_low_mean","ci_high_mean","mean_delta","ci_low_delta","ci_high_delta"):
                    missing[name] = np.nan
                profiles.append(missing)
                print(f"  {cohort}/{selection}: insufficient fixed-stratum support; reported as missing",flush=True)
                continue
            point,boot = np.zeros(wide.shape[1]),np.zeros((n_boot,wide.shape[1]))
            for members,weight,_ in groups:
                p,b = estimate(members)
                point += weight*p
                boot += weight*b
            frame,delta,draws = result(point,boot,cohort,selection,n,"ok")
            profiles.append(frame)
            if selection.startswith("std_"):
                type_results[selection] = (delta,draws)
        frame = wide.columns.to_frame(index=False)
        frame["cohort"] = cohort
        if len(type_results)==2:
            low,sf = [type_results[f"std_{kind}"] for kind in TYPES]
            frame["mean_contrast"] = low[0]-sf[0]
            frame["ci_low"],frame["ci_high"] = np.quantile(low[1]-sf[1],[.025,.975],axis=0)
            frame["status"] = "ok"
        else:
            frame["mean_contrast"],frame["ci_low"],frame["ci_high"] = np.nan,np.nan,np.nan
            frame["status"] = "unsupported_type_standardization"
        contrasts.append(frame)
    return pd.concat(profiles,ignore_index=True),pd.concat(contrasts,ignore_index=True),pd.DataFrame(support)


def _forecasts(profiles, full_root):
    frames = [pd.read_csv(full_root/"forecast_outer_exact_binomial_z0.csv").assign(snapnum=90,redshift_EX0=0.)]
    selected = profiles.loc[profiles.snapnum.ne(90)&profiles.region.eq("outer")&profiles.metric.eq("fc_030")
        &profiles.condition.eq("lp1_snr20")&profiles.noise_seed.eq(42)&profiles.half_window_kms.eq(300)
        &profiles.selection.ne("all_halos")]
    rows = []
    for key,group in selected.groupby(["snapnum","redshift_EX0","cohort","selection"]):
        common = dict(zip(["snapnum","redshift_EX0","cohort","selection"],key))
        group = group.set_index("model")
        for model in MODELS[1:]:
            base = dict(**common,model=model,n_sim_halos=int(group.loc[model,"n_halos"]),
                        p0=float(group.loc["EX_0","mean"]),p1=float(group.loc[model,"mean"]),alpha_requested=.05)
            if not group.status.eq("ok").all():
                rows.extend([dict(**base,target_power=power,N_pairs=None,status="unsupported_selection") for power in (.8,.95)])
            else:
                rows.extend([dict(**base,**r) for r in exact_pair_counts(base["p0"],base["p1"])])
    frames.append(pd.DataFrame(rows))
    return pd.concat(frames,ignore_index=True)


def _plot(profiles, contrasts, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    base = profiles.loc[profiles.region.eq("outer")&profiles.half_window_kms.eq(300)]
    observed = base.loc[base.condition.eq("lp1_snr20")&base.noise_seed.eq(42)]
    type_contrast = contrasts.loc[contrasts.region.eq("outer")&contrasts.half_window_kms.eq(300)
                                 &contrasts.condition.eq("lp1_snr20")&contrasts.noise_seed.eq(42)]
    colors = ["#0072B2","#009E73","#D55E00","#CC79A7"]
    paths = []
    def curve(ax,frame,color,point="mean_delta",low="ci_low_delta",high="ci_high_delta",scale=1.):
        for cohort,style in (("full","-"),("offset_cut","--")):
            rows = frame.loc[frame.cohort.eq(cohort)].sort_values("redshift_EX0")
            ax.plot(rows.redshift_EX0,scale*rows[point],style,color=color,marker="o" if cohort=="full" else None,ms=4)
            if cohort=="full":
                ax.fill_between(rows.redshift_EX0,scale*rows[low],scale*rows[high],color=color,alpha=.13,linewidth=0)
    def finish(fig,axes,stem,title,handles):
        for ax in np.asarray(axes).ravel():
            ax.axhline(0,color=".5",lw=.8)
            ax.set_xticks([0.,.1,.27],["0","0.10","0.27"])
            ax.set_xlabel("EX0 reference redshift")
            ax.grid(axis="y",alpha=.15)
        fig.suptitle(title)
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.065),ncol=min(4,len(handles)),frameon=False)
        fig.text(.5,.018,"Outer CGM: 0.5–1 Rvir,EX0. Solid: full cohort; dashed: offset cut. Bands: pointwise 95% halo-bootstrap intervals.\nIndependent EX0-selected populations at each epoch; one simulation box; no progenitor tracking.",ha="center",fontsize=9)
        fig.tight_layout(rect=[0,.18,1,.94])
        for ext in ("png","pdf"):
            path = output/f"{stem}.{ext}"
            fig.savefig(path,dpi=180,bbox_inches="tight")
            paths.append(path)
        plt.close(fig)
    fig,axes = plt.subplots(2,3,figsize=(12,8),sharex=True,sharey="row")
    for j,model in enumerate(MODELS[1:]):
        for i,(metric,scale,label) in enumerate((("W_r_A",1.,r"$\Delta\langle W_r\rangle$ [Å]"),
                                                ("fc_030",100.,r"$\Delta f_c(W_r\geq0.30\,\mathrm{\AA})$ [pp]"))):
            for mass,color in zip(MASSES,colors):
                rows = observed.loc[observed.model.eq(model)&observed.metric.eq(metric)&observed.selection.eq(f"mass_{mass}")]
                curve(axes[i,j],rows,color,scale=scale)
            if i==0:
                axes[i,j].set_title(f"{model} − EX_0")
            if j==0:
                axes[i,j].set_ylabel(label)
    finish(fig,axes,"outer_feedback_vs_redshift","Fixed COS LP1 response | S/N 20 | seed 42 | ±300 km/s",
           [Line2D([],[],color=c,label=f"log M200c: {m}") for c,m in zip(colors,MASSES)])
    fig,axes = plt.subplots(2,3,figsize=(12,8),sharex=True,sharey="row")
    for j,model in enumerate(MODELS[1:]):
        for kind,color in zip(TYPES,(colors[0],colors[2])):
            rows = observed.loc[observed.model.eq(model)&observed.metric.eq("W_r_A")&observed.selection.eq(f"std_{kind}")]
            curve(axes[0,j],rows,color)
        rows = type_contrast.loc[type_contrast.model.eq(model)&type_contrast.metric.eq("W_r_A")]
        curve(axes[1,j],rows,"#5B4B8A",point="mean_contrast",low="ci_low",high="ci_high")
        axes[0,j].set_title(f"{model} − EX_0")
    axes[0,0].set_ylabel("Mass-standardized EW response [Å]")
    axes[1,0].set_ylabel("Response: low-sSFR − star-forming [Å]")
    finish(fig,axes,"outer_type_response_vs_redshift","Original fixed mass weights | Fixed COS LP1 | S/N 20 | ±300 km/s",
           [Line2D([],[],color=c,label=k) for c,k in zip((colors[0],colors[2],"#5B4B8A"),(*TYPES,"Type contrast"))])
    fig,axes = plt.subplots(1,3,figsize=(12,4.8),sharey=True)
    for model,ax in zip(MODELS[1:],axes):
        for mass,color in zip(MASSES,colors):
            rows = base.loc[base.model.eq(model)&base.metric.eq("log10_NHI_window")&base.selection.eq(f"mass_{mass}")]
            curve(ax,rows,color)
        ax.set_title(f"{model} − EX_0")
    axes[0].set_ylabel(r"$\Delta\langle\log_{10} N_{\mathrm{HI}}^{\mathrm{win}}\rangle$ [dex]")
    finish(fig,axes,"outer_intrinsic_nhi_vs_redshift","Intrinsic window columns | ±300 km/s",
           [Line2D([],[],color=c,label=f"log M200c: {m}") for c,m in zip(colors,MASSES)])
    return paths


def run_redshift_comparison(code_root, lsf_path, n_boot=5000, seed=42, block_size=512):
    """Run once all eight new HDF5 files and both matching CSV/JSON pairs exist."""
    root = Path(code_root)
    source = root/"data/galaxy_absorption/spectra"
    match_root = root/"outputs/galaxy_absorption"
    full = match_root/"full"
    output = match_root/"redshift_evolution"
    required = [source/f"galaxy_full_{m}_{s:03d}.hdf5" for s in (86,80) for m in MODELS]
    required += [match_root/f"galaxy_matches_{s:03d}.{ext}" for s in (86,80) for ext in ("csv","json")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Transfer the completed extraction products first:\n"+"\n".join(missing))
    if n_boot<2 or block_size<1:
        raise ValueError("Use n_boot >= 2 and block_size >= 1")
    saved = json.loads((full/"measurement_settings_z0.json").read_text())
    expected = dict(tau_multiplier=1.,clean_noise_seed=-1,flux_clipped=False,
                    independent_noise_between_models=True,same_standard_noise_across_snr=True,
                    noise_sigma_flux="sqrt(2) / SNR_resel",continuum="known exactly")
    for key,value in expected.items():
        if saved[key] != value:
            raise ValueError(f"Unexpected saved galaxy setting: {key}")
    if saved["W_cuts_A"] != [.1,.3]:
        raise ValueError("Expected the established 0.1/0.3-A covering thresholds")
    template = _lp1_setup(lsf_path,saved)
    nhi_settings = json.loads((full/"intrinsic_nhi/intrinsic_nhi_settings_z0.json").read_text())
    factor = float(nhi_settings["tau_to_NHI_factor_cm2_per_kms"])
    if not np.isfinite(factor) or factor<=0:
        raise ValueError("Invalid saved native-tau column factor")
    strata = _strata(full/"mass_standardized_weights_z0.csv")
    all_profiles,all_contrasts,all_support,all_epochs = [],[],[],[]
    output.mkdir(parents=True,exist_ok=True)
    for snap in (90,86,80):
        destination = output/f"snap{snap:03d}"
        destination.mkdir(exist_ok=True)
        epochs,manifests = [],{}
        if snap==90:
            halo = pd.read_csv(full/"halo_measurements_z0.csv")
            nhi_halo = pd.read_csv(full/"intrinsic_nhi/intrinsic_nhi_halo_measurements_z0.csv")
            meta = pd.read_csv(full/"center_offset_cohort_z0.csv",index_col="group_id_EX0")
            for model in MODELS:
                with h5py.File(source/f"galaxy_full_{model}_090.hdf5","r") as f:
                    rows,epoch = _read_manifest(f,model,90)
                if abs(epoch["redshift"]) > 1e-6:
                    raise ValueError("The saved z=0 reference is not at z=0")
                epoch.update(n_pixels_lp1=362,dv_lp1_kms=epoch["vmax_kms"]/362)
                epochs.append(epoch)
                manifests[model] = rows
            np.testing.assert_allclose(epochs[0]["vmax_kms"],2500.,rtol=1e-8)
            print("090: reusing completed EW/NHI halo measurements",flush=True)
        else:
            halo_frames,nhi_halo_frames = [],[]
            for model in MODELS:
                ew,nhi,hh,nh,rows,epoch = _measure_file(source/f"galaxy_full_{model}_{snap:03d}.hdf5",
                    model,snap,saved,factor,template,block_size)
                ew.to_csv(destination/f"measurements_{model}.csv.gz",index=False)
                nhi.to_csv(destination/f"intrinsic_nhi_{model}.csv.gz",index=False)
                halo_frames.append(hh)
                nhi_halo_frames.append(nh)
                manifests[model] = rows
                epochs.append(epoch)
                del ew,nhi
            halo,nhi_halo = pd.concat(halo_frames,ignore_index=True),pd.concat(nhi_halo_frames,ignore_index=True)
            meta = _pair_and_cohort(manifests,epochs,match_root,snap)
            halo.to_csv(destination/"halo_measurements.csv",index=False)
            nhi_halo.to_csv(destination/"intrinsic_nhi_halo_measurements.csv",index=False)
            meta.to_csv(destination/"cohort.csv",index_label="group_id_EX0")
        wide = _wide(halo,nhi_halo)
        print(f"{snap:03d}: {len(meta)} halos; {int(meta.retained.astype(str).str.lower().eq('true').sum())} after offset cut; bootstrapping",flush=True)
        profiles,contrasts,support = _summarize(wide,meta,strata,n_boot,seed+snap)
        zref = epochs[0]["redshift"]
        for frame in (profiles,contrasts,support):
            frame["snapnum"],frame["redshift_EX0"] = snap,zref
        all_profiles.append(profiles)
        all_contrasts.append(contrasts)
        all_support.append(support)
        all_epochs.extend(epochs)
    profiles = pd.concat(all_profiles,ignore_index=True)
    contrasts = pd.concat(all_contrasts,ignore_index=True)
    support = pd.concat(all_support,ignore_index=True)
    epochs = pd.DataFrame(all_epochs)
    forecasts = _forecasts(profiles,full)
    for name,frame in (("profiles",profiles),("type_contrasts",contrasts),("support",support),
                       ("epochs",epochs),("forecasts",forecasts)):
        frame.to_csv(output/f"{name}.csv",index=False)
    metadata = dict(schema_version=1,snapshots=[90,86,80],galaxy_measurement_settings=saved,
        tau_multiplier=1.,tau_to_NHI_factor_cm2_per_kms=factor,
        instrument="Fixed original 1300-A LP1 velocity response across epochs; controlled comparison, not wavelength-specific COS forward modeling",
        target_pixel_spacing_kms=TARGET_DV,actual_sampling="Per model in epochs.csv; nearest integer pixel count preserving full box length",
        galaxy_velocity="Each model's velfac * LOS position + central peculiar velocity, periodically wrapped",
        reference_definitions="EX0 halo mass, galaxy type and Rvir at each snapshot; independent selections, no progenitor tracking",
        epoch_convention="Model-specific a and z from spectrum Header; paired results plotted at EX0 reference z; permitted |a/a_EX0-1| <= .001",
        primary_cohort="All commonly matched halos",sensitivity="Union of center offsets >1 EX0 Rvir removed at each snapshot",
        standardization_strata=strata,unsupported_strata="Any fixed stratum with fewer than 2 halos yields missing standardized results; no adaptive reweighting",
        outer_annular_weights={"2":5/12,"3":7/12},bootstrap_draws=n_boot,bootstrap_seed_rule="seed + snapnum",
        seed=seed,bootstrap="Whole halos, shared across paired models/metrics/radii/settings; independently within fixed type/mass strata",
        uncertainty="Pointwise 95% intervals conditional on this box; no cosmic-variance estimate or cross-epoch difference significance",
        forecasts="Exact one-sided alpha=.05 count test; fixed empirical probabilities; N80/N95 capped at 100000; z=0 forecasts reused",
        completed_z0_products_modified=False)
    (output/"settings.json").write_text(json.dumps(metadata,indent=2)+"\n")
    figures = _plot(profiles,contrasts,output)
    print(f"Saved redshift comparison in {output}",flush=True)
    return dict(profiles=profiles,type_contrasts=contrasts,support=support,epochs=epochs,
                forecasts=forecasts,figures=figures,output_dir=output)
