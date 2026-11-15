"""Plotly v0: offline 3D particles, genuine NHI grids and paired spectra.

One standalone HTML per EX0-selected halo, using its four compact HDF5 files.
No server, no snapshot access, no volume rendering and no particle subsampling.
V0 selects rays with a dropdown. Click-to-select is deliberately left for v1.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from plotly.offline import get_plotlyjs

MODEL_LABELS = ["Fiducial TNG", "Extreme AGN", "Extreme stellar winds", "No feedback"]
COLORS = ["#3978c6", "#d15b41", "#2c9b74", "#995bb0"]


def _clean(value):
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(v) for v in value]
    return value


def _log(values):
    values = np.asarray(values, dtype=float)
    result = np.full_like(values, np.nan)
    np.log10(values, out=result, where=values > 0)
    return np.round(result, 4)


def _read_model(path, index):
    with h5py.File(path, "r") as file:
        if not file.attrs.get("complete", False) or not file.attrs.get("nhi_grid_ready", False):
            raise ValueError(f"{path.name}: run add_galaxy_nhi_grids first; a local projection is not a window-integrated map.")
        if file.attrs["model"] != f"EX_{index}":
            raise ValueError("Unexpected model order.")
        halo = dict(file["halo"].attrs)
        rvir = float(halo["Rvir_EX0_kpc"])
        gas, rays, spec, grid = (file[name] for name in ("gas", "skewers", "spectra", "nhi_grid"))
        # All arrays remain in the order recorded in this model's ray_id dataset.
        model = dict(key=f"EX_{index}", label=MODEL_LABELS[index], color=COLORS[index],
            halo_id=int(file.attrs["group_id_EX0"]), group_id=int(halo["group_id_model"]),
            type=str(halo["type_EX0"]), logm=float(np.log10(halo["M200c_EX0_Msun"])),
            rvir_kpc=rvir, v200=float(halo["V200_model_kms"]),
            half_window=float(file.attrs["half_window_kms"]), snr=float(file.attrs["snr_resel"]),
            seed=int(file.attrs["noise_seed"]), scale_factor=float(file["source_header"].attrs["Time"]),
            hubble_param=float(file["source_header"].attrs["HubbleParam"]),
            half_length=float(spec.attrs["window_hubble_half_length_cMpc_h"]),
            beyond=float(spec.attrs["window_beyond_scene_halfwidth_cMpc_h"]),
            gas=dict(xyz=np.round(gas["position_kpc"][:]/rvir, 6), radius=np.round(gas["cell_radius_kpc"][:]/rvir, 6),
                lognhi=_log(gas["nHI_cm3"][:]), logt=_log(gas["temperature_K"][:]),
                Z=np.round(gas["metallicity_solar"][:], 5), sf=gas["star_forming"][:].astype(int),
                velocity=np.round(gas["velocity_relative_kms"][:], 2)),
            stars=np.round(file["stars/position_kpc"][:]/rvir, 6),
            bh=np.round(file["black_holes/position_kpc"][:]/rvir, 6),
            bh_mass=file["black_holes/BH_mass_Msun"][:],
            ray_ids=rays["ray_id"][:], axes=rays["axis"][:],
            offsets=np.round(rays["offset_kpc"][:]/rvir, 7), b=rays["b_over_Rvir_EX0"][:],
            vc=rays["galaxy_velocity_kms"][:],
            native_edges=spec["edges_native_kms"][:], cos_edges=spec["edges_cos_kms"][:],
            native=spec["flux_native"][:], cos=spec["flux_cos_clean"][:], noisy=spec["flux_cos_noisy"][:],
            W={name:file[f"statistics/W_{name}_A"][:] for name in ("native", "cos_clean", "cos_noisy")},
            sigmaW=file["statistics/sigma_W_cos_noisy_A"][:],
            map_centers=grid["centers_Rvir_EX0"][:], maps=_log(grid["NHI_window_cm2"][:]),
            map_definition=str(grid.attrs["map_definition"]))
    return model


def build_system_viewer(system_dir, output_dir, *, halo=58, preferred_ray=None):
    """Build one self-contained HTML; all four models and rays are embedded."""
    system_dir, output_dir = Path(system_dir), Path(output_dir)
    models = [_read_model(system_dir/f"halo_{halo:03d}_EX_{i}_090.hdf5", i) for i in range(4)]
    base = models[0]
    ray_ids = base["ray_ids"].tolist()
    for model in models:
        if len(model["ray_ids"]) != len(ray_ids) or len(np.unique(model["ray_ids"])) != len(ray_ids) or set(model["ray_ids"]) != set(ray_ids):
            raise ValueError("Model ray IDs disagree.")
        if (model["half_window"], model["snr"], model["seed"], model["halo_id"]) != (base["half_window"], base["snr"], base["seed"], base["halo_id"]):
            raise ValueError("System files have incompatible measurement settings.")
        for key in ("rvir_kpc", "scale_factor", "hubble_param"):
            np.testing.assert_allclose(model[key], base[key], rtol=1e-7)
        np.testing.assert_allclose(model["map_centers"], base["map_centers"])
        row = {int(rid):i for i,rid in enumerate(model["ray_ids"])}
        order = [row[rid] for rid in ray_ids]
        for key in ("ray_ids", "axes", "offsets", "b", "vc", "native", "cos", "noisy", "sigmaW"):
            model[key] = model[key][order]
        model["W"] = {key:values[order] for key,values in model["W"].items()}
        np.testing.assert_array_equal(model["axes"], base["axes"])
        np.testing.assert_allclose(model["offsets"], base["offsets"], atol=2e-6)
        np.testing.assert_allclose(model["b"], base["b"], rtol=1e-6)
    if preferred_ray is None:
        preferred_ray = {58:2811, 77:3738}.get(halo, ray_ids[0])
    if preferred_ray not in ray_ids:
        raise ValueError(f"Ray {preferred_ray} is absent from halo {halo}.")
    limits = {}
    for field in ("lognhi", "logt"):
        values = np.concatenate([model["gas"][field][model["gas"]["sf"] == 0] if field == "logt"
                                 else model["gas"][field] for model in models])
        values = values[np.isfinite(values)]
        limits[field] = [float(np.floor(values.min())), float(np.ceil(values.max()))] if len(values) else [0.,1.]
        if limits[field][0] == limits[field][1]:
            limits[field][1] += 1
    map_values = np.concatenate([model["maps"].ravel() for model in models])
    finite = map_values[np.isfinite(map_values)]
    map_range = [float(np.floor(finite.min())), float(np.ceil(finite.max()))] if len(finite) else [12.,20.]
    if map_range[0] == map_range[1]:
        map_range[1] += 1
    payload = _clean(dict(models=models, ray_ids=ray_ids, selected=ray_ids.index(preferred_ray), limits=limits, map_range=map_range))
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    page = HTML.replace("__DATA__", encoded).replace("__PLOTLY__", get_plotlyjs())
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir/f"galaxy_system_halo{halo:03d}_snap090.html"
    target.write_text(page, encoding="utf-8")
    print(f"Saved {target} ({target.stat().st_size/1e6:.1f} MB; offline, all four models)")
    return target


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Galaxy absorption · spatial viewer</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#1e3044;font:14px/1.5 system-ui,sans-serif}main{max-width:1600px;margin:auto;padding:24px}h1{margin:0;font-size:26px;font-weight:650}h2{font-size:17px;margin:0 0 4px}p{margin:4px 0 12px}.muted{color:#53667b;font-size:12px}.topline{font-size:11px;text-transform:uppercase;letter-spacing:.14em;color:#526c89}.toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:16px 0}.models{display:flex;gap:6px;flex-wrap:wrap}button,select{background:white;border:1px solid #bdc9d6;border-radius:6px;padding:8px 10px;color:inherit;font:inherit}button{cursor:pointer}button.active{background:#183e65;border-color:#183e65;color:white}label{display:flex;align-items:center;gap:7px}.card{background:white;border:1px solid #dce3eb;border-radius:10px;padding:16px;margin-bottom:18px}.split{display:grid;grid-template-columns:minmax(380px,.92fr) minmax(550px,1.3fr);gap:18px}.plot3d{height:560px}.maps{height:560px}.spectra{height:680px}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}th,td{text-align:right;padding:7px 14px;border-bottom:1px solid #e7ecf2}th:first-child,td:first-child{text-align:left}.foot{font-size:12px;color:#53667b;margin-top:8px}.error{color:#a22424;white-space:pre-wrap}#status{font-size:12px;color:#53667b}@media(max-width:1080px){.split{grid-template-columns:1fr}.maps{height:650px}}@media(max-width:600px){main{padding:12px}.maps{height:600px}.plot3d{height:440px}h1{font-size:21px}.card{padding:9px}}
</style><script>__PLOTLY__</script></head><body><main>
<div class="topline">Galaxy-centred Lyα · Plotly v0</div><h1 id="title"></h1><p id="subtitle" class="muted"></p>
<div class="toolbar"><div class="models" id="model-buttons"></div><label>Gas colour <select id="field"><option value="lognhi">log nHI [cm⁻³]</option><option value="logt">log T [K]</option></select></label><label>Skewer <select id="ray"></select></label></div>
<p id="status">Loading embedded data…</p>
<div class="split"><section class="card"><h2>3D particles and sightlines</h2><p id="scene-caption" class="muted"></p><div id="scene" class="plot3d"></div><p id="depth-note" class="foot"></p><p class="foot">All gas-cell centres within 1.5 Rvir,EX0 are shown. Marker diameter is proportional to cell radius in screen space; points are not physical spheres. White stars exclude wind particles. Magenta diamonds mark BHs. The wire sphere is Rvir,EX0. Grey gas has an effective star-forming temperature or an unavailable colour value.</p></section>
<section class="card"><h2>Window-integrated NHI</h2><p class="muted">Matched full-box skewer grids · common colour scale · circles are Rvir,EX0 · selected pierce point outlined in white</p><div id="maps" class="maps"></div><p class="foot">NHI(window) is the intrinsic profile-weighted column in the same galaxy-centred velocity window as W, integrated from unscaled native optical depth. It includes peculiar velocities and line broadening. It is not inferred from COS flux or projected from the local gas cutout.</p></section></div>
<section class="card"><div class="toolbar" style="margin-top:0"><h2 style="margin-right:auto">Selected skewer · four models</h2><label><input type="checkbox" id="noise"> Show saved COS + noise</label></div><p class="muted">Native (thin grey), COS (model colour), noisy COS (faint). Blue shading: measurement window. Grey shading: ±V200 for each model, computed from its M200c and R200c.</p><div id="spectra" class="spectra"></div><div id="stats" class="table-wrap"></div><p class="foot">W and its noise uncertainty are copied from the saved measurements. No new mean-flux matching or flux clipping is applied. Spectral curves retain the saved display-cache precision.</p></section>
<p class="foot">V0 uses the skewer dropdown. Click-to-select linking is reserved for v1. Particle quantities describe snapshot gas; the skewer maps use the original fake_spectra ionization prescription. Galaxy type, spatial normalization and reference mass are defined in EX0.</p>
</main><script id="system-data" type="application/json">__DATA__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('system-data').textContent), M=D.models;
let currentModel=0, currentRay=D.selected, field='lognhi', busy=Promise.resolve();
const config={responsive:true,displaylogo:false,toImageButtonOptions:{format:'png',scale:2}}, axes=['x','y','z'];
const finite=v=>v!==null&&Number.isFinite(v), fmt=(v,n=3)=>finite(v)?v.toFixed(n):'—';
const xy=(a,j)=>a.map(p=>p[j]);
const circular=(v,p)=>((v+p/2)%p+p)%p-p/2;
function ewText(j){return M.map((m,i)=>`EX${i}: Wnative=${fmt(m.W.native[j])} Å; WCOS=${fmt(m.W.cos_clean[j])} Å`).join('<br>');}
function sphere(){let x=[],y=[],z=[];for(let lat of [-60,-30,0,30,60]){let t=lat*Math.PI/180;for(let k=0;k<=96;k++){let q=k*2*Math.PI/96;x.push(Math.cos(t)*Math.cos(q));y.push(Math.cos(t)*Math.sin(q));z.push(Math.sin(t));}x.push(null);y.push(null);z.push(null);}for(let lng of [0,30,60,90,120,150]){let p=lng*Math.PI/180;for(let k=0;k<=96;k++){let q=k*2*Math.PI/96;x.push(Math.cos(q)*Math.cos(p));y.push(Math.cos(q)*Math.sin(p));z.push(Math.sin(q));}x.push(null);y.push(null);z.push(null);}return {type:'scatter3d',mode:'lines',x,y,z,line:{color:'#a8bdd5',width:2},hoverinfo:'skip',showlegend:false};}
function sceneData(){const m=M[currentModel],g=m.gas,values=g[field], valid=[],grey=[];for(let i=0;i<values.length;i++)((field==='logt'&&g.sf[i])||!finite(values[i])?grey:valid).push(i);
function gasTrace(ids,greyed){return {type:'scatter3d',mode:'markers',name:greyed?'SF / unavailable':'Gas',x:ids.map(i=>g.xyz[i][0]),y:ids.map(i=>g.xyz[i][1]),z:ids.map(i=>g.xyz[i][2]),customdata:ids.map(i=>[g.radius[i]*m.rvir_kpc,g.lognhi[i],g.logt[i],g.Z[i],g.sf[i],...g.velocity[i]]),marker:{size:ids.map(i=>g.radius[i]*36),sizemode:'diameter',opacity:greyed?.36:.66,color:greyed?'#88929c':ids.map(i=>values[i]),colorscale:field==='logt'?'Inferno':'Viridis',cmin:D.limits[field][0],cmax:D.limits[field][1],showscale:!greyed,colorbar:{title:{text:field==='logt'?'log T [K]':'log nHI [cm⁻³]'},thickness:12,len:.65,x:1.02}},hovertemplate:'r_cell=%{customdata[0]:.2f} pkpc<br>log nHI=%{customdata[1]:.3f}<br>log T=%{customdata[2]:.3f}<br>Z/Zsun=%{customdata[3]:.3f}<br>SF=%{customdata[4]}<br>Δv=(%{customdata[5]:.1f}, %{customdata[6]:.1f}, %{customdata[7]:.1f}) km/s<extra>Snapshot gas</extra>',showlegend:false};}
let traces=[gasTrace(valid,false),gasTrace(grey,true),sphere()];
traces.push({type:'scatter3d',mode:'markers',x:xy(m.stars,0),y:xy(m.stars,1),z:xy(m.stars,2),marker:{color:'#ffffff',size:2,opacity:.85},name:'Stars',hovertemplate:'Real star<br>(%{x:.3f}, %{y:.3f}, %{z:.3f}) Rvir,EX0<extra></extra>',showlegend:false});
traces.push({type:'scatter3d',mode:'markers',x:xy(m.bh,0),y:xy(m.bh,1),z:xy(m.bh,2),customdata:m.bh_mass,marker:{color:'#ff77dc',size:7,symbol:'diamond'},name:'BH',hovertemplate:'BH mass=%{customdata:.3e} Msun<extra></extra>',showlegend:false});
for(let j=0;j<D.ray_ids.length;j++){let points=[];for(let k=0;k<9;k++){let p=m.offsets[j].slice();p[m.axes[j]-1]=-1.5+3*k/8;points.push(p);}traces.push({type:'scatter3d',mode:'lines',x:xy(points,0),y:xy(points,1),z:xy(points,2),line:{color:points.map(()=>m.b[j]),colorscale:'Turbo',cmin:0,cmax:1,width:2,showscale:j===0,colorbar:{title:{text:'b/Rvir,EX0'},thickness:10,len:.25,x:1.02,y:.05,yanchor:'bottom'}},text:points.map(()=>`Ray ${D.ray_ids[j]} · LOS ${axes[m.axes[j]-1]}<br>b/Rvir,EX0=${fmt(m.b[j])}<br>${ewText(j)}`),hovertemplate:'%{text}<extra></extra>',showlegend:false});}
let p=m.offsets[currentRay].slice(),q=p.slice();p[m.axes[currentRay]-1]=-1.5;q[m.axes[currentRay]-1]=1.5;traces.push({type:'scatter3d',mode:'lines',x:[p[0],q[0]],y:[p[1],q[1]],z:[p[2],q[2]],line:{color:'#fff',width:6},text:[ewText(currentRay),ewText(currentRay)],hovertemplate:`Selected ray ${D.ray_ids[currentRay]}<br>%{text}<extra></extra>`,showlegend:false});return traces;}
function sceneLayout(){const ax=a=>({title:{text:`${a} / Rvir,EX0`,font:{color:'#d4dfed'}},range:[-1.5,1.5],backgroundcolor:'#132338',gridcolor:'#29415d',zerolinecolor:'#4e6684',tickfont:{color:'#d4dfed'}});return {margin:{l:0,r:70,t:5,b:0},paper_bgcolor:'#fff',uirevision:'keep-camera',scene:{xaxis:ax('x'),yaxis:ax('y'),zaxis:ax('z'),aspectmode:'cube',camera:{eye:{x:1.6,y:1.6,z:1.2}},bgcolor:'#132338'}};}
function mapFigure(){let traces=[],layout={margin:{l:50,r:90,t:30,b:38},paper_bgcolor:'#fff',showlegend:false,annotations:[],shapes:[],uirevision:`maps-${M[0].axes[currentRay]}`,coloraxis:{colorscale:'Viridis',cmin:D.map_range[0],cmax:D.map_range[1],colorbar:{title:{text:'log NHI<br>[cm⁻²]'},thickness:12,len:.8}}};let a=M[0].axes[currentRay]-1,t=[0,1,2].filter(i=>i!==a);
for(let k=0;k<4;k++){let m=M[k],n=k+1,s=k?' '+n:'',xr=k?'x'+n:'x',yr=k?'y'+n:'y',xd=k%2?[.55,1]:[0,.45],yd=k<2?[.57,1]:[0,.43];layout['xaxis'+(k?n:'')]={domain:xd,anchor:yr,range:[-1.5,1.5],title:{text:`${axes[t[0]]} / Rvir,EX0`},constrain:'domain'};layout['yaxis'+(k?n:'')]={domain:yd,anchor:xr,range:[-1.5,1.5],scaleanchor:xr,scaleratio:1,title:{text:`${axes[t[1]]} / Rvir,EX0`},constrain:'domain'};layout.annotations.push({xref:'paper',yref:'paper',x:(xd[0]+xd[1])/2,y:yd[1]+.025,text:`EX${k} · ${m.label}`,showarrow:false,font:{size:12}});layout.shapes.push({type:'circle',xref:xr,yref:yr,x0:-1,x1:1,y0:-1,y1:1,line:{color:'#fff',width:1,dash:'dot'}});
traces.push({type:'heatmap',x:m.map_centers,y:m.map_centers,z:m.maps[a],xaxis:xr,yaxis:yr,coloraxis:'coloraxis',zsmooth:false,hoverongaps:false,hovertemplate:`EX${k}<br>${axes[t[0]]}=%{x:.3f}, ${axes[t[1]]}=%{y:.3f}<br>log NHI=%{z:.3f}<extra></extra>`});
let ids=m.axes.map((value,j)=>value===a+1?j:-1).filter(j=>j>=0);traces.push({type:'scatter',mode:'markers',x:ids.map(j=>m.offsets[j][t[0]]),y:ids.map(j=>m.offsets[j][t[1]]),xaxis:xr,yaxis:yr,marker:{size:6,color:ids.map(j=>m.b[j]),colorscale:'Turbo',cmin:0,cmax:1,line:{color:'#182b42',width:1}},text:ids.map(j=>`Ray ${D.ray_ids[j]} · b/Rvir,EX0=${fmt(m.b[j])}<br>${ewText(j)}`),hovertemplate:'%{text}<extra></extra>'});traces.push({type:'scatter',mode:'markers',x:[m.offsets[currentRay][t[0]]],y:[m.offsets[currentRay][t[1]]],xaxis:xr,yaxis:yr,marker:{size:14,color:'rgba(255,255,255,0)',line:{color:'#fff',width:3}},text:[ewText(currentRay)],hovertemplate:`Selected ray ${D.ray_ids[currentRay]}<br>%{text}<extra></extra>`});}return {traces,layout};}
function spectrumCurve(m,kind,j,span){let edges=kind==='native'?m.native_edges:m.cos_edges,p=edges[edges.length-1]-edges[0];let points=m[kind][j].map((y,i)=>[circular((edges[i]+edges[i+1])/2-m.vc[j],p),y]).filter(p=>Math.abs(p[0])<=span).sort((a,b)=>a[0]-b[0]);return {x:points.map(p=>p[0]),y:points.map(p=>p[1])};}
function spectralFigure(){let traces=[],layout={margin:{l:60,r:25,t:28,b:52},paper_bgcolor:'#fff',legend:{orientation:'h',x:0,y:1.08},shapes:[],annotations:[],hovermode:'x unified'};const noise=document.getElementById('noise').checked,span=Math.max(M[0].half_window*1.65,...M.map(m=>m.v200*1.2));
for(let k=0;k<4;k++){const m=M[k],n=k+1,xr=k?'x'+n:'x',yr=k?'y'+n:'y',bottom=(3-k)*.25;layout['xaxis'+(k?n:'')]={domain:[0,1],anchor:yr,range:[-span,span],matches:k?'x':undefined,showticklabels:k===3,title:k===3?{text:'Velocity relative to matched central [km/s]'}:undefined,zerolinecolor:'#a7b7c8'};layout['yaxis'+(k?n:'')]={domain:[bottom,bottom+.205],anchor:xr,range:noise?[-.3,1.4]:[-.04,1.1],title:{text:'Flux'},zeroline:false};for(const [bound,fill] of [[m.half_window,'rgba(69,132,204,.10)'],[m.v200,'rgba(40,55,75,.10)']])layout.shapes.push({type:'rect',xref:xr,yref:yr+' domain',x0:-bound,x1:bound,y0:0,y1:1,fillcolor:fill,line:{width:0},layer:'below'});layout.annotations.push({xref:'paper',yref:'paper',x:0,y:bottom+.213,xanchor:'left',text:`EX${k} · ${m.label} · V200=${fmt(m.v200,1)} km/s`,showarrow:false,font:{size:12,color:m.color}});
for(const [kind,name,color,width] of [['native','Native','#8a98a8',1],['cos','COS',m.color,2],['noisy','COS + noise',m.color,.8]]){let curve=spectrumCurve(m,kind,currentRay,span);traces.push({type:'scatter',mode:'lines',...curve,xaxis:xr,yaxis:yr,name,legendgroup:kind,showlegend:k===0,visible:kind==='noisy'&&!noise?false:true,line:{color,width},opacity:kind==='noisy'?.38:1,hovertemplate:`EX${k} ${name}<br>Δv=%{x:.1f} km/s<br>F=%{y:.4f}<extra></extra>`});}}return {traces,layout};}
function updateText(){let m=M[currentModel],j=currentRay;document.getElementById('scene-caption').textContent=`EX${currentModel} · matched group ${m.group_id} · ${m.gas.xyz.length.toLocaleString()} gas cells · ${m.stars.length.toLocaleString()} real stars · ${m.bh.length} BHs`;document.getElementById('depth-note').textContent=`The ±${fmt(m.half_window,0)} km/s window has a pure-Hubble half-length of ${fmt(m.half_length,2)} cMpc/h: about ${fmt(m.beyond,2)} cMpc/h beyond each face of the displayed cube along the LOS. Peculiar velocities change which gas enters the window.`;document.getElementById('status').textContent=`Ray ${D.ray_ids[j]} · LOS ${axes[m.axes[j]-1]} · b/Rvir,EX0=${fmt(m.b[j],4)} · b=${fmt(m.b[j]*m.rvir_kpc,1)} pkpc · ±${fmt(m.half_window,0)} km/s · COS S/N ${fmt(m.snr,0)}, seed ${m.seed}`;document.getElementById('stats').innerHTML='<table><thead><tr><th>Model</th><th>W native [Å]</th><th>W COS [Å]</th><th>W COS + noise [Å]</th><th>σW [Å]</th></tr></thead><tbody>'+M.map((v,i)=>`<tr><td>EX${i} · ${v.label}</td><td>${fmt(v.W.native[j],4)}</td><td>${fmt(v.W.cos_clean[j],4)}</td><td>${fmt(v.W.cos_noisy[j],4)}</td><td>${fmt(v.sigmaW[j],4)}</td></tr>`).join('')+'</tbody></table>';document.querySelectorAll('#model-buttons button').forEach((b,i)=>b.classList.toggle('active',i===currentModel));}
async function render(all=true){updateText();await Plotly.react('scene',sceneData(),sceneLayout(),config);if(all){let map=mapFigure(),spec=spectralFigure();await Promise.all([Plotly.react('maps',map.traces,map.layout,config),Plotly.react('spectra',spec.traces,spec.layout,config)]);}}
function queue(all=true){busy=busy.then(()=>render(all)).catch(e=>{document.getElementById('status').textContent='Viewer error: '+e.message;document.getElementById('status').className='error';console.error(e);});}
document.getElementById('title').textContent=`${M[0].type.replaceAll('_','-')} · EX0 halo ${M[0].halo_id}`;
document.getElementById('subtitle').textContent=`log M200c,EX0/Msun=${fmt(M[0].logm,3)} · Rvir,EX0=${fmt(M[0].rvir_kpc,1)} physical kpc · shared positions normalized to EX0 Rvir`;
M.forEach((m,i)=>{let b=document.createElement('button');b.textContent=`EX${i}`;b.title=m.label;b.addEventListener('click',()=>{currentModel=i;queue(false);});document.getElementById('model-buttons').appendChild(b);});
D.ray_ids.forEach((id,j)=>{let o=document.createElement('option');o.value=j;o.textContent=`${id} · ${axes[M[0].axes[j]-1]} · b/Rvir ${fmt(M[0].b[j])}`;document.getElementById('ray').appendChild(o);});document.getElementById('ray').value=currentRay;
document.getElementById('ray').addEventListener('change',e=>{currentRay=Number(e.target.value);queue(true);});document.getElementById('field').addEventListener('change',e=>{field=e.target.value;queue(false);});document.getElementById('noise').addEventListener('change',()=>{busy=busy.then(()=>{let s=spectralFigure();return Plotly.react('spectra',s.traces,s.layout,config);});});queue(true);
</script></body></html>'''
