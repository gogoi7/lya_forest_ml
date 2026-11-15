"""Add linked local gas slices to the existing offline spectrum viewer.

Reads the saved spectrum .bin plus the local cutouts; no spectrum, COS, noise,
EW, matching or population analysis is rerun. All spectrum records are copied
byte-for-byte by ray ID. The existing spectrum viewer source is reused without
editing it. Output is a separate, self-contained HTML for the cutout halos.

Requires galaxy_spatial_maps.py and galaxy_spectrum_viewer.py in the same src
directory, plus their existing dependencies and Pillow (used by matplotlib).

Maps use sample_ray_slice's physical conversions, 3-D nearest-cell sampling,
star-forming T/HI masks and conservative cutout-boundary masks. Each stored ray
gets its own plane through the matched central. Spatial coordinates are not
identified with spectral velocities. The full-box spectrum can include gas
outside the cutout, and snapshot HI may differ from fake_spectra's HI treatment.

Log map values are quantized to 16 bits and stored in lossless RGB PNGs as a
compact display cache. Masked values have code 0; finite values have codes
1..65535. Browser decoding reconstructs values within half a quantization step.
Use the cutouts and original science products for quantitative measurements.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .galaxy_spatial_maps import FIELDS, load_gas_cutout, sample_ray_slice
    from .galaxy_spectrum_viewer import MAGIC, MODEL_INFO, _HTML
else:
    from galaxy_spatial_maps import FIELDS, load_gas_cutout, sample_ray_slice
    from galaxy_spectrum_viewer import MAGIC, MODEL_INFO, _HTML


def _json(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def _read_spectrum_subset(path, halos, preferred_rays):
    """Keep exact source records and row/ID correspondence."""
    with Path(path).open("rb") as handle:
        prefix = handle.read(16)
        if len(prefix) != 16 or prefix[:8] != MAGIC:
            raise ValueError("Expected the .bin produced by build_spectrum_viewer.")
        length = struct.unpack("<Q", prefix[8:])[0]
        if not 2 <= length <= 128 * 1024**2:
            raise ValueError("Invalid spectrum cache header length.")
        header = json.loads(handle.read(length))
        if header.get("format") != "lya-galaxy-viewer" or header.get("version") != 1:
            raise ValueError("Unsupported spectrum cache format/version.")
        stride = int(header["record_floats"]) * 4
        start = 16 + length
        if stride <= 0 or header["n_rows"] != len(header["rays"]) or Path(path).stat().st_size != start + stride * header["n_rows"]:
            raise ValueError("Spectrum cache size disagrees with its index.")
        if [m["key"] for m in header["models"]] != [m[0] for m in MODEL_INFO]:
            raise ValueError("Expected EX_0, EX_1, EX_2 and EX_3 in the spectrum cache.")
        indices = [i for i, ray in enumerate(header["rays"]) if int(ray["halo"]) in halos]
        selected = [header["rays"][i] for i in indices]
        ids = [int(ray["id"]) for ray in selected]
        if len(set(ids)) != len(ids) or set(int(r["halo"]) for r in selected) != set(halos):
            raise ValueError("The requested halos need nonempty, unique ray IDs in the spectrum cache.")
        if not set(preferred_rays).issubset(ids):
            raise ValueError("Both preferred rays must belong to the selected cutout halos.")
        records = []
        for i in indices:
            handle.seek(start + i * stride)
            record = handle.read(stride)
            if len(record) != stride:
                raise ValueError("Truncated spectrum record.")
            records.append(record)
    subset = copy.deepcopy(header)
    subset.update(n_rows=len(ids), rays=selected, preferred_rays=list(preferred_rays))
    subset["halos"] = {str(h): header["halos"][str(h)] for h in halos}
    return subset, b"".join(records)


def _encode_map(values, bounds):
    """Encode log values in RGB channels R/G, preserving masked pixels."""
    low, high = bounds
    values = np.asarray(values)
    good = np.isfinite(values)
    code = np.zeros(values.shape, dtype=np.uint16)
    code[good] = 1 + np.rint(np.clip((values[good] - low) / (high - low), 0, 1) * 65534).astype(np.uint16)
    rgb = np.zeros(values.shape + (3,), dtype=np.uint8)
    rgb[..., 0] = code >> 8
    rgb[..., 1] = code & 255
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG", compress_level=6)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _insert_once(page, anchor, replacement):
    if page.count(anchor) != 1:
        raise ValueError("The existing spectrum viewer template has changed; review its integration anchors.")
    return page.replace(anchor, replacement, 1)


def build_spatial_viewer(cutout_root, spectrum_data, output_dir, *,
                         halos=(58, 77), preferred_rays=(2811, 3738),
                         pixels=192, extent_rvir=1.5, limits=None):
    """Build an offline HTML with all saved rays from the specified halos.

    ``spectrum_data`` is the existing galaxy_spectrum_viewer_snap090.bin.
    ``limits`` maps nH/temperature/nHI to shared log10 colour limits. Defaults
    reproduce plot_example_slices's 320-pixel, preferred-pair percentile scales.
    Spatial resolution affects display sampling only. Returns html, n_rays,
    size_mb, colour_limits and map_quantization_step_dex.
    """
    from plotly.offline import get_plotlyjs

    halos = tuple(dict.fromkeys(int(h) for h in halos))
    preferred_rays = tuple(int(r) for r in preferred_rays)
    if len(preferred_rays) != 2 or int(pixels) != pixels or pixels < 8:
        raise ValueError("Supply two preferred ray IDs and integer pixels >= 8.")
    pixels = int(pixels)
    header, raw = _read_spectrum_subset(spectrum_data, halos, preferred_rays)
    snapnum = int(header["snapnum"])
    cutouts = {}
    for halo_id in halos:
        expected_ids = {int(r["id"]) for r in header["rays"] if int(r["halo"]) == halo_id}
        for model_index, (key, *_) in enumerate(MODEL_INFO):
            path = Path(cutout_root) / f"galaxy_cutouts_{key}_{snapnum:03d}.hdf5"
            cutout = load_gas_cutout(path, halo_id)
            reference = header["halos"][str(halo_id)]
            if cutout["model"] != key or cutout["snapnum"] != snapnum or (
                int(cutout["meta"]["group_id_model"]) != reference["groups"][model_index]
                or int(cutout["meta"]["subhalo_id_model"]) != reference["subhalos"][model_index]
            ):
                raise ValueError(f"Cutout identities disagree with the spectrum cache: {key}, halo {halo_id}.")
            if set(cutout["rays"]) != expected_ids:
                raise ValueError(f"Cutout/spectrum ray IDs disagree: {key}, halo {halo_id}.")
            for attr, cache_key in (("Time", "scale_factor"), ("HubbleParam", "hubble_param")):
                if not np.isclose(cutout["header"][attr], header[cache_key], rtol=1e-9, atol=1e-12):
                    raise ValueError(f"Cutout/spectrum cosmology mismatch: {attr}.")
            cutouts[(halo_id, key)] = cutout

    ranges, scales = {}, {} if limits is None else dict(limits)
    reference_maps = []
    for ray_id in dict.fromkeys(preferred_rays):
        ray = next(r for r in header["rays"] if int(r["id"]) == ray_id)
        for key, *_ in MODEL_INFO:
            reference_maps.append(sample_ray_slice(cutouts[(int(ray["halo"]), key)], ray_id,
                                                   pixels=320, extent_rvir=extent_rvir))
    for field, _, _ in FIELDS:
        logs = []
        for cutout in cutouts.values():
            values = cutout["values"][field]
            keep = np.isfinite(values) & (values > 0)
            if field in ("temperature", "nHI"):
                keep &= ~cutout["star_forming"]
            logs.append(np.log10(values[keep]))
        all_values = np.concatenate(logs)
        if all_values.size:
            low, high = float(all_values.min()), float(all_values.max())
            ranges[field] = [low, max(high, low + 0.5)]
        else:
            ranges[field] = [0.0, 1.0]
        if field not in scales:
            values = np.concatenate([p["maps"][field].ravel() for p in reference_maps])
            values = values[np.isfinite(values)]
            if values.size:
                low, high = np.percentile(values, [1, 99])
                low, high = float(np.floor(low * 2) / 2), float(np.ceil(high * 2) / 2)
                scales[field] = [low, max(high, low + 0.5)]
            else:
                scales[field] = list(ranges[field])
        low, high = scales[field]
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError(f"Invalid log colour range for {field}.")
        scales[field] = [float(low), float(high)]
    del reference_maps

    payload = dict(version=1, pixels=pixels, extent=extent_rvir, ranges=ranges,
                   limits=scales, models=header["models"], rays={}, state=None)
    count = len(header["rays"])
    print(f"Preparing spatial slices for {count} rays in {len(halos)} halos...", flush=True)
    for number, ray in enumerate(header["rays"], 1):
        ray_id, halo_id = int(ray["id"]), int(ray["halo"])
        result = {"halo": halo_id, "axis": int(ray["axis"]), "b": float(ray["b"]),
                  "rvir_kpc": float(header["halos"][str(halo_id)]["rvir_kpc"]),
                  "type": header["halos"][str(halo_id)]["type"], "models": {}}
        for key, *_ in MODEL_INFO:
            panel = sample_ray_slice(cutouts[(halo_id, key)], ray_id,
                                     pixels=pixels, extent_rvir=extent_rvir)
            if panel["axis"] != ray["axis"] or not np.isclose(panel["b_over_rvir"], ray["b"], atol=1e-5, rtol=0):
                raise ValueError(f"Ray geometry disagrees with spectrum metadata: {key}, ray {ray_id}.")
            if not np.isclose(panel["rvir_kpc"], result["rvir_kpc"], rtol=1e-6, atol=1e-6):
                raise ValueError(f"Reference radius disagrees with spectrum metadata: {key}, ray {ray_id}.")
            result["models"][key] = {
                "images": {field: _encode_map(panel["maps"][field], ranges[field]) for field, _, _ in FIELDS},
                "supported": panel["supported_fraction"], "has_HI": panel["has_snapshot_HI"],
            }
        payload["rays"][str(ray_id)] = result
        if number % 12 == 0 or number == count:
            print(f"  {number}/{count} rays", flush=True)

    embedded = _json({"header": header, "records": base64.b64encode(raw).decode("ascii"), "state": None})
    page = _HTML.replace("__PLOTLY_BUNDLE__", get_plotlyjs())
    page = _insert_once(page, '<script id="embedded-data" type="application/json">null</script>',
                        '<script id="embedded-data" type="application/json">' + embedded + '</script>')
    page = _insert_once(page, '<h1>Compare two sightlines</h1>', '<h1>Compare spectra and surrounding gas</h1>')
    page = _insert_once(page, 'Choose each sightline independently. Every panel overlays all four matched feedback models.',
                        'Choose stored sightlines in the cutout halos. Spectra and local gas slices follow the same ray IDs across all four models.')
    anchor = '<details class="card"><summary>Model definitions and measurement conventions</summary>'
    page = _insert_once(page, anchor, _SPATIAL_HTML + anchor)
    page = _insert_once(page, '</style>', _SPATIAL_CSS + '\n</style>')
    # Let the spatial extension trim its data and record its display controls
    # when the existing viewer exports a selected pair. The source is untouched.
    anchor = "    const blob=new Blob("
    page = _insert_once(page, anchor,
        "    window.dispatchEvent(new CustomEvent('lya-spatial-export', {detail:{clone,rayIDs:subset.rays.map(r=>r.id)}}));\n" + anchor)
    page = _insert_once(page, '</body></html>',
        '<script id="spatial-data" type="application/json">' + _json(payload) + '</script>\n'
        + '<script>' + _SPATIAL_JS + '</script>\n</body></html>')
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    html = destination / f"galaxy_spatial_viewer_snap{snapnum:03d}.html"
    temporary = html.with_suffix('.html.tmp')
    temporary.write_text(page, encoding='utf-8')
    temporary.replace(html)
    size_mb = html.stat().st_size / 1e6
    print(f"Saved {html} ({size_mb:.1f} MB; spectra and maps embedded)", flush=True)
    return {"html": html, "n_rays": count, "size_mb": size_mb, "colour_limits": scales,
            "map_quantization_step_dex": {key: (high - low) / 65534 for key, (low, high) in ranges.items()}}


_SPATIAL_CSS = r'''
.load .file-button{display:none}.gas-section{margin-top:20px}.gas-header{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.gas-header h2{font-size:20px;margin:0}.gas-header p{margin:0;color:var(--muted)}
.gas-tools{display:flex;align-items:end;gap:12px;flex-wrap:wrap;margin:14px 0}.gas-tools label{width:115px}.gas-tools .gas-field{width:265px}
.gas-tools .spacer{flex:1}.gas-plot-card{padding:0 5px;overflow-x:auto}#gas-plot{min-width:1000px;min-height:850px}
.gas-note{font-size:12px;color:var(--muted);margin:10px 0}#gas-status{font-size:12px;color:var(--muted);min-height:18px}
#gas-error{color:#a02927;font-size:13px}#gas-error:empty{display:none}
'''

_SPATIAL_HTML = r'''
<section class="gas-section" aria-label="Local gas slices">
  <div class="gas-header"><h2>Gas around the selected sightlines</h2><p>Each plane contains the matched central and the selected ray.</p></div>
  <div class="gas-tools">
    <label class="gas-field">Map quantity<select id="gas-field">
      <option value="nH">Total hydrogen density</option>
      <option value="temperature">Temperature · non-star-forming gas</option>
      <option value="nHI" selected>Snapshot H I density · non-star-forming gas</option>
    </select></label>
    <label>Colour min · log₁₀<input id="gas-low" type="number" step="0.5"></label>
    <label>Colour max · log₁₀<input id="gas-high" type="number" step="0.5"></label>
    <button id="gas-reset-range">Reset colour range</button><div class="spacer"></div>
    <button id="gas-save">Save maps as PNG</button>
  </div>
  <div id="gas-error" role="alert"></div><div id="gas-status" role="status" aria-live="polite"></div>
  <div class="card gas-plot-card"><div id="gas-plot"></div></div>
  <p class="gas-note">Dashed line: selected ray. Dotted circle: EX0 virial radius. Cross: matched central. Both sightlines and all models share the colour range. Grey pixels are masked or unavailable; values outside the colour range use its end colours.</p>
  <details class="card"><summary>How to read these spatial maps</summary>
    <p>These are thin, nearest-cell slices through the simulation mesh. The vertical direction points from the galaxy toward the selected ray; the horizontal direction follows its x, y or z line-of-sight axis. Axes are in the EX0 virial radius; physical radii appear above the maps.</p>
    <p>The spectra traverse the full periodic box. The maps show only the local cutout, so a feature in the spectrum is not automatically attributable to gas visible here. Spatial positions are not spectral velocities.</p>
    <p>Temperature uses internal energy and electron abundance. Star-forming cells are masked in temperature and H I because their snapshot values use an effective equation of state. Hydrogen densities are volume number densities, and H I uses the saved snapshot neutral fraction. Pixels with an uncertain nearest cell at the cutout boundary are masked.</p>
    <p>The initial colour limits match the two static example slices; those limits stay shared when you change rays. The maps are a quantized display cache. Use the original cutouts for measurements.</p>
  </details>
</section>
'''

_SPATIAL_JS = r'''
(() => {
'use strict';
const $=id=>document.getElementById(id), sides=['left','right'];
const data=JSON.parse($('spatial-data').textContent);
const info={
  nH:{label:'log₁₀ n<sub>H</sub> (cm⁻³)',scale:'Viridis'},
  temperature:{label:'log₁₀ T (K)',scale:'Magma'},
  nHI:{label:'log₁₀ n<sub>HI,snapshot</sub> (cm⁻³)',scale:'Cividis'}
};
const limits=JSON.parse(JSON.stringify(data.state?.limits||data.limits));
const cache=new Map(); let token=0, valid=false;
const rayID=side=>$(side+'-ray')?.selectedOptions[0]?.dataset.rayId??null;
const ax=(letter,index)=>letter+(index===1?'':index);
const layoutKey=(letter,index)=>letter+'axis'+(index===1?'':index);
const safeJSON=value=>JSON.stringify(value).replace(/</g,'\\u003c');

function setInputs(){const range=limits[$('gas-field').value];$('gas-low').value=range[0];$('gas-high').value=range[1];}
function decode(id,key,field){
  const name=[id,key,field].join('|');
  if(cache.has(name))return cache.get(name);
  const promise=new Promise((resolve,reject)=>{
    const img=new Image();
    img.onerror=()=>reject(Error('Could not decode an embedded gas map.'));
    img.onload=()=>{
      try{
        if(img.width!==data.pixels||img.height!==data.pixels)throw Error('Embedded map dimensions disagree.');
        const canvas=document.createElement('canvas');canvas.width=img.width;canvas.height=img.height;
        const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(img,0,0);
        const rgba=ctx.getImageData(0,0,img.width,img.height).data,[low,high]=data.ranges[field];
        const z=Array.from({length:img.height},()=>new Array(img.width));
        for(let j=0;j<img.height;j++)for(let i=0;i<img.width;i++){
          const pos=4*(j*img.width+i),q=(rgba[pos]<<8)|rgba[pos+1];
          z[j][i]=q===0?null:low+(q-1)/65534*(high-low);
        }
        resolve(z);
      }catch(err){reject(err);}
    };
    img.src='data:image/png;base64,'+data.rays[id].models[key].images[field];
  });
  cache.set(name,promise);if(cache.size>32)cache.delete(cache.keys().next().value);
  promise.catch(()=>cache.delete(name));return promise;
}

async function drawGas(){
  const mine=++token;valid=false;$('gas-save').disabled=true;$('gas-error').textContent='';
  const field=$('gas-field').value, low=Number($('gas-low').value),high=Number($('gas-high').value);
  if(!$('gas-low').value.trim()||!$('gas-high').value.trim()||!Number.isFinite(low)||!Number.isFinite(high)||low>=high){
    $('gas-error').textContent='Enter finite colour limits with minimum < maximum.';$('gas-status').textContent='';return;
  }
  limits[field]=[low,high];$('gas-status').textContent='Loading selected gas slices…';
  const ids=sides.map(rayID),traces=[],annotations=[],shapes=[];
  const E=data.extent,coord=Array.from({length:data.pixels},(_,i)=>-E+(i+.5)*2*E/data.pixels);
  const domains=[[0,.205],[.24,.445],[.52,.725],[.76,.965]],rows=[[.56,.96],[.04,.44]];
  const layout={height:850,margin:{l:68,r:105,t:108,b:75},paper_bgcolor:'#fff',plot_bgcolor:'#d9dfe3',
    font:{family:'Arial, sans-serif',size:11,color:'#213747'},showlegend:false,hovermode:'closest',
    coloraxis:{cmin:low,cmax:high,colorscale:info[field].scale,colorbar:{title:{text:info[field].label,side:'right'},thickness:14,len:.9,x:1.015}},
    annotations,shapes,uirevision:ids.join('|')};
  try{
    const decoded=await Promise.all(ids.map(async id=>{
      if(!id||!data.rays[id])return null;
      return Promise.all(data.models.map(model=>decode(id,model.key,field)));
    }));
    if(mine!==token)return;
    for(let side=0;side<2;side++){
      const id=ids[side],ray=data.rays[id];
      if(!ray||!decoded[side]){
        annotations.push({xref:'paper',yref:'paper',x:side?.74:.22,y:.5,text:'No selected cutout sightline',showarrow:false,font:{size:14,color:'#617581'}});continue;
      }
      const typ=ray.type==='low_sSFR'?'Low sSFR':ray.type;
      annotations.push({xref:'paper',yref:'paper',x:side?.52:0,y:1.13,xanchor:'left',yanchor:'top',align:'left',showarrow:false,
        text:`<b>${side?'B':'A'} · EX0 halo ${ray.halo} · ray ${id}</b><br>${typ} · b/Rvir = ${ray.b.toFixed(4)} · ${'xyz'[ray.axis-1]} LOS · Rvir = ${ray.rvir_kpc.toFixed(1)} kpc`,font:{size:12,color:'#182b3a'}});
      for(let m=0;m<4;m++){
        const model=data.models[m],col=side*2+m%2,row=Math.floor(m/2),n=row*4+col+1;
        const xref=ax('x',n),yref=ax('y',n),xd=domains[col],yd=rows[row];
        layout[layoutKey('x',n)]={domain:xd,anchor:yref,range:[-E,E],constrain:'domain',zeroline:false,showgrid:false,
          title:{text:row===1?'LOS distance / Rvir,EX0':'',standoff:8,font:{size:10}},ticks:'outside',tickfont:{size:10}};
        layout[layoutKey('y',n)]={domain:yd,anchor:xref,range:[-E,E],scaleanchor:xref,scaleratio:1,constrain:'domain',zeroline:false,showgrid:false,
          title:{text:col%2===0?'Transverse / Rvir,EX0':'',standoff:5,font:{size:10}},ticks:'outside',tickfont:{size:10}};
        traces.push({type:'heatmap',x:coord,y:coord,z:decoded[side][m],xaxis:xref,yaxis:yref,coloraxis:'coloraxis',zsmooth:false,hoverongaps:false,
          hovertemplate:`${model.short} · ray ${id}<br>LOS = %{x:.3f} Rvir<br>Transverse = %{y:.3f} Rvir<br>${info[field].label} = %{z:.4f}<extra></extra>`});
        traces.push({type:'scatter',x:[0],y:[0],xaxis:xref,yaxis:yref,mode:'markers',marker:{symbol:'cross',size:7,color:'white',line:{color:'#17212b',width:1}},
          hovertemplate:'Matched central<extra></extra>'});
        annotations.push({xref:'paper',yref:'paper',x:(xd[0]+xd[1])/2,y:yd[1]+.015,xanchor:'center',yanchor:'bottom',showarrow:false,
          text:`<b>${model.short}</b> · ${model.label}`,font:{size:10.5}});
        for(const [color,width] of [['#24333d',2.5],['white',1]]){
          shapes.push({type:'circle',xref,yref,x0:-1,x1:1,y0:-1,y1:1,line:{color,width,dash:'dot'}});
          shapes.push({type:'line',xref,yref,x0:-E,x1:E,y0:ray.b,y1:ray.b,line:{color,width,dash:'dash'}});
        }
        if(field==='nHI'&&!ray.models[model.key].has_HI)annotations.push({xref,yref,x:0,y:0,text:'Snapshot H I unavailable',showarrow:false});
      }
    }
    await Plotly.react($('gas-plot'),traces,layout,{responsive:true,displaylogo:false,scrollZoom:false,
      modeBarButtonsToRemove:['toggleSpikelines','select2d','lasso2d'],toImageButtonOptions:{format:'png',filename:'galaxy_gas_slices',scale:2}});
    if(mine!==token)return;
    valid=decoded.some(Boolean);$('gas-save').disabled=!valid;
    $('gas-status').textContent=`${data.pixels} × ${data.pixels} samples per slice · view ±${E} Rvir,EX0 · ${ids.filter(id=>id&&data.rays[id]).map(id=>'ray '+id).join(' and ')} · shared colour range`;
  }catch(err){if(mine===token){$('gas-error').textContent=err.message;$('gas-status').textContent='';}}
}

$('gas-field').value=data.state?.field||'nHI';setInputs();
$('gas-field').addEventListener('change',()=>{setInputs();drawGas();});
for(const id of ['gas-low','gas-high'])$(id).addEventListener('change',drawGas);
$('gas-reset-range').addEventListener('click',()=>{const field=$('gas-field').value;limits[field]=[...data.limits[field]];setInputs();drawGas();});
for(const side of sides)$(side+'-controls').addEventListener('change',event=>{
  if(!event.target.id.endsWith('-snr')&&!event.target.id.endsWith('-mode'))drawGas();
});
$('cohort').addEventListener('change',drawGas);$('reset-pair').addEventListener('click',drawGas);
$('gas-save').addEventListener('click',()=>{if(valid)Plotly.downloadImage($('gas-plot'),{format:'png',filename:`gas_${$('gas-field').value}_rays_${sides.map(rayID).join('_')}`,width:1700,height:950,scale:2});});
window.addEventListener('lya-spatial-export',event=>{
  const {clone,rayIDs}=event.detail;
  const subset={...data,rays:Object.fromEntries([...new Set(rayIDs.map(String))].map(id=>[id,data.rays[id]])),state:{field:$('gas-field').value,limits}};
  clone.querySelector('#spatial-data').textContent=safeJSON(subset);
  clone.querySelector('#gas-plot').innerHTML='';clone.querySelector('#gas-error').textContent='';clone.querySelector('#gas-status').textContent='';
});
const count=Object.keys(data.rays).length,haloCount=new Set(Object.values(data.rays).map(r=>r.halo)).size;
$('file-status').textContent=`Embedded spectra and spatial slices · ${count} paired sightlines · ${haloCount} cutout halos · ready offline`;
$('footer').textContent='Spectra and gas maps are embedded in this file. Ray selections use EX0 reference labels. Original science products remain the measurement source.';
drawGas();
})();
'''
