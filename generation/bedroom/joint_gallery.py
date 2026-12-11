"""Local interactive gallery of joint team states, excluded from agent inputs."""
from html import escape
import json
from pathlib import Path
import re

from reobservation import AGENT_IDS, VIEW_IDS, joint_configurations


def write_gallery(cfg, views, records, out_dir):
    combinations = joint_configurations()
    data = {}
    for record in records:
        key = record["combination_id"]
        group = data.setdefault(key, {"states": combinations[key]["agent_states"], "images": {}})
        group["images"][record["agent_id"] or "overview"] = record["image_path"]
    selectors = []
    for agent in AGENT_IDS:
        options = ''.join(f'<option value="{state}">{index}. {escape(views["agents"][agent][state]["label"])}</option>'
                          for index, state in enumerate(VIEW_IDS, 1))
        selectors.append(f'<label>Robot {agent}<select id="state-{agent}" aria-label="Robot {agent} state">{options}</select></label>')
    cards = ''.join(f'<figure><a id="link-{agent}" target="_blank"><img id="image-{agent}" alt="Robot {agent} observation"></a>'
                    f'<figcaption><b>{escape(cfg["robots"][agent]["frame_id"])} / {agent}</b><br><span id="caption-{agent}"></span></figcaption></figure>'
                    for agent in AGENT_IDS)
    links = ''.join(f'<a href="#{key}">{key}: ' + ' · '.join(f'{agent}{VIEW_IDS.index(spec["states"][agent]) + 1}' for agent in AGENT_IDS) + '</a>'
                    for key, spec in data.items())
    # Embed only physical information, escaped for an HTML script context.
    encoded = json.dumps({"configurations": data,
                          "labels": {a: {v: views["agents"][a][v]["label"] for v in VIEW_IDS} for a in AGENT_IDS}}).replace('<', '\\u003c')
    legend = ''
    if cfg["objects"].get("bedside_index", {}).get("enabled"):
        legend = ('<aside class="legend"><b>Reading the medication documents</b>'
                  '<p><b>Medication directory:</b> which plan folder belongs to each resident, and where care records are filed. '
                  '<b>Medication plan:</b> which medicine belongs to each treatment course. '
                  '<b>Care record:</b> administration history and authorized formulation.</p>'
                  '<details><summary>What the codes and panel numbers mean</summary>'
                  '<p>N = resident; F = plan folder; T = treatment course; P = medicine product; '
                  'B = refill batch; PK = physical package; R / REF = care-record reference. '
                  'L and R in a FORM row are fictional formulation codes.</p>'
                  '<p>“Resident → plan folder” maps a person’s ID to their document. '
                  '“Panel 02: …” lists the records filed on panel 02. '
                  'Numbered holders 02 and 03 are read from the corresponding inspection views in each area.</p>'
                  '</details></aside>')
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bedroom joint configurations</title><style>
*{box-sizing:border-box}body{font:16px system-ui,sans-serif;margin:0;background:#f5f2ec;color:#252a2d}
main{max-width:1380px;margin:auto;padding:24px}h1{margin:0 0 8px}p{line-height:1.5}a{color:#14566d}
.selectors,.views{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
label{font-weight:650}select{display:block;width:100%;margin-top:6px;padding:10px;background:white;border:1px solid #aaa;border-radius:6px}
.nav{display:flex;align-items:center;gap:14px;margin:20px 0;flex-wrap:wrap}button{padding:8px 16px;font:inherit;border:1px solid #aaa;border-radius:6px;background:white;cursor:pointer}
figure{margin:0;background:white;border-radius:8px;overflow:hidden;border:1px solid #dbd6ce}img{display:block;width:100%;height:auto;aspect-ratio:1}
figcaption{padding:12px;line-height:1.5}.team{display:grid;grid-template-columns:minmax(250px,430px) 1fr;gap:24px;margin-top:24px;align-items:start}
.all{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:16px 0}details{margin:24px 0}summary{cursor:pointer}#missing{color:#8d310d}
.legend{padding:16px;margin:16px 0;background:#fff;border:1px solid #dbd6ce;border-radius:8px}.legend p{margin:8px 0}.legend details{margin:8px 0 0}
@media(max-width:700px){.selectors,.views,.team,.all{grid-template-columns:1fr}}
</style><main><h1>Bedroom · joint team configurations</h1>
<p id="counts"></p><p>Choose a state for each robot independently. All three camera images and the overview below come from the same team placement. Click an image to enlarge it.</p>
LEGEND
<div class="selectors">SELECTORS</div>
<div class="nav"><button id="previous">Previous placement</button><b id="current"></b><button id="next">Next placement</button><span id="missing" role="status"></span></div>
<div class="views">CARDS</div>
<div class="team"><figure><a id="link-overview" target="_blank"><img id="image-overview" alt="Team placement overview"></a><figcaption>Current joint team placement · human review only</figcaption></figure>
<div><h2>One configuration, one joint decision context</h2><p id="state-summary"></p>
<p>Teammates can occupy different positions even when a robot keeps its own camera pose. Their bodies and occlusions are rendered again for every configuration.</p>
<p>These are observation states. A downstream controller selects the matching three images after each simultaneous camera action. No model decisions or physical retrieval are generated here.</p></div></div>
<details><summary>Browse every captured configuration</summary><div class="all">LINKS</div></details>
<noscript>Enable JavaScript to select a joint configuration. Individual PNG files are available in this folder.</noscript>
<script id="gallery-data" type="application/json">DATA</script>
<script>
const data=JSON.parse(document.getElementById('gallery-data').textContent);
const configurations=data.configurations, keys=Object.keys(configurations), agents=['A','B','C'];
document.getElementById('counts').textContent=`${keys.length} joint configurations · ${keys.length*3} agent images + ${keys.length} team overviews`;
let current=keys[0];
function show(key){
  if(!configurations[key])return;
  current=key; const spec=configurations[key];
  document.getElementById('current').textContent=`Placement ${keys.indexOf(key)+1} / ${keys.length} · ${key}`;
  document.getElementById('missing').textContent='';
  for(const agent of agents){
    document.getElementById('state-'+agent).value=spec.states[agent];
    document.getElementById('caption-'+agent).textContent=data.labels[agent][spec.states[agent]];
  }
  for(const agent of [...agents,'overview']){
    document.getElementById('image-'+agent).src=spec.images[agent];
    document.getElementById('link-'+agent).href=spec.images[agent];
  }
  document.getElementById('state-summary').textContent=agents.map(a=>`${a}: ${spec.states[a]}`).join(' · ');
  if(location.hash.slice(1)!==key)location.hash=key;
}
for(const agent of agents)document.getElementById('state-'+agent).addEventListener('change',()=>{
  const match=keys.find(k=>agents.every(a=>configurations[k].states[a]===document.getElementById('state-'+a).value));
  if(match)show(match);else document.getElementById('missing').textContent='This combination was not captured in this smoke subset.';
});
document.getElementById('previous').onclick=()=>show(keys[(keys.indexOf(current)+keys.length-1)%keys.length]);
document.getElementById('next').onclick=()=>show(keys[(keys.indexOf(current)+1)%keys.length]);
window.addEventListener('keydown',event=>{
  if(event.altKey||event.ctrlKey||event.metaKey||event.target.isContentEditable||['INPUT','SELECT','TEXTAREA'].includes(event.target.tagName))return;
  const control={ArrowLeft:'previous',ArrowRight:'next'}[event.key];
  if(control){document.getElementById(control).click();event.preventDefault();}
});
window.addEventListener('hashchange',()=>show(location.hash.slice(1)));
show(configurations[location.hash.slice(1)]?location.hash.slice(1):keys[0]);
</script></main></html>'''
    replacements = {"SELECTORS": ''.join(selectors), "CARDS": cards, "LINKS": links, "DATA": encoded, "LEGEND": legend}
    html = re.sub(r"\b(?:SELECTORS|CARDS|LINKS|DATA|LEGEND)\b", lambda match: replacements[match.group()], html)
    (Path(out_dir) / "gallery.html").write_text(html, encoding="utf-8")
