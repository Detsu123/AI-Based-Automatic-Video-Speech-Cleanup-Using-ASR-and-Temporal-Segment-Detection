"""Web UI: drop a video in, get it back with the hesitations cut out.

    pip install flask
    python scripts/app.py                      # -> http://127.0.0.1:7860
    python scripts/app.py --classifier models/xlmr    # use the trained model by default

Runs only on this machine (127.0.0.1): the video never leaves the laptop, which is the point
for lecture recordings of named people. Every job keeps its own folder under --work with the
input, the cleaned output, report.txt, report.json and tokens.csv, so any cut can be audited
later. One job at a time, because Whisper wants the whole GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import traceback
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

import clean_video

ALLOWED = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".mp3", ".wav", ".m4a"}
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
app = Flask(__name__)
CFG: dict = {}

PAGE = """<!doctype html>
<html lang="mn"><head><meta charset="utf-8"><title>Ярианы цэвэрлэгээ</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0f1115;--card:#181b22;--line:#2a2f3a;--fg:#e8eaed;--dim:#9aa3b2;--acc:#6ea8fe;--ok:#58c08a;--warn:#e0a34d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:860px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--dim);margin:0 0 28px;font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin-bottom:18px}
#drop{border:2px dashed var(--line);border-radius:12px;padding:38px 20px;text-align:center;cursor:pointer;transition:.15s}
#drop:hover,#drop.over{border-color:var(--acc);background:#1b2030}
#drop b{color:var(--acc)}#fname{margin-top:10px;color:var(--dim);font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin-top:18px}
label{display:block;font-size:13px;color:var(--dim);margin-bottom:5px}
input[type=number],select{width:100%;background:#0f1218;color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:9px 10px;font:inherit}
.row{display:flex;align-items:center;gap:9px;margin-top:14px;font-size:14px}
button{background:var(--acc);color:#0b1020;border:0;border-radius:9px;padding:12px 22px;font:600 15px system-ui;cursor:pointer;margin-top:20px}
button:disabled{opacity:.5;cursor:default}
.hint{color:var(--dim);font-size:12.5px;margin-top:6px}
pre{background:#0c0f14;border:1px solid var(--line);border-radius:9px;padding:13px;overflow:auto;font-size:12.5px;max-height:260px;margin:0}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:6px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}th{color:var(--dim);font-weight:600}
td.r,th.r{text-align:right}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px}
.stat{background:#0f1218;border:1px solid var(--line);border-radius:9px;padding:12px}
.stat .v{font-size:19px;font-weight:650}.stat .k{color:var(--dim);font-size:12px;margin-top:2px}
video{width:100%;border-radius:9px;margin-top:6px;background:#000}
a.dl{display:inline-block;margin-top:14px;background:var(--ok);color:#06240f;padding:11px 20px;border-radius:9px;text-decoration:none;font-weight:600}
.err{color:var(--warn);white-space:pre-wrap}
.hide{display:none}
h2{font-size:16px;margin:0 0 12px}
.tag{display:inline-block;background:#0f1218;border:1px solid var(--line);border-radius:20px;padding:3px 11px;margin:3px 5px 0 0;font-size:12.5px}
</style></head><body><div class="wrap">
<h1>Монгол ярианы автомат цэвэрлэгээ</h1>
<p class="sub">Видео оруулахад чөдөр авиа, давталт, утгагүй холбоос үг, хэт урт завсрыг тайрч буцаана. Бүх боловсруулалт зөвхөн энэ компьютер дээр явагдана.</p>

<div class="card" id="form">
  <div id="drop">Видеогоо энд хаях, эсвэл <b>дарж сонгох</b>
    <div id="fname"></div></div>
  <input id="file" type="file" class="hide" accept="video/*,audio/*">
  <div class="grid">
    <div><label>Шийдвэрлэх систем</label><select id="system"></select></div>
    <div><label>Босго (өндөр = бага тайрна)</label><input id="threshold" type="number" step="0.05" min="0.05" max="0.99"></div>
    <div><label>Урт завсрын хязгаар, сек</label><input id="maxpause" type="number" step="0.1" min="0.3" value="1.0"></div>
    <div><label>Богиносгосон завсар, сек</label><input id="keeppause" type="number" step="0.1" min="0.05" value="0.3"></div>
  </div>
  <div class="row"><input id="cutgaps" type="checkbox"><label for="cutgaps" style="margin:0">Whisper бичээгүй дуу авиаг ч тайрах (эрсдэлтэй)</label></div>
  <div class="row"><input id="force" type="checkbox"><label for="force" style="margin:0">Үгийн 25%-иас илүү тайрахыг зөвшөөрөх</label></div>
  <button id="go" disabled>Цэвэрлэх</button>
  <div class="hint" id="hint"></div>
</div>

<div class="card hide" id="prog"><h2>Боловсруулалт</h2><pre id="log"></pre></div>

<div class="card hide" id="result"><h2>Үр дүн</h2>
  <div class="stats" id="stats"></div>
  <div id="reasons" style="margin-top:14px"></div>
  <video id="vid" controls></video>
  <a class="dl" id="dl" href="#">Цэвэрлэгдсэн видеог татах</a>
  <div style="margin-top:22px"><h2>Тайралтууд</h2><div style="max-height:320px;overflow:auto"><table id="cuts"></table></div></div>
  <div class="hint" id="files"></div>
</div>

<div class="card hide" id="fail"><h2>Боллгүй</h2><div class="err" id="errtext"></div></div>

<script>
const $=id=>document.getElementById(id);
let file=null, job=null;
fetch('/config').then(r=>r.json()).then(c=>{
  $('system').innerHTML=c.systems.map(s=>`<option value="${s.id}" ${s.id==c.default_system?'selected':''}>${s.name}</option>`).join('');
  $('threshold').value=c.default_threshold;
  setHint();
});
$('system').onchange=setHint;
function setHint(){const s=$('system').value;
  $('hint').textContent = s==='baseline'
    ? 'Дүрмийн систем: чөдөр авиа, давталтыг сайн олно, холбоос үгийг дутуу олно.'
    : 'Сургасан загвар + дүрэм: өгүүлбэрийн дундах за/тэгээд/нөгөөг контекстээр нь олно.';}
$('drop').onclick=()=>$('file').click();
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('over')};
$('drop').ondragleave=()=>$('drop').classList.remove('over');
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('over');pick(e.dataTransfer.files[0])};
$('file').onchange=e=>pick(e.target.files[0]);
function pick(f){if(!f)return;file=f;$('fname').textContent=f.name+'  ('+(f.size/1048576).toFixed(1)+' MB)';$('go').disabled=false}
$('go').onclick=async()=>{
  if(!file)return; $('go').disabled=true; $('fail').classList.add('hide'); $('result').classList.add('hide');
  $('prog').classList.remove('hide'); $('log').textContent='Файл хуулж байна ...';
  const fd=new FormData();
  fd.append('file',file);
  for(const k of ['system','threshold','maxpause','keeppause']) fd.append(k,$(k).value);
  fd.append('cutgaps',$('cutgaps').checked?'1':'0');
  fd.append('force',$('force').checked?'1':'0');
  const r=await fetch('/run',{method:'POST',body:fd});
  const j=await r.json();
  if(!r.ok){fail(j.error||'Үл мэдэгдэх алдаа');return}
  job=j.job; poll();
};
function fail(t){$('prog').classList.add('hide');$('fail').classList.remove('hide');$('errtext').textContent=t;$('go').disabled=false}
async function poll(){
  const r=await fetch('/status/'+job); const j=await r.json();
  $('log').textContent=j.log.join('\\n'); $('log').scrollTop=1e6;
  if(j.state==='running'){setTimeout(poll,1000);return}
  if(j.state==='error'){fail(j.error);return}
  show(j);
}
const ts=s=>{const m=Math.floor(s/60),x=(s%60).toFixed(1);return m+':'+(x<10?'0':'')+x};
function show(j){
  $('go').disabled=false; $('result').classList.remove('hide');
  const d=j.report, kept=d.duration-d.removed_sec;
  $('stats').innerHTML=[
    ['Эх урт',ts(d.duration)],['Шинэ урт',ts(kept)],
    ['Хассан',ts(d.removed_sec)+' ('+(d.ratio*100).toFixed(1)+'%)'],
    ['Тайралт',d.cuts.length+' хэсэг'],
    ['Үгийн тайралт',(d.word_ratio*100).toFixed(1)+'%'],
    ['Босго',d.threshold]
  ].map(([k,v])=>`<div class="stat"><div class="v">${v}</div><div class="k">${k}</div></div>`).join('');
  $('reasons').innerHTML=Object.entries(d.by_reason).sort((a,b)=>b[1]-a[1])
    .map(([k,v])=>`<span class="tag">${k}: ${v}</span>`).join('');
  $('cuts').innerHTML='<tr><th>Цаг</th><th class="r">Урт</th><th>Шалтгаан</th><th>Хассан үг</th></tr>'+
    d.cuts.map(c=>`<tr><td>${ts(c.start)}</td><td class="r">${(c.end-c.start).toFixed(2)}s</td><td>${c.reason}</td><td>${(c.words.join(' ')||'(чимээгүй)')}</td></tr>`).join('');
  $('vid').src='/file/'+job+'/output'; $('dl').href='/file/'+job+'/output?download=1';
  $('files').textContent='Бүрэн тайлан: '+j.work;
}
</script></div></body></html>"""


@app.get("/")
def index():
    return PAGE


@app.get("/config")
def config():
    systems = [{"id": "baseline", "name": "Дүрмийн систем (загвар хэрэггүй)"}]
    if CFG["classifier"]:
        systems.insert(0, {"id": "model", "name": f"Сургасан загвар + дүрэм ({Path(CFG['classifier']).name})"})
    return jsonify({"systems": systems,
                    "default_system": "model" if CFG["classifier"] else "baseline",
                    "default_threshold": CFG["threshold"]})


def run_job(job_id: str, args) -> None:
    job = JOBS[job_id]

    def log(msg: str) -> None:
        for line in str(msg).splitlines():
            job["log"].append(line)
        del job["log"][:-400]

    try:
        info = clean_video.clean(args, log=log)
        job["report"] = info["report"]
        job["output"] = str(info["output"])
        job["work"] = str(info["work"])
        job["state"] = "done"
    except Exception as e:  # noqa: BLE001 - the browser shows whatever went wrong
        job["error"] = str(e) if isinstance(e, (RuntimeError, FileNotFoundError)) else \
            f"{type(e).__name__}: {e}"
        job["state"] = "error"
        if not isinstance(e, (RuntimeError, FileNotFoundError)):
            log(traceback.format_exc())


@app.post("/run")
def run():
    with LOCK:
        if any(j["state"] == "running" for j in JOBS.values()):
            return jsonify({"error": "Өмнөх бичлэг боловсруулагдаж байна. Дуусахыг хүлээнэ үү."}), 409
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "Файл хоосон."}), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        return jsonify({"error": f"{ext} өргөтгөлийг дэмжихгүй. Дэмжих: {', '.join(sorted(ALLOWED))}"}), 400

    job_id = uuid.uuid4().hex[:12]
    work = Path(CFG["work"]) / job_id
    work.mkdir(parents=True, exist_ok=True)
    src = work / f"input{ext}"
    f.save(src)

    args = clean_video.defaults()
    args.input = str(src)
    args.output = str(work / "cleaned.mp4")
    args.model = CFG["model"]
    args.backend = CFG["backend"]
    form = request.form
    if form.get("system") == "model" and CFG["classifier"]:
        args.classifier = CFG["classifier"]
    for key, name in (("threshold", "threshold"), ("maxpause", "max_pause"), ("keeppause", "keep_pause")):
        try:
            setattr(args, name, float(form[key]))
        except (KeyError, TypeError, ValueError):
            pass
    args.cut_gaps = form.get("cutgaps") == "1"
    args.force = form.get("force") == "1"

    JOBS[job_id] = {"state": "running", "log": [f"Файл: {f.filename}"], "work": str(work)}
    threading.Thread(target=run_job, args=(job_id, args), daemon=True).start()
    return jsonify({"job": job_id})


@app.get("/status/<job_id>")
def status(job_id: str):
    job = JOBS.get(job_id) or abort(404)
    return jsonify({k: v for k, v in job.items() if k != "output"})


@app.get("/file/<job_id>/output")
def output(job_id: str):
    job = JOBS.get(job_id) or abort(404)
    path = job.get("output")
    if not path or not Path(path).is_file():
        abort(404)
    return send_file(path, as_attachment=bool(request.args.get("download")),
                     download_name="cleaned.mp4", conditional=True)


@app.get("/work/<job_id>/<path:name>")
def work_file(job_id: str, name: str):
    job = JOBS.get(job_id) or abort(404)
    return send_from_directory(job["work"], name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1", help="зөвхөн энэ компьютер (анхдагч)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--work", default=os.environ.get("MNSC_WORK", "webapp_jobs"),
                   help="бичлэг, тайлан хадгалах хавтас")
    p.add_argument("--classifier", help="сургасан загварын хавтас, жишээ models/xlmr")
    p.add_argument("--model", default="large-v3", help="Whisper модел")
    p.add_argument("--backend", default="faster")
    p.add_argument("--threshold", type=float, default=0.75, help="интерфэйсийн анхдагч босго")
    p.add_argument("--max-size", type=int, default=2048, help="хамгийн том файл, МБ")
    args = p.parse_args()

    clf = args.classifier
    if clf:
        d = Path(clf)
        if not d.is_absolute() and not d.exists():
            d = Path(os.environ.get("MNSC_ROOT", ".")) / clf
        if not (d / "model.pt").is_file():
            raise SystemExit(f"[!] {d}/model.pt алга. Эхлээд train.py ажиллуулна, эсвэл --classifier-гүй нээнэ үү.")
        clf = str(d)
    CFG.update(work=args.work, classifier=clf, model=args.model, backend=args.backend,
               threshold=args.threshold)
    Path(args.work).mkdir(parents=True, exist_ok=True)
    app.config["MAX_CONTENT_LENGTH"] = args.max_size * 1024 * 1024
    print(f"Систем: {'загвар ' + Path(clf).name if clf else 'дүрмийн baseline'} | Whisper: {args.model}")
    print(f"Ажлын хавтас: {Path(args.work).resolve()}")
    print(f"\n  Хөтчөөр нээнэ:  http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
