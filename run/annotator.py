"""
Anotador em grade — Etapa 1 (taxa base).

Marca, por instância de uma busca:
  - gt_geral : 1 se é UGV esportivo (footage amador de ação esportiva ao vivo), senão 0
  - gt_muvy  : (só nos gt_geral=1) 1 se serve ao MUVY (arquibancada/evento identificável)

Características:
  - grade com thumbnail local + título + descrição (passar o olho no lixo óbvio)
  - botão "ver vídeo" abre o player do YouTube embutido SÓ naquela instância
  - persistência por video_id, salva o CSV INTEIRO (sem append duplicado)
  - reabrir continua de onde parou
  - contador de taxa base ao vivo (positivos / total)

Uso:
  python anotador_grade.py --csv caminho/da/busca.csv
  (abre em http://127.0.0.1:5000)

O arquivo de saída é <csv_sem_extensao>_annotated.csv, salvo ao lado do original.
"""

import argparse
import os
import threading
import webbrowser

import pandas as pd
from flask import Flask, request, jsonify, send_file, abort

# ----------------------------------------------------------------------
# Configuração / carga
# ----------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True, help="CSV da busca a anotar")
parser.add_argument("--port", type=int, default=5000)
ARGS = parser.parse_args()

INPUT_CSV = ARGS.csv
if not os.path.exists(INPUT_CSV):
    raise SystemExit(f"CSV não encontrado: {INPUT_CSV}")

base, _ = os.path.splitext(INPUT_CSV)
OUTPUT_CSV = base + "_annotated.csv"

REQUIRED = ["video_id", "title", "video_description"]
# thumbnail_path é opcional (cai para a URL 'thumbnail' se não existir)

def load_df():
    """Carrega o annotated se já existir (continua de onde parou), senão o original."""
    path = OUTPUT_CSV if os.path.exists(OUTPUT_CSV) else INPUT_CSV
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Colunas faltando no CSV: {missing}. Colunas presentes: {list(df.columns)}")
    # garante colunas de anotação
    for col in ("gt_geral", "gt_muvy"):
        if col not in df.columns:
            df[col] = pd.NA
    # descrição NaN -> string vazia (não quebra a tela nem o futuro prompt)
    df["video_description"] = df["video_description"].fillna("")
    return df

DF = load_df()
LOCK = threading.Lock()  # protege escrita concorrente do CSV

def save_df():
    with LOCK:
        DF.to_csv(OUTPUT_CSV, index=False)

def row_for(video_id):
    idx = DF.index[DF["video_id"] == video_id]
    return idx[0] if len(idx) else None

# ----------------------------------------------------------------------
# App
# ----------------------------------------------------------------------
app = Flask(__name__)

@app.route("/")
def index():
    return PAGE

@app.route("/api/data")
def api_data():
    """Devolve todas as instâncias + estado atual de anotação."""
    records = []
    has_path = "thumbnail_path" in DF.columns
    has_url = "thumbnail" in DF.columns
    for _, r in DF.iterrows():
        gg = r["gt_geral"]
        gm = r["gt_muvy"]
        records.append({
            "video_id": r["video_id"],
            "title": str(r["title"]),
            "description": str(r["video_description"])[:600],
            "channel": str(r["channel"]) if "channel" in DF.columns else "",
            "has_local_thumb": bool(has_path and isinstance(r.get("thumbnail_path"), str) and os.path.exists(str(r.get("thumbnail_path")))),
            "thumb_url": str(r["thumbnail"]) if has_url and isinstance(r.get("thumbnail"), str) else "",
            "gt_geral": None if pd.isna(gg) else int(gg),
            "gt_muvy": None if pd.isna(gm) else int(gm),
        })
    total = len(DF)
    annotated = int(DF["gt_geral"].notna().sum())
    positives = int((DF["gt_geral"] == 1).sum())
    muvy = int((DF["gt_muvy"] == 1).sum())
    return jsonify({
        "records": records,
        "stats": {"total": total, "annotated": annotated,
                  "positives": positives, "muvy": muvy},
    })

@app.route("/api/thumb/<video_id>")
def api_thumb(video_id):
    """Serve a thumbnail local pelo video_id (evita expor caminhos no HTML)."""
    idx = row_for(video_id)
    if idx is None:
        abort(404)
    p = DF.at[idx, "thumbnail_path"] if "thumbnail_path" in DF.columns else None
    if isinstance(p, str) and os.path.exists(p):
        return send_file(os.path.abspath(p))
    abort(404)

@app.route("/api/mark", methods=["POST"])
def api_mark():
    """Marca gt_geral e/ou gt_muvy de uma instância e persiste."""
    data = request.get_json(force=True)
    vid = data.get("video_id")
    idx = row_for(vid)
    if idx is None:
        return jsonify({"ok": False, "error": "video_id não encontrado"}), 404

    if "gt_geral" in data:
        val = data["gt_geral"]
        DF.at[idx, "gt_geral"] = pd.NA if val is None else int(val)
        # se virou negativo, gt_muvy não se aplica -> zera para 0
        if val == 0:
            DF.at[idx, "gt_muvy"] = 0
        # se virou positivo e gt_muvy estava vazio, deixa em aberto (NA) para você decidir
    if "gt_muvy" in data:
        val = data["gt_muvy"]
        DF.at[idx, "gt_muvy"] = pd.NA if val is None else int(val)

    save_df()

    total = len(DF)
    annotated = int(DF["gt_geral"].notna().sum())
    positives = int((DF["gt_geral"] == 1).sum())
    muvy = int((DF["gt_muvy"] == 1).sum())
    return jsonify({"ok": True,
                    "stats": {"total": total, "annotated": annotated,
                              "positives": positives, "muvy": muvy}})

# ----------------------------------------------------------------------
# Página (HTML + JS embutidos)
# ----------------------------------------------------------------------
PAGE = r"""
<!doctype html>
<html lang="pt-br">
<head>
<meta charset="utf-8">
<title>Anotador — taxa base</title>
<style>
  :root{
    --bg:#0f1115; --card:#171a21; --line:#262b36; --txt:#e6e9ef;
    --muted:#9aa3b2; --pos:#2ea043; --neg:#cf3b3b; --muvy:#3b82f6; --warn:#caa024;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--txt);
       font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
  header{position:sticky;top:0;z-index:100;background:var(--bg);
         border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:18px;
         align-items:center;flex-wrap:wrap}
  header h1{font-size:15px;margin:0;font-weight:600}
  .stat{font-size:13px;color:var(--muted)}
  .stat b{color:var(--txt)}
  .filterbtn{font-size:12px;background:#1f2430;color:var(--txt);border:1px solid var(--line);
             padding:5px 10px;border-radius:6px;cursor:pointer}
  .filterbtn.active{border-color:var(--muvy);color:#cfe0ff}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));
        gap:12px;padding:16px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:10px;
        overflow:hidden;display:flex;flex-direction:column}
  .card.done-pos{border-color:var(--pos)}
  .card.done-neg{border-color:var(--neg);opacity:.55}
  .thumb{width:100%;aspect-ratio:16/9;object-fit:cover;background:#000;display:block;cursor:pointer}
  .placeholder{width:100%;aspect-ratio:16/9;display:flex;align-items:center;justify-content:center;
               background:#0c0e12;color:#555;font-size:12px;cursor:pointer}
  .body{padding:10px 12px;display:flex;flex-direction:column;gap:6px;flex:1}
  .title{font-size:13px;font-weight:600;line-height:1.3}
  .chan{font-size:11px;color:var(--muted)}
  .desc{font-size:11px;color:var(--muted);max-height:54px;overflow:hidden;line-height:1.3}
  .row{display:flex;gap:6px;margin-top:auto;padding-top:6px}
  .b{flex:1;font-size:12px;font-weight:600;padding:7px 4px;border-radius:6px;cursor:pointer;
     border:1px solid var(--line);background:#1f2430;color:var(--txt)}
  .b.pos.on{background:var(--pos);border-color:var(--pos);color:#fff}
  .b.neg.on{background:var(--neg);border-color:var(--neg);color:#fff}
  .muvyrow{display:none;gap:6px;margin-top:6px}
  .muvyrow.show{display:flex}
  .b.muvy.on{background:var(--muvy);border-color:var(--muvy);color:#fff}
  .b.nomuvy.on{background:#444b5a;border-color:#444b5a;color:#fff}
  .muvylabel{font-size:10px;color:var(--muted);margin-top:8px}
  .videowrap{padding:0 12px 10px;display:none}
  .videowrap.show{display:block}
  iframe{width:100%;aspect-ratio:16/9;border:0;border-radius:8px}
  .ytlink{display:inline-block;margin-top:6px;font-size:11px;color:#7fb0ff;
          text-decoration:none}
  .ytlink:hover{text-decoration:underline}
  .hint{font-size:11px;color:var(--muted);padding:0 16px 24px}
  kbd{background:#222834;border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:11px}
</style>
</head>
<body>
<header>
  <h1>Anotador · taxa base</h1>
  <span class="stat">Anotadas <b id="s-ann">0</b>/<b id="s-tot">0</b></span>
  <span class="stat">UGV geral <b id="s-pos">0</b> · <b id="s-rate">0%</b></span>
  <span class="stat">MUVY <b id="s-muvy">0</b></span>
  <span style="flex:1"></span>
  <button class="filterbtn" data-f="all">Todas</button>
  <button class="filterbtn" data-f="todo">Pendentes</button>
  <button class="filterbtn" data-f="pos">Positivas</button>
</header>

<div id="grid" class="grid"></div>
<div class="hint">
  Clique na <b>thumbnail</b> para abrir o vídeo quando precisar confirmar.
  Marque <b>UGV geral</b> primeiro; se for positivo, aparece a linha do <b>MUVY</b>.
  Tudo é salvo automaticamente a cada clique.
</div>

<script>
let RECORDS = [];
let FILTER = "all";

async function load(){
  const r = await fetch("/api/data");
  const d = await r.json();
  RECORDS = d.records;
  setStats(d.stats);
  render();
}

function setStats(s){
  document.getElementById("s-tot").textContent = s.total;
  document.getElementById("s-ann").textContent = s.annotated;
  document.getElementById("s-pos").textContent = s.positives;
  document.getElementById("s-muvy").textContent = s.muvy;
  const rate = s.total ? Math.round(100*s.positives/s.total) : 0;
  document.getElementById("s-rate").textContent = rate + "%";
}

function visible(rec){
  if(FILTER==="all") return true;
  if(FILTER==="todo") return rec.gt_geral===null;
  if(FILTER==="pos") return rec.gt_geral===1;
  return true;
}

function render(){
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  for(const rec of RECORDS){
    if(!visible(rec)) continue;
    grid.appendChild(card(rec));
  }
}

function card(rec){
  const el = document.createElement("div");
  el.className = "card";
  if(rec.gt_geral===1) el.classList.add("done-pos");
  if(rec.gt_geral===0) el.classList.add("done-neg");

  const thumbSrc = rec.has_local_thumb ? ("/api/thumb/"+encodeURIComponent(rec.video_id))
                                       : (rec.thumb_url || "");
  const thumbHTML = thumbSrc
      ? `<img class="thumb" src="${thumbSrc}" loading="lazy" title="abrir vídeo">`
      : `<div class="placeholder">sem thumbnail — clique p/ vídeo</div>`;

  el.innerHTML = `
    ${thumbHTML}
    <div class="videowrap" id="vw-${rec.video_id}"></div>
    <div class="body">
      <div class="title">${escapeHtml(rec.title)}</div>
      <div class="chan">${escapeHtml(rec.channel)}</div>
      <div class="desc">${escapeHtml(rec.description)}</div>
      <div class="row">
        <button class="b pos ${rec.gt_geral===1?'on':''}">UGV geral</button>
        <button class="b neg ${rec.gt_geral===0?'on':''}">não</button>
      </div>
      <div class="muvyrow ${rec.gt_geral===1?'show':''}" id="mr-${rec.video_id}">
        <span class="muvylabel">MUVY?</span>
        <button class="b muvy ${rec.gt_muvy===1?'on':''}">sim</button>
        <button class="b nomuvy ${rec.gt_muvy===0?'on':''}">não</button>
      </div>
    </div>`;

  // abrir vídeo ao clicar na thumbnail/placeholder
  const thumbEl = el.querySelector(".thumb, .placeholder");
  thumbEl.addEventListener("click", ()=>toggleVideo(rec.video_id));

  const [bPos, bNeg] = el.querySelectorAll(".row .b");
  bPos.addEventListener("click", ()=>mark(rec, {gt_geral: rec.gt_geral===1?null:1}));
  bNeg.addEventListener("click", ()=>mark(rec, {gt_geral: rec.gt_geral===0?null:0}));

  const mr = el.querySelector(".muvyrow");
  const [bMuvy, bNoMuvy] = mr.querySelectorAll(".b");
  bMuvy.addEventListener("click", ()=>mark(rec, {gt_muvy: rec.gt_muvy===1?null:1}));
  bNoMuvy.addEventListener("click", ()=>mark(rec, {gt_muvy: rec.gt_muvy===0?null:0}));

  return el;
}

function toggleVideo(vid){
  const wrap = document.getElementById("vw-"+vid);
  if(!wrap) return;
  if(wrap.classList.contains("show")){
    wrap.classList.remove("show"); wrap.innerHTML="";
  } else {
    wrap.innerHTML = `<iframe src="https://www.youtube.com/embed/${vid}"
        allow="accelerometer;autoplay;clipboard-write;encrypted-media;gyroscope;picture-in-picture"
        allowfullscreen></iframe>
        <a class="ytlink" href="https://www.youtube.com/watch?v=${vid}" target="_blank"
           rel="noopener">Se não tocar aqui, abrir no YouTube ↗</a>`;
    wrap.classList.add("show");
  }
}

async function mark(rec, patch){
  // otimista: atualiza estado local e manda ao servidor
  Object.assign(rec, patch);
  if(patch.gt_geral===0) rec.gt_muvy = 0;
  const r = await fetch("/api/mark", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify(Object.assign({video_id: rec.video_id}, patch))
  });
  const d = await r.json();
  if(d.ok) setStats(d.stats);
  render();
}

function escapeHtml(s){
  return (s||"").replace(/[&<>"']/g, c => (
    {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

load();
</script>
</body>
</html>
"""

# ----------------------------------------------------------------------
if __name__ == "__main__":
    url = f"http://127.0.0.1:{ARGS.port}"
    print(f"Anotando: {INPUT_CSV}")
    print(f"Saída:    {OUTPUT_CSV}")
    print(f"Abrindo:  {url}")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(port=ARGS.port, debug=False)