"""Étapes 2 et 3.4 : crée annoter.html, page pour écouter et juger les 60 phrases de resultats/a_annoter.csv.

Usage : python page_annotation.py && open annoter.html
Les choix sont gardés dans le navigateur ; le bouton « Exporter » télécharge verdicts.csv,
à recopier ensuite dans resultats/a_annoter.csv.
"""
import json
from pathlib import Path

import pandas as pd

feuille = pd.read_csv("resultats/a_annoter.csv", keep_default_na=False)
lignes = [
    {"n": i + 1, "path": r["path"], "attendu": r["sentence"], "blue": r["blueraccoon"], "mms": r["mms"],
     "kabyle": r["kabyle"], "ok_kabyle": r["ok_kabyle"],
     "ok_blueraccoon": r["ok_blueraccoon"], "ok_mms": r["ok_mms"], "ref_fausse": r["ref_fausse"], "note": r["note"]}
    for i, r in feuille.iterrows()
]

PAGE = """<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><title>Annoter : Whisper kabyle</title>
<style>
 body{font:15px/1.45 -apple-system,system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#222;background:#fafaf8}
 h1{font-size:20px;margin:0 0 4px} .aide{color:#555;margin:0 0 16px}
 .barre{position:sticky;top:0;background:#fafaf8;padding:8px 0;border-bottom:1px solid #ddd;display:flex;gap:12px;align-items:center;z-index:1}
 .carte{background:#fff;border:1px solid #e2e2dc;border-radius:8px;padding:12px 14px;margin:12px 0}
 .carte.fait{border-left:5px solid #3a8f5c} .carte.doute{border-left:5px solid #d39b2a}
 .num{font-weight:600;color:#888;margin-right:6px} audio{width:100%;height:34px;margin:6px 0}
 table{border-collapse:collapse;width:100%} td{padding:3px 6px;vertical-align:top} td.l{width:110px;color:#666}
 .att td{font-weight:600} label{margin-right:12px;white-space:nowrap;cursor:pointer}
 input[type=text]{width:100%;box-sizing:border-box;padding:4px 6px;border:1px solid #ccc;border-radius:4px}
 button{padding:6px 12px;border-radius:6px;border:1px solid #888;background:#fff;cursor:pointer}
 .choix{display:flex;flex-wrap:wrap;gap:4px 0;margin:6px 0}
</style></head><body>
<h1>Whisper kabyle : jugement des transcriptions</h1>
<p class="aide">Critère « sens compris » : <b>ok</b> si, en lisant la transcription, un kabylophone comprend la phrase dite
(doubles lettres, petites fautes d'orthographe ou mots mal découpés ne comptent pas ; un mot qui change le sens, si).
Si la référence elle-même est fausse, cochez « réf fausse » : pas besoin de verdict.
Raccourci : la touche <b>espace</b> rejoue la dernière phrase écoutée.</p>
<div class="barre"><span id="compte"></span><button onclick="exporter()">Exporter verdicts.csv</button>
<label><input type="checkbox" id="masquer" onchange="filtrer()"> masquer les phrases faites</label></div>
<div id="liste"></div>
<script>
const LIGNES = __DONNEES__;
const CLE = "whisper-kabyle-verdicts-v3";  // v3 : ajout de notre modèle, repart du CSV
const etat = JSON.parse(localStorage.getItem(CLE) || "{}");
for (const l of LIGNES) if (!etat[l.n]) etat[l.n] = {b: l.ok_blueraccoon, m: l.ok_mms, k: l.ok_kabyle, r: l.ref_fausse, note: l.note};
let dernier = null;
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

function radio(n, champ, valeur, texte) {
  const coche = etat[n][champ] === valeur ? "checked" : "";
  return `<label><input type="radio" name="${champ}${n}" ${coche} onchange="choisir(${n},'${champ}','${valeur}')"> ${texte}</label>`;
}
function dessiner() {
  document.getElementById("liste").innerHTML = LIGNES.map(l => `
   <div class="carte" id="c${l.n}">
    <span class="num">${l.n}.</span>
    <audio controls preload="none" src="data/test/${esc(l.path)}" onplay="dernier=this"></audio>
    <table>
     <tr class="att"><td class="l">attendu</td><td>${esc(l.attendu)}</td></tr>
     <tr><td class="l">BlueRaccoon</td><td>${esc(l.blue)}</td></tr>
     <tr><td class="l">MMS</td><td>${esc(l.mms)}</td></tr>
     <tr><td class="l">Notre modèle</td><td>${esc(l.kabyle)}</td></tr>
    </table>
    <div class="choix">BlueRaccoon :&nbsp;${radio(l.n,"b","oui","ok")}${radio(l.n,"b","non","faux")}
     &nbsp;&nbsp; MMS :&nbsp;${radio(l.n,"m","oui","ok")}${radio(l.n,"m","non","faux")}
     &nbsp;&nbsp; Notre modèle :&nbsp;${radio(l.n,"k","oui","ok")}${radio(l.n,"k","non","faux")}
     &nbsp;&nbsp; <label><input type="checkbox" ${etat[l.n].r==="oui"?"checked":""} onchange="choisir(${l.n},'r',this.checked?'oui':'')"> réf fausse</label></div>
    <input type="text" placeholder="remarque (facultatif)" value="${esc(etat[l.n].note)}" oninput="choisir(${l.n},'note',this.value)">
   </div>`).join("");
  LIGNES.forEach(l => marquer(l.n)); filtrer();
}
function fait(n) { const e = etat[n]; return e.r === "oui" || (["oui","non"].includes(e.b) && ["oui","non"].includes(e.m) && ["oui","non"].includes(e.k)); }
function marquer(n) {
  const c = document.getElementById("c"+n);
  c.classList.toggle("fait", fait(n));
  c.classList.toggle("doute", /REVOIR|supposé|confirmer/i.test(etat[n].note));
}
function choisir(n, champ, valeur) {
  etat[n][champ] = valeur; localStorage.setItem(CLE, JSON.stringify(etat)); marquer(n); compter();
}
function compter() {
  document.getElementById("compte").textContent = `${LIGNES.filter(l => fait(l.n)).length} / ${LIGNES.length} jugées`;
}
function filtrer() {
  const m = document.getElementById("masquer").checked;
  LIGNES.forEach(l => document.getElementById("c"+l.n).style.display = (m && fait(l.n)) ? "none" : "");
  compter();
}
function exporter() {
  const q = s => '"' + String(s).replace(/"/g,'""') + '"';
  const csv = ["path,ok_blueraccoon,ok_mms,ok_kabyle,ref_fausse,note"].concat(
    LIGNES.map(l => [l.path, etat[l.n].b, etat[l.n].m, etat[l.n].k, etat[l.n].r, etat[l.n].note].map(q).join(","))).join("\\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"})); a.download = "verdicts.csv"; a.click();
}
document.addEventListener("keydown", e => {
  if (e.code === "Space" && e.target.tagName !== "INPUT" && dernier) { e.preventDefault(); dernier.currentTime = 0; dernier.play(); }
});
dessiner();
</script></body></html>"""

donnees = json.dumps(lignes, ensure_ascii=False).replace("</", "<\\/")
Path("annoter.html").write_text(PAGE.replace("__DONNEES__", donnees), encoding="utf-8")
print(f"annoter.html : {len(lignes)} phrases")
