// Worker : charge le modèle allégé (ONNX, 8 bits) et transcrit, sans bloquer la page.
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0";

const MODELE = "Aminovic06/whisper-small-kabyle-ONNX";
let reconnaitre;

async function charger() {
  const fichiers = {};  // taille reçue et taille totale de chaque gros fichier
  reconnaitre = await pipeline("automatic-speech-recognition", MODELE, {
    dtype: "q8",
    device: "wasm",
    progress_callback: (p) => {
      if (p.status !== "progress" || !p.file.endsWith(".onnx")) return;
      fichiers[p.file] = p;
      const somme = (cle) => Object.values(fichiers).reduce((s, f) => s + f[cle], 0);
      // Tant qu'un seul des deux fichiers a commencé, on se base sur la taille connue de l'ensemble
      postMessage({ type: "progres", valeur: Math.min(100, (100 * somme("loaded")) / Math.max(somme("total"), 287e6)) });
    },
  });
  postMessage({ type: "pret" });
}

async function transcrire(audio) {
  const debut = performance.now();
  // Le kabyle réutilise le jeton du haoussa, comme pendant l'entraînement
  const { text } = await reconnaitre(audio, { language: "hausa", task: "transcribe", max_new_tokens: 128 });
  postMessage({ type: "texte", texte: text.trim(), secondes: (performance.now() - debut) / 1000 });
}

onmessage = async ({ data }) => {
  try {
    await (data.type === "charger" ? charger() : transcrire(data.audio));
  } catch (e) {
    postMessage({ type: "erreur", message: String(e) });
  }
};
