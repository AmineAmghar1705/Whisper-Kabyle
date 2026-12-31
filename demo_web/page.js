// Page de démo : enregistre ou lit un audio, puis l'envoie à modele.js qui fait la transcription.
const DUREE_MAX = 30;      // secondes : Whisper lit l'audio par fenêtres de 30 s
const VOLUME_MIN = 0.005;  // en dessous, c'est un silence : Whisper inventerait une phrase
// Le navigateur « améliore » le son du micro (volume, bruit, écho) et le déforme : le modèle se mettait à répéter un mot
const SON_BRUT = { autoGainControl: false, noiseSuppression: false, echoCancellation: false };
const EXEMPLES = [
  { fichier: "common_voice_kab_25980284.mp3", phrase: "D tanglizit ay ḥemmleɣ aṭas akk." },
  { fichier: "common_voice_kab_18190638.mp3", phrase: "Ay abrid ttun medden, yemɣi-d leḥcic di later-ik." },
  { fichier: "common_voice_kab_17614533.mp3", phrase: "Akka, amyag di teqbaylit yebḍa ɣef sin isufar" },
];

const $ = (id) => document.getElementById(id);
const etat = (message) => { $("etat").textContent = message; };
let travailleur, enregistreur, minuterie, adresse;

function occuper(oui) {
  $("fichier").disabled = oui;
  $("micro").disabled = oui;
  document.querySelectorAll(".exemple button").forEach((b) => { b.disabled = oui; });
}

// Le calcul se fait dans un « worker », à part, pour que la page ne se fige pas
$("charger").onclick = () => {
  $("charger").disabled = true;
  $("barre").hidden = false;
  etat("Téléchargement du modèle…");
  travailleur = new Worker("modele.js", { type: "module" });
  travailleur.onmessage = ({ data }) => {
    if (data.type === "progres") {
      $("barre").value = data.valeur;
      etat(data.valeur < 100 ? `Téléchargement du modèle : ${Math.round(data.valeur)} %` : "Préparation du modèle…");
    } else if (data.type === "pret") {
      $("chargement").hidden = true;
      $("outils").hidden = $("exemples").hidden = false;
      etat("Prêt. Appuyez sur Parler et dites une phrase.");
    } else if (data.type === "texte") {
      $("texte").textContent = data.texte;
      etat(`Transcrit en ${data.secondes.toFixed(1).replace(".", ",")} s`);
      occuper(false);
    } else if (data.type === "erreur") {
      echec(data.message);
    }
  };
  travailleur.onerror = (e) => echec(e.message || "chargement impossible");
  travailleur.postMessage({ type: "charger" });
};

function echec(message) {
  console.error(message);
  if ($("outils").hidden) {
    travailleur.terminate();
    $("charger").disabled = false;
    $("barre").hidden = true;
    etat("Le modèle n'a pas pu être chargé. Vérifiez votre connexion, puis réessayez.");
  } else {
    occuper(false);
    etat("La transcription a échoué. Réessayez avec une phrase plus courte.");
  }
}

async function transcrire(blob) {
  occuper(true);
  $("texte").textContent = "";
  if (adresse) URL.revokeObjectURL(adresse);
  adresse = URL.createObjectURL(blob);
  $("ecoute").src = adresse;
  $("ecoute").hidden = false;
  let son;
  try {
    // decodeAudioData ramène aussi le son à 16 kHz, la fréquence attendue par Whisper
    son = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(await blob.arrayBuffer());
  } catch {
    occuper(false);
    return etat("Ce fichier audio n'est pas lisible par votre navigateur.");
  }
  const audio = new Float32Array(son.length);  // moyenne des canaux : stéréo → mono
  for (let c = 0; c < son.numberOfChannels; c++) {
    son.getChannelData(c).forEach((v, i) => { audio[i] += v / son.numberOfChannels; });
  }
  // Une demi-seconde de marge : un enregistrement arrêté à 30 s dépasse toujours un peu
  if (son.duration > DUREE_MAX + 0.5) { occuper(false); return etat(`Audio trop long : ${DUREE_MAX} secondes au maximum.`); }
  if (!audio.some((v) => Math.abs(v) >= VOLUME_MIN)) { occuper(false); return etat("Aucun son détecté : vérifiez votre micro."); }
  etat("Transcription en cours…");
  travailleur.postMessage({ type: "transcrire", audio: audio.slice(0, DUREE_MAX * 16000) });
}

$("micro").onclick = async () => {
  if (enregistreur?.state === "recording") return enregistreur.stop();
  let flux;
  try {
    flux = await navigator.mediaDevices.getUserMedia({ audio: SON_BRUT });
  } catch {
    return etat("Micro refusé ou absent. Autorisez-le dans le navigateur, ou choisissez un fichier audio.");
  }
  const morceaux = [];
  enregistreur = new MediaRecorder(flux);
  enregistreur.ondataavailable = (e) => morceaux.push(e.data);
  enregistreur.onstop = () => {
    clearTimeout(minuterie);
    flux.getTracks().forEach((piste) => piste.stop());
    $("micro").textContent = "Parler";
    $("micro").classList.remove("actif");
    transcrire(new Blob(morceaux, { type: enregistreur.mimeType }));
  };
  occuper(true);
  $("micro").disabled = false;
  enregistreur.start();
  minuterie = setTimeout(() => enregistreur.stop(), DUREE_MAX * 1000);
  $("micro").textContent = "Arrêter";
  $("micro").classList.add("actif");
  etat("Je vous écoute…");
};

$("fichier").onchange = (e) => {
  if (e.target.files[0]) transcrire(e.target.files[0]);
  e.target.value = "";
};

for (const { fichier, phrase } of EXEMPLES) {
  const bloc = document.createElement("div");
  bloc.className = "exemple";
  const texte = document.createElement("p");
  texte.append("Phrase lue : ", Object.assign(document.createElement("strong"), { textContent: phrase, lang: "kab" }));
  const bouton = Object.assign(document.createElement("button"), { textContent: "Transcrire cet exemple" });
  bouton.onclick = async () => {
    try {
      const reponse = await fetch(`exemples/${fichier}`);
      if (!reponse.ok) throw new Error(reponse.status);
      await transcrire(await reponse.blob());
    } catch (e) {
      console.error(e);
      etat("L'exemple n'a pas pu être chargé.");
    }
    scrollTo({ top: 0, behavior: "smooth" });
  };
  bloc.append(texte, bouton);
  $("liste").append(bloc);
}
