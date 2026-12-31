"""Étape 1 : mesure le taux d'erreur (WER, CER) d'un modèle sur le test kabyle.

Usage : python evaluer.py <modele> [--n 500]
  whisper-small  Whisper d'origine (ne connaît pas le kabyle)
  blueraccoon    meilleur Whisper-small kabyle publié (WER annoncé : 41 %)
  mms            MMS de Meta (modèle 1 milliard de paramètres, gère le kabyle)

Écrit resultats/<modele>.csv (chaque phrase : attendu / transcrit) et ajoute une ligne à resultats/resume.csv.
"""
import argparse
import csv
import re
import time
import unicodedata
from pathlib import Path

import jiwer
import librosa
import pandas as pd
import torch

DATA = Path("data")
RESULTATS = Path("resultats")
APPAREIL = "mps" if torch.backends.mps.is_available() else "cpu"
LOT = 16

MODELES = {
    "whisper-small": "openai/whisper-small",
    "blueraccoon": "BlueRaccoon/whisper-small-kab",
    "mms": "facebook/mms-1b-all",
    "kabyle":"Aminovic06/whisper-small-kabyle",
}


# Sosies tapés à la place des lettres kabyles (258 phrases du test ont un ε grec au lieu de ɛ)
SOSIES = str.maketrans("εԑΕԐγΓğĞ", "ɛɛƐƐɣƔǧǦ")


def normaliser(texte):
    """Même règle pour la référence et la transcription : minuscules, sans ponctuation.
    Les traits d'union (yenna-yas) sont comptés comme des espaces, les doubles lettres comme simples."""
    texte = unicodedata.normalize("NFC", texte).translate(SOSIES).lower().replace("-", " ")
    texte = re.sub(r"[^\w\s]", " ", texte)  # \w garde les lettres kabyles (ɛ, ɣ, č, ḍ, ṭ...)
    texte = re.sub(r"(.)\1+", r"\1", texte)  # gémination : tt → t, ḍḍ → ḍ (jugé sans effet sur le sens)
    return " ".join(texte.split())



def echantillon(n):
    """Les n mêmes phrases pour tous les modèles (tirage fixe)."""
    df = pd.read_csv(DATA / "test.tsv", sep="\t", quoting=csv.QUOTE_NONE, usecols=["path", "sentence"])
    df = df[df["path"].map(lambda p: (DATA / "test" / p).exists())]
    return df.sample(n=min(n, len(df)), random_state=0).reset_index(drop=True)


def charger_audio(chemin):
    audio, _ = librosa.load(DATA / "test" / chemin, sr=16000)
    return audio


def transcrire_whisper(nom, audios):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processeur = WhisperProcessor.from_pretrained(nom)
    # float32 pour tous : certains fine-tunes sont stockés en float16
    modele = WhisperForConditionalGeneration.from_pretrained(nom, dtype=torch.float32).to(APPAREIL).eval()
    # Les anciens fine-tunes (fin 2022, ex. BlueRaccoon) ont été entraînés sans jeton de langue
    # ni de tâche : leur configuration ne connaît pas « task », le modèle choisit seul.
    options = {"task": "transcribe"} if hasattr(modele.generation_config, "lang_to_id") else {}
    sorties = []
    for i in range(0, len(audios), LOT):
        entrees = processeur(audios[i:i + LOT], sampling_rate=16000, return_tensors="pt").input_features.to(APPAREIL)
        with torch.no_grad():
            ids = modele.generate(entrees, max_new_tokens=128, **options)
        textes = processeur.batch_decode(ids, skip_special_tokens=True)
        # les tokenizers anciens ne marquent pas toujours <|ka|>, <|transcribe|>... comme spéciaux
        sorties += [re.sub(r"<\|[^|]*\|>", "", t).strip() for t in textes]
        print(f"  {min(i + LOT, len(audios))}/{len(audios)}", end="\r")
    return sorties


def transcrire_mms(nom, audios):
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    processeur = AutoProcessor.from_pretrained(nom, target_lang="kab")
    modele = Wav2Vec2ForCTC.from_pretrained(nom, target_lang="kab", ignore_mismatched_sizes=True).to(APPAREIL).eval()
    sorties = []
    for i, audio in enumerate(audios):  # une phrase à la fois : pas de remplissage, résultat exact
        entrees = processeur(audio, sampling_rate=16000, return_tensors="pt").to(APPAREIL)
        with torch.no_grad():
            logits = modele(**entrees).logits
        sorties.append(processeur.decode(logits.argmax(dim=-1)[0]))
        print(f"  {i + 1}/{len(audios)}", end="\r")
    return sorties


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modele", choices=MODELES)
    parser.add_argument("--n", type=int, default=500)
    args = parser.parse_args()

    df = echantillon(args.n)
    audios = [charger_audio(p) for p in df["path"]]
    print(f"{args.modele} : {len(audios)} phrases sur {APPAREIL}")

    debut = time.time()
    nom = MODELES[args.modele]
    transcriptions = transcrire_mms(nom, audios) if args.modele == "mms" else transcrire_whisper(nom, audios)
    duree = time.time() - debut

    references = [normaliser(s) for s in df["sentence"]]
    hypotheses = [normaliser(t) for t in transcriptions]
    wer = jiwer.wer(references, hypotheses)
    cer = jiwer.cer(references, hypotheses)
    print(f"\n{args.modele} : WER {wer:.1%}  CER {cer:.1%}  ({duree:.0f} s)")

    RESULTATS.mkdir(exist_ok=True)
    df.assign(transcription=transcriptions, ref_norm=references, hyp_norm=hypotheses).to_csv(
        RESULTATS / f"{args.modele}.csv", index=False)
    nouveau = not (RESULTATS / "resume.csv").exists()
    with open(RESULTATS / "resume.csv", "a", newline="") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["modele", "n", "wer", "cer", "secondes"])
        w.writerow([args.modele, len(audios), round(wer, 4), round(cer, 4), round(duree)])


if __name__ == "__main__":
    main()
