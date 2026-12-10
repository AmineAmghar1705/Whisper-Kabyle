"""Étape 2 : analyse des erreurs de BlueRaccoon et MMS (après evaluer.py).

Usage : python analyser.py [--n 60]
  1. Affiche les erreurs les plus fréquentes (mots et lettres) et l'effet de normalisations possibles.
  2. Écrit resultats/a_annoter.csv : n phrases ratées, à classer à la main (colonne « verdict ») :
       M = vraie erreur du modèle
       R = référence fausse (la phrase écrite ne correspond pas à ce qui est dit)
       O = simple différence d'orthographe (ṛ/r, mots collés ou séparés, e muet...)
"""
import argparse
import collections
import difflib
import re
from pathlib import Path

import jiwer
import pandas as pd

RESULTATS = Path("resultats")
MODELES = ["blueraccoon", "mms"]

# Normalisations candidates : on mesure ce que chacune ferait gagner, avant de décider
VARIANTES = {
    "ṛ → r": lambda t: t.replace("ṛ", "r"),
    "ẓ → z": lambda t: t.replace("ẓ", "z"),
    "lettres emphatiques → simples": lambda t: t.translate(str.maketrans("ṛẓṣḍṭ", "rzsdt")),
    "consonnes doublées → simples": lambda t: re.sub(r"(\w)\1", r"\1", t),
}


def charger(modele):
    return pd.read_csv(RESULTATS / f"{modele}.csv", keep_default_na=False)


def erreurs_frequentes(df):
    sortie = jiwer.process_words(list(df["ref_norm"]), list(df["hyp_norm"]))
    mots, lettres = collections.Counter(), collections.Counter()
    for ref, hyp, alignement in zip(sortie.references, sortie.hypotheses, sortie.alignments):
        for a in alignement:
            if a.type == "substitute":
                for r, h in zip(ref[a.ref_start_idx:a.ref_end_idx], hyp[a.hyp_start_idx:a.hyp_end_idx]):
                    mots[(r, h)] += 1
                    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, r, h).get_opcodes():
                        if op != "equal":
                            lettres[(r[i1:i2] or "∅", h[j1:j2] or "∅")] += 1
    return sortie, mots, lettres


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=60)
    args = parser.parse_args()

    tables = {m: charger(m) for m in MODELES}
    for modele, df in tables.items():
        sortie, mots, lettres = erreurs_frequentes(df)
        print(f"\n=== {modele} : WER {sortie.wer:.1%}  —  {sortie.substitutions} mots faux, "
              f"{sortie.deletions} oubliés, {sortie.insertions} ajoutés")
        print("Lettres :", ", ".join(f"{a}→{b} ({n})" for (a, b), n in lettres.most_common(12)))
        print("Mots    :", ", ".join(f"{a}→{b} ({n})" for (a, b), n in mots.most_common(12)))
        # mots collés : la transcription sans espaces égale la référence sans espaces
        colles = sum(r != h and r.replace(" ", "") == h.replace(" ", "")
                     for r, h in zip(df["ref_norm"], df["hyp_norm"]))
        print(f"Phrases fausses seulement à cause des espaces : {colles}")
        for nom, f in VARIANTES.items():
            wer = jiwer.wer([f(t) for t in df["ref_norm"]], [f(t) for t in df["hyp_norm"]])
            print(f"  si {nom:32s} WER {wer:.1%}")

    # Feuille à annoter : mêmes phrases, les deux modèles côte à côte
    base = tables["blueraccoon"][["path", "sentence", "ref_norm"]].copy()
    for modele, df in tables.items():
        base[modele] = df["transcription"]
        base[f"wer_{modele}"] = [round(jiwer.wer(r, h), 2) if r else 0
                                 for r, h in zip(df["ref_norm"], df["hyp_norm"])]
    ratees = base[(base["wer_blueraccoon"] > 0) | (base["wer_mms"] > 0)]
    feuille = ratees.sample(n=min(args.n, len(ratees)), random_state=0).drop(columns="ref_norm")
    feuille["verdict"] = ""
    feuille["note"] = ""
    feuille.to_csv(RESULTATS / "a_annoter.csv", index=False)
    print(f"\n{len(ratees)} phrases ratées par au moins un modèle ; "
          f"{len(feuille)} tirées dans resultats/a_annoter.csv (verdict : M, R ou O)")


if __name__ == "__main__":
    main()
