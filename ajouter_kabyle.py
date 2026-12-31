"""Étape 3.4 : ajoute les transcriptions de notre modèle à resultats/a_annoter.csv, sans toucher aux jugements.

Usage : python ajouter_kabyle.py   (après python evaluer.py kabyle)
"""
import pandas as pd

FEUILLE = "resultats/a_annoter.csv"

# keep_default_na=False : une case vide reste un texte vide, au lieu de devenir NaN
feuille = pd.read_csv(FEUILLE, keep_default_na=False)
kabyle = pd.read_csv("resultats/kabyle.csv", keep_default_na=False)

# Table de correspondance : nom du fichier audio → transcription
transcriptions = kabyle.set_index("path")["transcription"]
feuille["kabyle"] = feuille["path"].map(transcriptions)
assert feuille["kabyle"].notna().all(), "phrase absente de resultats/kabyle.csv"

# Colonne à remplir à la main ; si elle existe déjà, on garde les jugements
if "ok_kabyle" not in feuille:
    feuille["ok_kabyle"] = ""

feuille.to_csv(FEUILLE, index=False)
print(f"{len(feuille)} phrases, dont {(feuille['ok_kabyle'] == '').sum()} à juger pour notre modèle")
