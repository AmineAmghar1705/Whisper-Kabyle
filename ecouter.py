"""Étape 2 : écoute les phrases de resultats/a_annoter.csv (macOS).

Usage : python ecouter.py 1-10    les phrases 1 à 10
        python ecouter.py 4       la phrase 4
        python ecouter.py 3 5 7   plusieurs phrases
Chaque phrase est annoncée, affichée (attendu / BlueRaccoon / MMS) puis jouée deux fois.
"""
import subprocess
import sys
import time

import pandas as pd

feuille = pd.read_csv("resultats/a_annoter.csv", keep_default_na=False)

numeros = []
for arg in sys.argv[1:] or ["1-10"]:
    debut, _, fin = arg.partition("-")
    numeros += range(int(debut), int(fin or debut) + 1)

for n in numeros:
    ligne = feuille.iloc[n - 1]
    print(f"\n{n}. attendu : {ligne['sentence']}\n   BlueR.  : {ligne['blueraccoon']}\n   MMS     : {ligne['mms']}")
    subprocess.run(["say", "-v", "Thomas", f"phrase {n}"])
    for _ in range(2):
        subprocess.run(["afplay", f"data/test/{ligne['path']}"])
        time.sleep(0.7)
    time.sleep(1)
