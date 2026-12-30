"""Assemble les scripts du dossier en deux notebooks à importer dans Kaggle.

    python3 kaggle/creer_notebooks.py

- essai_entrainement.ipynb : quelques minutes de calcul, teste l'envoi sur Hugging Face puis la reprise.
- entrainement_complet.ipynb : le vrai entraînement, à lancer avec « Save & Run All ».
"""
import json
from pathlib import Path

ICI = Path(__file__).parent


def cellules(fichier):
    """Découpe un script à chaque ligne « # %% » (le texte avant la première est ignoré)."""
    texte = (ICI / fichier).read_text(encoding="utf-8")
    return ["# %%" + bloc.rstrip() for bloc in ("\n" + texte).split("\n# %%")[1:]]


def remplacer(texte, avant, apres):
    """Remplace un passage, et s'arrête s'il n'est pas présent exactement une fois."""
    assert texte.count(avant) == 1, f"passage introuvable ou en double : {avant}"
    return texte.replace(avant, apres)


def ecrire(nom, blocs):
    for bloc in blocs:
        compile(bloc, nom, "exec")   # refuse d'écrire un notebook avec une erreur de syntaxe
    notebook = {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                   "source": bloc.splitlines(keepends=True)} for bloc in blocs],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True},
        },
        "nbformat": 4, "nbformat_minor": 4,
    }
    (ICI / nom).write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(nom, ":", len(blocs), "cellules")


preparation = cellules("preparer_donnees.py")[:4]
outils = cellules("essai_court.py")[:3]                                  # cellules 5, 6 et 7
outils[2] = outils[2].split("\n# Petit échantillon pour l'essai")[0]    # sans l'échantillon de l'étape 3.2
reglages, connexion, donnees, modele, reglages_trainer, entrainement = cellules("entrainement.py")

# La connexion passe en premier : si le secret manque, on le sait tout de suite, pas après 15 min.
ecrire("entrainement_complet.ipynb",
       [connexion, *preparation, *outils, reglages, donnees, modele, reglages_trainer, entrainement])

# Essai : 1 archive de train sur 4, 20 pas, 50 phrases de suivi, et un dépôt séparé.
preparation_essai = list(preparation)
preparation_essai[1] = remplacer(preparation[1], 'telecharger("train", 4)', 'telecharger("train", 1)')
reglages_essai = remplacer(reglages, "print(", "PAS_TOTAL = PAS_SAUVEGARDE = 20   # essai seulement\n"
                           'DEPOT_MODELE = "Aminovic06/whisper-kabyle-essai"   # essai seulement\nprint(')
donnees_essai = remplacer(donnees, "n=500", "n=50")

suite = """# %% Essai : on fait comme après une coupure, avec un modèle neuf, et on continue jusqu'au pas 40
import gc
del entraineur, modele
gc.collect()
torch.cuda.empty_cache()
PAS_TOTAL = 40"""

verdict = """# %% Essai : verdict
from huggingface_hub import HfApi
infos = HfApi().model_info(DEPOT_MODELE)
fichiers = [f.rfilename for f in infos.siblings]
journal = entraineur.state.log_history
print("dépôt privé :", infos.private)
print("sauvegarde envoyée :", "last-checkpoint/trainer_state.json" in fichiers)
print("reprise puis fin au pas 40 :", sauvegarde.exists() and entraineur.state.global_step == 40)
print("WER et CER mesurés aux pas :", [l["step"] for l in journal if "eval_wer" in l], "(attendu : 20 et 40)")"""

ecrire("essai_entrainement.ipynb",
       [connexion, *preparation_essai, *outils, reglages_essai, donnees_essai, modele, reglages_trainer, entrainement,
        suite, modele, reglages_trainer, entrainement, verdict])
