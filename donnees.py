"""Étape 1 : télécharge le jeu de test kabyle de Common Voice 22 (licence CC0).

Résultat : data/test.tsv (phrases) et data/test/*.mp3 (enregistrements).
"""
import shutil
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

DEPOT = "fsicoli/common_voice_22_0"  # copie publique de Common Voice 22 sur Hugging Face
DATA = Path("data")


def telecharger(partie):
    tsv = hf_hub_download(DEPOT, f"transcript/kab/{partie}.tsv", repo_type="dataset")
    shutil.copy(tsv, DATA / f"{partie}.tsv")

    dossier = DATA / partie
    if dossier.exists() and any(dossier.iterdir()):
        print(f"{partie} : déjà extrait")
        return
    archive = hf_hub_download(DEPOT, f"audio/kab/{partie}/kab_{partie}_0.tar", repo_type="dataset")
    dossier.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        # filter="data" : refuse les chemins dangereux (../, liens) d'une archive téléchargée
        for membre in tar.getmembers():
            if membre.isfile() and membre.name.endswith(".mp3"):
                membre.name = Path(membre.name).name  # à plat dans data/<partie>/
                tar.extract(membre, dossier, filter="data")
    print(f"{partie} : {len(list(dossier.glob('*.mp3')))} enregistrements")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    telecharger("test")
