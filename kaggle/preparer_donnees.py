"""Étape 3.1 : préparer les données d'entraînement sur Kaggle.

À copier dans un notebook Kaggle, une cellule par bloc « # %% ».
Réglages du notebook : Accelerator = GPU T4 x2, Internet = On (téléphone vérifié).
Le jeu Hugging Face fsicoli/common_voice_22_0 ne demande pas d'accepter de conditions : pas de token.
"""

# %% Cellule 1 : vérifier la machine (GPU, disque, versions)
# Il faut environ 9 Go libres dans /tmp : 4 Go d'archives + 4 Go d'audio extrait.
import subprocess   # dans un notebook, on peut écrire à la place : !nvidia-smi … et !df -h …
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
subprocess.run(["df", "-h", "/kaggle/working", "/tmp"])
import torch, transformers
print(torch.__version__, transformers.__version__)

# %% Cellule 2 : télécharger et extraire l'audio (même logique que donnees.py)
# Différences : plusieurs archives (le train en a 4), et chaque archive est supprimée après extraction.
import csv, shutil, tarfile, unicodedata
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

DEPOT = "fsicoli/common_voice_22_0"
DATA = Path("/tmp/cv")   # disque temporaire : les mp3 ne doivent pas finir dans les sorties du notebook
DATA.mkdir(parents=True, exist_ok=True)

def telecharger(partie, nb_archives):
    tsv = hf_hub_download(DEPOT, f"transcript/kab/{partie}.tsv", repo_type="dataset")
    shutil.copy(tsv, DATA / f"{partie}.tsv")
    dossier = DATA / partie
    dossier.mkdir(exist_ok=True)
    for i in range(nb_archives):
        archive = hf_hub_download(DEPOT, f"audio/kab/{partie}/kab_{partie}_{i}.tar",
                                  repo_type="dataset", local_dir=DATA / "tar")
        with tarfile.open(archive) as tar:
            for membre in tar.getmembers():
                if membre.isfile() and membre.name.endswith(".mp3"):
                    membre.name = Path(membre.name).name           # tous les mp3 à plat dans le dossier
                    tar.extract(membre, dossier, filter="data")    # refuse les chemins dangereux
        Path(archive).unlink()   # l'archive n'est plus utile : on libère la place
    print(partie, ":", len(list(dossier.glob("*.mp3"))), "enregistrements")

telecharger("dev", 1)
telecharger("train", 4)

# %% Cellule 3 : nettoyer les textes
# On garde majuscules et ponctuation (le modèle apprend à écrire un texte naturel) ;
# la comparaison sans majuscules ni ponctuation se fait à l'évaluation (normaliser() dans evaluer.py).
SOSIES = str.maketrans("εԑΕԐγΓğĞ", "ɛɛƐƐɣƔǧǦ")   # la même table que dans evaluer.py

def nettoyer(texte):
    return " ".join(unicodedata.normalize("NFC", str(texte)).translate(SOSIES).split())

def charger(partie):
    df = pd.read_csv(DATA / f"{partie}.tsv", sep="\t", quoting=csv.QUOTE_NONE,
                     usecols=["path", "sentence", "client_id"])
    df["sentence"] = df["sentence"].map(nettoyer)
    df = df[df["path"].map(lambda p: (DATA / partie / p).exists())]   # garde seulement l'audio présent
    return df.reset_index(drop=True)

train, dev = charger("train"), charger("dev")
print(len(train), "phrases train,", len(dev), "phrases dev")

# %% Cellule 4 : le jeton haoussa en action (décision 3.0 : <|ha|> réutilisé pour le kabyle)
# Le processor = extracteur (son → spectrogramme) + tokenizer (texte → jetons).
from transformers import WhisperProcessor

processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="hausa", task="transcribe")

ids = processor.tokenizer("Ɣriɣ-d i tɣellist.").input_ids
print(processor.tokenizer.decode(ids))     # attendu : <|startoftranscript|><|ha|><|transcribe|><|notimestamps|>…
print(len(ids), "jetons")

longueurs = train["sentence"].map(lambda s: len(processor.tokenizer(s).input_ids))
print(longueurs.describe())                # Whisper accepte au plus 448 jetons

# %% Suite (pas encore écrite) : les spectrogrammes sont calculés PENDANT l'entraînement
# (data collator), car 152 000 spectrogrammes calculés à l'avance prendraient ~70 Go.
