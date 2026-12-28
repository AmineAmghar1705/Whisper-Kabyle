"""Étape 3.2 : essai court d'entraînement (environ 30 minutes) sur Kaggle.

À coller dans le même notebook que preparer_donnees.py, après ses 4 cellules (DATA, train, dev,
processor existent déjà). Une cellule par bloc « # %% ».
Écrit pour transformers 5.20 (version installée sur Kaggle le 16/12/2026).

But : vérifier que tout tourne (mémoire, sauvegardes) et que la perte baisse, sur un petit échantillon,
avant de lancer l'entraînement complet (3.3).
"""

# %% Cellule 5 : lire un enregistrement comme Whisper le veut
# Chaque exemple = un spectrogramme (ce que le modèle entend) + des jetons (ce qu'il doit écrire).
# L'audio est converti au moment où on en a besoin, pas à l'avance (~70 Go sinon).
import librosa
import torch


class DonneesAudio(torch.utils.data.Dataset):
    """Donne, pour la i-ème phrase, son spectrogramme et ses jetons."""

    def __init__(self, df, partie):
        self.df = df
        self.dossier = DATA / partie

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        ligne = self.df.iloc[i]
        audio, _ = librosa.load(self.dossier / ligne["path"], sr=16000)   # mp3 → 16 000 valeurs par seconde
        spectro = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
        jetons = processor.tokenizer(ligne["sentence"]).input_ids
        return {"input_features": spectro, "labels": jetons}


exemple = DonneesAudio(dev, "dev")[0]
print("spectrogramme :", exemple["input_features"].shape)    # attendu : (80, 3000) = 80 bandes × 30 s
print("phrase :", processor.tokenizer.decode(exemple["labels"]))


# %% Cellule 6 : assembler plusieurs exemples en un lot
# Les phrases n'ont pas toutes la même longueur : on complète les plus courtes, et on marque ces
# compléments par -100 pour que la perte les ignore.
class Assembleur:
    def __call__(self, exemples):
        lot = processor.feature_extractor.pad(
            [{"input_features": e["input_features"]} for e in exemples], return_tensors="pt")
        etiquettes = processor.tokenizer.pad(
            [{"input_ids": e["labels"]} for e in exemples], return_tensors="pt")
        labels = etiquettes["input_ids"].masked_fill(etiquettes["attention_mask"].ne(1), -100)
        # Le modèle ajoute lui-même <|startoftranscript|> au début : on l'enlève des étiquettes
        # pour qu'il ne soit pas compté deux fois.
        if (labels[:, 0] == processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")).all():
            labels = labels[:, 1:]
        lot["labels"] = labels
        return lot


lot = Assembleur()([DonneesAudio(dev, "dev")[i] for i in range(4)])
print("lot :", lot["input_features"].shape, lot["labels"].shape)   # attendu : (4, 80, 3000) et (4, ~25)


# %% Cellule 7 : mesurer le WER et le CER sur le dev, avec la même normalisation que evaluer.py
import re
import subprocess

subprocess.run(["pip", "install", "-q", "jiwer"])
import jiwer


def normaliser(texte):
    """Copie exacte de normaliser() dans evaluer.py."""
    texte = unicodedata.normalize("NFC", texte).translate(SOSIES).lower().replace("-", " ")
    texte = re.sub(r"[^\w\s]", " ", texte)
    texte = re.sub(r"(.)\1+", r"\1", texte)
    return " ".join(texte.split())


def calculer_metriques(pred):
    """Appelée par le Trainer à chaque évaluation : jetons prédits → textes → WER et CER."""
    predits = pred.predictions.copy()
    attendus = pred.label_ids.copy()
    predits[predits == -100] = processor.tokenizer.pad_token_id      # -100 = remplissage
    attendus[attendus == -100] = processor.tokenizer.pad_token_id
    hypotheses = [normaliser(t) for t in processor.tokenizer.batch_decode(predits, skip_special_tokens=True)]
    references = [normaliser(t) for t in processor.tokenizer.batch_decode(attendus, skip_special_tokens=True)]
    return {"wer": 100 * jiwer.wer(references, hypotheses), "cer": 100 * jiwer.cer(references, hypotheses)}


# Petit échantillon pour l'essai : 4 000 phrases d'entraînement, 200 du dev pour mesurer.
essai_train = train.sample(n=4000, random_state=0).reset_index(drop=True)
essai_dev = dev.sample(n=200, random_state=0).reset_index(drop=True)
print(len(essai_train), "phrases d'essai,", len(essai_dev), "phrases de contrôle")


# %% Cellule 8 : l'essai d'entraînement
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration


class EntraineurDemiPrecision(Seq2SeqTrainer):
    """Avec 2 cartes dans un notebook, le Trainer n'applique pas fp16 au modèle : on l'active ici.
    Sans ça, les calculs restent en précision complète et la mémoire déborde (vu le 28/12/2026)."""

    def compute_loss_context_manager(self):
        return torch.autocast("cuda", dtype=torch.float16)


modele = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
modele.generation_config.language = "hausa"        # décision 3.0 : <|ha|> pour le kabyle
modele.generation_config.task = "transcribe"
modele.generation_config.forced_decoder_ids = None  # ancien réglage, remplacé par language et task

reglages = Seq2SeqTrainingArguments(
    output_dir="/kaggle/working/essai",   # dossier conservé après la session
    per_device_train_batch_size=8,        # 8 phrases par carte, soit 16 avec les 2 T4
    gradient_accumulation_steps=2,        # on cumule 2 lots avant de corriger le modèle : 32 phrases par pas
    per_device_eval_batch_size=8,
    learning_rate=1e-5,                   # petits pas : on affine un modèle déjà entraîné
    warmup_steps=50,                      # on monte doucement jusqu'à ce rythme
    max_steps=200,                        # 200 pas × 32 phrases = 6 400 phrases vues
    fp16=True,                            # calcul en demi-précision : 2 fois plus rapide sur T4
    eval_strategy="steps",
    eval_steps=100,                       # mesure du WER/CER sur le dev aux pas 100 et 200
    save_strategy="steps",
    save_steps=100,                       # sauvegarde aux mêmes moments
    save_total_limit=2,
    logging_steps=20,                     # affiche la perte tous les 20 pas
    predict_with_generate=True,           # à l'évaluation, le modèle écrit vraiment une transcription
    generation_max_length=128,
    dataloader_num_workers=4,             # 4 processus lisent les mp3 pendant que le GPU calcule
    remove_unused_columns=False,
    report_to="none",
)

entraineur = EntraineurDemiPrecision(
    model=modele,
    args=reglages,
    train_dataset=DonneesAudio(essai_train, "train"),
    eval_dataset=DonneesAudio(essai_dev, "dev"),
    data_collator=Assembleur(),
    compute_metrics=calculer_metriques,
    processing_class=processor,
)
# Whisper calcule déjà une perte moyenne, mais le Trainer croit que c'est une somme : sans cette ligne, la perte
# affichée est 4 fois trop grande (2 cartes × 2 lots cumulés).
entraineur.model_accepts_loss_kwargs = False
entraineur.train()


# %% Cellule 9 : sauvegardes et mémoire
import subprocess
print(subprocess.run("du -sh /kaggle/working/essai/*", shell=True, capture_output=True, text=True).stdout)
for i in range(torch.cuda.device_count()):
    print(f"GPU {i} : {torch.cuda.max_memory_allocated(i) / 1e9:.1f} Go utilisés au maximum")


# %% Cellule 10 : reprendre depuis une sauvegarde, comme après une coupure de Kaggle
# On repart d'un modèle neuf et on charge la dernière sauvegarde : si la reprise marche, le compteur continue
# à partir de ce pas, et la perte reste basse au lieu de repartir de plus haut.
import gc
from transformers.trainer_utils import get_last_checkpoint

sauvegarde = get_last_checkpoint("/kaggle/working/essai")
pas_sauvegarde = int(sauvegarde.split("-")[-1])      # "…/checkpoint-100" → 100
print("reprise depuis", sauvegarde)

del entraineur, modele
gc.collect()
torch.cuda.empty_cache()

modele = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
modele.generation_config.language = "hausa"
modele.generation_config.task = "transcribe"
modele.generation_config.forced_decoder_ids = None

reglages_reprise = Seq2SeqTrainingArguments(
    output_dir="/kaggle/working/essai_reprise",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=1e-5,
    warmup_steps=50,
    max_steps=pas_sauvegarde + 20,        # 20 pas de plus que la sauvegarde
    fp16=True,
    eval_strategy="no",
    save_strategy="no",
    logging_steps=10,
    dataloader_num_workers=4,
    remove_unused_columns=False,
    report_to="none",
)
entraineur = EntraineurDemiPrecision(
    model=modele,
    args=reglages_reprise,
    train_dataset=DonneesAudio(essai_train, "train"),
    data_collator=Assembleur(),
    processing_class=processor,
)
entraineur.model_accepts_loss_kwargs = False
entraineur.train(resume_from_checkpoint=sauvegarde)
for ligne in entraineur.state.log_history[-4:]:
    print(ligne)
