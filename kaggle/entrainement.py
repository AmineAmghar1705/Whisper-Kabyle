"""Étape 3.3 : entraînement complet sur Kaggle."""
# %% Réglages
NB_PASSAGES = 2
PHRASES_PAR_PAS = 32 # 8 phrases × 2 cartes × 2 lots cumulés.
PAS_TOTAL = len(train)//PHRASES_PAR_PAS * NB_PASSAGES
PAS_SAUVEGARDE = 1000  # une sauvegarde toutes les 45 min environ (1 000 pas × 2,8 s)
PAS_CHAUFFE = 500  # environ 5 % du total : on monte doucement jusqu'au rythme normal
DEPOT_MODELE = "Aminovic06/whisper-small-kabyle"  # dépôt privé Hugging Face
print("nombre total de pas :", PAS_TOTAL)
# %% Connexion à Hugging Face
from huggingface_hub import login
from kaggle_secrets import UserSecretsClient

jeton = UserSecretsClient().get_secret("HF_TOKEN")
login(token=jeton)   
# %% Données
dev_suivi = dev.sample(n=500, random_state=0).reset_index(drop=True)
print(len(train), "phrases d'entraînement,", len(dev_suivi), "phrases de contrôle")
# %% Modèle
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


# %% Réglages du Trainer
reglages = Seq2SeqTrainingArguments(
    output_dir="/kaggle/working/entrainement",  # sauvegardes locales, copiées sur Hugging Face
    per_device_train_batch_size=8,        # 8 phrases par carte, soit 16 avec les 2 T4
    gradient_accumulation_steps=2,        # on cumule 2 lots avant de corriger le modèle : 32 phrases par pas
    per_device_eval_batch_size=8,
    learning_rate=1e-5,                   # petits pas : on affine un modèle déjà entraîné
    warmup_steps=PAS_CHAUFFE,             # on monte doucement jusqu'à ce rythme
    max_steps=PAS_TOTAL,                  # 2 passages complets sur le train
    fp16=True,                            # calcul en demi-précision : 2 fois plus rapide sur T4
    eval_strategy="steps",
    eval_steps=PAS_SAUVEGARDE,            # mesure du WER/CER sur dev_suivi tous les 1 000 pas
    save_strategy="steps",
    save_steps=PAS_SAUVEGARDE,            # sauvegarde aux mêmes moments
    save_total_limit=2,
    logging_steps=100,                    # affiche la perte tous les 100 pas
    predict_with_generate=True,           # à l'évaluation, le modèle écrit vraiment une transcription
    generation_max_length=128,
    dataloader_num_workers=4,             # 4 processus lisent les mp3 pendant que le GPU calcule
    remove_unused_columns=False,
    report_to="none",
    push_to_hub=True,                     # envoie les sauvegardes sur Hugging Face
    hub_model_id=DEPOT_MODELE,            # le dépôt où les envoyer
    hub_private_repo=True,                # dépôt créé en privé
    hub_strategy="checkpoint",            # envoie aussi last-checkpoint, pour reprendre après une coupure
)
# %% Entraînement

entraineur = EntraineurDemiPrecision(
    model=modele,
    args=reglages,
    train_dataset=DonneesAudio(train, "train"),
    eval_dataset=DonneesAudio(dev_suivi, "dev"),
    data_collator=Assembleur(),
    compute_metrics=calculer_metriques,
    processing_class=processor,
)

# Whisper calcule déjà une perte moyenne, mais le Trainer croit que c'est une somme : sans cette ligne, la perte
# affichée est 4 fois trop grande (2 cartes × 2 lots cumulés).
entraineur.model_accepts_loss_kwargs = False

# Reprise : on récupère la dernière sauvegarde envoyée sur Hugging Face, s'il y en a une.
from huggingface_hub import snapshot_download

dossier = snapshot_download(DEPOT_MODELE, allow_patterns="last-checkpoint/*")
sauvegarde = Path(dossier) / "last-checkpoint"

if sauvegarde.exists():
    print("reprise depuis la sauvegarde")
    entraineur.train(resume_from_checkpoint=str(sauvegarde))
else:
    print("premier lancement")
    entraineur.train()
