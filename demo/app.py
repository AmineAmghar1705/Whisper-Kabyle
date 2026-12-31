"""Étape 4 : démo en ligne. On parle ou on dépose un audio en kabyle, la page affiche la transcription.

Usage : python demo/app.py, puis ouvrir l'adresse affichée.
"""
import gradio as gr
import librosa
from transformers import pipeline

DUREE_MAX = 30  # secondes : Whisper lit l'audio par fenêtres de 30 s
VOLUME_MIN = 0.005  # en dessous, on considère que c'est un silence (1 = volume maximal)

# Chargé une seule fois, au démarrage : dans la fonction, il serait rechargé à chaque phrase
transcrire = pipeline("automatic-speech-recognition", model="Aminovic06/whisper-small-kabyle")


def reconnaitre(chemin):
    if chemin is None:
        return "Enregistrez une phrase ou déposez un fichier audio."
    audio, frequence = librosa.load(chemin, sr=16000)  # Whisper attend du 16 kHz
    if len(audio) / frequence > DUREE_MAX:
        return f"Audio trop long : {DUREE_MAX} secondes au maximum."
    if abs(audio).max() < VOLUME_MIN:  # sur un silence, Whisper invente une phrase
        return "Aucun son détecté : vérifiez votre micro."
    return transcrire(audio)["text"].strip()


page = gr.Interface(
    fn=reconnaitre,
    inputs=gr.Audio(sources=["microphone", "upload"], type="filepath", label="Votre phrase en kabyle"),
    outputs=gr.Textbox(label="Transcription"),
    title="Reconnaissance vocale du kabyle",
    description="Parlez en kabyle ou déposez un audio de 30 secondes au maximum. Le modèle est un Whisper-small "
                "affiné sur Common Voice : 29,7 % de mots erronés sur le test. Il est entraîné sur des phrases "
                "courtes et lues, il peut donc se tromper davantage sur une conversation. "
                "[Fiche du modèle](https://huggingface.co/Aminovic06/whisper-small-kabyle)",
    submit_btn="Transcrire",
    clear_btn="Effacer",
    flagging_mode="never",
)

if __name__ == "__main__":
    page.launch()
