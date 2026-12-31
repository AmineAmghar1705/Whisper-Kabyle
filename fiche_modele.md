---
language:
- kab
license: apache-2.0
base_model: openai/whisper-small
library_name: transformers
pipeline_tag: automatic-speech-recognition
tags:
- whisper
- kabyle
- berber
- tamazight
datasets:
- fsicoli/common_voice_22_0
metrics:
- wer
- cer
model-index:
- name: whisper-small-kabyle
  results:
  - task:
      type: automatic-speech-recognition
      name: Automatic Speech Recognition
    dataset:
      name: Common Voice 22 (kab), 500 phrases du test
      type: fsicoli/common_voice_22_0
      config: kab
      split: test
    metrics:
    - type: wer
      value: 29.7
      name: WER (texte normalisé)
    - type: cer
      value: 10.9
      name: CER (texte normalisé)
---

# Whisper-small kabyle

Transcription automatique du **kabyle** (taqbaylit), obtenue en affinant
[openai/whisper-small](https://huggingface.co/openai/whisper-small) sur Common Voice 22.

*Kabyle speech recognition, fine-tuned from Whisper-small: 29.7 % WER on 500 Common Voice 22 test sentences.*

## Résultats

Mêmes 500 phrases du test Common Voice 22 pour tous les modèles, même normalisation du texte :

| Modèle | WER | CER | Sens compris* |
|---|---|---|---|
| **Ce modèle** | **29,7 %** | **10,9 %** | **42/54** |
| [BlueRaccoon/whisper-small-kab](https://huggingface.co/BlueRaccoon/whisper-small-kab) | 41,1 % | 15,1 % | 33/54 |
| [facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all) (adaptateur kab) | 47,2 % | 13,5 % | 36/54 |

\* Jugement d'un kabylophone natif : comprend-on la phrase dite en lisant la transcription ? Les phrases ont été
tirées parmi celles où l'un des deux autres modèles se trompait, ce qui avantage ce modèle, et le jugement n'était
pas à l'aveugle. La comparaison principale reste celle des 500 phrases.

**Normalisation avant le calcul :** minuscules, ponctuation retirée, traits d'union comptés comme des espaces,
lettres sosies unifiées (`ε` → `ɛ`, `γ` → `ɣ`) et doubles lettres réduites (`tt` → `t`). Sans cette dernière règle,
le WER serait plus élevé : ces chiffres ne se comparent donc pas directement à ceux publiés ailleurs.

## Utilisation

```python
import librosa
from transformers import pipeline

transcrire = pipeline("automatic-speech-recognition", model="Aminovic06/whisper-small-kabyle")
audio, _ = librosa.load("phrase.mp3", sr=16000)
print(transcrire(audio)["text"])
```

La langue est déjà réglée : Whisper ne connaissant aucune langue berbère, le modèle réutilise le jeton du haoussa
(`<|ha|>`), une langue de la même famille (afro-asiatique) écrite en alphabet latin. Ne pas choisir une autre langue.

## Limites

- **Phrases courtes et lues :** les clips d'entraînement durent au plus 11,5 s. Les conversations spontanées, le bruit
  et les longs enregistrements n'ont pas été évalués.
- **Peu de voix :** 162 locuteurs à l'entraînement, dont 10 font 47 % des enregistrements. Certains accents ou
  parlers régionaux peuvent être moins bien reconnus.
- **Mots mal découpés ou remplacés :** environ 3 mots sur 10 diffèrent de la référence. À relire avant tout usage
  sérieux.
- **Références imparfaites :** sur 60 phrases de test réécoutées, 6 avaient une transcription de référence fausse.
- **Silence :** comme les autres Whisper, le modèle peut inventer une phrase quand personne ne parle.

## Entraînement

- **Données :** Common Voice 22 kabyle (CC0), 152 479 enregistrements, 144 h. Aucun locuteur ni aucune phrase en commun
  avec le test.
- **Réglages :** 2 passages (9 528 pas), 32 phrases par pas, taux d'apprentissage 1e-5 avec 500 pas de chauffe,
  demi-précision (fp16).
- **Matériel :** 2 × T4 sur Kaggle.
- **Suivi sur 500 phrases du dev :** WER 54,5 % au pas 1 000, 30,2 % à la fin. Le test n'a servi qu'une fois, après
  l'entraînement.
