---
title: Reconnaissance vocale du kabyle
emoji: 🎙️
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Parlez en kabyle, la page écrit ce que vous dites
models:
- Aminovic06/whisper-small-kabyle-ONNX
- Aminovic06/whisper-small-kabyle
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

Démo de [whisper-small-kabyle](https://huggingface.co/Aminovic06/whisper-small-kabyle). Le modèle, converti en ONNX et
allégé, tourne dans le navigateur avec Transformers.js : la voix ne quitte pas l'appareil.
Exemples audio : Common Voice 22 (CC0).
