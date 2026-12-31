"""Étape 4 : allège le modèle (poids sur 8 bits) pour la démo dans le navigateur.

À lancer dans un environnement à part : pip install "optimum-onnx[onnxruntime]" (testé avec transformers 4.57).
  1. optimum-cli export onnx --model <dossier du modèle> --task automatic-speech-recognition-with-past fp32
     (le dossier : config, generation_config et model.safetensors de notre modèle, le reste de openai/whisper-small)
  2. python convertir_onnx.py
"""
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

SORTIE = Path("modele/onnx")
SORTIE.mkdir(parents=True, exist_ok=True)

for nom in ["encoder_model", "decoder_model_merged"]:
    fichier = SORTIE / f"{nom}_quantized.onnx"
    quantize_dynamic(f"fp32/{nom}.onnx", fichier, weight_type=QuantType.QUInt8,
                     extra_options={"EnableSubgraph": True, "MatMulConstBOnly": True})
    print(nom, round(fichier.stat().st_size / 1e6), "Mo")
