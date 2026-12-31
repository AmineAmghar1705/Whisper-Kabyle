# Whisper-Kabyle : reconnaissance vocale du kabyle

Fine-tuning de Whisper (OpenAI) pour transcrire le kabyle, ma langue maternelle, avec une évaluation
rigoureuse face aux modèles existants.

> Projet en cours. Modèle entraîné : **29,7 % de WER**, contre 41,1 % pour le meilleur Whisper kabyle publié,
> sur les mêmes 500 phrases. Modèle publié : [Aminovic06/whisper-small-kabyle](https://huggingface.co/Aminovic06/whisper-small-kabyle).
> **[Essayer la démo](https://huggingface.co/spaces/Aminovic06/whisper-kabyle-demo)** : elle tourne dans le navigateur, la voix ne quitte pas l'appareil.

## Pourquoi

Whisper ne prend pas officiellement en charge le kabyle : il transcrit en arabe ou en faux anglais.
Quelques Whisper-small kabyles existent déjà (le meilleur publié, `BlueRaccoon/whisper-small-kab`,
annonce un WER de 41 % sur Common Voice 11). L'objectif est de **faire mieux, chiffres à l'appui**,
et de comparer aussi avec MMS (Meta), qui gère le kabyle.

## Plan

1. **Mesure de départ** (`evaluer.py`) : WER et CER de chaque modèle sur les **mêmes 500 phrases**
   du test Common Voice 22 (tirage fixe, `random_state=0`).
2. **Analyse des erreurs** par un kabylophone : erreur du modèle, transcription fausse dans les
   données, ou simple différence d'orthographe ? Sert à fixer la normalisation du texte.
3. **Entraînement** sur Kaggle (GPU gratuit) : fine-tuning de Whisper-small sur le train kabyle.
4. **Démo, README, CV.**
5. Ensuite : un agent qui réutilise ce modèle et [Rag-Lois](https://github.com/AmineAmghar1705/Rag-Lois).

## Données

Common Voice 22, kabyle (licence CC0), via la copie Hugging Face `fsicoli/common_voice_22_0` :
train 4,1 Go, dev 0,4 Go, test 0,5 Go (15 003 enregistrements), plus `other` et `invalidated`.

```bash
python donnees.py                    # télécharge le test dans data/
python evaluer.py whisper-small      # ou blueraccoon, mms, kabyle ; --n 500 par défaut
```

## Démo

[En ligne](https://huggingface.co/spaces/Aminovic06/whisper-kabyle-demo) (`demo_web/`) : le modèle, converti en ONNX et allégé (`convertir_onnx.py`), passe de
967 à 287 Mo et tourne dans le navigateur. Sur les mêmes 500 phrases, il est à **31,1 % de WER et 11,6 % de CER**
(29,7 % et 10,9 % pour l'original).

Version Python, avec le modèle d'origine : `pip install gradio`, puis `python demo/app.py`.

## Résultats (test Common Voice 22, 500 phrases)

| Modèle | WER | CER | Remarque |
|---|---|---|---|
| **Notre modèle** (Whisper-small, 2 passages sur le train) | **29,7 %** | **10,9 %** | 188 phrases sur 500 sans aucune faute (BlueRaccoon : 114, MMS : 71) |
| Whisper-small d'origine | 119,7 % | 96,6 % | écrit en arabe ou en faux anglais ; capte souvent les sons |
| BlueRaccoon/whisper-small-kab | 41,1 % | 15,1 % | cohérent avec ses 41 % annoncés ; entraîné sur CV11 : recouvrement possible avec notre test |
| MMS-1b-all (Meta, adaptateur kab) | 47,2 % | 13,5 % | meilleur que BlueRaccoon sur les lettres : entend bien les sons, rate l'orthographe des mots |

Chiffres avec la normalisation de l'étape 2 (ci-dessous). Whisper-small d'origine n'a pas été relancé :
la nouvelle règle ne change presque rien pour lui (119,6 % / 96,9 % recalculés sur ses transcriptions).
Avant l'étape 2 : BlueRaccoon 42,9 % / 15,9 %, MMS 49,5 % / 14,4 %.

WER > 100 % : le modèle ajoute des mots en plus de se tromper sur tous les autres.

**Objectif de l'entraînement : passer sous 41,1 % de WER (BlueRaccoon) et sous 13,5 % de CER (MMS)** sur ce même test.
**Atteint le 31/12/2026.** L'avance sur BlueRaccoon est de 11,4 points de WER (intervalle à 95 % : 9 à 14 points,
par tirage répété des phrases). Le test n'a servi qu'une fois, après l'entraînement ; ses locuteurs et ses phrases
sont absents du train.

Note : BlueRaccoon (fin 2022) a été entraîné sans jeton de langue et réutilise `<|ka|>` (géorgien) ; `evaluer.py` retire ces balises, sinon elles comptent comme des mots faux.

## Analyse des erreurs par un kabylophone (étape 2)

`python analyser.py` tire 60 phrases dans `resultats/a_annoter.csv` ; `python page_annotation.py && open annoter.html`
ouvre une page pour écouter chaque phrase et juger les transcriptions des trois modèles.

**Critère : « sens compris »** : « ok » si, en lisant la transcription, un kabylophone comprend la phrase dite.
Doubles lettres, petites fautes d'orthographe ou mots mal découpés ne comptent pas ; un mot qui change le sens, si.
(Une règle plus stricte, « se lit exactement pareil », a été essayée puis abandonnée en cours d'annotation.)

Sur 60 phrases, **6 références sont fausses** (le locuteur ne dit pas la phrase écrite) : 10 %, donc
probablement une cinquantaine dans les 500 du test. Elles sont exclues du décompte ci-dessous.
Les 500 phrases du test sont pourtant **gardées telles quelles** pour le WER et le CER : tous les modèles sont
pénalisés de la même façon, la comparaison reste juste, et les chiffres restent comparables aux résultats publiés.
Conséquence : même un modèle parfait n'atteindrait pas 0 %.

| | Sens compris (54 phrases) |
|---|---|
| **Notre modèle** | **42/54 (78 %)** |
| MMS | 36/54 (67 %) |
| BlueRaccoon | 33/54 (61 %) |

Limite : ces 60 phrases ont été tirées parmi celles où BlueRaccoon ou MMS se trompait. Elles avantagent donc notre
modèle, ajouté après coup (`ajouter_kabyle.py`) ; les 500 phrases restent la comparaison principale.
Le jugement n'est pas à l'aveugle : l'annotateur savait quel modèle il jugeait. Et notre modèle ne gagne pas partout :
sur ses 12 phrases ratées, 11 sont comprises avec au moins un des deux autres.

Pour BlueRaccoon et MMS, les deux compris : 22 · BlueRaccoon seul : 11 · MMS seul : 14 · aucun : 7.

**Conclusion de l'étape 2 :** entre ces deux modèles, le jugement humain et le CER placent MMS devant ; seul le WER
place BlueRaccoon devant.
Le WER pénalise trop un modèle qui entend bien mais écrit mal les mots. L'entraînement a donc suivi
**le WER et le CER ensemble**. Les deux modèles se complètent : sur 25 phrases, un seul des deux est compris.

### Normalisation du texte

Appliquée à la référence et à la transcription avant le calcul (`normaliser()` dans `evaluer.py`) :
Unicode NFC, sosies remplacés (`ε` grec → `ɛ`, `γ` → `ɣ`…), minuscules, ponctuation retirée,
traits d'union comptés comme des espaces, **doubles lettres réduites** (`ttazzalen` = `tazzalen`).

Différences examinées et **gardées** comme des erreurs, sur décision du kabylophone :
le schwa (`tekkseḍ` / `tekkeseḍ`), les emphatiques (`ṛ` ≠ `r`), `w`/`u` et `y`/`i` en début de mot
(`wlac` / `ulac`), et le découpage des mots (`llant swaswa` / `llantswaswa`).
