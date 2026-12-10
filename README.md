# Whisper-Kabyle : reconnaissance vocale du kabyle

Fine-tuning de Whisper (OpenAI) pour transcrire le kabyle, ma langue maternelle, avec une évaluation
rigoureuse face aux modèles existants.

> Projet en cours. Étapes 1 (mesure de départ) et 2 (analyse des erreurs) terminées ; prochaine : entraînement.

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
python evaluer.py whisper-small      # ou blueraccoon, mms ; --n 500 par défaut
```

## Résultats (test Common Voice 22, 500 phrases)

| Modèle | WER | CER | Remarque |
|---|---|---|---|
| Whisper-small d'origine | 119,7 % | 96,6 % | écrit en arabe ou en faux anglais ; capte souvent les sons |
| BlueRaccoon/whisper-small-kab | **41,1 %** | 15,1 % | cohérent avec ses 41 % annoncés ; entraîné sur CV11 : recouvrement possible avec notre test |
| MMS-1b-all (Meta, adaptateur kab) | 47,2 % | **13,5 %** | meilleur sur les lettres : entend bien les sons, rate l'orthographe des mots |

Chiffres avec la normalisation de l'étape 2 (ci-dessous). Whisper-small d'origine n'a pas été relancé :
la nouvelle règle ne change presque rien pour lui (119,6 % / 96,9 % recalculés sur ses transcriptions).
Avant l'étape 2 : BlueRaccoon 42,9 % / 15,9 %, MMS 49,5 % / 14,4 %.

WER > 100 % : le modèle ajoute des mots en plus de se tromper sur tous les autres.

**Objectif de l'entraînement : passer sous 41,1 % de WER (BlueRaccoon) et sous 13,5 % de CER (MMS)** sur ce même test.

Note : BlueRaccoon (fin 2022) a été entraîné sans jeton de langue et réutilise `<|ka|>` (géorgien) ; `evaluer.py` retire ces balises, sinon elles comptent comme des mots faux.

## Analyse des erreurs par un kabylophone (étape 2)

`python analyser.py` tire 60 phrases dans `resultats/a_annoter.csv` ; `python page_annotation.py && open annoter.html`
ouvre une page pour écouter chaque phrase et juger les deux transcriptions (BlueRaccoon et MMS).

**Critère : « sens compris »** : « ok » si, en lisant la transcription, un kabylophone comprend la phrase dite.
Doubles lettres, petites fautes d'orthographe ou mots mal découpés ne comptent pas ; un mot qui change le sens, si.
(Une règle plus stricte, « se lit exactement pareil », a été essayée puis abandonnée en cours d'annotation.)

Sur 60 phrases, **5 références sont fausses** (le locuteur ne dit pas la phrase écrite) : 8 %, donc
probablement une quarantaine dans les 500 du test. Elles sont exclues du décompte ci-dessous.
Les 500 phrases du test sont pourtant **gardées telles quelles** pour le WER et le CER : tous les modèles sont
pénalisés de la même façon, la comparaison reste juste, et les chiffres restent comparables aux résultats publiés.
Conséquence : même un modèle parfait n'atteindrait pas 0 %.

| | Sens compris (55 phrases) |
|---|---|
| BlueRaccoon | 33/55 (60 %) |
| MMS | **37/55 (67 %)** |

Les deux compris : 22 · BlueRaccoon seul : 11 · MMS seul : 15 · aucun : 7.

**Conclusion :** le jugement humain et le CER placent MMS devant ; seul le WER place BlueRaccoon devant.
Le WER pénalise trop un modèle qui entend bien mais écrit mal les mots. L'entraînement suivra donc
**le WER et le CER ensemble**. Les deux modèles se complètent : sur 26 phrases, un seul des deux est compris.

### Normalisation du texte

Appliquée à la référence et à la transcription avant le calcul (`normaliser()` dans `evaluer.py`) :
Unicode NFC, sosies remplacés (`ε` grec → `ɛ`, `γ` → `ɣ`…), minuscules, ponctuation retirée,
traits d'union comptés comme des espaces, **doubles lettres réduites** (`ttazzalen` = `tazzalen`).

Différences examinées et **gardées** comme des erreurs, sur décision du kabylophone :
le schwa (`tekkseḍ` / `tekkeseḍ`), les emphatiques (`ṛ` ≠ `r`), `w`/`u` et `y`/`i` en début de mot
(`wlac` / `ulac`), et le découpage des mots (`llant swaswa` / `llantswaswa`).
