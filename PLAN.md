# Plan d'avancement : Whisper-Kabyle

**But :** entraîner un Whisper qui transcrit le kabyle mieux que les modèles existants, avec une évaluation
honnête, puis en faire une démo et une ligne de CV.

**Objectif chiffré : WER < 41,1 % (BlueRaccoon) et CER < 13,5 % (MMS)** sur les 500 phrases de test.

| Étape | État |
|---|---|
| 1. Mesure de départ | ✅ terminée le 25/11/2026 |
| 2. Analyse des erreurs par un kabylophone | ✅ terminée le 10/12/2026 |
| 3. Entraînement sur Kaggle | ✅ terminée le 31/12/2026, objectif atteint |
| 4. Démo et mise en valeur | ⏳ en cours (modèle et démo en ligne le 31/12/2026) |
| 5. L'agent (Whisper + Rag-Lois) | plus tard |

---

## ✅ Étape 1 : Mesure de départ

**Pourquoi :** sans point de comparaison, impossible de dire si notre modèle est bon.

**Ce qui a été fait :** trois modèles évalués sur **les mêmes 500 phrases** du test Common Voice 22 (`evaluer.py`) :
- **Whisper-small d'origine :** il ne connaît pas le kabyle. C'est notre point de départ avant entraînement.
- **BlueRaccoon :** le meilleur Whisper kabyle publié, donc l'adversaire à battre.
- **MMS de Meta :** un autre type de modèle, qui gère déjà le kabyle.

## ✅ Étape 2 : Analyse des erreurs par un kabylophone

**Pourquoi :** le WER compte un mot comme faux dès qu'une lettre diffère. Il fallait vérifier qu'il mesure de
vraies erreurs, et pas juste des variantes d'écriture.

**Ce qui a été fait :**
- Annotation de 60 phrases avec le critère « sens compris » : MMS 37/55, BlueRaccoon 33/55.
- Normalisation décidée : seules les doubles lettres sont réduites (`tt → t`).
- Environ 8 % des références de Common Voice sont fausses.

**Conclusion :** le WER seul trompe. On suit aussi le CER.

| Modèle | WER | CER | Sens compris |
|---|---|---|---|
| BlueRaccoon | **41,1 %** | 15,1 % | 33/55 |
| MMS | 47,2 % | **13,5 %** | **37/55** |

(Décompte du 10/12/2026. Une 6ᵉ référence jugée fausse le 31/12/2026 le ramène à 54 phrases, voir 3.4.)

---

## ✅ Étape 3 : Entraînement sur Kaggle

C'est le cœur du projet, découpé en petites étapes : un entraînement qui plante après 8 heures coûte cher en temps.

### 3.0 : Deux décisions avant de coder ✅ (10/12/2026)
- [x] **Le jeton de langue : on réutilise `<|ha|>` (haoussa).** Whisper ne connaît aucune langue berbère.
  Le haoussa est de la même famille (afro-asiatique), s'écrit en alphabet latin avec des lettres spéciales,
  et Whisper le connaît mal, donc il a peu d'habitudes à désapprendre. L'arabe (mauvais alphabet) et le géorgien
  (choix de BlueRaccoon, sans rapport) sont écartés.
- [x] **Les références fausses : on garde les 500 phrases telles quelles**, et la limite est écrite dans le README.
  Tous les modèles sont pénalisés de la même façon, donc la comparaison reste juste ; le jugement « sens compris »
  sert de mesure propre.
- **Règle :** les 500 phrases de test ne servent **jamais** à l'entraînement ni au choix des réglages.
  Pendant l'entraînement, on ne regarde que le *dev* ; le test ne sert qu'une fois, à la fin.

### 3.1 : Préparer les données ✅ (16/12/2026, `kaggle/preparer_donnees.py` lancé sur Kaggle)

**Ce qu'on sait du train (exploré le 10/12/2026 à partir des fichiers texte) :**

| | train | dev |
|---|---|---|
| Enregistrements | 152 479 | 15 002 |
| Durée | 144 h | 15 h |
| Clip le plus long | 11,5 s | 10,5 s |
| Locuteurs | 162 | 135 |

- Aucun clip ne dépasse 30 s (la limite de Whisper) : rien à découper.
- Test bien séparé du train : 0 phrase et 0 locuteur en commun. Le test mesure des voix nouvelles.
- 2 389 phrases du train ont des sosies (`ε`, `γ`…) : corrigés par la même table que `evaluer.py`.
- **À surveiller :** peu de locuteurs. Le premier fait 12,7 % du train, les 10 premiers 47 %.
  Si les résultats déçoivent (3.5), limiter le nombre de clips par locuteur.
- Kaggle : téléphone vérifié, Internet possible ; le jeu Hugging Face ne demande aucune condition ni token.
- Textes : majuscules et ponctuation gardées pour l'entraînement ; normalisation seulement à l'évaluation.
- Spectrogrammes calculés pendant l'entraînement (pas à l'avance : ~70 Go).

**Fait le 16/12/2026 :**
- [x] Train et dev téléchargés sur Kaggle : 152 479 et 15 002 phrases, aucun audio manquant.
- [x] Sosies corrigés (`ε → ɛ`…) avec la même table que `evaluer.py`.
- [x] Jeton `<|ha|>` vérifié ; phrases de 20 jetons en moyenne, 103 au maximum (limite de Whisper : 448).
- La conversion de l'audio (16 kHz puis spectrogramme) se fait pendant l'entraînement (3.2).
- Machine Kaggle : 2 × T4 (15 Go), Python 3.13, torch 2.11, **transformers 5.20** (noms de réglages de la v5).
- Piège rencontré : un import interrompu laisse `pandas` à moitié chargé → redémarrer la session.

### 3.2 : Essai court ✅ (28/12/2026, `kaggle/essai_court.py`)
- [x] Entraîner sur un petit échantillon (4 000 phrases, 200 pas, 9 min 20 s, le 28/12/2026).
- [x] Vérifier que le code tourne sans erreur de mémoire (après correction : demi-précision forcée, lots de 8).
- [x] Vérifier que la *perte* baisse bien : 1,35 → 1,17 sur le dev ; WER 87,6 → 82,3 %, CER 32,6 → 30,1 %
  (200 phrases du dev, à ne pas comparer aux 500 phrases de test).
- [x] Vérifier que les sauvegardes fonctionnent : reprise depuis `checkpoint-100`, perte 1,24 au pas 120.
- Durée estimée du vrai entraînement : environ 3 h 45 par passage complet sur le train.

### 3.3 : Entraînement complet ✅ (31/12/2026)
- [x] Écrire le script (30/12/2026, `kaggle/entrainement.py`) : 2 passages, soit 9 528 pas (environ 7 h 30), et une
  sauvegarde tous les 1 000 pas sur un dépôt privé Hugging Face, car `/kaggle/working` a été perdu le 28/12/2026.
- [x] Essai de l'envoi et de la reprise sur Kaggle (30/12/2026, `kaggle/essai_entrainement.ipynb`) : sauvegardes reçues
  aux pas 20 et 40 sur le dépôt privé, reprise réussie.
- [x] Lancer `kaggle/entrainement_complet.ipynb` avec « Save & Run All » (lancé le 30/12/2026 vers 23 h 20, durée prévue
  8 à 9 h). Suivi : `last-checkpoint/trainer_state.json` sur le dépôt `Aminovic06/whisper-small-kabyle`.
- [x] Whisper-small sur tout le train, avec suivi du WER **et** du CER sur le *dev*, des phrases que le modèle
  ne voit pas pendant l'entraînement. Au dernier pas (9 528) : WER 30,2 %, CER 10,9 % sur 500 phrases du dev.
- [x] Kaggle coupe les sessions au bout d'environ 12 heures, d'où une **sauvegarde régulière** du modèle
  (*checkpoint*) pour pouvoir reprendre. Finalement, aucune coupure.

### 3.4 : Évaluation finale ✅ (31/12/2026)
- [x] `evaluer.py` sur les 500 mêmes phrases, avec le modèle ajouté au tableau du README : **WER 29,7 %, CER 10,9 %**.
- [x] Ajouter une 3ᵉ colonne à l'annotation des 60 phrases : notre modèle est-il compris ? Ça permet de comparer
  aussi au jugement humain, pas seulement aux chiffres. Sur 54 phrases : **notre modèle 42**, MMS 36, BlueRaccoon 33.

### 3.5 : Si l'objectif n'est pas atteint (pas nécessaire)
Plusieurs leviers sont possibles : entraîner plus longtemps, ajouter des données (les parties `other` ou `validated`
de Common Voice), ou passer à un modèle plus gros (Whisper-medium). On choisit d'après les erreurs observées,
pas au hasard.

---

## Étape 4 : Démo et mise en valeur
- [x] **Publier le modèle** sur Hugging Face, avec une fiche qui donne les chiffres et la méthode d'évaluation
  (31/12/2026, `fiche_modele.md`). Historique de l'entraînement gardé dans `resultats/entrainement.json`.
- [x] **Démo en ligne :** une page où l'on parle ou dépose un audio, et qui renvoie la transcription
  (31/12/2026, https://huggingface.co/spaces/Aminovic06/whisper-kabyle-demo). Hugging Face demande maintenant un abonnement PRO pour
  une page Gradio (`demo/app.py`) : la page en ligne (`demo_web/`) fait donc tourner le modèle allégé dans le navigateur.
- [x] **README final**, avec les résultats et ce que l'analyse humaine a appris.
- [x] **Pousser sur GitHub** (dépôt privé pour l'instant).
- [ ] Rendre le dépôt public et ajouter une ligne au CV.

## Étape 5 : L'agent (plus tard)
Combiner ce Whisper avec **Rag-Lois** : on pose une question juridique à l'oral en kabyle, et l'agent répond.
Ça relie les deux projets en un seul.

---

**Calendrier :** le Projet BDD a une proposition à rendre le 12/12 et un rendu final le 06/01/2027. L'étape 3.0,
qui n'est que de la réflexion, peut se faire en parallèle. L'entraînement complet (3.3) est à garder pour après le 12/12.
