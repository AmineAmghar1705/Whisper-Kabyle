# Plan d'avancement : Whisper-Kabyle

**But :** entraîner un Whisper qui transcrit le kabyle mieux que les modèles existants, avec une évaluation
honnête, puis en faire une démo et une ligne de CV.

**Objectif chiffré : WER < 41,1 % (BlueRaccoon) et CER < 13,5 % (MMS)** sur les 500 phrases de test.

| Étape | État |
|---|---|
| 1. Mesure de départ | ✅ terminée le 25/11/2026 |
| 2. Analyse des erreurs par un kabylophone | ✅ terminée le 10/12/2026 |
| 3. Entraînement sur Kaggle | ⏳ en cours (3.0 fait, prochaine : 3.1) |
| 4. Démo et mise en valeur | à faire |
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

---

## ⏳ Étape 3 : Entraînement sur Kaggle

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

### 3.1 : Préparer les données
- [ ] Charger le *train* kabyle de Common Voice 22 (4,1 Go) dans un notebook Kaggle.
- [ ] Appliquer la même correction des sosies (`ε → ɛ`…) aux textes d'entraînement. Sinon le modèle apprend
  les fautes de frappe.
- [ ] Convertir l'audio au format attendu par Whisper : 16 kHz, transformé en spectrogramme, une sorte d'« image » du son.

### 3.2 : Essai court (environ 30 minutes)
- [ ] Entraîner sur quelques centaines de phrases seulement.
- [ ] Vérifier que le code tourne sans erreur de mémoire.
- [ ] Vérifier que la *perte* (l'erreur que le modèle cherche à réduire) baisse bien.
- [ ] Vérifier que les sauvegardes fonctionnent.

### 3.3 : Entraînement complet
- [ ] Whisper-small sur tout le train, avec suivi du WER **et** du CER sur le *dev*, des phrases que le modèle
  ne voit pas pendant l'entraînement.
- [ ] Kaggle coupe les sessions au bout d'environ 12 heures, d'où une **sauvegarde régulière** du modèle
  (*checkpoint*) pour pouvoir reprendre.

### 3.4 : Évaluation finale
- [ ] `evaluer.py` sur les 500 mêmes phrases, avec le modèle ajouté au tableau du README.
- [ ] Ajouter une 3ᵉ colonne à l'annotation des 60 phrases : notre modèle est-il compris ? Ça permet de comparer
  aussi au jugement humain, pas seulement aux chiffres.

### 3.5 : Si l'objectif n'est pas atteint
Plusieurs leviers sont possibles : entraîner plus longtemps, ajouter des données (les parties `other` ou `validated`
de Common Voice), ou passer à un modèle plus gros (Whisper-medium). On choisit d'après les erreurs observées,
pas au hasard.

---

## Étape 4 : Démo et mise en valeur
- [ ] **Publier le modèle** sur Hugging Face, avec une fiche qui donne les chiffres et la méthode d'évaluation.
- [ ] **Démo en ligne :** une page où l'on parle ou dépose un audio, et qui renvoie la transcription
  (Gradio sur Hugging Face Spaces, gratuit).
- [ ] **README final**, avec les résultats et ce que l'analyse humaine a appris.
- [ ] **Pousser sur GitHub** et ajouter une ligne au CV.

## Étape 5 : L'agent (plus tard)
Combiner ce Whisper avec **Rag-Lois** : on pose une question juridique à l'oral en kabyle, et l'agent répond.
Ça relie les deux projets en un seul.

---

**Calendrier :** le Projet BDD a une proposition à rendre le 12/12 et un rendu final le 06/01/2027. L'étape 3.0,
qui n'est que de la réflexion, peut se faire en parallèle. L'entraînement complet (3.3) est à garder pour après le 12/12.
