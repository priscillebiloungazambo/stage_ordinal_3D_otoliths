# Demandes de ma directrice de stage

Suivi de chaque demande de Pr. Émilie Poisson Caillault : où se trouve la réponse et où j'en suis.

Statut : ✅ fait · 🔄 en cours · ⏳ à faire

## Red Wine

| Date | Demande | Réponse (fichier) | Statut |
|---|---|---|---|
| 16/11 | Lire et comprendre l'article de Haas & Hüllermeier (2025) | rapports des semaines 1 et 2 | ✅ |
| 16/11 | S'entraîner sur Red Wine avec la méthode de l'article | `redwine/notebooks/03_redwine_uncertainty.ipynb`, section 2 | ✅ |
| 11/12 | Entrées / sortie : 11 attributs → 1 note de qualité | `01_redwine_exploration.ipynb`, section 1 | ✅ |
| 11/12 | Répartition des notes de qualité | `01_redwine_exploration.ipynb`, section 2 | ✅ |
| 11/12 | Qualité en fonction de chaque attribut | `01_redwine_exploration.ipynb`, section 3 | ✅ |
| 11/12 | Boîtes à moustaches (sur les 1 599 vins) | `01_redwine_exploration.ipynb`, section 4 | ✅ |
| 11/12 | Matrice de corrélation | `01_redwine_exploration.ipynb`, section 5 | ✅ |
| 11/12 | Quel est le classifieur ? (RF ?) → LightGBM | `01_redwine_exploration.ipynb`, section 6 | ✅ |
| 11/12 | Comment sont faits les plis (folds) ? | `01_redwine_exploration.ipynb`, section 7 | ✅ |
| 11/12 | Enregistrer les résultats en .csv | `redwine/results/01_exploration/` | ✅ |
| 11/12 | Tout mettre dans un notebook | `01_redwine_exploration.ipynb` | ✅ |
| 15/12 | Vérifier que mon script donne les mêmes résultats que le code des auteurs | `02_redwine_authors_code.ipynb` | 🔄 à lancer moi-même dans Colab |
| 15/12 | Expliquer en détail les métriques (MCR, MAE, MSE, QWK) et les 14 mesures | `03_redwine_uncertainty.ipynb`, section 1 | ✅ |
| 15/12 | Impact de 5 plis au lieu de 10 | `03_redwine_uncertainty.ipynb`, section 3 | ✅ |
| 15/12 | Regrouper en 3 classes (3-4 / 5-6 / 7-8) | `03_redwine_uncertainty.ipynb`, section 4 | 🔄 valeur de la classe 5-6 à confirmer |
| 15/12 | Impact d'écarts inégaux entre les classes | `03_redwine_uncertainty.ipynb`, section 4.1 | ✅ |
| 15/12 | Terminer Red Wine avant de passer aux otolithes | – | 🔄 jusqu'au 18/12 |

## Otolithes

| Date | Demande | Réponse (fichier) | Statut |
|---|---|---|---|
| 16/11 | Classes d'habitat : benthique, démersal, pélagique | `archive/otoliths_add_habitats_v1.py` (première version) | ✅ |
| 15/12 | Prendre l'habitat dans la colonne W « chp4Nicolas Habitat » | `otoliths/notebooks/01_otoliths_exploration.ipynb` | ⏳ janvier |
| 15/12 | Ne pas toucher au CSV : créer une copie dans le notebook et y ajouter la colonne habitat | `otoliths/notebooks/01_otoliths_exploration.ipynb` | ⏳ janvier |
| 15/12 | Coder l'habitat 0/1/2, puis 1/2/10, et tester 1/3/10 | `otoliths/notebooks/02_otoliths_ordinal_tabular.ipynb` | ⏳ janvier |
| 16/11 | Voxels / données 3D | `otoliths/notebooks/03_otoliths_3d_features.ipynb` | ⏳ février |
| 16/11 | Regarder le code de Nicolas (HAL) | `docs/` (notes) | ⏳ |

## Points à signaler

- 5 noms d'espèces sont écrits différemment dans `param_otoliths.csv` et dans le fichier de Nicolas (ex. *Dicentrachus* / *Dicentrarchus*). À corriger dans la copie, pas dans le fichier d'origine.
- Le fichier de Nicolas mélange « Benthique » (français) et « Demersal », « Pelagic » (anglais).
