# Ordinal and evidential classification of fish otoliths

M2 TSI internship – LISIC, Université du Littoral Côte d'Opale (16/11/2026 – 09/04/2027)
Intern: Priscille Bilounga Zambo · Supervisor: Pr. Émilie Poisson Caillault

**Subject:** analysis of ordinal and evidential classifiers, applied to predicting fish traits (habitat) from 3D otoliths.

## Approach

1. **Red Wine** – reproduce the method of Haas & Hüllermeier (2025), *Uncertainty quantification in ordinal classification: a comparison of measures* (IJAR 186, 109479), and check my code against the authors' code.
2. **Otoliths, tabular data** – apply the same method to the otolith shape parameters, with habitat as an ordinal class (benthic < demersal < pelagic).
3. **Otoliths, 3D data** – features extracted from the 3D meshes.
4. **Evidential classifiers** – compare with the ordinal approach.

## Project structure

```
src/                   shared code (used for Red Wine and for the otoliths)
  ordinal_uncertainty.py   LightGBM + cross-validation + 14 uncertainty measures + PRR
redwine/               step 1
  data/                original files (never modified)
  notebooks/           01 exploration · 02 authors' code · 03 my method
  results/             one folder per notebook
otoliths/              steps 2 to 4
  data/                original SEANOE files (never modified)
  notebooks/
  results/
docs/                  supervisor requests and notes
reports/weekly/        weekly reports
archive/               earlier versions, kept for traceability
```

## Main results so far (Red Wine)

| | Accuracy | MAE | QWK |
|---|---|---|---|
| 6 classes, 10 folds | 0.706 | 0.327 | 0.632 |
| 6 classes, 5 folds | 0.682 | 0.356 | 0.604 |

- My code gives the same PRR as the authors' code (to 0.001 for 13 of the 14 measures).
- Both are about 0.02 above Table 3 of the article, with the same ranking of measures.
- With unequal gaps between classes, only the measures that use the class values (VAR, CONS_Cns, R_l1, R_l2) change.

## Running

Locally:

```
python -m venv venvotoliths
venvotoliths\Scripts\activate
python -m pip install -r requirements.txt
```

Then open the notebooks in `redwine/notebooks/` (VS Code or Jupyter).

In Google Colab: put the project folder in Google Drive (`MyDrive/stage_ordinal_3D_otoliths`). The first cell of each notebook connects Drive. Notebook 02 only runs in Colab.

## Data

- Red Wine: Cortez et al. (2009), UCI Machine Learning Repository.
- Otoliths: SEANOE dataset (3D meshes, landmarks and shape parameters).
