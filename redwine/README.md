# Red Wine

Training dataset for the method of Haas & Hüllermeier (2025): 1,599 red wines, 11 physico-chemical attributes, quality score from 3 to 8 (6 ordered classes).

## Notebooks (run in this order)

| Notebook | What it does | Where it runs | Results |
|---|---|---|---|
| `01_redwine_exploration.ipynb` | Class distribution, attributes vs quality, boxplots, correlation, folds | local or Colab | `results/01_exploration/` |
| `02_redwine_authors_code.ipynb` | Runs the authors' official code, unchanged, and compares it with the article and with my code | Colab only | `results/02_authors_code/` |
| `03_redwine_uncertainty.ipynb` | My method (`src/ordinal_uncertainty.py`): reference, 10 vs 5 folds, 3 classes, unequal gaps | local or Colab | `results/03_uncertainty/` |

## Data (`data/`)

Original UCI files, names unchanged: `winequality-red.csv`, `winequality-white.csv`, `winequality.names`.

## Result file names

In `results/03_uncertainty/`, each experiment has a name such as `redwine_6classes_10folds`, and three files:

- `prr_<name>.csv`: PRR of the 14 uncertainty measures
- `performance_<name>.csv`: accuracy, MAE, MSE, QWK
- `rejection_curves_<name>.png`: rejection curves
