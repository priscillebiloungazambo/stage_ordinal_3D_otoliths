# Otoliths

Application dataset: 104 otoliths from 22 fish species (SEANOE). The target is the **habitat**, an ordinal class: benthic < demersal < pelagic.

## Data (`data/`)

Original SEANOE files, names unchanged:

| File | Content |
|---|---|
| `param_otoliths.csv` | shape parameters of each otolith |
| `119682.tps` | 6 landmarks per otolith |
| `119751.zip` | 3D meshes (.ply), 1.5 GB, not on GitHub |
| `121801.r` | R script provided with the data |
| `121802.md` | dataset description (README) |

The original files are never modified. The habitat column is added to a copy, inside the notebook (habitat taken from column W, "chp4Nicolas Habitat", of the comparison file).

## Planned notebooks

| Notebook | What it will do | Period |
|---|---|---|
| `01_otoliths_exploration.ipynb` | Copy of the data with habitat, class balance, species, parameters vs habitat | January |
| `02_otoliths_ordinal_tabular.ipynb` | Method of `src/ordinal_uncertainty.py` with habitat codings 0/1/2, 1/2/10, 1/3/10; mixed validation vs validation by species; 5 folds | January |
| `03_otoliths_3d_features.ipynb` | Features from the 3D meshes | February |
| `04_otoliths_ordinal_3d.ipynb` | Same method on the 3D features | February |
| `05_otoliths_evidential.ipynb` | Evidential classifiers, comparison with the ordinal approach | March |
