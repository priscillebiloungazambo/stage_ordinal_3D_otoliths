"""
Incertitude en classification ordinale - reproduction simplifiée de
Haas & Hüllermeier (2025), "Uncertainty quantification in ordinal classification:
A comparison of measures", sur Red Wine, puis application aux otolithes 3D.

Auteure : Priscille Bilounga Zambo - Stage M2 TSI, LISIC (ULCO)

Utilisation (Colab ou local) :
    python incertitude_ordinale.py                  # Red Wine (téléchargé depuis UCI)
    python incertitude_ordinale.py --csv mon.csv --cible habitat_ordinal \
        --valeurs 0 1 5 --groupe espece            # otolithes

Sorties dans le dossier resultats/ :
    - prr_<nom>.csv        : score PRR de chaque mesure (moyenne ± écart-type sur 10 plis)
    - performances_<nom>.csv : accuracy, MAE, MSE, QWK du modèle
    - courbes_rejet_<nom>.png : courbes de rejet (ACC et MAE)
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from scipy.stats import entropy
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

URL_RED_WINE = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                "wine-quality/winequality-red.csv")


# ---------------------------------------------------------------------------
# 1. Mesures d'incertitude
#    p : tableau (n_exemples, K) de probabilités ; v : valeur numérique de chaque
#    classe (par défaut 0, 1, ..., K-1 ; pour les habitats on peut tester 0, 1, 5).
#    Convention : plus la valeur est GRANDE, plus le modèle DOUTE.
# ---------------------------------------------------------------------------
def u_confiance(p, v):          # CONF : 1 - plus grande probabilité
    return 1 - p.max(1)


def u_marge(p, v):              # MARG : 1 - (p1 - p2)
    s = np.sort(p, 1)
    return 1 - (s[:, -1] - s[:, -2])


def u_entropie(p, v):           # ENT : entropie de Shannon
    return entropy(p.T)


def u_variance(p, v):           # VAR : variance de la classe prédite (utilise les valeurs v)
    mu = p @ v
    return ((v[None, :] - mu[:, None]) ** 2 * p).sum(1)


def u_tastle(p, v):             # 1 - consensus de Tastle & Wierman (utilise les valeurs v)
    mu = p @ v
    d = np.abs(v[None, :] - mu[:, None]) / (v.max() - v.min())
    return -(p * np.log2(1 - d + 1e-25)).sum(1)


def _cumul(p):                  # F_k = P(classe <= k), pour k = 1..K-1
    return np.cumsum(p, 1)[:, :-1]


def u_leik(p, v):               # 1 - C1 (Leik) : n'utilise que l'ORDRE
    K = p.shape[1]
    return 1 - np.abs(_cumul(p) - 0.5).sum(1) / ((K - 1) / 2)


def u_blair_lacy(p, v):         # 1 - C2 (Blair & Lacy) : n'utilise que l'ORDRE
    K = p.shape[1]
    return 1 - ((_cumul(p) - 0.5) ** 2).sum(1) / ((K - 1) / 4)


def u_ord_entropie(p, v):       # ORD_ENT : décomposition binaire avec l'entropie
    F = np.clip(_cumul(p), 1e-12, 1 - 1e-12)
    return -(F * np.log(F) + (1 - F) * np.log(1 - F)).sum(1)


def u_ord_variance(p, v):       # ORD_VAR : décomposition binaire avec la variance
    F = _cumul(p)
    return (F * (1 - F)).sum(1)


def u_ord_marge(p, v):          # ORD_MARG : décomposition binaire avec la marge
    F = _cumul(p)
    return (1 - np.abs(2 * F - 1)).sum(1)


MESURES = {
    "CONF": u_confiance, "MARG": u_marge, "ENT": u_entropie,
    "VAR": u_variance, "CONS_Cns": u_tastle, "CONS_C1": u_leik, "CONS_C2": u_blair_lacy,
    "ORD_ENT": u_ord_entropie, "ORD_MARG": u_ord_marge, "ORD_VAR": u_ord_variance,
}


# ---------------------------------------------------------------------------
# 2. Décisions de Bayes : la meilleure classe à prédire dépend de l'erreur visée
# ---------------------------------------------------------------------------
def decision(p, v, perte):
    if perte == "ACC":                                    # classe la plus probable
        return p.argmax(1)
    d = np.abs(v[:, None] - v[None, :])                  # distances entre classes
    if perte == "MSE":
        d = d ** 2
    risque = p @ d                                        # risque de prédire chaque classe
    return risque.argmin(1)


def erreur_par_exemple(y, yhat, v, perte):
    if perte == "ACC":
        return (y != yhat).astype(float)
    e = np.abs(v[y] - v[yhat])
    return e if perte == "MAE" else e ** 2


# ---------------------------------------------------------------------------
# 3. Courbe de rejet et PRR
#    On rejette d'abord les exemples les plus incertains et on mesure l'erreur
#    restante. PRR = 1 : rejet parfait (oracle) ; PRR = 0 : comme le hasard.
# ---------------------------------------------------------------------------
def courbe_rejet(erreurs, incertitude):
    n = len(erreurs)
    ordre = np.argsort(-incertitude, kind="stable")        # plus incertain d'abord
    restant = erreurs.sum() - np.concatenate([[0], np.cumsum(erreurs[ordre])])[:n]
    return restant / n                                     # erreur moyenne (sur n) après rejet


def prr(erreurs, incertitude):
    if erreurs.sum() == 0:
        return np.nan
    mesure = courbe_rejet(erreurs, incertitude).mean()
    oracle = courbe_rejet(erreurs, erreurs).mean()
    hasard = erreurs.mean() * (1 - np.arange(len(erreurs)) / len(erreurs)).mean()
    return (hasard - mesure) / (hasard - oracle)


# ---------------------------------------------------------------------------
# 4. Expérience complète en validation croisée
# ---------------------------------------------------------------------------
def experience(X, y, valeurs, nom, groupes=None, n_plis=10, graine=42):
    K = len(valeurs)
    v = np.asarray(valeurs, dtype=float)
    if groupes is None:
        cv = StratifiedKFold(n_splits=n_plis, shuffle=True, random_state=graine).split(X, y)
    else:   # validation PAR ESPÈCE : une espèce n'est jamais à la fois en train et en test
        cv = StratifiedGroupKFold(n_splits=n_plis, shuffle=True,
                                  random_state=graine).split(X, y, groupes)

    lignes_prr, lignes_perf, courbes = [], [], {"ACC": {}, "MAE": {}}
    for pli, (tr, te) in enumerate(cv):
        sc = StandardScaler().fit(X[tr])
        clf = LGBMClassifier(random_state=graine, verbose=-1)
        clf.fit(sc.transform(X[tr]), y[tr])
        p = np.zeros((len(te), K))                         # gère une classe absente du pli
        p[:, clf.classes_] = clf.predict_proba(sc.transform(X[te]))

        y_acc = decision(p, v, "ACC")
        lignes_perf.append({
            "pli": pli,
            "ACC": accuracy_score(y[te], y_acc),
            "MAE": erreur_par_exemple(y[te], decision(p, v, "MAE"), v, "MAE").mean(),
            "MSE": erreur_par_exemple(y[te], decision(p, v, "MSE"), v, "MSE").mean(),
            "QWK": cohen_kappa_score(y[te], y_acc, weights="quadratic"),
        })
        for perte in ["ACC", "MAE", "MSE"]:
            err = erreur_par_exemple(y[te], decision(p, v, perte), v, perte)
            for m, f in MESURES.items():
                u = f(p, v)
                lignes_prr.append({"pli": pli, "erreur": perte, "mesure": m, "PRR": prr(err, u)})
                if perte in courbes:
                    courbes[perte].setdefault(m, []).append(
                        np.interp(np.linspace(0, 0.9, 46), np.linspace(0, 1, len(err), endpoint=False),
                                  courbe_rejet(err, u) / np.maximum(1 - np.linspace(0, 1, len(err), endpoint=False), 1e-9)))

    os.makedirs("resultats", exist_ok=True)
    df = pd.DataFrame(lignes_prr)
    tab = (df.groupby(["mesure", "erreur"])["PRR"].agg(["mean", "std"]).round(3)
             .unstack("erreur").reindex(list(MESURES)))
    tab.to_csv(f"resultats/prr_{nom}.csv")
    perf = pd.DataFrame(lignes_perf).drop(columns="pli").agg(["mean", "std"]).round(3)
    perf.to_csv(f"resultats/performances_{nom}.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, perte, titre in zip(axes, ["ACC", "MAE"], ["Taux d'erreur", "MAE"]):
        for m in ["CONF", "ENT", "VAR", "CONS_C2", "ORD_VAR"]:
            ax.plot(np.linspace(0, 90, 46), np.mean(courbes[perte][m], 0), label=m)
        ax.set_xlabel("Pourcentage d'exemples rejetés (%)")
        ax.set_ylabel(f"{titre} sur les exemples gardés")
        ax.set_title(f"{nom} : courbe de rejet ({titre})")
        ax.grid(alpha=.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(f"resultats/courbes_rejet_{nom}.png", dpi=150)

    print(f"\n=== {nom} : performances du modèle (moyenne / écart-type sur {n_plis} plis) ===")
    print(perf.to_string())
    print(f"\n=== {nom} : PRR par mesure (plus c'est haut, mieux c'est) ===")
    print(tab["mean"].to_string())
    return tab, perf


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--csv", help="fichier de données (par défaut : Red Wine)")
    a.add_argument("--cible", default="quality")
    a.add_argument("--valeurs", type=float, nargs="+",
                   help="valeur numérique de chaque classe, dans l'ordre (ex. 0 1 5)")
    a.add_argument("--groupe", help="colonne de groupe (ex. espece) pour une validation par groupe")
    a.add_argument("--ignorer", nargs="*", default=[], help="colonnes à ne pas utiliser comme variables")
    a.add_argument("--nom", default=None)
    args = a.parse_args()

    if args.csv is None:
        df = pd.read_csv("winequality_red.csv ", sep=";")
        nom = args.nom or "RedWine"
    else:
        df = pd.read_csv(args.csv, sep=None, engine="python")
        nom = args.nom or os.path.splitext(os.path.basename(args.csv))[0]

    classes = np.sort(df[args.cible].unique())               # ex. 3,4,5,6,7,8 -> 0..5
    y = np.searchsorted(classes, df[args.cible].to_numpy())
    valeurs = args.valeurs if args.valeurs else list(range(len(classes)))
    assert len(valeurs) == len(classes), "il faut une valeur par classe"
    groupes = df[args.groupe].to_numpy() if args.groupe else None
    a_retirer = [args.cible] + ([args.groupe] if args.groupe else []) + args.ignorer
    X = df.drop(columns=a_retirer).select_dtypes("number").to_numpy(dtype=float)

    print(f"{nom} : {len(y)} exemples, {X.shape[1]} variables, classes {list(classes)}, "
          f"valeurs {valeurs}, effectifs {np.bincount(y).tolist()}")
    experience(X, y, valeurs, nom, groupes)


if __name__ == "__main__":
    main()
