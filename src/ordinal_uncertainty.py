"""
Incertitude en classification ordinale - reproduction simplifiée de
Haas & Hüllermeier (2025), "Uncertainty quantification in ordinal classification:
A comparison of measures", sur Red Wine, puis application aux otolithes 3D.

Auteure : Priscille Bilounga Zambo - Stage M2 TSI, LISIC (ULCO)

Ce fichier sert pour Red Wine ET pour les otolithes : il ne dépend d'aucun jeu de données.

Utilisation dans un notebook :
    import sys; sys.path.insert(0, "../../src")
    from ordinal_uncertainty import experience
    prr, perf = experience(X, y, valeurs, "redwine_6classes_10folds", n_plis=10, dossier="../results/03_uncertainty")

Utilisation en ligne de commande (depuis la racine du projet) :
    python src/ordinal_uncertainty.py --csv redwine/data/winequality-red.csv --sortie redwine/results/03_uncertainty
    python src/ordinal_uncertainty.py --csv redwine/data/winequality-red.csv --plis 5 --sortie ...
    python src/ordinal_uncertainty.py --csv mon.csv --cible Habitat_ordinal --valeurs 1 2 10 --groupe Latin_name --sortie ...

Sorties (dans le dossier indiqué, "results" par défaut) :
    - prr_<nom>.csv              : PRR des 14 mesures du tableau 3 (moyenne ± écart-type sur les plis)
    - performance_<nom>.csv      : accuracy, MAE, MSE, QWK du modèle
    - rejection_curves_<nom>.png : courbes de rejet (ACC et MAE)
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


def _triplets(motif):
    """Compte les triplets 110/011 (unimodaux) et 101 (bimodaux) d'un motif de 0 et de 1."""
    tu = tdu = 0
    K = len(motif)
    for i in range(K - 2):
        for j in range(i + 1, K - 1):
            for k in range(j + 1, K):
                t = (motif[i], motif[j], motif[k])
                if t in ((1, 1, 0), (0, 1, 1)):
                    tu += 1
                elif t == (1, 0, 1):
                    tdu += 1
    return tu, tdu


def _accord_van_der_eijk(q):
    """Coefficient d'accord A de Van der Eijk (entre -1 et 1), comme dans le code officiel."""
    q = np.array(q, dtype=float)
    K = len(q)
    A = 0.0
    for _ in range(K):
        if q.max() <= 0:
            break
        motif = (q > 0).astype(int)
        tu, tdu = _triplets(motif)
        U = 1.0 if tu == 0 and tdu == 0 else ((K - 2) * tu - (K - 1) * tdu) / ((K - 2) * (tu + tdu))
        m = q[q > 0].min()
        A += motif.sum() * m * U * (1 - (motif.sum() - 1) / (K - 1))
        q = q - motif * m
    return A


def u_accord(p, v):             # 1 - CA (Van der Eijk, ramené entre 0 et 1)
    return np.array([1 - (1 + _accord_van_der_eijk(ligne)) / 2 for ligne in p])


def _dfu(ligne):
    """Distance à l'unimodalité : plus grande remontée en s'éloignant de la classe la plus probable."""
    pos = int(np.argmax(ligne))
    ecart = 0.0
    for i in range(pos, len(ligne) - 1):
        ecart = max(ecart, ligne[i + 1] - ligne[i])
    for i in range(pos, 0, -1):
        ecart = max(ecart, ligne[i - 1] - ligne[i])
    return ecart


def u_dfu(p, v):                # DFU (Pavlopoulos & Likas)
    return np.array([_dfu(ligne) for ligne in p])


def _risque_bayes(p, v, puissance):
    d = np.abs(v[:, None] - v[None, :]) ** puissance    # distances entre classes
    risque = p @ d                                      # risque de prédire chaque classe
    return risque.min(1)                                # risque de la meilleure prédiction


def u_risque_l1(p, v):          # R_l1 : erreur absolue attendue de la meilleure prédiction
    return _risque_bayes(p, v, 1)


def u_risque_l2(p, v):          # R_l2 : erreur au carré attendue de la meilleure prédiction
    return _risque_bayes(p, v, 2)


MESURES = {
    "CONF": u_confiance, "MARG": u_marge, "ENT": u_entropie,
    "VAR": u_variance, "CONS_Cns": u_tastle, "CONS_C1": u_leik, "CONS_C2": u_blair_lacy,
    "CONS_CA": u_accord, "DFU": u_dfu,
    "ORD_ENT": u_ord_entropie, "ORD_MARG": u_ord_marge, "ORD_VAR": u_ord_variance,
    "R_l1": u_risque_l1, "R_l2": u_risque_l2,
}   # les 14 mesures du tableau 3 de l'article, dans le même ordre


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
def experience(X, y, valeurs, nom, groupes=None, n_plis=10, graine=42, dossier="results"):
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

    os.makedirs(dossier, exist_ok=True)
    df = pd.DataFrame(lignes_prr)
    tab = (df.groupby(["mesure", "erreur"])["PRR"].agg(["mean", "std"]).round(3)
             .unstack("erreur").reindex(list(MESURES)))
    tab.to_csv(os.path.join(dossier, f"prr_{nom}.csv"))
    perf = pd.DataFrame(lignes_perf).drop(columns="pli").agg(["mean", "std"]).round(3)
    perf.to_csv(os.path.join(dossier, f"performance_{nom}.csv"))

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
    fig.savefig(os.path.join(dossier, f"rejection_curves_{nom}.png"), dpi=150)
    plt.close(fig)

    print(f"\n=== {nom} : performances du modèle (moyenne / écart-type sur {n_plis} plis) ===")
    print(perf.to_string())
    print(f"\n=== {nom} : PRR par mesure (plus c'est haut, mieux c'est) ===")
    print(tab["mean"].to_string())
    return tab, perf


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--csv", help="fichier de données (par défaut : redwine/data/winequality-red.csv)")
    a.add_argument("--cible", default="quality")
    a.add_argument("--valeurs", type=float, nargs="+",
                   help="valeur numérique de chaque classe, dans l'ordre (ex. 0 1 5)")
    a.add_argument("--groupe", help="colonne de groupe (ex. espece) pour une validation par groupe")
    a.add_argument("--ignorer", nargs="*", default=[], help="colonnes à ne pas utiliser comme variables")
    a.add_argument("--nom", default=None)
    a.add_argument("--plis", type=int, default=10, help="nombre de plis de la validation croisée (10 par défaut)")
    a.add_argument("--sortie", default="results", help="dossier où enregistrer les résultats")
    args = a.parse_args()

    if args.csv is None:
        args.csv = os.path.join("redwine", "data", "winequality-red.csv")   # depuis la racine du projet
    df = pd.read_csv(args.csv, sep=None, engine="python")
    nom = args.nom or os.path.splitext(os.path.basename(args.csv))[0].lower()

    classes = np.sort(df[args.cible].unique())               # ex. 3,4,5,6,7,8 -> 0..5
    y = np.searchsorted(classes, df[args.cible].to_numpy())
    valeurs = args.valeurs if args.valeurs else list(range(len(classes)))
    assert len(valeurs) == len(classes), "il faut une valeur par classe"
    groupes = df[args.groupe].to_numpy() if args.groupe else None
    a_retirer = [args.cible] + ([args.groupe] if args.groupe else []) + args.ignorer
    X = df.drop(columns=a_retirer).select_dtypes("number").to_numpy(dtype=float)

    print(f"{nom} : {len(y)} exemples, {X.shape[1]} variables, classes {list(classes)}, "
          f"valeurs {valeurs}, effectifs {np.bincount(y).tolist()}")
    print(f"Validation croisée à {args.plis} plis")
    experience(X, y, valeurs, nom, groupes, n_plis=args.plis, dossier=args.sortie)


if __name__ == "__main__":
    main()
