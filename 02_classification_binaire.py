import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

# Le fichier pipeline_ble_corrige.py doit être enregistré sous le nom
# utils_pipeline.py (ou adapte l'import ci-dessous).
from utils_pipeline import (
    charger_donnees,
    CANDIDATES_DEFAUT,
    JEU_ROBUSTE,
    FAMILLES,
    split_par_site,
    split_blocs_dates,
    ajuster_modele_emboite,
    block_bootstrap_ic,
)

MODELES = ["RF", "XGBoost", "SVM", "LDA", "QDA"]


def regle_seuil_univariee(df_train, df_test, indice="ndvi", target_col="y_bin"):
    """Règle à seuil sur un indice, apprise sur le train (accuracy).

    Les lignes avec NaN sur l'indice sont retirées. Renvoie le sous-tableau
    test utilisé, les vraies classes et les prédictions (alignés).
    """
    tr = df_train.dropna(subset=[indice, target_col])
    te = df_test.dropna(subset=[indice, target_col])

    if tr.empty or te.empty or tr[target_col].nunique() < 2:
        raise ValueError("Données insuffisantes pour la règle à seuil.")

    x_tr = tr[indice].to_numpy()
    y_tr = tr[target_col].to_numpy()

    best_acc, best_s, best_sens = -1.0, x_tr[0], 1
    for s in np.unique(x_tr):
        for sens in (1, -1):
            pred = (x_tr >= s) if sens == 1 else (x_tr <= s)
            acc = accuracy_score(y_tr, pred.astype(int))
            if acc > best_acc:
                best_acc, best_s, best_sens = acc, s, sens

    x_te = te[indice].to_numpy()
    pred_te = (x_te >= best_s) if best_sens == 1 else (x_te <= best_s)
    return te, te[target_col].to_numpy(), pred_te.astype(int)


def _fold_df(df_te, y_true, y_pred, y_prob=None):
    """Tableau d'un pli, aligné ligne à ligne avec les prédictions."""
    out = df_te[["serie_id", "date"]].copy()
    out["y_true"] = np.asarray(y_true)
    out["y_pred"] = np.asarray(y_pred)
    if y_prob is not None:
        out["y_prob"] = np.asarray(y_prob)
    return out


def _resume(nom, plis, pos_label, avec_auc):
    """Agrège les plis et calcule les métriques avec IC bootstrap par blocs."""
    res = pd.concat(plis, ignore_index=True)
    # Tri chronologique par série, requis par le bootstrap par blocs.
    res = res.sort_values(["serie_id", "date"], kind="stable").reset_index(
        drop=True
    )
    y_true = res["y_true"].to_numpy()
    y_pred = res["y_pred"].to_numpy()

    ic_low, ic_high = block_bootstrap_ic(res, y_true, y_pred, accuracy_score)

    auc = np.nan
    if avec_auc and "y_prob" in res and len(np.unique(y_true)) == 2:
        auc = round(roc_auc_score(y_true, res["y_prob"].to_numpy()), 4)

    return {
        "Modele": nom,
        "N_test": len(res),
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "IC95_Acc": f"[{ic_low:.3f}; {ic_high:.3f}]",
        "Bal_Acc": round(balanced_accuracy_score(y_true, y_pred), 4),
        "F1_BleTendre": round(
            f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0), 4
        ),
        "AUC": auc,
    }


def evaluer_configuration_binaire(
    df, cols_candidates, schema="site", selection=True, pos_label=1
):
    splits = split_par_site(df) if schema == "site" else split_blocs_dates(df)
    resultats = []

    # Règles à seuil univariées.
    for indice in ["ndvi", "ndre"]:
        plis = []
        for nom_pli, idx_tr, idx_te in splits:
            try:
                te, y_true, preds = regle_seuil_univariee(
                    df.iloc[idx_tr], df.iloc[idx_te], indice=indice
                )
            except ValueError as e:
                print(f"[{nom_pli}] Seuil_{indice.upper()} ignoré : {e}")
                continue
            plis.append(_fold_df(te, y_true, preds))

        if plis:
            resultats.append(
                _resume(f"Seuil_{indice.upper()}", plis, pos_label, False)
            )

    # Modèles d'apprentissage.
    for nom in MODELES:
        plis = []
        for nom_pli, idx_tr, idx_te in splits:
            df_tr, df_te = df.iloc[idx_tr], df.iloc[idx_te]
            try:
                r = ajuster_modele_emboite(
                    nom,
                    df_tr,
                    df_te,
                    cols_candidates,
                    "y_bin",
                    selection=selection,
                )
            except ValueError as e:
                print(f"[{nom_pli}] {nom} ignoré : {e}")
                continue

            clf = r["modele"]
            if len(r["encodeur"].classes_) < 2:
                print(f"[{nom_pli}] {nom} ignoré : une seule classe dans le train.")
                continue

            preds = clf.predict(r["X_test"])
            probs = clf.predict_proba(r["X_test"])[:, 1]
            plis.append(_fold_df(r["df_test"], r["y_test"], preds, probs))

        if plis:
            resultats.append(_resume(nom, plis, pos_label, True))

    return pd.DataFrame(resultats)


if __name__ == "__main__":
    df, le_bin, _ = charger_donnees("data/base_ble.csv")
    encodage = dict(enumerate(le_bin.classes_))
    print("Encodage binaire :", encodage)

    # Classe positive = blé tendre si on la trouve, sinon 1.
    pos_label = next(
        (i for i, c in encodage.items() if "tendre" in str(c).lower()), 1
    )

    configs = [
        (
            "[BINAIRE] CONFIGURATION 1 : MODÈLE GLOBAL (Blocs de dates, Jeu principal)",
            CANDIDATES_DEFAUT, "blocs", True,
            "resultats/02_binaire_global.csv",
        ),
        (
            "[BINAIRE] CONFIGURATION 4 : TRANSFERT INTER-SITES (Jeu principal)",
            CANDIDATES_DEFAUT, "site", True,
            "resultats/02_binaire_transfert_principal.csv",
        ),
        (
            "[BINAIRE] TRANSFERT INTER-SITES (Jeu robuste)",
            JEU_ROBUSTE, "site", True,
            "resultats/02_binaire_transfert_robuste.csv",
        ),
        (
            "[BINAIRE] QR1 : SATELLITES SEULS (Optique + Radar) EN TRANSFERT",
            FAMILLES["optique"] + FAMILLES["radar"], "site", False,
            "resultats/02_binaire_satellites.csv",
        ),
    ]

    for titre, cols, schema, selection, sortie in configs:
        res = evaluer_configuration_binaire(
            df, cols, schema=schema, selection=selection, pos_label=pos_label
        )
        print(f"\n=== {titre} ===")
        print(res.to_string(index=False))
        res.to_csv(sortie, index=False)
