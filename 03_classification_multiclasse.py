import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Le fichier pipeline_ble_corrige.py doit être enregistré sous le nom
# utils_pipeline.py (ou adapte l'import ci-dessous).
from utils_pipeline import (
    charger_donnees,
    CANDIDATES_DEFAUT,
    FAMILLES,
    split_par_site,
    split_blocs_dates,
    ajuster_modele_emboite,
    block_bootstrap_ic,
    RANDOM_STATE,
)

MODELES = ["RF", "XGBoost", "SVM", "LDA", "QDA"]


def f1_macro_fn(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def arbre_univarie_profondeur2(df_train, df_test, indice="ndvi", target_col="y_multi"):
    """Arbre de profondeur 2 sur un seul indice.

    Les NaN sont retirés. Comme pour les modèles, on retire du test les lignes
    dont la classe est absente du train (impossibles à prédire).
    Renvoie le sous-tableau test utilisé, les vraies classes et les prédictions.
    """
    tr = df_train.dropna(subset=[indice, target_col])
    te = df_test.dropna(subset=[indice, target_col])
    te = te[te[target_col].isin(tr[target_col].unique())]

    if tr.empty or te.empty or tr[target_col].nunique() < 2:
        raise ValueError("Données insuffisantes pour l'arbre.")

    dt = DecisionTreeClassifier(
        criterion="gini", max_depth=2, random_state=RANDOM_STATE
    )
    dt.fit(tr[[indice]].to_numpy(), tr[target_col].to_numpy())
    preds = dt.predict(te[[indice]].to_numpy())
    return te, te[target_col].to_numpy(), preds


def _fold_df(df_te, y_true, y_pred):
    """Tableau d'un pli, aligné ligne à ligne avec les prédictions."""
    out = df_te[["serie_id", "date"]].copy()
    out["y_true"] = np.asarray(y_true)
    out["y_pred"] = np.asarray(y_pred)
    return out


def _resume(nom, plis, classes):
    """Agrège les plis ; renvoie la ligne de résultats et la matrice de confusion.

    Les classes sont celles de l'encodage global (y_multi). Un rappel est NaN
    pour une classe absente du test, et non 0.
    """
    res = pd.concat(plis, ignore_index=True)
    # Tri chronologique par série, requis par le bootstrap par blocs.
    res = res.sort_values(["serie_id", "date"], kind="stable").reset_index(
        drop=True
    )
    y_true = res["y_true"].to_numpy()
    y_pred = res["y_pred"].to_numpy()

    labels = np.arange(len(classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    support = cm.sum(axis=1)
    rappels = np.where(support > 0, np.diag(cm) / np.maximum(support, 1), np.nan)

    ic_low, ic_high = block_bootstrap_ic(res, y_true, y_pred, f1_macro_fn)

    ligne = {
        "Modele": nom,
        "N_test": len(res),
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "F1_Macro": round(f1_macro_fn(y_true, y_pred), 4),
        "IC95_F1": f"[{ic_low:.3f}; {ic_high:.3f}]",
    }
    for i, classe in enumerate(classes):
        ligne[f"Rappel_{classe}"] = (
            round(rappels[i], 3) if np.isfinite(rappels[i]) else np.nan
        )

    cm_df = pd.DataFrame(
        cm,
        index=[f"Vrai_{c}" for c in classes],
        columns=[f"Pred_{c}" for c in classes],
    )
    return ligne, cm_df


def evaluer_configuration_multiclasse(
    df, le_multi, cols_candidates, schema="site", selection=True
):
    splits = split_par_site(df) if schema == "site" else split_blocs_dates(df)
    classes = list(le_multi.classes_)
    resultats = []
    matrices_confusion = {}

    # Arbres univariés.
    for indice in ["ndvi", "ndre"]:
        plis = []
        for nom_pli, idx_tr, idx_te in splits:
            try:
                te, y_true, preds = arbre_univarie_profondeur2(
                    df.iloc[idx_tr], df.iloc[idx_te], indice=indice
                )
            except ValueError as e:
                print(f"[{nom_pli}] Arbre2_{indice.upper()} ignoré : {e}")
                continue
            plis.append(_fold_df(te, y_true, preds))

        if plis:
            nom = f"Arbre2_{indice.upper()}"
            ligne, cm = _resume(nom, plis, classes)
            resultats.append(ligne)
            matrices_confusion[nom] = cm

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
                    "y_multi",
                    selection=selection,
                )
            except ValueError as e:
                print(f"[{nom_pli}] {nom} ignoré : {e}")
                continue

            enc = r["encodeur"]
            if len(enc.classes_) < 2:
                print(f"[{nom_pli}] {nom} ignoré : une seule classe dans le train.")
                continue

            preds = r["modele"].predict(r["X_test"])
            # Retour aux classes de l'encodage global (y_multi) pour que les
            # matrices de confusion et les rappels portent les bons noms.
            y_true_glob = enc.inverse_transform(r["y_test"])
            y_pred_glob = enc.inverse_transform(np.asarray(preds).astype(int))
            plis.append(_fold_df(r["df_test"], y_true_glob, y_pred_glob))

        if plis:
            ligne, cm = _resume(nom, plis, classes)
            resultats.append(ligne)
            matrices_confusion[nom] = cm

    return pd.DataFrame(resultats), matrices_confusion


if __name__ == "__main__":
    df, _, le_multi = charger_donnees("data/base_ble.csv")
    print("Classes multiclasses :", dict(enumerate(le_multi.classes_)))

    res_glob, _ = evaluer_configuration_multiclasse(
        df, le_multi, CANDIDATES_DEFAUT, schema="blocs", selection=True
    )
    print("\n=== [MULTICLASSE] CONFIGURATION 1 : MODÈLE GLOBAL (Blocs de dates, Jeu principal) ===")
    print(res_glob.to_string(index=False))
    res_glob.to_csv("resultats/03_multiclasse_global.csv", index=False)

    res_trans, cm_trans = evaluer_configuration_multiclasse(
        df, le_multi, CANDIDATES_DEFAUT, schema="site", selection=True
    )
    print("\n=== [MULTICLASSE] CONFIGURATION 4 : TRANSFERT INTER-SITES (Jeu principal) ===")
    print(res_trans.to_string(index=False))
    res_trans.to_csv("resultats/03_multiclasse_transfert_principal.csv", index=False)

    if "RF" in cm_trans:
        print("\nMatrice de confusion (Random Forest - Transfert) :")
        print(cm_trans["RF"])
        cm_trans["RF"].to_csv("resultats/03_matrice_confusion_RF_transfert.csv")

    vars_sat = FAMILLES["optique"] + FAMILLES["radar"]
    res_sat, _ = evaluer_configuration_multiclasse(
        df, le_multi, vars_sat, schema="site", selection=False
    )
    print("\n=== [MULTICLASSE] QR1 : SATELLITES SEULS (Optique + Radar) EN TRANSFERT ===")
    print(res_sat.to_string(index=False))
    res_sat.to_csv("resultats/03_multiclasse_satellites.csv", index=False)
