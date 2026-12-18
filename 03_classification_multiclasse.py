import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

from utils_pipeline import (
    charger_donnees, CANDIDATES_27, FAMILLES,
    split_par_site, split_blocs_dates, ajuster_modele_emboite, block_bootstrap_ic, RANDOM_STATE
)

def arbre_univarie_profondeur2(df_train, df_test, indice="ndvi", target_col="y_multi"):
    dt = DecisionTreeClassifier(criterion="gini", max_depth=2, random_state=RANDOM_STATE)
    dt.fit(df_train[[indice]].values, df_train[target_col].values)
    return dt.predict(df_test[[indice]].values)

def evaluer_configuration_multiclasse(df, le_multi, cols_candidates, schema="site", selection=True, standardiser_test=False):
    splits = split_par_site(df) if schema == "site" else split_blocs_dates(df)
    modeles = ["RF", "XGBoost", "SVM", "LDA", "QDA"]
    resultats = []
    matrices_confusion = {}

    f1_macro_fn = lambda yt, yp: f1_score(yt, yp, average="macro")

    for indice in ["ndvi", "ndre"]:
        y_true_all, y_pred_all, df_test_list = [], [], []
        for _, idx_tr, idx_te in splits:
            preds = arbre_univarie_profondeur2(df.iloc[idx_tr], df.iloc[idx_te], indice=indice)
            y_true_all.extend(df.iloc[idx_te]["y_multi"].values)
            y_pred_all.extend(preds)
            df_test_list.append(df.iloc[idx_te])
        df_te_concat = pd.concat(df_test_list).reset_index(drop=True)
        y_true_arr, y_pred_arr = np.array(y_true_all), np.array(y_pred_all)
        ic_low, ic_high = block_bootstrap_ic(df_te_concat, y_true_arr, y_pred_arr, f1_macro_fn)
        rappels = recall_score(y_true_arr, y_pred_arr, average=None)

        ligne = {
            "Modele": f"Arbre2_{indice.upper()}",
            "Accuracy": round(accuracy_score(y_true_arr, y_pred_arr), 4),
            "F1_Macro": round(f1_macro_fn(y_true_arr, y_pred_arr), 4),
            "IC95_F1": f"[{ic_low:.3f}; {ic_high:.3f}]",
        }
        for i, classe in enumerate(le_multi.classes_):
            ligne[f"Rappel_{classe}"] = round(rappels[i], 3)
        resultats.append(ligne)

    for nom in modeles:
        y_true_all, y_pred_all, df_test_list = [], [], []
        for _, idx_tr, idx_te in splits:
            df_tr, df_te = df.iloc[idx_tr], df.iloc[idx_te]
            clf, _, X_te_p, _ = ajuster_modele_emboite(
                nom, df_tr, cols_candidates, "y_multi",
                selection=selection, standardiser_test=standardiser_test, df_test=df_te
            )
            preds = clf.predict(X_te_p)
            y_true_all.extend(df_te["y_multi"].values)
            y_pred_all.extend(preds)
            df_test_list.append(df_te)

        df_te_concat = pd.concat(df_test_list).reset_index(drop=True)
        y_true_arr, y_pred_arr = np.array(y_true_all), np.array(y_pred_all)
        ic_low, ic_high = block_bootstrap_ic(df_te_concat, y_true_arr, y_pred_arr, f1_macro_fn)
        rappels = recall_score(y_true_arr, y_pred_arr, average=None)
        matrices_confusion[nom] = pd.DataFrame(
            confusion_matrix(y_true_arr, y_pred_arr),
            index=[f"Vrai_{c}" for c in le_multi.classes_],
            columns=[f"Pred_{c}" for c in le_multi.classes_]
        )

        ligne = {
            "Modele": nom,
            "Accuracy": round(accuracy_score(y_true_arr, y_pred_arr), 4),
            "F1_Macro": round(f1_macro_fn(y_true_arr, y_pred_arr), 4),
            "IC95_F1": f"[{ic_low:.3f}; {ic_high:.3f}]",
        }
        for i, classe in enumerate(le_multi.classes_):
            ligne[f"Rappel_{classe}"] = round(rappels[i], 3)
        resultats.append(ligne)

    return pd.DataFrame(resultats), matrices_confusion

if __name__ == "__main__":
    df, _, le_multi = charger_donnees("data/base_ble.csv")
    print("Classes multiclasses :", dict(enumerate(le_multi.classes_)))

    res_glob, _ = evaluer_configuration_multiclasse(df, le_multi, CANDIDATES_27, schema="blocs", selection=True)
    print("\n=== [MULTICLASSE] CONFIGURATION 1 : MODÈLE GLOBAL (Blocs de dates, Jeu principal) ===")
    print(res_glob.to_string(index=False))
    res_glob.to_csv("resultats/03_multiclasse_global.csv", index=False)

    res_trans, cm_trans = evaluer_configuration_multiclasse(df, le_multi, CANDIDATES_27, schema="site", selection=True)
    print("\n=== [MULTICLASSE] CONFIGURATION 4 : TRANSFERT INTER-SITES (Jeu principal) ===")
    print(res_trans.to_string(index=False))
    res_trans.to_csv("resultats/03_multiclasse_transfert_principal.csv", index=False)

    print("\nMatrice de confusion (Random Forest - Transfert) :")
    print(cm_trans["RF"])
    cm_trans["RF"].to_csv("resultats/03_matrice_confusion_RF_transfert.csv")

    vars_sat = FAMILLES["optique"] + FAMILLES["radar"]
    res_sat, _ = evaluer_configuration_multiclasse(df, le_multi, vars_sat, schema="site", selection=False)
    print("\n=== [MULTICLASSE] QR1 : SATELLITES SEULS (Optique + Radar) EN TRANSFERT ===")
    print(res_sat.to_string(index=False))
    res_sat.to_csv("resultats/03_multiclasse_satellites.csv", index=False)
