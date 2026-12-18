import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from utils_pipeline import (
    charger_donnees, CANDIDATES_27, JEU_ROBUSTE, FAMILLES,
    split_par_site, split_blocs_dates, ajuster_modele_emboite, block_bootstrap_ic
)

def regle_seuil_univariee(df_train, df_test, indice="ndvi", target_col="y_bin"):
    x_tr = df_train[indice].values
    y_tr = df_train[target_col].values
    seuils = np.unique(x_tr)
    best_acc, best_s, best_sens = -1.0, seuils[0], 1

    for s in seuils:
        for sens in [1, -1]:
            pred = (x_tr >= s).astype(int) if sens == 1 else (x_tr <= s).astype(int)
            acc = accuracy_score(y_tr, pred)
            if acc > best_acc:
                best_acc, best_s, best_sens = acc, s, sens

    x_te = df_test[indice].values
    return (x_te >= best_s).astype(int) if best_sens == 1 else (x_te <= best_s).astype(int)

def evaluer_configuration_binaire(df, cols_candidates, schema="site", selection=True, standardiser_test=False):
    splits = split_par_site(df) if schema == "site" else split_blocs_dates(df)
    modeles = ["RF", "XGBoost", "SVM", "LDA", "QDA"]
    resultats = []

    for indice in ["ndvi", "ndre"]:
        y_true_all, y_pred_all, df_test_list = [], [], []
        for _, idx_tr, idx_te in splits:
            preds = regle_seuil_univariee(df.iloc[idx_tr], df.iloc[idx_te], indice=indice)
            y_true_all.extend(df.iloc[idx_te]["y_bin"].values)
            y_pred_all.extend(preds)
            df_test_list.append(df.iloc[idx_te])
        df_te_concat = pd.concat(df_test_list).reset_index(drop=True)
        y_true_arr, y_pred_arr = np.array(y_true_all), np.array(y_pred_all)
        ic_low, ic_high = block_bootstrap_ic(df_te_concat, y_true_arr, y_pred_arr, accuracy_score)
        resultats.append({
            "Modele": f"Seuil_{indice.upper()}",
            "Accuracy": round(accuracy_score(y_true_arr, y_pred_arr), 4),
            "IC95_Acc": f"[{ic_low:.3f}; {ic_high:.3f}]",
            "Bal_Acc": round(balanced_accuracy_score(y_true_arr, y_pred_arr), 4),
            "F1_BleTendre": round(f1_score(y_true_arr, y_pred_arr, pos_label=1), 4),
            "AUC": np.nan
        })

    for nom in modeles:
        y_true_all, y_pred_all, y_prob_all, df_test_list = [], [], [], []
        for _, idx_tr, idx_te in splits:
            df_tr, df_te = df.iloc[idx_tr], df.iloc[idx_te]
            clf, _, X_te_p, _ = ajuster_modele_emboite(
                nom, df_tr, cols_candidates, "y_bin",
                selection=selection, standardiser_test=standardiser_test, df_test=df_te
            )
            preds = clf.predict(X_te_p)
            probs = clf.predict_proba(X_te_p)[:, 1]
            y_true_all.extend(df_te["y_bin"].values)
            y_pred_all.extend(preds)
            y_prob_all.extend(probs)
            df_test_list.append(df_te)

        df_te_concat = pd.concat(df_test_list).reset_index(drop=True)
        y_true_arr, y_pred_arr, y_prob_arr = np.array(y_true_all), np.array(y_pred_all), np.array(y_prob_all)
        ic_low, ic_high = block_bootstrap_ic(df_te_concat, y_true_arr, y_pred_arr, accuracy_score)

        resultats.append({
            "Modele": nom,
            "Accuracy": round(accuracy_score(y_true_arr, y_pred_arr), 4),
            "IC95_Acc": f"[{ic_low:.3f}; {ic_high:.3f}]",
            "Bal_Acc": round(balanced_accuracy_score(y_true_arr, y_pred_arr), 4),
            "F1_BleTendre": round(f1_score(y_true_arr, y_pred_arr, pos_label=1), 4),
            "AUC": round(roc_auc_score(y_true_arr, y_prob_arr), 4)
        })

    return pd.DataFrame(resultats)

if __name__ == "__main__":
    df, le_bin, _ = charger_donnees("data/base_ble.csv")
    print("Encodage binaire :", dict(enumerate(le_bin.classes_)))

    res_glob = evaluer_configuration_binaire(df, CANDIDATES_27, schema="blocs", selection=True)
    print("\n=== [BINAIRE] CONFIGURATION 1 : MODÈLE GLOBAL (Blocs de dates, Jeu principal) ===")
    print(res_glob.to_string(index=False))
    res_glob.to_csv("resultats/02_binaire_global.csv", index=False)

    res_trans = evaluer_configuration_binaire(df, CANDIDATES_27, schema="site", selection=True)
    print("\n=== [BINAIRE] CONFIGURATION 4 : TRANSFERT INTER-SITES (Jeu principal) ===")
    print(res_trans.to_string(index=False))
    res_trans.to_csv("resultats/02_binaire_transfert_principal.csv", index=False)

    res_rob = evaluer_configuration_binaire(df, JEU_ROBUSTE, schema="site", selection=True)
    print("\n=== [BINAIRE] TRANSFERT INTER-SITES (Jeu robuste) ===")
    print(res_rob.to_string(index=False))
    res_rob.to_csv("resultats/02_binaire_transfert_robuste.csv", index=False)

    vars_sat = FAMILLES["optique"] + FAMILLES["radar"]
    res_sat = evaluer_configuration_binaire(df, vars_sat, schema="site", selection=False)
    print("\n=== [BINAIRE] QR1 : SATELLITES SEULS (Optique + Radar) EN TRANSFERT ===")
    print(res_sat.to_string(index=False))
    res_sat.to_csv("resultats/02_binaire_satellites.csv", index=False)
