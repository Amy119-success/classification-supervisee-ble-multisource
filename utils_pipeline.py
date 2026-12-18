import os
import warnings
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal
from statsmodels.stats.outliers_influence import variance_inflation_factor

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
os.makedirs("resultats", exist_ok=True)

# Exclusion de biomasse_log des prédicteurs optiques pour éviter la fuite de données
FAMILLES = {
    "optique": ["ndvi", "ndre", "savi", "cire", "ndwi", "lai", "fapar"],
    "radar": ["vv", "vh", "rvi", "ssm"],
    "sol": [
        "temp (°C)", "humidity (%)", "ec (?s/cm)", "ph",
        "nitrogen (mg/kg)", "phosphorus (mg/kg)", "potassium (mg/kg)", "salinity (mg/kg)"
    ],
    "sol_dynamique": ["temp (°C)", "humidity (%)"],
    "climat": [
        "temp_min_c", "temp_moy_c", "temp_max_c",
        "hum_rel_min_pct", "hum_rel_moy_pct", "hum_rel_max_pct",
        "vent_ms", "rad_sol_mjm2"
    ]
}

# Jeu principal sans biomasse simulée ni empreinte chimique fixe des parcelles
CANDIDATES_28 = FAMILLES["optique"] + FAMILLES["radar"] + FAMILLES["sol_dynamique"] + FAMILLES["climat"]
JEU_ROBUSTE = [c for c in CANDIDATES_28 if c not in ["ndwi", "lai", "fapar"]]

def charger_donnees(chemin_csv="data/base_ble.csv"):
    df = pd.read_csv(chemin_csv, sep=";", decimal=",", encoding="latin1")
    col_ec = [c for c in df.columns if c.startswith("ec")][0]
    if col_ec != "ec (?s/cm)":
        df = df.rename(columns={col_ec: "ec (?s/cm)"})

    df["date"] = pd.to_datetime(df["date"])
    df["variete_clean"] = df["variete"].str.replace(r"\d+$", "", regex=True)
    df["serie_id"] = df["site"].astype(str) + "_" + df["variete"].astype(str)
    df = df.sort_values(["serie_id", "date"]).reset_index(drop=True)

    # Interpolation causale vers l'avant uniquement (sans utiliser les observations futures)
    cols_radar = ["vv", "vh", "rvi", "ssm"]
    df[cols_radar] = (
        df.groupby("serie_id")[cols_radar]
        .transform(lambda s: s.interpolate(method="linear", limit_direction="forward").bfill())
    )

    if "biomasse_cum" in df.columns:
        df["biomasse_log"] = np.log1p(df["biomasse_cum"])

    le_bin = LabelEncoder()
    df["y_bin"] = le_bin.fit_transform(df["type_ble"])

    le_multi = LabelEncoder()
    df["y_multi"] = le_multi.fit_transform(df["variete_clean"])

    return df, le_bin, le_multi

class TukeyEtSelection(BaseEstimator, TransformerMixin):
    def _init_(self, selection=True, y_joint=None, seuil_tau=0.80, seuil_vif=10.0, alpha=0.05):
        self.selection = selection
        self.y_joint = y_joint
        self.seuil_tau = seuil_tau
        self.seuil_vif = seuil_vif
        self.alpha = alpha

    def fit(self, X, y):
        X_df = pd.DataFrame(X).copy()
        self.cols_init_ = list(X_df.columns)

        q1 = X_df.quantile(0.25)
        q3 = X_df.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        X_clip = X_df.clip(self.lower_, self.upper_, axis=1)

        if not self.selection:
            self.selected_cols_ = self.cols_init_
            return self

        seuil_bonf = self.alpha / len(self.cols_init_)
        p_min = {}

        for col in self.cols_init_:
            vals = X_clip[col].values
            if self.y_joint is not None:
                yb, ym = self.y_joint
                g_bin = [vals[yb == c] for c in np.unique(yb)]
                _, p_b = mannwhitneyu(g_bin[0], g_bin[1], alternative="two-sided") if len(g_bin) == 2 else (0, 1.0)
                g_mul = [vals[ym == c] for c in np.unique(ym)]
                _, p_m = kruskal(*g_mul) if len(g_mul) > 1 else (0, 1.0)
                p_min[col] = min(p_b, p_m)
            else:
                classes = np.unique(y)
                groupes = [vals[y == c] for c in classes]
                if len(classes) == 2:
                    _, p = mannwhitneyu(groupes[0], groupes[1], alternative="two-sided")
                else:
                    _, p = kruskal(*groupes)
                p_min[col] = p

        retenues = [c for c, p in p_min.items() if p < seuil_bonf]
        if not retenues:
            retenues = [min(p_min, key=p_min.get)]

        retenues = sorted(retenues, key=lambda c: p_min[c])
        corr_mat = X_clip[retenues].corr(method="kendall").abs()
        non_redondantes = []
        for col in retenues:
            if all(corr_mat.loc[col, kept] < self.seuil_tau for kept in non_redondantes):
                non_redondantes.append(col)

        cols_vif = list(non_redondantes)
        while len(cols_vif) > 1:
            X_mat = X_clip[cols_vif].values
            X_const = np.column_stack([np.ones(len(X_mat)), X_mat])
            vifs = [variance_inflation_factor(X_const, i + 1) for i in range(len(cols_vif))]
            if max(vifs) > self.seuil_vif:
                cols_vif.pop(int(np.argmax(vifs)))
            else:
                break

        self.selected_cols_ = cols_vif
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X, columns=self.cols_init_).copy()
        X_clip = X_df.clip(self.lower_, self.upper_, axis=1)
        return X_clip[self.selected_cols_].values

def split_par_site(df):
    splits = []
    for site in df["site"].unique():
        idx_test = np.where(df["site"] == site)[0]
        idx_train = np.where(df["site"] != site)[0]
        splits.append((f"Test_{site}", idx_train, idx_test))
    return splits

def split_blocs_dates(df, n_blocs=3, tampon_jours=5):
    dates_uniques = np.sort(df["date"].unique())
    blocs = np.array_split(dates_uniques, n_blocs)
    splits = []
    for i, bloc_test in enumerate(blocs, start=1):
        d_min, d_max = bloc_test.min(), bloc_test.max()
        mask_test = df["date"].isin(bloc_test)
        mask_tampon = (df["date"] >= d_min - pd.Timedelta(days=tampon_jours)) & (
            df["date"] <= d_max + pd.Timedelta(days=tampon_jours)
        )
        idx_train = np.where(~mask_tampon)[0]
        idx_test = np.where(mask_test)[0]
        splits.append((f"Bloc_{i}", idx_train, idx_test))
    return splits

def grilles_hyperparametres():
    return {
        "RF": (
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
            {"max_depth":, "min_samples_leaf":}
        ),
        "XGBoost": (
            XGBClassifier(n_estimators=100, random_state=RANDOM_STATE, eval_metric="logloss"),
            {"max_depth":, "learning_rate": [0.03, 0.1]}
        ),
        "SVM": (
            SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
            {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]}
        ),
        "LDA": (LinearDiscriminantAnalysis(), {}),
        "QDA": (QuadraticDiscriminantAnalysis(reg_param=0.05), {})
    }

def ajuster_modele_emboite(nom_modele, df_train, cols_candidates, target_col, selection=True, standardiser_test=False, df_test=None):
    base_clf, grille = grilles_hyperparametres()[nom_modele]
    besoin_scaler = nom_modele in ["SVM", "LDA", "QDA"]

    cles = list(grille.keys())
    combos = [dict(zip(cles, v)) for v in product(*grille.values())] if cles else [{}]

    splits_internes = split_blocs_dates(df_train.reset_index(drop=True), n_blocs=3, tampon_jours=5)
    meilleur_score = -1.0
    meilleurs_params = combos[0]

    for params in combos:
        y_true_int, y_pred_int = [], []
        for _, idx_tr_in, idx_va_in in splits_internes:
            if len(idx_tr_in) == 0 or len(idx_va_in) == 0:
                continue
            sub_tr = df_train.iloc[idx_tr_in]
            sub_va = df_train.iloc[idx_va_in]

            prep = TukeyEtSelection(
                selection=selection,
                y_joint=(sub_tr["y_bin"].values, sub_tr["y_multi"].values)
            )
            X_tr_p = prep.fit_transform(sub_tr[cols_candidates], sub_tr[target_col].values)
            X_va_p = prep.transform(sub_va[cols_candidates])

            if besoin_scaler:
                sc = StandardScaler()
                X_tr_p = sc.fit_transform(X_tr_p)
                X_va_p = sc.transform(X_va_p)

            clf = base_clf._class_(*{*base_clf.get_params(), **params})
            clf.fit(X_tr_p, sub_tr[target_col].values)
            preds = clf.predict(X_va_p)

            y_true_int.extend(sub_va[target_col].values)
            y_pred_int.extend(preds)

        score = f1_score(y_true_int, y_pred_int, average="macro", zero_division=0)
        if score > meilleur_score:
            meilleur_score = score
            meilleurs_params = params

    prep_final = TukeyEtSelection(
        selection=selection,
        y_joint=(df_train["y_bin"].values, df_train["y_multi"].values)
    )
    X_tr_final = prep_final.fit_transform(df_train[cols_candidates], df_train[target_col].values)
    X_te_final = prep_final.transform(df_test[cols_candidates])

    if besoin_scaler:
        sc_tr = StandardScaler()
        X_tr_final = sc_tr.fit_transform(X_tr_final)
        if standardiser_test:
            X_te_final = StandardScaler().fit_transform(X_te_final)
        else:
            X_te_final = sc_tr.transform(X_te_final)

    clf_final = base_clf._class_(*{*base_clf.get_params(), **meilleurs_params})
    clf_final.fit(X_tr_final, df_train[target_col].values)

    return clf_final, prep_final.selected_cols_, X_te_final, meilleurs_params

def block_bootstrap_ic(df_test, y_true, y_pred, metric_fn, taille_bloc=7, n_boot=1000):
    rng = np.random.default_rng(RANDOM_STATE)
    scores = []
    series_indices = [
        np.where(df_test["serie_id"].values == s)[0]
        for s in df_test["serie_id"].unique()
    ]

    for _ in range(n_boot):
        boot_idx = []
        for idx_s in series_indices:
            n_s = len(idx_s)
            if n_s <= taille_bloc:
                boot_idx.extend(rng.choice(idx_s, size=n_s, replace=True))
            else:
                blocs = [idx_s[i : i + taille_bloc] for i in range(n_s - taille_bloc + 1)]
                n_tirages = int(np.ceil(n_s / taille_bloc))
                choisis = rng.choice(len(blocs), size=n_tirages, replace=True)
                boot_idx.extend(np.concatenate([blocs[b] for b in choisis])[:n_s])
        scores.append(metric_fn(y_true[boot_idx], y_pred[boot_idx]))

    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))
