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
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.metrics import f1_score
from xgboost import XGBClassifier


warnings.filterwarnings("ignore")
RANDOM_STATE = 42
os.makedirs("resultats", exist_ok=True)


# Variables regroupées par famille.
# biomasse_log, latitude et longitude ne sont pas des prédicteurs par défaut.
FAMILLES = {
    "optique": ["ndvi", "ndre", "savi", "cire", "ndwi", "lai", "fapar"],
    "radar": ["vv", "vh", "rvi", "ssm"],
    "sol": [
        "temp (°C)",
        "humidity (%)",
        "ec (?s/cm)",
        "ph",
        "nitrogen (mg/kg)",
        "phosphorus (mg/kg)",
        "potassium (mg/kg)",
        "salinity (mg/kg)",
    ],
    "sol_dynamique": ["temp (°C)", "humidity (%)"],
    "climat": [
        "temp_min_c",
        "temp_moy_c",
        "temp_max_c",
        "hum_rel_min_pct",
        "hum_rel_moy_pct",
        "hum_rel_max_pct",
        "vent_ms",
        "rad_sol_mjm2",
    ],
}

# Jeu par défaut : optique + radar + sol dynamique + climat = 21 variables.
CANDIDATES_DEFAUT = (
    FAMILLES["optique"]
    + FAMILLES["radar"]
    + FAMILLES["sol_dynamique"]
    + FAMILLES["climat"]
)

# Jeu avec le sol complet : 7 + 4 + 8 + 8 = 27 variables.
CANDIDATES_SOL_COMPLET = (
    FAMILLES["optique"]
    + FAMILLES["radar"]
    + FAMILLES["sol"]
    + FAMILLES["climat"]
)

JEU_ROBUSTE = [
    colonne
    for colonne in CANDIDATES_DEFAUT
    if colonne not in ["ndwi", "lai", "fapar"]
]


def charger_donnees(chemin_csv="data/base_ble.csv"):
    """Charge les données et crée les variables de cible et d'identification."""
    df = pd.read_csv(
        chemin_csv,
        sep=";",
        decimal=",",
        encoding="latin1",
    )

    # Harmonise le nom de la colonne ec si elle est présente sous une autre forme.
    colonnes_ec = [c for c in df.columns if c.lower().startswith("ec")]
    if colonnes_ec and "ec (?s/cm)" not in df.columns:
        df = df.rename(columns={colonnes_ec[0]: "ec (?s/cm)"})

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["variete_clean"] = df["variete"].astype(str).str.replace(
        r"\d+$", "", regex=True
    )
    df["serie_id"] = df["site"].astype(str) + "_" + df["variete"].astype(str)

    df = df.sort_values(["serie_id", "date"]).reset_index(drop=True)

    # Remplissage strictement causal : on propage la dernière valeur connue
    # vers l'avant. Aucune valeur future n'est utilisée.
    cols_radar = ["vv", "vh", "rvi", "ssm"]
    cols_radar_presentes = [c for c in cols_radar if c in df.columns]

    if cols_radar_presentes:
        df[cols_radar_presentes] = df.groupby("serie_id")[
            cols_radar_presentes
        ].ffill()

    # Variable conservée pour les analyses séparées seulement.
    if "biomasse_cum" in df.columns:
        df["biomasse_log"] = np.log1p(df["biomasse_cum"].clip(lower=0))

    le_bin = LabelEncoder()
    df["y_bin"] = le_bin.fit_transform(df["type_ble"].astype(str))

    le_multi = LabelEncoder()
    df["y_multi"] = le_multi.fit_transform(df["variete_clean"].astype(str))

    return df, le_bin, le_multi


def verifier_colonnes(df, colonnes):
    """Vérifie que les prédicteurs demandés existent dans le tableau."""
    absentes = [c for c in colonnes if c not in df.columns]
    if absentes:
        raise ValueError(
            "Colonnes prédictives absentes du fichier : " + ", ".join(absentes)
        )


def _p_value(groupes):
    """p-value d'un test de rangs ; renvoie 1.0 si le test n'est pas calculable
    (groupe vide, colonne constante, etc.)."""
    groupes = [g for g in groupes if len(g) > 0]
    if len(groupes) < 2:
        return 1.0
    try:
        if len(groupes) == 2:
            p = mannwhitneyu(
                groupes[0], groupes[1], alternative="two-sided"
            )[1]
        else:
            p = kruskal(*groupes)[1]
    except ValueError:
        return 1.0
    return 1.0 if not np.isfinite(p) else float(p)


class TukeyEtSelection(BaseEstimator, TransformerMixin):
    """Écrêtage des valeurs extrêmes (Tukey) et sélection de variables.

    Les p-values servent de filtre de sélection, pas de tests inférentiels :
    les observations d'une même série ne sont pas indépendantes.
    """

    def __init__(
        self,
        selection=True,
        y_joint=None,
        seuil_tau=0.80,
        seuil_vif=10.0,
        alpha=0.05,
    ):
        self.selection = selection
        self.y_joint = y_joint
        self.seuil_tau = seuil_tau
        self.seuil_vif = seuil_vif
        self.alpha = alpha

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X).copy()
        self.cols_init_ = list(X_df.columns)

        q1 = X_df.quantile(0.25)
        q3 = X_df.quantile(0.75)
        iqr = q3 - q1

        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        X_clip = X_df.clip(self.lower_, self.upper_, axis=1)

        if not self.selection or not self.cols_init_:
            self.selected_cols_ = self.cols_init_
            return self

        # Bonferroni : deux tests par variable si y_joint, un seul sinon.
        n_tests_par_variable = 2 if self.y_joint is not None else 1
        seuil_bonf = self.alpha / (n_tests_par_variable * len(self.cols_init_))
        p_values = {}

        for colonne in self.cols_init_:
            valeurs = X_clip[colonne].to_numpy()

            if self.y_joint is not None:
                y_bin, y_multi = self.y_joint
                p_bin = _p_value(
                    [valeurs[y_bin == c] for c in np.unique(y_bin)]
                )
                p_multi = _p_value(
                    [valeurs[y_multi == c] for c in np.unique(y_multi)]
                )
                p_values[colonne] = min(p_bin, p_multi)
            else:
                y_arr = np.asarray(y)
                p_values[colonne] = _p_value(
                    [valeurs[y_arr == c] for c in np.unique(y_arr)]
                )

        retenues = [c for c, p in p_values.items() if p < seuil_bonf]
        if not retenues:
            retenues = [min(p_values, key=p_values.get)]

        retenues = sorted(retenues, key=lambda c: p_values[c])
        corr_mat = X_clip[retenues].corr(method="kendall").abs()

        non_redondantes = []
        for colonne in retenues:
            if all(
                corr_mat.loc[colonne, gardee] < self.seuil_tau
                for gardee in non_redondantes
            ):
                non_redondantes.append(colonne)

        cols_vif = list(non_redondantes)

        while len(cols_vif) > 1:
            matrice = X_clip[cols_vif].to_numpy()
            matrice_constante = np.column_stack(
                [np.ones(len(matrice)), matrice]
            )
            vifs = [
                variance_inflation_factor(matrice_constante, i + 1)
                for i in range(len(cols_vif))
            ]
            if not np.all(np.isfinite(vifs)) or max(vifs) > self.seuil_vif:
                cols_vif.pop(int(np.argmax(vifs)))
            else:
                break

        self.selected_cols_ = cols_vif
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X, columns=self.cols_init_).copy()
        X_clip = X_df.clip(self.lower_, self.upper_, axis=1)
        return X_clip[self.selected_cols_].to_numpy()


def split_par_site(df):
    """Laisse un site entier de côté pour tester le transfert inter-sites."""
    splits = []
    sites = df["site"].to_numpy()

    for site in df["site"].dropna().unique():
        idx_test = np.where(sites == site)[0]
        idx_train = np.where(sites != site)[0]
        splits.append((f"Test_{site}", idx_train, idx_test))

    return splits


def split_blocs_dates(df, n_blocs=3, tampon_jours=5):
    """Crée des blocs de dates et retire une période tampon de l'entraînement."""
    dates_uniques = np.sort(df["date"].dropna().unique())
    blocs = np.array_split(dates_uniques, n_blocs)
    splits = []

    for numero, bloc_test in enumerate(blocs, start=1):
        if len(bloc_test) == 0:
            continue

        d_min = pd.Timestamp(bloc_test.min())
        d_max = pd.Timestamp(bloc_test.max())

        mask_test = df["date"].isin(bloc_test)
        mask_tampon = (
            (df["date"] >= d_min - pd.Timedelta(days=tampon_jours))
            & (df["date"] <= d_max + pd.Timedelta(days=tampon_jours))
        )

        idx_train = np.where(~mask_tampon.to_numpy())[0]
        idx_test = np.where(mask_test.to_numpy())[0]

        splits.append((f"Bloc_{numero}", idx_train, idx_test))

    return splits


def grilles_hyperparametres():
    """Définit les modèles et les grilles d'hyperparamètres."""
    return {
        "RF": (
            RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
            ),
            {
                "max_depth": [None, 10, 20],
                "min_samples_leaf": [5, 10],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
            ),
            {
                "max_depth": [3, 5],
                "learning_rate": [0.03, 0.1],
            },
        ),
        "SVM": (
            SVC(
                kernel="rbf",
                probability=True,
                random_state=RANDOM_STATE,
            ),
            {
                "C": [0.1, 1, 10],
                "gamma": ["scale", 0.01, 0.1],
            },
        ),
        "LDA": (LinearDiscriminantAnalysis(), {}),
        "QDA": (
            QuadraticDiscriminantAnalysis(reg_param=0.05),
            {},
        ),
    }


def _encoder_et_filtrer(train, test, target_col):
    """Encode la cible avec les classes présentes dans train (classes 0..K-1
    contiguës, requis par XGBoost) et retire du test les lignes dont la classe
    est absente de train : le modèle ne peut pas les prédire."""
    le = LabelEncoder()
    y_train = le.fit_transform(train[target_col].to_numpy())

    connues = test[target_col].isin(le.classes_)
    test = test[connues.to_numpy()]
    y_test = (
        le.transform(test[target_col].to_numpy())
        if len(test) > 0
        else np.array([], dtype=int)
    )
    return test, y_train, y_test, le


def ajuster_modele_emboite(
    nom_modele,
    df_train,
    df_test,
    cols_candidates,
    target_col,
    selection=True,
):
    """Choisit les hyperparamètres par validation croisée interne en blocs de
    dates sur le train, puis ajuste le modèle final sur tout le train.

    Renvoie un dictionnaire avec le modèle, les colonnes retenues, X_test,
    y_test (encodé), le sous-tableau test réellement utilisé (aligné avec
    y_test et X_test) et l'encodeur de classes.
    """
    verifier_colonnes(df_train, cols_candidates)
    verifier_colonnes(df_test, cols_candidates)

    base_clf, grille = grilles_hyperparametres()[nom_modele]
    besoin_scaler = nom_modele in ["SVM", "LDA", "QDA"]

    cles = list(grille.keys())
    combinaisons = (
        [dict(zip(cles, valeurs)) for valeurs in product(*grille.values())]
        if cles
        else [{}]
    )

    df_train_cv = df_train.reset_index(drop=True)
    splits_internes = split_blocs_dates(df_train_cv, n_blocs=3, tampon_jours=5)

    colonnes_utiles = cols_candidates + [target_col]
    meilleur_score = -1.0
    meilleurs_params = combinaisons[0]

    for params in combinaisons:
        y_true_interne = []
        y_pred_interne = []

        for _, idx_train_interne, idx_val_interne in splits_internes:
            if len(idx_train_interne) == 0 or len(idx_val_interne) == 0:
                continue

            sous_train = df_train_cv.iloc[idx_train_interne].dropna(
                subset=colonnes_utiles
            )
            sous_val = df_train_cv.iloc[idx_val_interne].dropna(
                subset=colonnes_utiles
            )

            if sous_train.empty or sous_val.empty:
                continue

            sous_val, y_tr, y_va, _ = _encoder_et_filtrer(
                sous_train, sous_val, target_col
            )
            if sous_val.empty or len(np.unique(y_tr)) < 2:
                continue

            prep = TukeyEtSelection(
                selection=selection,
                y_joint=(
                    sous_train["y_bin"].to_numpy(),
                    sous_train["y_multi"].to_numpy(),
                ),
            )
            X_train = prep.fit_transform(sous_train[cols_candidates], y_tr)
            X_val = prep.transform(sous_val[cols_candidates])

            if besoin_scaler:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_val = scaler.transform(X_val)

            clf = base_clf.__class__(**{**base_clf.get_params(), **params})
            clf.fit(X_train, y_tr)

            y_true_interne.extend(y_va)
            y_pred_interne.extend(clf.predict(X_val))

        if y_true_interne:
            score = f1_score(
                y_true_interne,
                y_pred_interne,
                average="macro",
                zero_division=0,
            )
        else:
            score = -1.0

        if score > meilleur_score:
            meilleur_score = score
            meilleurs_params = params

    # Ajustement final sur tout le train.
    train_final = df_train.dropna(subset=colonnes_utiles)
    test_final = df_test.dropna(subset=colonnes_utiles)

    if train_final.empty or test_final.empty:
        raise ValueError(
            "Aucune ligne exploitable après suppression des valeurs manquantes."
        )

    test_final, y_train_final, y_test_final, le = _encoder_et_filtrer(
        train_final, test_final, target_col
    )
    if test_final.empty:
        raise ValueError(
            "Aucune classe du test n'est présente dans le train."
        )

    prep_final = TukeyEtSelection(
        selection=selection,
        y_joint=(
            train_final["y_bin"].to_numpy(),
            train_final["y_multi"].to_numpy(),
        ),
    )
    X_train_final = prep_final.fit_transform(
        train_final[cols_candidates], y_train_final
    )
    X_test_final = prep_final.transform(test_final[cols_candidates])

    if besoin_scaler:
        scaler_final = StandardScaler()
        X_train_final = scaler_final.fit_transform(X_train_final)
        X_test_final = scaler_final.transform(X_test_final)

    clf_final = base_clf.__class__(
        **{**base_clf.get_params(), **meilleurs_params}
    )
    clf_final.fit(X_train_final, y_train_final)

    return {
        "modele": clf_final,
        "colonnes_retenues": prep_final.selected_cols_,
        "X_test": X_test_final,
        "y_test": y_test_final,
        "df_test": test_final,
        "params": meilleurs_params,
        "encodeur": le,
    }


def block_bootstrap_ic(
    df_test,
    y_true,
    y_pred,
    metric_fn,
    taille_bloc=7,
    n_boot=1000,
):
    """Intervalle bootstrap à 95 % par blocs consécutifs au sein de chaque série.

    df_test, y_true et y_pred doivent être alignés ligne à ligne et triés par
    serie_id puis date (utiliser resultat["df_test"] de ajuster_modele_emboite).
    """
    rng = np.random.default_rng(RANDOM_STATE)
    scores = []

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) != len(y_pred) or len(y_true) != len(df_test):
        raise ValueError(
            "df_test, y_true et y_pred doivent avoir la même longueur."
        )

    serie_ids = df_test["serie_id"].to_numpy()
    series_indices = [
        np.where(serie_ids == serie)[0]
        for serie in df_test["serie_id"].dropna().unique()
    ]

    for _ in range(n_boot):
        boot_idx = []

        for idx_serie in series_indices:
            n_serie = len(idx_serie)
            if n_serie == 0:
                continue

            if n_serie <= taille_bloc:
                boot_idx.extend(
                    rng.choice(idx_serie, size=n_serie, replace=True)
                )
                continue

            blocs = [
                idx_serie[i : i + taille_bloc]
                for i in range(n_serie - taille_bloc + 1)
            ]
            n_tirages = int(np.ceil(n_serie / taille_bloc))
            choisis = rng.choice(len(blocs), size=n_tirages, replace=True)
            indices_tires = np.concatenate([blocs[i] for i in choisis])[
                :n_serie
            ]
            boot_idx.extend(indices_tires)

        if boot_idx:
            scores.append(metric_fn(y_true[boot_idx], y_pred[boot_idx]))

    if not scores:
        return np.nan, np.nan

    return (
        float(np.percentile(scores, 2.5)),
        float(np.percentile(scores, 97.5)),
    )
