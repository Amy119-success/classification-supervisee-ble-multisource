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
# biomasse_log n'est pas incluse dans les prédicteurs par défaut.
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

# Jeu par défaut sans biomasse et sans les mesures de sol fixes.
CANDIDATES_27 = (
    FAMILLES["optique"]
    + FAMILLES["radar"]
    + FAMILLES["sol_dynamique"]
    + FAMILLES["climat"]
)

JEU_ROBUSTE = [
    colonne
    for colonne in CANDIDATES_27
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
    df["serie_id"] = (
        df["site"].astype(str) + "_" + df["variete"].astype(str)
    )

    df = df.sort_values(["serie_id", "date"]).reset_index(drop=True)

    # Interpolation vers l'avant seulement.
    # Les valeurs manquantes au début des séries restent manquantes.
    cols_radar = ["vv", "vh", "rvi", "ssm"]
    cols_radar_presentes = [c for c in cols_radar if c in df.columns]

    if cols_radar_presentes:
        df[cols_radar_presentes] = (
            df.groupby("serie_id")[cols_radar_presentes]
            .transform(
                lambda serie: serie.interpolate(
                    method="linear",
                    limit_direction="forward",
                )
            )
        )

    # Variable conservée pour les analyses séparées seulement.
    if "biomasse_cum" in df.columns:
        df["biomasse_log"] = np.log1p(
            df["biomasse_cum"].clip(lower=0)
        )

    le_bin = LabelEncoder()
    df["y_bin"] = le_bin.fit_transform(df["type_ble"].astype(str))

    le_multi = LabelEncoder()
    df["y_multi"] = le_multi.fit_transform(
        df["variete_clean"].astype(str)
    )

    return df, le_bin, le_multi


def verifier_colonnes(df, colonnes):
    """Vérifie que les prédicteurs demandés existent dans le tableau."""
    absentes = [c for c in colonnes if c not in df.columns]
    if absentes:
        raise ValueError(
            "Colonnes prédictives absentes du fichier : "
            + ", ".join(absentes)
        )


class TukeyEtSelection(BaseEstimator, TransformerMixin):
    """Écrêtage des valeurs extrêmes et sélection de variables."""

    def _init_(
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

        if not self.selection:
            self.selected_cols_ = self.cols_init_
            return self

        if not self.cols_init_:
            self.selected_cols_ = []
            return self

        seuil_bonf = self.alpha / len(self.cols_init_)
        p_values = {}

        for colonne in self.cols_init_:
            valeurs = X_clip[colonne].to_numpy()

            if self.y_joint is not None:
                y_bin, y_multi = self.y_joint

                groupes_bin = [
                    valeurs[y_bin == classe]
                    for classe in np.unique(y_bin)
                ]
                groupes_multi = [
                    valeurs[y_multi == classe]
                    for classe in np.unique(y_multi)
                ]

                if len(groupes_bin) == 2:
                    _, p_bin = mannwhitneyu(
                        groupes_bin[0],
                        groupes_bin[1],
                        alternative="two-sided",
                    )
                elif len(groupes_bin) > 2:
                    _, p_bin = kruskal(*groupes_bin)
                else:
                    p_bin = 1.0

                if len(groupes_multi) > 1:
                    _, p_multi = kruskal(*groupes_multi)
                else:
                    p_multi = 1.0

                p_values[colonne] = min(p_bin, p_multi)

            else:
                classes = np.unique(y)
                groupes = [
                    valeurs[y == classe]
                    for classe in classes
                ]

                if len(classes) == 2:
                    _, p_value = mannwhitneyu(
                        groupes[0],
                        groupes[1],
                        alternative="two-sided",
                    )
                elif len(groupes) > 1:
                    _, p_value = kruskal(*groupes)
                else:
                    p_value = 1.0

                p_values[colonne] = p_value

        retenues = [
            colonne
            for colonne, p_value in p_values.items()
            if p_value < seuil_bonf
        ]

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

    for site in df["site"].dropna().unique():
        idx_test = np.where(df["site"].to_numpy() == site)[0]
        idx_train = np.where(df["site"].to_numpy() != site)[0]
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


def ajuster_modele_emboite(
    nom_modele,
    df_train,
    cols_candidates,
    target_col,
    selection=True,
    standardiser_test=False,
    df_test=None,
):
    """Sélectionne les paramètres sur les dates d'entraînement, puis ajuste le modèle."""
    if df_test is None:
        raise ValueError("df_test doit être fourni.")

    verifier_colonnes(df_train, cols_candidates)
    verifier_colonnes(df_test, cols_candidates)

    base_clf, grille = grilles_hyperparametres()[nom_modele]
    besoin_scaler = nom_modele in ["SVM", "LDA", "QDA"]

    cles = list(grille.keys())
    combinaisons = (
        [
            dict(zip(cles, valeurs))
            for valeurs in product(*grille.values())
        ]
        if cles
        else [{}]
    )

    df_train_cv = df_train.reset_index(drop=True)
    splits_internes = split_blocs_dates(
        df_train_cv,
        n_blocs=3,
        tampon_jours=5,
    )

    meilleur_score = -1.0
    meilleurs_params = combinaisons[0]

    for params in combinaisons:
        y_true_interne = []
        y_pred_interne = []

        for _, idx_train_interne, idx_val_interne in splits_internes:
            if len(idx_train_interne) == 0 or len(idx_val_interne) == 0:
                continue

            sub_train = df_train_cv.iloc[idx_train_interne]
            sub_val = df_train_cv.iloc[idx_val_interne]

            # Les lignes avec valeurs manquantes sont retirées ici.
            # Pour une imputation plus complète, utiliser un pipeline ajusté sur train.
            sous_train = sub_train.dropna(
                subset=cols_candidates + [target_col]
            )
            sous_val = sub_val.dropna(
                subset=cols_candidates + [target_col]
            )

            if sous_train.empty or sous_val.empty:
                continue

            prep = TukeyEtSelection(
                selection=selection,
                y_joint=(
                    sous_train["y_bin"].to_numpy(),
                    sous_train["y_multi"].to_numpy(),
                ),
            )

            X_train = prep.fit_transform(
                sous_train[cols_candidates],
                sous_train[target_col].to_numpy(),
            )
            X_val = prep.transform(sous_val[cols_candidates])

            if besoin_scaler:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_val = scaler.transform(X_val)

            clf = base_clf._class_(
                *{*base_clf.get_params(), **params}
            )
            clf.fit(X_train, sous_train[target_col].to_numpy())
            predictions = clf.predict(X_val)

            y_true_interne.extend(sous_val[target_col].to_numpy())
            y_pred_interne.extend(predictions)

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

    train_final = df_train.dropna(
        subset=cols_candidates + [target_col]
    )
    test_final = df_test.dropna(
        subset=cols_candidates + [target_col]
    )

    if train_final.empty or test_final.empty:
        raise ValueError(
            "Aucune ligne exploitable après suppression des valeurs manquantes."
        )

    prep_final = TukeyEtSelection(
        selection=selection,
        y_joint=(
            train_final["y_bin"].to_numpy(),
            train_final["y_multi"].to_numpy(),
        ),
    )

    X_train_final = prep_final.fit_transform(
        train_final[cols_candidates],
        train_final[target_col].to_numpy(),
    )
    X_test_final = prep_final.transform(
        test_final[cols_candidates]
    )

    if besoin_scaler:
        scaler_final = StandardScaler()
        X_train_final = scaler_final.fit_transform(X_train_final)
        X_test_final = scaler_final.transform(X_test_final)

    clf_final = base_clf._class_(
        *{*base_clf.get_params(), **meilleurs_params}
    )
    clf_final.fit(
        X_train_final,
        train_final[target_col].to_numpy(),
    )

    return (
        clf_final,
        prep_final.selected_cols_,
        X_test_final,
        meilleurs_params,
        test_final[target_col].to_numpy(),
    )


def block_bootstrap_ic(
    df_test,
    y_true,
    y_pred,
    metric_fn,
    taille_bloc=7,
    n_boot=1000,
):
    """Calcule un intervalle bootstrap en rééchantillonnant par blocs de séries."""
    rng = np.random.default_rng(RANDOM_STATE)
    scores = []

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) != len(y_pred) or len(y_true) != len(df_test):
        raise ValueError(
            "df_test, y_true et y_pred doivent avoir la même longueur."
        )

    series_indices = [
        np.where(df_test["serie_id"].to_numpy() == serie)[0]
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
            choisis = rng.choice(
                len(blocs),
                size=n_tirages,
                replace=True,
            )
            indices_tires = np.concatenate(
                [blocs[i] for i in choisis]
            )[:n_serie]
            boot_idx.extend(indices_tires)

        if boot_idx:
            scores.append(
                metric_fn(y_true[boot_idx], y_pred[boot_idx])
            )

    if not scores:
        return np.nan, np.nan

    return (
        float(np.percentile(scores, 2.5)),
        float(np.percentile(scores, 97.5)),
    )
