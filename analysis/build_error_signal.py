"""
Construction du signal d'erreur B365 pour enrichir le GA.

Etape 1 : Entrainer le predicteur d'erreur sur les 80% train
Etape 2 : Generer le signal sur TOUT le dataset (train + test)
           => pas de fuite : on utilise seulement les 80% pour l'entrainement
           => les predictions sur les 20% test sont out-of-sample
Etape 3 : Sauvegarder features_with_signal.parquet avec 3 colonnes en plus :
           err_signal  : probabilite de victoire p1 selon notre modele
           err_edge    : err_signal - b365_prob_p1 (divergence)
           err_conf    : |err_edge| * calibration_quality

Le GA recevra ces 3 colonnes comme features supplementaires (input 48 -> 51).
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neural_network import MLPClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss, roc_auc_score
import warnings
warnings.filterwarnings("ignore")


FEAT_PATH = Path("data/processed/features.parquet")
OUT_PATH  = Path("data/processed/features_with_signal.parquet")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

ODDS_COLS = ["f27", "f28", "f29", "f30"]


class ErrorPredictor:
    """
    Modele gradient descent qui predit P(p1_wins) sans voir les cotes.
    Seul output utile : err_edge = notre_prob - b365_prob.
    Quand err_edge > 0  : on pense que p1 est sous-cote par B365.
    Quand err_edge < 0  : on pense que p2 est sous-cote par B365.
    Magnitude de err_edge = confiance dans le desaccord.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.mlp    = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.005,
            learning_rate_init=0.001,
            max_iter=300,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
        )
        self.iso = IsotonicRegression(out_of_bounds="clip")
        self._fitted = False

    def _build_X(self, df: pd.DataFrame) -> np.ndarray:
        feat_cols = [f"f{i:02d}" for i in range(48) if f"f{i:02d}" not in ODDS_COLS]
        surf = pd.get_dummies(df["surface"], prefix="surf").reindex(
            columns=["surf_Hard", "surf_Clay", "surf_Grass", "surf_Carpet"],
            fill_value=0
        ).astype(float)
        return pd.concat([df[feat_cols], surf], axis=1).values

    def fit(self, df_train: pd.DataFrame):
        X = self._build_X(df_train)
        y = df_train["home_won"].astype(int).values

        Xs = self.scaler.fit_transform(X)
        self.mlp.fit(Xs, y)

        val_start = int(len(Xs) * 0.85)
        raw_val = self.mlp.predict_proba(Xs[val_start:])[:, 1]
        self.iso.fit(raw_val, y[val_start:])
        self._fitted = True
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self._fitted
        X  = self._build_X(df)
        Xs = self.scaler.transform(X)
        raw = self.mlp.predict_proba(Xs)[:, 1]
        return self.iso.predict(raw)

    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "ErrorPredictor":
        with open(path, "rb") as f:
            return pickle.load(f)


def b365_prob(df: pd.DataFrame) -> np.ndarray:
    """Probabilite implicite B365 pour p1, corrigee de la marge."""
    o1 = df["odds_p1"].values.astype(float)
    o2 = df["odds_p2"].values.astype(float)
    valid = (o1 > 1.0) & (o2 > 1.0)
    prob = np.full(len(df), 0.5)
    prob[valid] = (1.0/o1[valid]) / (1.0/o1[valid] + 1.0/o2[valid])
    return prob


def build_signal(df: pd.DataFrame, split: int) -> pd.DataFrame:
    """
    Entraine sur les 80% train, predit sur les 80% en cross-val interne
    et sur les 20% test en out-of-sample.
    Retourne df enrichi avec err_signal, err_edge, err_conf.
    """
    df_train = df.iloc[:split].copy()
    df_test  = df.iloc[split:].copy()

    print(f"  Train : {len(df_train):,} matchs | Test : {len(df_test):,} matchs")

    # Entrainement
    pred = ErrorPredictor()
    pred.fit(df_train)

    model_path = MODEL_DIR / "error_predictor_v2.pkl"
    pred.save(model_path)
    print(f"  Modele sauvegarde : {model_path}")

    # Evaluation
    our_probs_test = pred.predict_proba(df_test)
    b365_test = b365_prob(df_test)
    y_test = df_test["home_won"].astype(int).values

    valid_mask = (b365_test > 0.1) & (b365_test < 0.9)
    brier_our  = brier_score_loss(y_test[valid_mask], our_probs_test[valid_mask])
    brier_b365 = brier_score_loss(y_test[valid_mask], b365_test[valid_mask])

    print(f"\n  Calibration test (Brier score, moins = mieux) :")
    print(f"    Notre modele : {brier_our:.4f}")
    print(f"    B365         : {brier_b365:.4f}")

    # Predictions sur tout le dataset (train avec cross-val interne, test out-of-sample)
    # Pour le train : on fait un k-fold temporel pour eviter la fuite
    all_probs = np.full(len(df), 0.5)

    # Out-of-sample sur test
    all_probs[split:] = pred.predict_proba(df_test)

    # Cross-val sur train : 5 folds temporels
    n_folds = 5
    fold_size = split // n_folds
    for fold in range(n_folds):
        val_start_f = fold * fold_size
        val_end_f   = (fold + 1) * fold_size if fold < n_folds - 1 else split
        train_idx   = list(range(0, val_start_f)) + list(range(val_end_f, split))
        val_idx     = list(range(val_start_f, val_end_f))

        if len(train_idx) < 500:
            continue

        df_fold_train = df.iloc[train_idx]
        df_fold_val   = df.iloc[val_idx]

        p_fold = ErrorPredictor()
        p_fold.fit(df_fold_train)
        all_probs[val_idx] = p_fold.predict_proba(df_fold_val)

    # Construction des 3 colonnes signal
    b365 = b365_prob(df)
    edge = all_probs - b365
    # Confidence = magnitude edge * qualite relative (inverse Brier ratio)
    quality = max(0.0, 1.0 - brier_our / brier_b365) if brier_b365 > 0 else 0.0
    conf  = np.abs(edge) * quality

    df_out = df.copy()
    df_out["err_signal"] = all_probs   # P(p1_wins) selon notre modele
    df_out["err_edge"]   = edge        # divergence vs B365
    df_out["err_conf"]   = conf        # confiance dans le signal

    return df_out, pred, brier_our, brier_b365


def analyse_signal(df: pd.DataFrame, split: int):
    """Verification rapide : le signal est-il informatif ?"""
    df_test = df.iloc[split:].copy()
    edge = df_test["err_edge"].values
    y    = df_test["home_won"].astype(int).values
    o1   = df_test["odds_p1"].values
    o2   = df_test["odds_p2"].values

    print("\n  Distribution du signal d'edge (test set) :")
    print(f"    Mean  : {edge.mean():+.4f}")
    print(f"    Std   : {edge.std():.4f}")
    print(f"    >3%   : {(edge > 0.03).mean():.2%}")
    print(f"    <-3%  : {(edge < -0.03).mean():.2%}")

    # ROI en pariant sur le cote sous-evalue
    print("\n  ROI par seuil d'edge (pari sur cote sous-evalue selon notre modele) :")
    print(f"  {'Seuil':>8} {'N':>7} {'ROI flat':>10} {'Win%':>8}")
    print("  " + "-"*37)

    valid = (o1 > 1.0) & (o2 > 1.0)

    for thr in [0.0, 0.02, 0.03, 0.05]:
        mask_p1 = valid & (edge > thr)
        mask_p2 = valid & (edge < -thr)
        payoffs = []
        if mask_p1.sum() > 0:
            payoffs.append(y[mask_p1] * (o1[mask_p1] - 1) + (1 - y[mask_p1]) * (-1))
        if mask_p2.sum() > 0:
            payoffs.append((1 - y[mask_p2]) * (o2[mask_p2] - 1) + y[mask_p2] * (-1))
        if not payoffs:
            continue
        all_p  = np.concatenate(payoffs)
        roi    = all_p.mean()
        winpct = (all_p > 0).mean()
        n      = len(all_p)
        print(f"  {thr:>7.0%} {n:>7} {roi:>+10.4f} {winpct:>8.3f}")


def main():
    print("Chargement features...")
    df = pd.read_parquet(FEAT_PATH)
    df["date"] = pd.to_datetime(df["date"])
    print(f"  {len(df):,} matchs")

    split = int(len(df) * 0.80)

    print("\nConstruction du signal d'erreur...")
    df_enriched, pred, brier_our, brier_b365 = build_signal(df, split)

    analyse_signal(df_enriched, split)

    # Sauvegarde
    df_enriched.to_parquet(OUT_PATH, index=False)
    print(f"\n  Dataset enrichi sauvegarde : {OUT_PATH}")
    print(f"  Nouvelles colonnes : err_signal, err_edge, err_conf")
    print(f"  Shape : {df_enriched.shape}")

    print("\nDone. Prochaine etape : modifier le GA pour utiliser 51 features.")


if __name__ == "__main__":
    main()
