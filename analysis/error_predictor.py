"""
Meta-Error Modeling - Phase 1 : Predicteur d'erreur B365.

Principe :
  1. Entrainer un reseau (gradient descent) sur les features match SANS les cotes
  2. Comparer ses predictions aux probabilites B365
  3. Quand notre modele diverge de B365 -> signal d'edge potentiel
  4. Sauvegarder le modele pour integration dans le GA

Architecture :
  - Input  : features match sans cotes (f00-f26, f31-f32) + surface + round
  - Output : P(p1_wins) calibree
  - Methode : MLPClassifier sklearn avec calibration isotonique
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neural_network import MLPClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss, log_loss
import warnings
warnings.filterwarnings("ignore")


class CalibratedModel:
    """MLP + calibration isotonique — serialisable via pickle."""
    def __init__(self, base, iso):
        self.base = base
        self.iso  = iso

    def predict_proba(self, X):
        raw = self.base.predict_proba(X)[:, 1]
        cal = self.iso.predict(raw)
        return np.column_stack([1 - cal, cal])


FEAT_PATH = Path("data/processed/features.parquet")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# Features sans cotes (f27-f30 sont les probabilites implicites B365/PS)
# On les exclut deliberement
ODDS_FEATURE_COLS = ["f27", "f28", "f29", "f30"]

# Features de contexte a ajouter
META_COLS = ["surface", "tour"]


def load_and_prepare():
    df = pd.read_parquet(FEAT_PATH)

    feat_cols = [f"f{i:02d}" for i in range(48)]
    no_odds_cols = [c for c in feat_cols if c not in ODDS_FEATURE_COLS]

    # Ajout surface one-hot
    surf_dummies = pd.get_dummies(df["surface"], prefix="surf").astype(float)

    X_no_odds = pd.concat([df[no_odds_cols], surf_dummies], axis=1).values
    X_with_odds = df[feat_cols].values   # pour comparaison

    y = df["home_won"].values.astype(int)
    dates = pd.to_datetime(df["date"])
    odds_p1 = df["odds_p1"].values
    odds_p2 = df["odds_p2"].values

    return X_no_odds, X_with_odds, y, dates, odds_p1, odds_p2, df


def b365_implied_prob(odds_p1, odds_p2):
    """Probabilite implicite B365 corrigee de la marge."""
    margin = 1.0/odds_p1 + 1.0/odds_p2
    return (1.0/odds_p1) / margin


def evaluate_edge_segments(our_probs, b365_probs, outcomes, label=""):
    """
    Analyse les ROI selon le signal d'edge (notre_prob - b365_prob).
    Segments cles : fort desaccord dans un sens ou l'autre.
    """
    edge = our_probs - b365_probs
    odds = np.where(outcomes == 1,
                    1.0 / (b365_probs + 1e-9),   # approximation cote depuis prob
                    1.0 / (1 - b365_probs + 1e-9))

    # Utilise les vraies cotes si possible
    results = []
    buckets = [
        ("Edge fort contre B365 (<-5%)", edge < -0.05),
        ("Edge modere contre B365 (-5% a -3%)", (edge >= -0.05) & (edge < -0.03)),
        ("Edge faible (-3% a -1%)", (edge >= -0.03) & (edge < -0.01)),
        ("Accord B365 (-1% a +1%)", (edge >= -0.01) & (edge <= 0.01)),
        ("Edge faible (+1% a +3%)", (edge > 0.01) & (edge <= 0.03)),
        ("Edge modere B365 (+3% a +5%)", (edge > 0.03) & (edge <= 0.05)),
        ("Edge fort pour B365 (>+5%)", edge > 0.05),
    ]

    print(f"\n{'Segment':<35} {'N':>6} {'Brier':>8} {'Edge moy':>10}")
    print("-"*62)
    for name, mask in buckets:
        n = mask.sum()
        if n < 50:
            continue
        brier = brier_score_loss(outcomes[mask], our_probs[mask])
        mean_edge = edge[mask].mean()
        results.append({"label": name, "n": int(n), "brier": brier, "mean_edge": mean_edge})
        print(f"{name:<35} {n:>6} {brier:>8.4f} {mean_edge:>+10.4f}")

    return results


def train_and_evaluate():
    print("Chargement features...")
    X, X_full, y, dates, odds_p1, odds_p2, df = load_and_prepare()
    print(f"  {len(X):,} matchs | {X.shape[1]} features (sans cotes)")

    # Split temporel 80/20
    split = int(len(X) * 0.80)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    op1_test = odds_p1[split:]
    op2_test = odds_p2[split:]

    print(f"  Train : {len(X_train):,} | Test : {len(X_test):,}")

    # Normalisation
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Modele 1 : MLP petit (rapide, pas d'overfitting)
    print("\nEntrainement MLP (gradient descent)...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.01,          # regularisation L2
        learning_rate_init=0.001,
        max_iter=200,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
    )
    mlp.fit(X_train_s, y_train)
    print(f"  Iterations convergence : {mlp.n_iter_}")

    # Calibration isotonique sur un sous-ensemble de validation
    print("  Calibration isotonique...")
    val_start = int(len(X_train_s) * 0.85)
    raw_probs_val = mlp.predict_proba(X_train_s[val_start:])[:, 1]
    iso_reg = IsotonicRegression(out_of_bounds="clip")
    iso_reg.fit(raw_probs_val, y_train[val_start:])
    calibrated = CalibratedModel(mlp, iso_reg)

    # Predictions sur test
    our_probs_test = calibrated.predict_proba(X_test_s)[:, 1]
    b365_probs_test = b365_implied_prob(op1_test, op2_test)

    # Filtrer les NaN/inf dans les cotes
    valid = np.isfinite(b365_probs_test) & np.isfinite(our_probs_test)
    valid &= (op1_test > 1.0) & (op2_test > 1.0)
    our_probs_test  = our_probs_test[valid]
    b365_probs_test = b365_probs_test[valid]
    op1_test        = op1_test[valid]
    op2_test        = op2_test[valid]
    y_test          = y_test[valid]
    test_dates_raw  = df["date"].values[split:][valid]
    print(f"  Matchs test avec cotes valides : {valid.sum():,} / {len(valid):,}")

    # Metriques de base
    brier_our  = brier_score_loss(y_test, our_probs_test)
    brier_b365 = brier_score_loss(y_test, b365_probs_test)
    ll_our     = log_loss(y_test, our_probs_test)
    ll_b365    = log_loss(y_test, b365_probs_test)

    print(f"\n{'Metrique':<25} {'Notre modele':>14} {'B365':>10}")
    print("-"*50)
    print(f"{'Brier score':<25} {brier_our:>14.4f} {brier_b365:>10.4f}")
    print(f"{'Log-loss':<25} {ll_our:>14.4f} {ll_b365:>10.4f}")
    print(f"{'Calibration edge':<25} {'< Brier = mieux calibre':>24}")

    # Analyse des segments d'edge
    print("\n" + "="*70)
    print("SIGNAL D'EDGE : divergence Notre Modele vs B365")
    print("="*70)
    evaluate_edge_segments(our_probs_test, b365_probs_test, y_test)

    # ROI reel : on parie toujours sur le cote que NOTRE modele juge sous-evalue
    # edge > 0  -> on pense que p1 est sous-cote par B365 -> on parie p1
    # edge < 0  -> on pense que p2 est sous-cote par B365 -> on parie p2
    print("\n" + "="*70)
    print("ROI REEL — pari sur le cote sous-evalue selon notre modele")
    print("="*70)

    edge = our_probs_test - b365_probs_test

    def roi_bet_undervalued(mask, min_edge_abs=0.0):
        """Pari sur p1 si edge>0, p2 si edge<0, dans le mask donne."""
        sub_edge  = edge[mask]
        sub_y     = y_test[mask]
        sub_op1   = op1_test[mask]
        sub_op2   = op2_test[mask]
        # Pari p1 quand edge > min_edge_abs
        m1 = sub_edge > min_edge_abs
        # Pari p2 quand edge < -min_edge_abs
        m2 = sub_edge < -min_edge_abs
        payoffs = []
        if m1.sum() > 0:
            payoffs.append(sub_y[m1] * (sub_op1[m1] - 1) + (1 - sub_y[m1]) * (-1))
        if m2.sum() > 0:
            payoffs.append((1 - sub_y[m2]) * (sub_op2[m2] - 1) + sub_y[m2] * (-1))
        if not payoffs:
            return 0.0, 0, 0.0
        all_p = np.concatenate(payoffs)
        return all_p.mean(), len(all_p), (all_p > 0).mean()

    print(f"\n{'Strategie':<35} {'N paris':>8} {'ROI flat':>10} {'Win%':>8}")
    print("-"*64)

    thresholds = [
        ("Tout pari (edge abs > 0%)",   0.00),
        ("edge abs > 1%",               0.01),
        ("edge abs > 2%",               0.02),
        ("edge abs > 3%",               0.03),
        ("edge abs > 5%",               0.05),
        ("edge abs > 7%",               0.07),
        ("edge abs > 10%",              0.10),
    ]
    for name, thr in thresholds:
        roi, n, wr = roi_bet_undervalued(np.ones(len(edge), dtype=bool), thr)
        if n < 30:
            continue
        print(f"{name:<35} {n:>8} {roi:>+10.4f} {wr:>8.3f}")

    # Analyse temporelle
    test_dates = pd.to_datetime(test_dates_raw)
    print("\n" + "="*70)
    print("ROI PAR ANNEE (edge abs > 3%, pari cote sous-evalue)")
    print("="*70)
    print(f"{'Annee':<8} {'N total':>8} {'N paris':>8} {'ROI':>10} {'Coverage':>10}")
    print("-"*48)

    for year in sorted(pd.DatetimeIndex(test_dates).year.unique()):
        mask_yr = pd.DatetimeIndex(test_dates).year == year
        n_total = mask_yr.sum()
        if n_total < 50:
            continue
        roi_yr, n_yr, _ = roi_bet_undervalued(mask_yr, 0.03)
        print(f"{year:<8} {n_total:>8} {n_yr:>8} {roi_yr:>+10.4f} {n_yr/n_total:>9.1%}")

    # Sauvegarde
    model_data = {
        "mlp": mlp,
        "calibrated": calibrated,
        "scaler": scaler,
        "feature_cols": [f"f{i:02d}" for i in range(48) if f"f{i:02d}" not in ODDS_FEATURE_COLS],
        "n_features": X.shape[1],
        "train_size": len(X_train),
        "brier_our": brier_our,
        "brier_b365": brier_b365,
    }
    out_path = MODEL_DIR / "error_predictor.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(model_data, f)
    print(f"\nModele sauvegarde : {out_path}")

    return model_data, our_probs_test, b365_probs_test, y_test, edge


def generate_edge_features(model_data, feature_df: pd.DataFrame) -> np.ndarray:
    """
    Genere le vecteur de signal d'edge pour chaque match du DataFrame.
    Retourne un array (N, 3) : [edge, our_prob, b365_prob]
    A integrer comme features supplementaires dans le GA.
    """
    calibrated = model_data["calibrated"]
    scaler     = model_data["scaler"]

    feat_cols  = [f"f{i:02d}" for i in range(48) if f"f{i:02d}" not in ODDS_FEATURE_COLS]
    surf_dummies = pd.get_dummies(feature_df["surface"], prefix="surf").reindex(
        columns=["surf_Hard", "surf_Clay", "surf_Grass", "surf_Carpet"], fill_value=0
    ).astype(float)

    X = pd.concat([feature_df[feat_cols], surf_dummies], axis=1).values
    X_s = scaler.transform(X)
    our_probs = calibrated.predict_proba(X_s)[:, 1]

    b365_probs = b365_implied_prob(feature_df["odds_p1"].values,
                                   feature_df["odds_p2"].values)
    edge = our_probs - b365_probs

    return np.column_stack([edge, our_probs, b365_probs])


if __name__ == "__main__":
    model_data, our_probs, b365_probs, y_test, edge = train_and_evaluate()
    print("\nDone.")
