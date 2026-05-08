"""
Meta-Error Modeling - Phase 2 : Signal Pinnacle/B365.

Tout vient de features.parquet, tout est deja aligne (p1/p2 randomises).

  odds_p1, odds_p2 = cotes B365
  f29 = 1/PS_p1, f30 = 1/PS_p2
  home_won = p1 gagne (verite terrain)

Filtre PS disponible : f29 + f30 > 1.005 (marge bookmaker ~2% detectee)

Signal :
  B365_prob_p1  = (1/odds_p1) / (1/odds_p1 + 1/odds_p2)  [marge corrigee]
  PS_prob_p1    = f29 / (f29 + f30)                       [marge corrigee]
  divergence_p1 = PS_prob_p1 - B365_prob_p1
  (positif = Pinnacle pense que p1 gagne plus souvent que B365 -> B365 generous)

On parie sur p1 quand B365 est genereux (divergence_p1 > seuil)
          sur p2 quand B365 est genereux sur p2 (divergence_p1 < -seuil)
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
import warnings
warnings.filterwarnings("ignore")


FEAT_PATH = Path("data/processed/features.parquet")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

ODDS_COLS = ["f27", "f28", "f29", "f30"]
DIV_THRESHOLD = 0.02   # B365 doit donner 2% de plus que PS


def load_and_align():
    df = pd.read_parquet(FEAT_PATH)
    df["date"] = pd.to_datetime(df["date"])

    # Filtrer matchs avec PS disponible
    df["ps_sum"] = df["f29"] + df["f30"]
    df_ps = df[df["ps_sum"] > 1.005].copy()
    df_ps = df_ps[
        (df_ps["odds_p1"] > 1.01) &
        (df_ps["odds_p2"] > 1.01) &
        (df_ps["f29"] > 0.1) &
        (df_ps["f30"] > 0.1)
    ].copy()

    # Probabilites implicites corrigees de la marge
    df_ps["b365_prob_p1"] = (1.0/df_ps["odds_p1"]) / (1.0/df_ps["odds_p1"] + 1.0/df_ps["odds_p2"])
    df_ps["b365_prob_p2"] = 1.0 - df_ps["b365_prob_p1"]
    df_ps["ps_prob_p1"]   = df_ps["f29"] / (df_ps["f29"] + df_ps["f30"])
    df_ps["ps_prob_p2"]   = 1.0 - df_ps["ps_prob_p1"]

    # Divergence (positif = Pinnacle pense p1 PLUS likely que B365 = B365 generous sur p1)
    df_ps["div_p1"] = df_ps["ps_prob_p1"] - df_ps["b365_prob_p1"]

    return df_ps.reset_index(drop=True)


def analyse_oracle(df):
    """
    ROI si on connaissait la divergence parfaitement.
    C'est le plafond theorique du systeme.
    """
    print("\n" + "="*70)
    print("ORACLE : ROI avec connaissance parfaite de la divergence")
    print("  (impossible en pratique, mais montre si le signal existe)")
    print("="*70)

    for thr in [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]:
        # Pari p1 quand B365 generous sur p1
        mask_p1 = df["div_p1"] > thr
        # Pari p2 quand B365 generous sur p2
        mask_p2 = df["div_p1"] < -thr

        payoffs = []
        if mask_p1.sum() > 0:
            sub = df[mask_p1]
            payoffs.append((sub["home_won"].astype(float) * (sub["odds_p1"] - 1)
                            + (1 - sub["home_won"].astype(float)) * (-1)).values)
        if mask_p2.sum() > 0:
            sub = df[mask_p2]
            payoffs.append(((1 - sub["home_won"].astype(float)) * (sub["odds_p2"] - 1)
                            + sub["home_won"].astype(float) * (-1)).values)

        if not payoffs:
            continue
        all_p = np.concatenate(payoffs)
        roi = all_p.mean()
        n = len(all_p)
        win_rate = (all_p > 0).mean()
        print(f"  div > {thr:.0%} : N={n:>6} | ROI={roi:>+8.4f} | Win%={win_rate:.3f}")


def train_predictor(df, split: int):
    """
    Entraine un modele qui predit la divergence B365/PS sans regarder les cotes.
    Target : parier sur p1 sera-t-il rentable ?
             = div_p1 > 2% (B365 generous sur p1)
    """
    feat_no_odds = [f"f{i:02d}" for i in range(48) if f"f{i:02d}" not in ODDS_COLS]
    surf_dummies = pd.get_dummies(df["surface"], prefix="surf").astype(float)
    X = pd.concat([df[feat_no_odds], surf_dummies], axis=1).values
    y = (df["div_p1"] > DIV_THRESHOLD).astype(int).values

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    df_test = df.iloc[split:].copy()

    print(f"\n  Train positifs : {y_train.mean():.2%} | Test positifs : {y_test.mean():.2%}")

    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.03,
        max_depth=4,
        min_samples_leaf=40,
        l2_regularization=2.0,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    print(f"  AUC ROC : {auc:.4f}")

    return model, probs, y_test, df_test


def evaluate_roi(probs, y_true, df_test, label=""):
    """ROI en pariant sur p1 quand le modele predit une divergence."""
    print(f"\n{'Seuil':>10} {'N paris':>8} {'ROI':>10} {'Win%':>8} {'Precision':>10}")
    print("-"*50)

    for threshold in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        mask = probs >= threshold
        n = mask.sum()
        if n < 20:
            continue
        sub = df_test[mask]
        roi = (sub["home_won"].astype(float) * (sub["odds_p1"] - 1)
               + (1 - sub["home_won"].astype(float)) * (-1)).mean()
        win_pct = sub["home_won"].mean()
        precision = y_true[mask].mean()
        print(f"{threshold:>10.0%} {n:>8} {roi:>+10.4f} {win_pct:>8.3f} {precision:>10.3f}")


def analyse_divergence_distribution(df):
    """Distribution de la divergence et calibration."""
    print("\n" + "="*70)
    print("DISTRIBUTION DIVERGENCE B365 vs PINNACLE")
    print("="*70)
    div = df["div_p1"]
    print(f"  Mean   : {div.mean():+.4f}")
    print(f"  Std    : {div.std():.4f}")
    print(f"  Min    : {div.min():+.4f}")
    print(f"  Max    : {div.max():+.4f}")
    print(f"  >2%    : {(div > 0.02).mean():.2%} des matchs")
    print(f"  <-2%   : {(div < -0.02).mean():.2%} des matchs")
    print(f"  [-1%,+1%] (accord) : {((div > -0.01) & (div < 0.01)).mean():.2%}")

    # ROI par bucket de divergence (tout le dataset)
    print(f"\n{'Bucket divergence':>25} {'N':>7} {'ROI sur p1':>12} {'Win% p1':>9}")
    print("-"*56)

    buckets = [
        ("B365 tres genereux >5%",    div > 0.05),
        ("B365 genereux 3-5%",        (div > 0.03) & (div <= 0.05)),
        ("B365 genereux 2-3%",        (div > 0.02) & (div <= 0.03)),
        ("B365 genereux 1-2%",        (div > 0.01) & (div <= 0.02)),
        ("Accord [-1%,+1%]",          (div >= -0.01) & (div <= 0.01)),
        ("PS genereux 1-2%",          (div < -0.01) & (div >= -0.02)),
        ("PS genereux 2-3%",          (div < -0.02) & (div >= -0.03)),
        ("PS genereux 3-5%",          (div < -0.03) & (div >= -0.05)),
        ("PS tres genereux >5%",      div < -0.05),
    ]
    for name, mask in buckets:
        n = mask.sum()
        if n < 50:
            continue
        sub = df[mask]
        roi_p1 = (sub["home_won"].astype(float) * (sub["odds_p1"] - 1)
                  + (1 - sub["home_won"].astype(float)) * (-1)).mean()
        win_p1 = sub["home_won"].mean()
        print(f"{name:>25} {n:>7} {roi_p1:>+12.4f} {win_p1:>9.3f}")


def analyse_temporal(df, split: int):
    """L'edge persiste-t-il dans le temps ?"""
    print("\n" + "="*70)
    print("PERSISTANCE DU SIGNAL PAR ANNEE (div_p1 > 2%)")
    print("="*70)

    df_test = df.iloc[split:].copy()
    mask = df_test["div_p1"] > DIV_THRESHOLD

    print(f"{'Annee':<8} {'N total':>8} {'N paris':>8} {'ROI':>10} {'Win%':>8}")
    print("-"*46)

    for year in sorted(df_test["date"].dt.year.unique()):
        m_yr = df_test["date"].dt.year == year
        n_total = m_yr.sum()
        if n_total < 50:
            continue
        m_edge = mask & m_yr
        n_edge = m_edge.sum()
        if n_edge < 10:
            print(f"{year:<8} {n_total:>8} {n_edge:>8} {'--':>10}")
            continue
        sub = df_test[m_edge]
        roi = (sub["home_won"].astype(float) * (sub["odds_p1"] - 1)
               + (1 - sub["home_won"].astype(float)) * (-1)).mean()
        win_pct = sub["home_won"].mean()
        print(f"{year:<8} {n_total:>8} {n_edge:>8} {roi:>+10.4f} {win_pct:>8.3f}")


def main():
    print("Chargement et alignement des donnees...")
    df = load_and_align()
    print(f"  {len(df):,} matchs avec cotes Pinnacle disponibles")
    print(f"  Periode : {df['date'].min().date()} -> {df['date'].max().date()}")

    analyse_divergence_distribution(df)
    analyse_oracle(df)

    split = int(len(df) * 0.80)
    print(f"\n  Split : train={split:,} | test={len(df)-split:,}")

    print("\n" + "="*70)
    print("MODELE : Prediction divergence B365/Pinnacle (sans regarder les cotes)")
    print("="*70)

    model, probs, y_test, df_test = train_predictor(df, split)

    print("\nROI en pariant sur p1 selon seuil de prediction :")
    evaluate_roi(probs, y_test, df_test)

    analyse_temporal(df, split)

    # Sauvegarde
    feat_no_odds = [f"f{i:02d}" for i in range(48) if f"f{i:02d}" not in ODDS_COLS]
    surf_cols = ["surf_Hard", "surf_Clay", "surf_Grass", "surf_Carpet"]
    pkg = {
        "model": model,
        "feat_names": feat_no_odds + surf_cols,
        "div_threshold": DIV_THRESHOLD,
        "auc": roc_auc_score(y_test, probs),
    }
    with open(MODEL_DIR / "pinnacle_predictor.pkl", "wb") as f:
        pickle.dump(pkg, f)
    print(f"\nModele sauvegarde : models/pinnacle_predictor.pkl")
    print("Done.")


if __name__ == "__main__":
    main()
