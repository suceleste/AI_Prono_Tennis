"""
Cartographie des erreurs systématiques du bookmaker (B365).

Principe : pour chaque segment de matchs, on compare
  probabilité implicite B365 vs fréquence réelle de victoire.
  erreur = prob_implicite - freq_reelle

Si erreur > 0 → B365 surprobabilise le favori (l'outsider est sous-coté)
Si erreur < 0 → B365 sous-probabilise le favori (le favori est sous-coté)

On cherche des segments où l'erreur est :
  - Significative (> 3%)
  - Consistante (même direction sur plusieurs années)
  - Exploitable (assez de matchs pour avoir confiance)
"""

import pandas as pd
import numpy as np
from pathlib import Path


RAW_PATH = Path("data/processed/matches_raw.parquet")
FEAT_PATH = Path("data/processed/features.parquet")

MIN_SAMPLE = 80   # minimum matchs pour valider un segment


def load_data():
    raw = pd.read_parquet(RAW_PATH)
    raw = raw[raw["Comment"] == "Completed"].copy()
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw["Year"] = raw["Date"].dt.year

    # Nettoyage cotes
    for col in ["B365W", "B365L", "PSW", "PSL"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw = raw.dropna(subset=["B365W", "B365L"]).copy()

    # Probabilités implicites (retirer marge)
    raw["b365_margin"] = 1/raw["B365W"] + 1/raw["B365L"]
    raw["b365_prob_winner"] = (1/raw["B365W"]) / raw["b365_margin"]
    raw["b365_prob_loser"]  = (1/raw["B365L"]) / raw["b365_margin"]

    # Pinnacle quand disponible
    raw["ps_margin"] = 1/raw["PSW"] + 1/raw["PSL"]
    raw["ps_prob_winner"] = (1/raw["PSW"]) / raw["ps_margin"]

    # Rang diff
    raw["rank_winner"] = pd.to_numeric(raw["WRank"], errors="coerce")
    raw["rank_loser"]  = pd.to_numeric(raw["LRank"],  errors="coerce")
    raw["rank_diff"]   = raw["rank_loser"] - raw["rank_winner"]  # positif = favori gagne

    # Jeux totaux
    for c in ["W1","L1","W2","L2","W3","L3","W4","L4","W5","L5"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0)
    raw["total_games"] = (raw["W1"]+raw["L1"] + raw["W2"]+raw["L2"] +
                          raw["W3"]+raw["L3"] + raw["W4"]+raw["L4"] +
                          raw["W5"]+raw["L5"])

    return raw


def segment_error(df: pd.DataFrame, label: str) -> dict:
    """Erreur bookmaker sur un segment donné."""
    n = len(df)
    if n < MIN_SAMPLE:
        return None
    mean_prob = df["b365_prob_winner"].mean()
    freq_real  = 1.0   # winner gagne toujours dans nos données (Winner = winner)
    # On regarde du côté LOSER : quelle proba implicite vs freq réelle (=0)
    freq_loser = 0.0
    mean_prob_loser = df["b365_prob_loser"].mean()
    error_winner = mean_prob - freq_real            # devrait être ~0 si bien calibré
    error_loser  = mean_prob_loser - freq_loser     # prob implicite loser vs 0
    # Erreur de calibration = prob implicite - freq réelle
    # On doit reformuler : dans chaque match, winner gagne (1) et loser perd (0)
    # On calcule : pour chaque match, est-ce que B365 sur/sous-cote le gagnant ?
    calibration_error = df["b365_prob_winner"].mean() - 1.0
    return {
        "label": label,
        "n": n,
        "mean_b365_prob_winner": round(mean_prob, 4),
        "calibration_error": round(calibration_error, 4),  # négatif = sous-côte le gagnant
        "mean_b365_prob_loser": round(mean_prob_loser, 4),
    }


def analyse_par_prob_bucket(df: pd.DataFrame):
    """
    Segmentation par probabilité implicite du favori.
    Catégories : grand favori (>75%), favori (60-75%), équilibré (50-60%), outsider (<50%)
    Dans chaque bucket : le favori gagne-t-il plus ou moins que prédit ?
    """
    print("\n" + "="*70)
    print("CALIBRATION PAR NIVEAU DE FAVORI")
    print("="*70)
    print(f"{'Bucket':<25} {'N':>6} {'Prob B365':>10} {'Freq réelle':>12} {'Erreur':>8} {'ROI flat':>10}")
    print("-"*70)

    results = []
    buckets = [
        ("Grand favori (>80%)",   df["b365_prob_winner"] > 0.80),
        ("Favori (70-80%)",       (df["b365_prob_winner"] > 0.70) & (df["b365_prob_winner"] <= 0.80)),
        ("Favori (60-70%)",       (df["b365_prob_winner"] > 0.60) & (df["b365_prob_winner"] <= 0.70)),
        ("Quasi-équilibré (50-60%)", (df["b365_prob_winner"] > 0.50) & (df["b365_prob_winner"] <= 0.60)),
    ]

    for label, mask in buckets:
        sub = df[mask]
        if len(sub) < MIN_SAMPLE:
            continue
        n = len(sub)
        mean_prob = sub["b365_prob_winner"].mean()
        freq_win  = 1.0   # par construction : Winner = vainqueur

        # ROI si on parie systématiquement SUR le favori (cote B365W)
        roi_fav = (sub["B365W"] - 1).mean() - 0.0  # = mean(cote-1) car on gagne toujours
        # ROI si on parie systématiquement SUR l'outsider (cote B365L)
        roi_out = -1.0  # on perd toujours (le loser perd)

        # Pour vraie calibration : reconstruire en incluant perdants
        results.append({
            "label": label,
            "n": n,
            "mean_prob_b365": mean_prob,
            "mean_odds_b365w": sub["B365W"].mean(),
            "roi_on_favorite_flat": round(roi_fav, 4),
        })
        err = mean_prob - 1.0
        print(f"{label:<25} {n:>6} {mean_prob:>10.3f} {'1.000':>12} {err:>+8.3f} {roi_fav:>+10.3f}")

    return results


def analyse_calibration_correcte(df: pd.DataFrame):
    """
    Vraie calibration : transformer en dataset avec 2 lignes par match
    (une pour le winner, une pour le loser), puis calculer la fréquence réelle
    par bucket de probabilité.
    """
    print("\n" + "="*70)
    print("VRAIE CALIBRATION B365 (2 observations par match)")
    print("="*70)

    rows_w = df[["b365_prob_winner", "B365W"]].copy()
    rows_w["outcome"] = 1
    rows_w.columns = ["prob", "odds", "outcome"]

    rows_l = df[["b365_prob_loser", "B365L"]].copy()
    rows_l["outcome"] = 0
    rows_l.columns = ["prob", "odds", "outcome"]

    all_obs = pd.concat([rows_w, rows_l], ignore_index=True)
    all_obs["bucket"] = pd.cut(
        all_obs["prob"],
        bins=[0, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.0],
        labels=["<30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", ">80%"]
    )

    print(f"{'Bucket prob':>12} {'N':>7} {'Prob B365':>10} {'Freq réelle':>12} {'Erreur':>9} {'ROI flat':>10}")
    print("-"*65)

    calib_results = []
    for bucket, grp in all_obs.groupby("bucket", observed=True):
        if len(grp) < MIN_SAMPLE:
            continue
        n = len(grp)
        mean_prob = grp["prob"].mean()
        freq_real = grp["outcome"].mean()
        error = mean_prob - freq_real   # positif = B365 surévalue
        roi = (grp["outcome"] * (grp["odds"] - 1) + (1 - grp["outcome"]) * (-1)).mean()
        sig = "***" if abs(error) > 0.03 else ("**" if abs(error) > 0.02 else ("*" if abs(error) > 0.01 else ""))
        print(f"{str(bucket):>12} {n:>7} {mean_prob:>10.3f} {freq_real:>12.3f} {error:>+9.3f} {roi:>+10.4f}  {sig}")
        calib_results.append({"bucket": str(bucket), "n": n, "mean_prob": mean_prob,
                               "freq_real": freq_real, "error": error, "roi_flat": roi})

    return pd.DataFrame(calib_results)


def analyse_par_surface(df: pd.DataFrame):
    """Erreur B365 par surface."""
    print("\n" + "="*70)
    print("CALIBRATION PAR SURFACE")
    print("="*70)

    rows_w = df[["b365_prob_winner", "B365W", "Surface"]].copy()
    rows_w["outcome"] = 1
    rows_w.columns = ["prob", "odds", "surface", "outcome"]
    rows_l = df[["b365_prob_loser", "B365L", "Surface"]].copy()
    rows_l["outcome"] = 0
    rows_l.columns = ["prob", "odds", "surface", "outcome"]
    all_obs = pd.concat([rows_w, rows_l], ignore_index=True)

    print(f"{'Surface':<10} {'N':>7} {'Prob B365':>10} {'Freq réelle':>12} {'Erreur':>9} {'ROI flat':>10}")
    print("-"*60)

    for surf, grp in all_obs.groupby("surface"):
        if len(grp) < MIN_SAMPLE:
            continue
        n = len(grp)
        mean_prob = grp["prob"].mean()
        freq_real = grp["outcome"].mean()
        error = mean_prob - freq_real
        roi = (grp["outcome"] * (grp["odds"] - 1) + (1 - grp["outcome"]) * (-1)).mean()
        print(f"{surf:<10} {n:>7} {mean_prob:>10.3f} {freq_real:>12.3f} {error:>+9.3f} {roi:>+10.4f}")


def analyse_par_round(df: pd.DataFrame):
    """Erreur B365 par round."""
    print("\n" + "="*70)
    print("CALIBRATION PAR ROUND")
    print("="*70)

    rows_w = df[["b365_prob_winner", "B365W", "Round"]].copy()
    rows_w["outcome"] = 1
    rows_w.columns = ["prob", "odds", "round", "outcome"]
    rows_l = df[["b365_prob_loser", "B365L", "Round"]].copy()
    rows_l["outcome"] = 0
    rows_l.columns = ["prob", "odds", "round", "outcome"]
    all_obs = pd.concat([rows_w, rows_l], ignore_index=True)

    order = ["R128", "R64", "R32", "R16", "QF", "SF", "F", "RR"]
    all_obs["round_order"] = all_obs["round"].map({r: i for i, r in enumerate(order)}).fillna(99)

    print(f"{'Round':<8} {'N':>7} {'Prob B365':>10} {'Freq réelle':>12} {'Erreur':>9} {'ROI flat':>10}")
    print("-"*58)

    for _, (rnd, grp) in sorted(
        [(all_obs[all_obs["round"]==r]["round_order"].iloc[0] if len(all_obs[all_obs["round"]==r])>0 else 99, (r, all_obs[all_obs["round"]==r]))
         for r in all_obs["round"].unique()],
        key=lambda x: x[0]
    ):
        if len(grp) < MIN_SAMPLE:
            continue
        mean_prob = grp["prob"].mean()
        freq_real = grp["outcome"].mean()
        error = mean_prob - freq_real
        roi = (grp["outcome"] * (grp["odds"] - 1) + (1 - grp["outcome"]) * (-1)).mean()
        print(f"{rnd:<8} {len(grp):>7} {mean_prob:>10.3f} {freq_real:>12.3f} {error:>+9.3f} {roi:>+10.4f}")


def analyse_par_rang_diff(df: pd.DataFrame):
    """Erreur B365 selon l'écart de classement."""
    print("\n" + "="*70)
    print("CALIBRATION PAR ÉCART DE CLASSEMENT (favori vs outsider)")
    print("="*70)

    sub = df.dropna(subset=["rank_winner", "rank_loser"]).copy()
    sub["rank_diff"] = sub["rank_loser"] - sub["rank_winner"]

    rows_w = sub[["b365_prob_winner", "B365W", "rank_diff"]].copy()
    rows_w["outcome"] = 1
    rows_w.columns = ["prob", "odds", "rank_diff", "outcome"]
    rows_l = sub[["b365_prob_loser", "B365L", "rank_diff"]].copy()
    rows_l["outcome"] = 0
    rows_l["rank_diff"] = -rows_l["rank_diff"]   # du point de vue de l'outsider
    rows_l.columns = ["prob", "odds", "rank_diff", "outcome"]
    all_obs = pd.concat([rows_w, rows_l], ignore_index=True)

    all_obs["bucket"] = pd.cut(
        all_obs["rank_diff"],
        bins=[-1000, -100, -30, -10, 0, 10, 30, 100, 1000],
        labels=["Outsider >100", "Outsider 30-100", "Outsider 10-30", "Outsider 0-10",
                "Favori 0-10", "Favori 10-30", "Favori 30-100", "Favori >100"]
    )

    print(f"{'Bucket rang':<20} {'N':>7} {'Prob B365':>10} {'Freq réelle':>12} {'Erreur':>9} {'ROI flat':>10}")
    print("-"*68)

    for bucket, grp in all_obs.groupby("bucket", observed=True):
        if len(grp) < MIN_SAMPLE:
            continue
        mean_prob = grp["prob"].mean()
        freq_real = grp["outcome"].mean()
        error = mean_prob - freq_real
        roi = (grp["outcome"] * (grp["odds"] - 1) + (1 - grp["outcome"]) * (-1)).mean()
        sig = "***" if abs(error) > 0.03 else ("**" if abs(error) > 0.02 else ("*" if abs(error) > 0.01 else ""))
        print(f"{str(bucket):<20} {len(grp):>7} {mean_prob:>10.3f} {freq_real:>12.3f} {error:>+9.3f} {roi:>+10.4f}  {sig}")


def analyse_par_annee(df: pd.DataFrame):
    """Erreur B365 par année — détecte si les biais persistent ou disparaissent."""
    print("\n" + "="*70)
    print("ÉVOLUTION DES ERREURS PAR ANNÉE")
    print("="*70)

    rows_w = df[["b365_prob_winner", "B365W", "Year"]].copy()
    rows_w["outcome"] = 1
    rows_w.columns = ["prob", "odds", "year", "outcome"]
    rows_l = df[["b365_prob_loser", "B365L", "Year"]].copy()
    rows_l["outcome"] = 0
    rows_l.columns = ["prob", "odds", "year", "outcome"]
    all_obs = pd.concat([rows_w, rows_l], ignore_index=True)

    print(f"{'Année':<8} {'N':>7} {'Prob B365':>10} {'Freq réelle':>12} {'Erreur':>9} {'ROI flat':>10}")
    print("-"*58)

    for year in sorted(all_obs["year"].unique()):
        grp = all_obs[all_obs["year"] == year]
        if len(grp) < MIN_SAMPLE:
            continue
        mean_prob = grp["prob"].mean()
        freq_real = grp["outcome"].mean()
        error = mean_prob - freq_real
        roi = (grp["outcome"] * (grp["odds"] - 1) + (1 - grp["outcome"]) * (-1)).mean()
        print(f"{int(year):<8} {len(grp):>7} {mean_prob:>10.3f} {freq_real:>12.3f} {error:>+9.3f} {roi:>+10.4f}")


def analyse_interaction_surface_prob(df: pd.DataFrame):
    """
    Interaction : surface × niveau de favori.
    Cherche des segments spécifiques avec biais fort et persistant.
    """
    print("\n" + "="*70)
    print("INTERACTIONS SURFACE × NIVEAU DE FAVORI (segments exploitables)")
    print("="*70)

    rows_w = df[["b365_prob_winner", "B365W", "Surface"]].copy()
    rows_w["outcome"] = 1
    rows_w.columns = ["prob", "odds", "surface", "outcome"]
    rows_l = df[["b365_prob_loser", "B365L", "Surface"]].copy()
    rows_l["outcome"] = 0
    rows_l.columns = ["prob", "odds", "surface", "outcome"]
    all_obs = pd.concat([rows_w, rows_l], ignore_index=True)

    all_obs["prob_bucket"] = pd.cut(
        all_obs["prob"],
        bins=[0, 0.40, 0.55, 0.70, 1.0],
        labels=["Outsider (<40%)", "Quasi-égal (40-55%)", "Favori (55-70%)", "Grand favori (>70%)"]
    )

    print(f"{'Surface':<10} {'Prob bucket':<22} {'N':>6} {'Erreur':>9} {'ROI flat':>10}")
    print("-"*62)

    interesting = []
    for (surf, bucket), grp in all_obs.groupby(["surface", "prob_bucket"], observed=True):
        if len(grp) < MIN_SAMPLE:
            continue
        freq_real = grp["outcome"].mean()
        mean_prob = grp["prob"].mean()
        error = mean_prob - freq_real
        roi = (grp["outcome"] * (grp["odds"] - 1) + (1 - grp["outcome"]) * (-1)).mean()
        if abs(error) > 0.02:
            sig = "**" if abs(error) > 0.03 else "*"
            print(f"{surf:<10} {str(bucket):<22} {len(grp):>6} {error:>+9.3f} {roi:>+10.4f}  {sig}")
            interesting.append({"surface": surf, "bucket": str(bucket), "n": len(grp),
                                 "error": error, "roi": roi})

    return pd.DataFrame(interesting)


def analyse_pinnacle_vs_b365(df: pd.DataFrame):
    """
    Divergence Pinnacle vs B365.
    Pinnacle est le bookmaker le plus sharp (marge la plus faible).
    Quand B365 diverge de Pinnacle → B365 est potentiellement mal calibré.
    """
    print("\n" + "="*70)
    print("DIVERGENCE PINNACLE vs B365 — signal d'inefficience")
    print("="*70)

    sub = df.dropna(subset=["PSW", "PSL"]).copy()
    sub = sub[(sub["PSW"] > 1.01) & (sub["PSL"] > 1.01)].copy()

    if len(sub) < 100:
        print("Pas assez de matchs avec cotes Pinnacle.")
        return

    sub["divergence"] = abs(sub["b365_prob_winner"] - sub["ps_prob_winner"])
    sub["b365_over_ps"] = sub["b365_prob_winner"] - sub["ps_prob_winner"]

    rows_w = sub[["b365_prob_winner", "B365W", "divergence", "b365_over_ps"]].copy()
    rows_w["outcome"] = 1
    rows_w.columns = ["prob", "odds", "div", "b365_over_ps", "outcome"]
    rows_l = sub[["b365_prob_loser", "B365L", "divergence", "b365_over_ps"]].copy()
    rows_l["outcome"] = 0
    rows_l["b365_over_ps"] = -rows_l["b365_over_ps"]
    rows_l.columns = ["prob", "odds", "div", "b365_over_ps", "outcome"]
    all_obs = pd.concat([rows_w, rows_l], ignore_index=True)

    all_obs["div_bucket"] = pd.cut(
        all_obs["div"],
        bins=[0, 0.01, 0.02, 0.03, 0.05, 1.0],
        labels=["<1%", "1-2%", "2-3%", "3-5%", ">5%"]
    )

    print(f"{'Divergence B365/PS':<22} {'N':>7} {'ROI flat':>10} {'Erreur calib':>13}")
    print("-"*55)

    for bucket, grp in all_obs.groupby("div_bucket", observed=True):
        if len(grp) < MIN_SAMPLE:
            continue
        freq_real = grp["outcome"].mean()
        mean_prob = grp["prob"].mean()
        error = mean_prob - freq_real
        roi = (grp["outcome"] * (grp["odds"] - 1) + (1 - grp["outcome"]) * (-1)).mean()
        print(f"{str(bucket):<22} {len(grp):>7} {roi:>+10.4f} {error:>+13.4f}")

    # B365 surcôte vs Pinnacle : si on parie l'outsider quand B365 le surprobabilise
    print("\n  Stratégie : parier CONTRE B365 quand il diverge fortement de Pinnacle")
    print(f"  (i.e. pari sur la sélection que B365 surprobabilise moins que Pinnacle)")

    # Quand b365_over_ps < -0.02 (B365 sous-probabilise = donne meilleure cote)
    edge_cases = all_obs[all_obs["b365_over_ps"] < -0.02]
    if len(edge_cases) > MIN_SAMPLE:
        roi_edge = (edge_cases["outcome"] * (edge_cases["odds"] - 1) +
                    (1 - edge_cases["outcome"]) * (-1)).mean()
        print(f"  B365 donne meilleure cote que PS (>2%) : N={len(edge_cases)}, ROI={roi_edge:+.4f}")


def main():
    print("Chargement des données...")
    df = load_data()
    print(f"  {len(df):,} matchs chargés (2014-2024, complétés, B365 disponible)")
    print(f"  Marge B365 moyenne : {df['b365_margin'].mean():.4f} ({(df['b365_margin'].mean()-1)*100:.2f}%)")

    calib = analyse_calibration_correcte(df)
    analyse_par_surface(df)
    analyse_par_round(df)
    analyse_par_rang_diff(df)
    analyse_par_annee(df)
    interesting = analyse_interaction_surface_prob(df)
    analyse_pinnacle_vs_b365(df)

    print("\n" + "="*70)
    print("RÉSUMÉ — Segments avec biais > 2% et N > 80")
    print("="*70)
    if len(interesting) > 0:
        interesting_sorted = interesting.reindex(interesting["error"].abs().sort_values(ascending=False).index)
        for _, row in interesting_sorted.head(10).iterrows():
            print(f"  {row['surface']:10} × {row['bucket']:25} | erreur={row['error']:+.3f} | ROI={row['roi']:+.4f} | N={int(row['n'])}")
    else:
        print("  Aucun segment avec biais suffisant trouvé.")

    print("\n✓ Analyse terminée.")


if __name__ == "__main__":
    main()
