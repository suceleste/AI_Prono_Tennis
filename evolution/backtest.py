"""
Backtest en conditions réelles — rejoue le meilleur modèle sur les données de test.

Usage :
  python main.py backtest              → meilleur modèle (best_genome.pkl)
  python main.py backtest --gen 140   → checkpoint génération 140
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data.features import load_features, get_feature_columns
from evolution.fitness import simulate_session, resolve_bet, OVER_GAMES_THRESHOLD, GlobalTracker, build_session_state
from evolution.genome import BettingNetwork, ACTIONS


def load_config() -> dict:
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def _load_model(gen: int | None, config: dict) -> tuple[BettingNetwork, str]:
    save_dir = Path(config["models"]["save_dir"])
    if gen is not None:
        path = save_dir / f"checkpoint_gen{gen:04d}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint gen {gen} introuvable : {path}")
        with open(path, "rb") as f:
            population = pickle.load(f)
        return population[0], f"checkpoint gen {gen}"
    else:
        path = save_dir / "best_genome.pkl"
        if not path.exists():
            raise FileNotFoundError("Aucun modèle entraîné (best_genome.pkl absent).")
        return BettingNetwork.load(path), "best_genome"


ACTION_LABELS = {
    0: "SKIP",
    1: "p1 gagne le match",
    2: "p2 gagne le match",
    3: f"over {OVER_GAMES_THRESHOLD} jeux",
    4: f"under {OVER_GAMES_THRESHOLD} jeux",
    5: "p1 gagne set 1",
    6: "p2 gagne set 1",
}


def run_backtest(gen: int | None = None, verbose: bool = True,
                 flat_stake: float | None = None, config: dict | None = None):
    if config is None:
        config = load_config()

    ev = config["evolution"]
    initial_bk = 1000.0 if flat_stake is not None else float(ev["initial_bankroll"])
    ruin_pct = float(ev.get("ruin_threshold_pct", 0.1))

    print("\n" + "=" * 70)
    print("  BACKTEST — CONDITIONS RÉELLES")
    print("=" * 70)

    model, label = _load_model(gen, config)
    stake_mode = f"flat {flat_stake} unités" if flat_stake else "compound (% bankroll)"
    print(f"  Modèle    : {label}")
    print(f"  Mode mise : {stake_mode}")

    feature_df = load_features(config)
    split = int(len(feature_df) * 0.8)
    test_df = feature_df.iloc[split:].reset_index(drop=True)

    date_min = test_df["date"].min() if "date" in test_df.columns else "?"
    date_max = test_df["date"].max() if "date" in test_df.columns else "?"
    print(f"  Données   : {len(test_df)} matchs de test ({date_min} → {date_max})")
    print(f"  Bankroll  : {initial_bk:.0f} unités")
    print("=" * 70 + "\n")

    feat_cols = get_feature_columns()
    bankroll = initial_bk
    peak_bk = initial_bk
    max_drawdown = 0.0

    n_bets = 0
    n_wins = 0
    n_skips = 0
    profits_per_bet = []
    bankroll_history = [initial_bk]

    by_action: dict[int, dict] = {
        a: {"bets": 0, "wins": 0, "profit": 0.0} for a in range(1, 7)
    }

    # État de session glissante (remis à zéro toutes les `session_len` décisions)
    session_len = ev["session_length"]
    session_results = []

    # Tracker global : persiste sur tout le backtest, alimente les 19 features réseau
    tracker = GlobalTracker()
    tracker.peak_bk = initial_bk

    for idx, row in test_df.iterrows():
        if bankroll <= initial_bk * ruin_pct:
            print(f"\n  ⛔  Ruine atteinte au match {idx + 1} (bankroll = {bankroll:.2f})")
            break

        # Reconstruit l'état de session
        wins_s = sum(1 for r in session_results if r[0])
        losses_s = sum(1 for r in session_results if not r[0] and r[1] > 0)
        bets_s = sum(1 for r in session_results if r[1] > 0)
        pos = idx % session_len
        streak = _streak(session_results)

        session_state = build_session_state(
            bankroll, initial_bk, pos, session_len,
            wins_s, losses_s, streak, bets_s, tracker,
        )

        feats = np.array([float(row.get(c, 0.0)) for c in feat_cols], dtype=np.float32)
        decision = model.forward(feats, session_state)

        if (idx + 1) % session_len == 0:
            session_results = []

        surface = row.get("surface", "?")
        date = str(row.get("date", ""))[:10]

        if not decision["should_bet"]:
            n_skips += 1
            session_results.append((False, 0.0))
            if verbose:
                print(f"  {idx+1:>5}  {date}  {surface:<5}  SKIP"
                      f"                              BK={bankroll:>9.2f}")
            continue

        action = decision["action"]
        won, odds = resolve_bet(action, row)

        if odds <= 0:
            n_skips += 1
            session_results.append((False, 0.0))
            if verbose:
                print(f"  {idx+1:>5}  {date}  {surface:<5}  SKIP (cote indispo)"
                      f"                  BK={bankroll:>9.2f}")
            continue

        stake = flat_stake if flat_stake is not None else decision["stake_pct"] * bankroll
        profit = stake * (odds - 1) if won else -stake
        bankroll = max(bankroll + profit, 0.0)
        tracker.record(action, won, bankroll)

        if bankroll > peak_bk:
            peak_bk = bankroll
        dd = (peak_bk - bankroll) / max(peak_bk, 1e-9)
        max_drawdown = max(max_drawdown, dd)

        n_bets += 1
        if won:
            n_wins += 1
        profits_per_bet.append(profit / initial_bk)
        bankroll_history.append(bankroll)
        session_results.append((won, odds))

        by_action[action]["bets"] += 1
        by_action[action]["wins"] += won
        by_action[action]["profit"] += profit

        result_icon = "✓ WIN" if won else "✗ LOSS"
        profit_str = f"{profit:+.2f}"

        if verbose:
            print(
                f"  {idx+1:>5}  {date}  {surface:<5}  "
                f"BET {ACTION_LABELS[action]:<28} "
                f"cote={odds:.2f}  stake={stake:.1f}  "
                f"{result_icon}  {profit_str:>8}  BK={bankroll:>9.2f}"
            )

    # ── Résumé ────────────────────────────────────────────────────────────────
    total_matches = n_bets + n_skips
    roi = (bankroll - initial_bk) / initial_bk
    win_rate = n_wins / max(n_bets, 1)

    if len(profits_per_bet) > 1:
        sharpe = float(np.mean(profits_per_bet)) / (float(np.std(profits_per_bet)) + 1e-8)
    else:
        sharpe = 0.0

    print("\n" + "=" * 70)
    print("  RÉSULTATS")
    print("=" * 70)
    print(f"  Matchs analysés   : {total_matches}")
    print(f"  Paris placés      : {n_bets}  ({100*n_bets/max(total_matches,1):.1f}%)")
    print(f"  Matchs skippés    : {n_skips}  ({100*n_skips/max(total_matches,1):.1f}%)")
    print(f"  Victoires         : {n_wins} / {n_bets}  ({100*win_rate:.1f}%)")
    print(f"  ROI               : {roi:+.2%}")
    if flat_stake is not None:
        invested = n_bets * flat_stake
        flat_roi_str = f"  ROI flat          : {(bankroll - initial_bk) / max(invested, 1):+.2%}  (sur {invested:.0f} misés au total)"
        print(flat_roi_str)
    print(f"  Bankroll finale   : {bankroll:.2f}  (départ {initial_bk:.2f})")
    print(f"  Profit net        : {bankroll - initial_bk:+.2f} unités")
    print(f"  Max drawdown      : {max_drawdown:.2%}")
    print(f"  Sharpe            : {sharpe:+.3f}")
    print()
    print("  Détail par type de pari :")
    for a in range(1, 7):
        s = by_action[a]
        if s["bets"] == 0:
            continue
        wr = s["wins"] / s["bets"]
        print(f"    [{a}] {ACTION_LABELS[a]:<30} "
              f"{s['bets']:>4} paris  "
              f"{100*wr:.0f}% win  "
              f"profit={s['profit']:+.2f}")

    print()
    print("  Win rate observé par type (fenêtre glissante réseau) :")
    for a in range(1, 7):
        n = len(tracker.type_history[a])
        if n == 0:
            continue
        wr = tracker.win_rate(a)
        label = ACTION_LABELS.get(a, f"type {a}")
        print(f"    [{a}] {label:<30} "
              f"n={n:>3}  "
              f"win={100*wr:.1f}%")

    print("=" * 70 + "\n")

    return {
        "roi": roi,
        "n_bets": n_bets,
        "n_wins": n_wins,
        "win_rate": win_rate,
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
        "final_bankroll": bankroll,
    }


def _streak(results: list[tuple]) -> int:
    active = [r for r in results if r[1] > 0]
    if not active:
        return 0
    last_won = active[-1][0]
    streak = 0
    for r in reversed(active):
        if r[0] == last_won:
            streak += 1 if last_won else -1
        else:
            break
    return streak
