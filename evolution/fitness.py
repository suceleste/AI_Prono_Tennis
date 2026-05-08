"""
Simulation de bankroll sur une session — évaluation du génome sur données réelles.

Fitness function basée sur la recherche :
  fitness = mean_roi × (1 + sharpe_ratio) × (1 - max_drawdown_pct)
  Source : GeneTrader, EvoTorch, "Beating the Bookmakers" (EUR Thesis)
"""

import math
import os
import pickle
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
from typing import NamedTuple
import yaml

from evolution.genome import BettingNetwork, ACTIONS
from data.features import get_feature_columns


def load_config() -> dict:
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


# Seuil calculé pour que over/under soit ~50/50 sur données ATP réelles
# Moyenne ATP : 26.1 jeux/match → 24.5 donne 50.5% over (le plus équilibré)
OVER_GAMES_THRESHOLD = 24.5

# Marge bookmaker appliquée aux cotes calculées (~5% = Bet365/Betclic)
_BOOK_MARGIN = 0.95
# Facteur de compression match→set1 calibré sur données ATP
# Logit(p_set1) = 0.60 × Logit(p_match) — set 1 plus serré que le match entier
_SET1_LOGIT_FACTOR = 0.60


def _set1_odds(odds_fav: float, odds_und: float) -> tuple[float, float]:
    """
    Calcule les cotes set 1 réalistes depuis les cotes match.
    Formule : compression des log-odds match avec facteur 0.60.
    Retourne (cote_favori_set1, cote_outsider_set1).
    """
    if odds_fav <= 1.0 or odds_und <= 1.0:
        return 0.0, 0.0

    # Retire la marge bookmaker pour avoir les vraies probabilités
    p_raw_fav = 1.0 / odds_fav
    p_raw_und = 1.0 / odds_und
    total = p_raw_fav + p_raw_und
    p_true_fav = p_raw_fav / total  # probabilité vraie favori

    # Compression log-odds : set 1 moins clivant que le match entier
    logit_match = math.log(p_true_fav / (1.0 - p_true_fav))
    p_set1_fav = 1.0 / (1.0 + math.exp(-_SET1_LOGIT_FACTOR * logit_match))

    # Cotes avec marge bookmaker
    odds_set1_fav = max((1.0 / p_set1_fav) * _BOOK_MARGIN, 1.05)
    odds_set1_und = max((1.0 / (1.0 - p_set1_fav)) * _BOOK_MARGIN, 1.05)
    return round(odds_set1_fav, 3), round(odds_set1_und, 3)


class BetResult(NamedTuple):
    won: bool
    odds_used: float
    stake: float
    profit: float
    action: int
    bankroll_after: float


class SessionStats(NamedTuple):
    roi: float
    sharpe_contrib: float
    max_drawdown: float
    n_bets: int
    n_wins: int
    skip_rate: float
    final_bankroll: float


class GlobalTracker:
    """
    Suivi glissant par type de pari — persiste entre les sessions d'une même évaluation.
    Fournit au réseau les statistiques réelles de chaque type pour qu'il apprenne
    lui-même à gérer le bankroll (Kelly implicite appris par le GA).
    """

    WINDOW = 50

    def __init__(self):
        self.type_history: dict[int, deque] = {a: deque(maxlen=self.WINDOW) for a in range(1, 7)}
        self.peak_bk: float = 0.0

    def record(self, action: int, won: bool, bankroll: float) -> None:
        if 1 <= action <= 6:
            self.type_history[action].append(won)
        if bankroll > self.peak_bk:
            self.peak_bk = bankroll

    def win_rate(self, action: int) -> float:
        h = self.type_history[action]
        return sum(h) / len(h) if h else 0.5  # prior neutre si pas de données

    def n_norm(self, action: int) -> float:
        return len(self.type_history[action]) / self.WINDOW

    def drawdown(self, bankroll: float) -> float:
        if self.peak_bk <= 0:
            return 0.0
        return max(0.0, (self.peak_bk - bankroll) / self.peak_bk)


def build_session_state(
    bankroll: float, initial_bk: float,
    pos: int, n: int,
    wins: int, losses: int,
    streak: int, bets_placed: int,
    tracker: GlobalTracker,
) -> np.ndarray:
    """Construit le vecteur de 19 features de contexte passé au réseau."""
    return np.array([
        # [0-5] état session courant
        bankroll / initial_bk,
        pos / max(n - 1, 1),
        wins / max(pos, 1),
        losses / max(pos, 1),
        streak / 10.0,
        bets_placed / max(n, 1),
        # [6-11] win rate glissant par type (prior 0.5 si pas de données)
        tracker.win_rate(1), tracker.win_rate(2), tracker.win_rate(3),
        tracker.win_rate(4), tracker.win_rate(5), tracker.win_rate(6),
        # [12-17] niveau de confiance des stats (0=vide, 1=fenêtre pleine)
        tracker.n_norm(1), tracker.n_norm(2), tracker.n_norm(3),
        tracker.n_norm(4), tracker.n_norm(5), tracker.n_norm(6),
        # [18] drawdown courant vs peak
        tracker.drawdown(bankroll),
    ], dtype=np.float32)


def resolve_bet(action: int, row: pd.Series) -> tuple[bool, float]:
    """Résout un pari sur les données historiques. Retourne (gagné, cote)."""
    home_won = bool(row.get("home_won", False))
    odds_p1 = float(row.get("odds_p1") or 0)
    odds_p2 = float(row.get("odds_p2") or 0)

    if action == 1:  # p1 gagne le match
        if odds_p1 <= 1.0:
            return False, 0.0
        return home_won, odds_p1

    if action == 2:  # p2 gagne le match
        if odds_p2 <= 1.0:
            return False, 0.0
        return not home_won, odds_p2

    if action == 3:  # over total jeux — cote marché réelle ~1.87 (Pinnacle/Bet365)
        total = int(row.get("games_p1") or 0) + int(row.get("games_p2") or 0)
        if total == 0:
            return False, 0.0
        odds = 1.87 if (odds_p1 > 0 or odds_p2 > 0) else 0.0
        return total > OVER_GAMES_THRESHOLD, odds

    if action == 4:  # under total jeux
        total = int(row.get("games_p1") or 0) + int(row.get("games_p2") or 0)
        if total == 0:
            return False, 0.0
        odds = 1.87 if (odds_p1 > 0 or odds_p2 > 0) else 0.0
        return total < OVER_GAMES_THRESHOLD, odds

    if action == 5:  # p1 gagne set 1 — cote calculée depuis cotes match
        s1p1 = int(row.get("set1_p1") or 0)
        s1p2 = int(row.get("set1_p2") or 0)
        if s1p1 == 0 and s1p2 == 0:
            return False, 0.0
        p1_fav = odds_p1 > 0 and (odds_p2 == 0 or odds_p1 <= odds_p2)
        if p1_fav:
            odds_s1, _ = _set1_odds(odds_p1, odds_p2)
        else:
            _, odds_s1 = _set1_odds(odds_p2, odds_p1)
        return s1p1 > s1p2, odds_s1

    if action == 6:  # p2 gagne set 1 — cote calculée depuis cotes match
        s1p1 = int(row.get("set1_p1") or 0)
        s1p2 = int(row.get("set1_p2") or 0)
        if s1p1 == 0 and s1p2 == 0:
            return False, 0.0
        p2_fav = odds_p2 > 0 and (odds_p1 == 0 or odds_p2 <= odds_p1)
        if p2_fav:
            odds_s1, _ = _set1_odds(odds_p2, odds_p1)
        else:
            _, odds_s1 = _set1_odds(odds_p1, odds_p2)
        return s1p2 > s1p1, odds_s1

    return False, 0.0  # action == 0 (skip) — ne devrait pas arriver ici


def simulate_session(
    network: BettingNetwork,
    session_matches: pd.DataFrame,
    initial_bankroll: float,
    ruin_threshold_pct: float = 0.1,
    tracker: GlobalTracker | None = None,
) -> tuple[float, list[BetResult]]:
    if tracker is None:
        tracker = GlobalTracker()
        tracker.peak_bk = initial_bankroll

    feat_cols = get_feature_columns()
    bankroll = initial_bankroll
    results: list[BetResult] = []
    n = len(session_matches)

    for i, (_, row) in enumerate(session_matches.iterrows()):
        if bankroll <= initial_bankroll * ruin_threshold_pct:
            break

        wins = sum(1 for r in results if r.won and r.odds_used > 0)
        losses = sum(1 for r in results if not r.won and r.odds_used > 0)
        streak = _compute_streak(results)
        bets_placed = sum(1 for r in results if r.odds_used > 0)

        session_state = build_session_state(
            bankroll, initial_bankroll, i, n,
            wins, losses, streak, bets_placed, tracker,
        )

        match_features = np.array(
            [float(row[c]) if c in row.index and pd.notna(row[c]) else 0.0 for c in feat_cols],
            dtype=np.float32
        )

        decision = network.forward(match_features, session_state)

        if not decision["should_bet"]:
            results.append(BetResult(False, 0.0, 0.0, 0.0, 0, bankroll))
            continue

        action = decision["action"]
        stake = decision["stake_pct"] * bankroll
        won, odds = resolve_bet(action, row)

        if odds <= 0:
            results.append(BetResult(False, 0.0, 0.0, 0.0, 0, bankroll))
            continue

        profit = stake * (odds - 1) if won else -stake
        bankroll = max(bankroll + profit, 0.0)
        tracker.record(action, won, bankroll)
        results.append(BetResult(won, odds, stake, profit, action, bankroll))

    return bankroll, results


def _compute_streak(results: list[BetResult]) -> int:
    if not results:
        return 0
    streak = 0
    active = [r for r in results if r.odds_used > 0]
    if not active:
        return 0
    last = active[-1].won
    for r in reversed(active):
        if r.won == last:
            streak += 1 if last else -1
        else:
            break
    return streak


def _session_stats(final_bk: float, initial_bk: float,
                    results: list[BetResult]) -> SessionStats:
    roi = (final_bk - initial_bk) / initial_bk
    active = [r for r in results if r.odds_used > 0]
    n_bets = len(active)
    n_wins = sum(1 for r in active if r.won)
    skip_rate = 1.0 - n_bets / max(len(results), 1)

    # Max drawdown sur la session
    peak = initial_bk
    max_dd = 0.0
    bk = initial_bk
    for r in results:
        bk += r.profit
        if bk > peak:
            peak = bk
        dd = (peak - bk) / max(peak, 1e-9)
        max_dd = max(max_dd, dd)

    # Contribution Sharpe : profit par pari normalisé
    if n_bets > 1:
        profits = [r.profit / initial_bk for r in active]
        sharpe = float(np.mean(profits)) / (float(np.std(profits)) + 1e-8)
    else:
        sharpe = 0.0

    return SessionStats(roi, sharpe, max_dd, n_bets, n_wins, skip_rate, final_bk)


def compute_fitness(
    network: BettingNetwork,
    feature_df: pd.DataFrame,
    config: dict | None = None,
    n_sessions: int = 20,
    session_indices: list[int] | None = None,
) -> tuple[float, dict]:
    """
    Retourne (fitness, logs_dict).

    Fitness = mean_roi × (1 + sharpe) × (1 - mean_drawdown)
    Basé sur : GeneTrader + "Beating the Bookmakers" (EUR Thesis)
    """
    if config is None:
        config = load_config()

    ev_cfg = config["evolution"]
    session_len = ev_cfg["session_length"]
    initial_bk = ev_cfg["initial_bankroll"]
    ruin_penalty = ev_cfg["ruin_penalty"]

    if len(feature_df) < session_len:
        return float(ruin_penalty), {}

    all_stats: list[SessionStats] = []
    all_actions_used: set[int] = set()

    # Tracker global partagé entre toutes les sessions de cette évaluation.
    # Le réseau voit les stats cumulées qui s'enrichissent session après session.
    tracker = GlobalTracker()
    tracker.peak_bk = initial_bk

    # 80% des données pour l'entraînement, 20% réservés pour le test
    train_end = int(len(feature_df) * 0.8)
    train_df = feature_df.iloc[:train_end]

    max_start = max(len(train_df) - session_len, 0)
    indices = session_indices if session_indices is not None else [
        int(np.random.randint(0, max_start + 1)) for _ in range(n_sessions)
    ]
    for start in indices:
        start = min(start, max_start)
        session = train_df.iloc[start: start + session_len].reset_index(drop=True)
        final_bk, results = simulate_session(network, session, initial_bk, tracker=tracker)
        all_stats.append(_session_stats(final_bk, initial_bk, results))
        for r in results:
            if r.odds_used > 0:
                all_actions_used.add(r.action)

    rois = [s.roi for s in all_stats]
    sharpes = [s.sharpe_contrib for s in all_stats]
    drawdowns = [s.max_drawdown for s in all_stats]
    skip_rates = [s.skip_rate for s in all_stats]
    n_bets_list = [s.n_bets for s in all_stats]

    mean_roi = float(np.mean(rois))
    mean_sharpe = float(np.mean(sharpes))
    mean_dd = float(np.mean(drawdowns))
    mean_skip = float(np.mean(skip_rates))
    mean_bets = float(np.mean(n_bets_list))
    std_roi = float(np.std(rois))

    # % de sessions rentables — métrique de stabilité principale
    win_sessions = sum(1 for r in rois if r > 0) / len(rois)

    # Sharpe cappé à 2.0
    sharpe_bonus = min(max(mean_sharpe, 0.0), 2.0)

    # Base : ROI × Sharpe × pénalité drawdown au carré
    fitness = mean_roi * (1.0 + sharpe_bonus) * max(1.0 - mean_dd, 0.01) ** 2

    # Multiplicateur de consistance linéaire avec plancher à 30%
    # Mapping : ≤30% → 0 | 50% → 0.29 | 70% → 0.57 | 90% → 0.86 | 100% → 1.0
    # Donne un gradient d'évolution clair sans bloquer les réseaux moyens
    consistency = max(win_sessions - 0.30, 0.0) / 0.70
    fitness *= consistency

    # Zone optimale : 2-7 paris sur 10 matchs
    if mean_bets < 2.0:
        fitness -= 0.5
    elif mean_bets > 8.5:
        fitness *= 0.60

    # Pénalité si skip rate > 85%
    if mean_skip > 0.85:
        fitness -= (mean_skip - 0.85) * 5.0

    # Pénalité variance réduite (0.05 — ne punit plus les paris à cotes élevées)
    fitness -= 0.05 * std_roi

    # Bonus diversité : récompense l'utilisation de 3+ types de paris différents
    # 1 type → ×0.80 | 2 types → ×0.90 | 3+ types → ×1.00
    n_active_types = len(all_actions_used)
    diversity_mult = min(0.70 + 0.10 * n_active_types, 1.0)
    fitness *= diversity_mult

    # Guard NaN/Inf — peut arriver sur sessions vides ou extreme
    if not np.isfinite(fitness):
        fitness = float(ruin_penalty)

    logs = {
        "mean_roi": round(mean_roi, 4),
        "mean_sharpe": round(mean_sharpe, 4),
        "sharpe_bonus_used": round(sharpe_bonus, 4),
        "mean_drawdown": round(mean_dd, 4),
        "std_roi": round(std_roi, 4),
        "mean_skip_rate": round(mean_skip, 4),
        "mean_bets_per_session": round(mean_bets, 2),
        "win_sessions": round(win_sessions, 4),
        "n_active_types": n_active_types,
        "diversity_mult": round(diversity_mult, 3),
        "fitness": round(fitness, 4),
    }
    return float(fitness), logs


def evaluate_on_test(
    network: BettingNetwork,
    feature_df: pd.DataFrame,
    config: dict | None = None,
    n_sessions: int = 10,
) -> dict:
    """
    Évalue le meilleur génome sur les 20% de données non vues.
    Utilise des mois calendaires consécutifs — conditions réelles de déploiement.
    Si les dates sont absentes, replie sur des fenêtres aléatoires.
    """
    if config is None:
        config = load_config()

    ev_cfg = config["evolution"]
    initial_bk = ev_cfg["initial_bankroll"]

    test_df = feature_df.iloc[int(len(feature_df) * 0.8):].reset_index(drop=True)

    if len(test_df) < 10:
        return {"error": "pas assez de données test"}

    # Découpe par mois calendaires si la colonne date est disponible
    monthly_sessions = _split_by_month(test_df)

    all_stats: list[SessionStats] = []

    tracker = GlobalTracker()
    tracker.peak_bk = initial_bk

    if len(monthly_sessions) >= 3:
        # Prend jusqu'à n_sessions mois (tous si possible)
        chosen = monthly_sessions if len(monthly_sessions) <= n_sessions else \
            [monthly_sessions[i] for i in
             np.linspace(0, len(monthly_sessions) - 1, n_sessions, dtype=int)]
        for month_df in chosen:
            if len(month_df) < 3:
                continue
            final_bk, results = simulate_session(network, month_df, initial_bk, tracker=tracker)
            all_stats.append(_session_stats(final_bk, initial_bk, results))
    else:
        # Fallback : fenêtres aléatoires de 30 matchs
        session_len = 30
        for _ in range(n_sessions):
            max_start = max(len(test_df) - session_len, 1)
            start = np.random.randint(0, max_start)
            session = test_df.iloc[start: start + session_len].reset_index(drop=True)
            final_bk, results = simulate_session(network, session, initial_bk, tracker=tracker)
            all_stats.append(_session_stats(final_bk, initial_bk, results))

    if not all_stats:
        return {"error": "aucune session valide"}

    rois = [s.roi for s in all_stats]
    return {
        "test_mean_roi": round(float(np.mean(rois)), 4),
        "test_std_roi": round(float(np.std(rois)), 4),
        "test_win_rate_sessions": round(sum(1 for r in rois if r > 0) / len(rois), 4),
        "test_mean_bets": round(float(np.mean([s.n_bets for s in all_stats])), 2),
        "test_mean_drawdown": round(float(np.mean([s.max_drawdown for s in all_stats])), 4),
        "test_n_months": len(all_stats),
    }


def _split_by_month(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Découpe un DataFrame en tranches mensuelles consécutives."""
    if "date" not in df.columns:
        return []
    try:
        dates = pd.to_datetime(df["date"], errors="coerce")
        keys = dates.dt.to_period("M")
        months = []
        for _, group in df.groupby(keys, sort=True):
            months.append(group.reset_index(drop=True))
        return months
    except Exception:
        return []


def _eval_one_process(args: tuple) -> tuple:
    """Évalue un réseau dans un processus séparé (vrais cœurs parallèles)."""
    net_bytes, df_bytes, config, session_indices = args
    net = pickle.loads(net_bytes)
    feature_df = pickle.loads(df_bytes)
    fitness, logs = compute_fitness(net, feature_df, config,
                                    session_indices=session_indices)
    net.fitness = fitness
    return pickle.dumps(net), logs


def evaluate_population(
    population: list[BettingNetwork],
    feature_df: pd.DataFrame,
    config: dict | None = None,
    n_sessions: int = 20,
) -> tuple[list[BettingNetwork], list[dict]]:
    """
    Évalue la population en parallèle sur tous les cœurs CPU disponibles.
    Tous les réseaux partagent les mêmes sessions → comparaison équitable.
    """
    if config is None:
        config = load_config()

    ev_cfg = config["evolution"]
    session_len = ev_cfg["session_length"]
    train_end = int(len(feature_df) * 0.8)
    train_df = feature_df.iloc[:train_end]

    # Sessions partagées par toute la génération (comparaison équitable)
    max_start = max(len(train_df) - session_len, 0)
    shared_indices = [
        int(np.random.randint(0, max_start + 1)) for _ in range(n_sessions)
    ]

    # Sérialise df une seule fois — partagé entre tous les workers
    df_bytes = pickle.dumps(feature_df)
    args = [(pickle.dumps(net), df_bytes, config, shared_indices)
            for net in population]

    n_workers = min(os.cpu_count() or 4, len(population))

    try:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            raw = list(executor.map(_eval_one_process, args))
        results = [(pickle.loads(nb), logs) for nb, logs in raw]
    except Exception:
        # Fallback séquentiel si ProcessPool échoue (ex: notebook interactif)
        results = []
        for net in population:
            fitness, logs = compute_fitness(net, feature_df, config,
                                            session_indices=shared_indices)
            net.fitness = fitness
            results.append((net, logs))

    results.sort(key=lambda x: x[0].fitness, reverse=True)
    sorted_pop = [r[0] for r in results]
    sorted_logs = [r[1] for r in results]
    return sorted_pop, sorted_logs
