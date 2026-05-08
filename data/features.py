"""
Feature engineering — transforme chaque match en vecteur numérique (48 dims).
"""

import numpy as np
import pandas as pd
from pathlib import Path
import yaml


def load_config() -> dict:
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


SURFACES = ["Hard", "Clay", "Grass", "Carpet"]
ROUNDS = ["R128", "R64", "R32", "R16", "QF", "SF", "F", "RR"]


class EloTracker:
    def __init__(self, k: int = 32, default: float = 1500.0):
        self.k = k
        self.default = default
        self.ratings: dict[str, float] = {}

    def get(self, player: str) -> float:
        return self.ratings.get(player, self.default)

    def update(self, winner: str, loser: str):
        rw = self.get(winner)
        rl = self.get(loser)
        exp_w = 1 / (1 + 10 ** ((rl - rw) / 400))
        self.ratings[winner] = rw + self.k * (1 - exp_w)
        self.ratings[loser] = rl + self.k * (0 - (1 - exp_w))


class PlayerStats:
    def __init__(self):
        self.history: dict[str, list] = {}

    def add(self, player: str, date, won: bool, surface: str,
            sets_won: int, sets_lost: int, games_won: int, games_lost: int):
        if player not in self.history:
            self.history[player] = []
        self.history[player].append((date, won, surface, sets_won, sets_lost,
                                      games_won, games_lost))

    def _recent(self, player: str, n: int, surface: str | None = None) -> list:
        h = self.history.get(player, [])
        if surface:
            h = [x for x in h if x[2] == surface]
        return h[-n:]

    def win_rate(self, player: str, n: int, surface: str | None = None) -> float:
        recent = self._recent(player, n, surface)
        if not recent:
            return 0.5
        return sum(1 for x in recent if x[1]) / len(recent)

    def avg_sets_ratio(self, player: str, n: int) -> float:
        recent = self._recent(player, n)
        if not recent:
            return 0.5
        ratios = [x[3] / max(x[3] + x[4], 1) for x in recent]
        return float(np.mean(ratios))

    def avg_games_ratio(self, player: str, n: int) -> float:
        recent = self._recent(player, n)
        if not recent:
            return 0.5
        ratios = [x[5] / max(x[5] + x[6], 1) for x in recent]
        return float(np.mean(ratios))

    def matches_played(self, player: str) -> int:
        return len(self.history.get(player, []))


class H2HTracker:
    def __init__(self):
        self.records: dict[tuple, list[bool]] = {}

    def _key(self, p1: str, p2: str) -> tuple:
        return (min(p1, p2), max(p1, p2))

    def add(self, winner: str, loser: str):
        key = self._key(winner, loser)
        if key not in self.records:
            self.records[key] = []
        self.records[key].append(winner == key[0])

    def win_rate_for(self, player: str, opponent: str, n: int = 10) -> float:
        key = self._key(player, opponent)
        history = self.records.get(key, [])[-n:]
        if not history:
            return 0.5
        wins = sum(1 for w in history if (w and key[0] == player) or (not w and key[1] == player))
        return wins / len(history)

    def total_meetings(self, p1: str, p2: str) -> int:
        return len(self.records.get(self._key(p1, p2), []))


def _safe_rank(rank) -> float:
    try:
        r = float(rank)
        return r if r > 0 else 500.0
    except (TypeError, ValueError):
        return 500.0


def _parse_sets(row: pd.Series) -> tuple[int, int, int, int, int, int]:
    """Retourne (sets_w, sets_l, games_w, games_l, set1_w, set1_l)."""
    sw, sl, gw, gl = 0, 0, 0, 0
    s1w, s1l = 0, 0
    for i in range(1, 6):
        w = row.get(f"W{i}", np.nan)
        l = row.get(f"L{i}", np.nan)
        try:
            w, l = int(float(w)), int(float(l))
            if w > 0 or l > 0:
                gw += w
                gl += l
                if w > l:
                    sw += 1
                elif l > w:
                    sl += 1
                if i == 1:
                    s1w, s1l = w, l
        except (TypeError, ValueError):
            break
    return sw, sl, gw, gl, s1w, s1l


def _odds_to_prob(odd: float) -> float:
    if odd <= 1.0:
        return 0.5
    return 1.0 / odd


def build_feature_matrix(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """
    Parcourt les matchs chronologiquement.
    Pour chaque match, p1/p2 sont assignés ALÉATOIREMENT (winner ou loser).
    home_won = True si p1 est le vrai vainqueur.
    Les features sont construites du point de vue de p1.
    """
    if config is None:
        config = load_config()

    windows = config["features"]["form_windows"]
    elo_k = config["features"]["elo_k_factor"]
    min_matches = config["features"]["min_matches_history"]

    elo = EloTracker(k=elo_k)
    stats = PlayerStats()
    h2h = H2HTracker()

    records = []

    for _, row in df.iterrows():
        winner = str(row["Winner"])
        loser = str(row["Loser"])
        surface = str(row.get("Surface", "Hard"))
        surface_clean = surface if surface in SURFACES else "Hard"

        wr = _safe_rank(row.get("WRank"))
        lr = _safe_rank(row.get("LRank"))

        elo_w = elo.get(winner)
        elo_l = elo.get(loser)

        b365w_raw = float(row.get("B365W") or 0)
        b365l_raw = float(row.get("B365L") or 0)
        psw_raw = float(row.get("PSW") or 0)
        psl_raw = float(row.get("PSL") or 0)

        if (stats.matches_played(winner) < min_matches or
                stats.matches_played(loser) < min_matches):
            sw, sl, gw, gl, s1w, s1l = _parse_sets(row)
            stats.add(winner, row.get("Date"), True, surface_clean, sw, sl, gw, gl)
            stats.add(loser, row.get("Date"), False, surface_clean, sl, sw, gl, gw)
            h2h.add(winner, loser)
            elo.update(winner, loser)
            continue

        sw, sl, gw, gl, s1w, s1l = _parse_sets(row)

        # ── Assignation aléatoire p1/p2 ──────────────────────────────────────
        # C'est le fix principal : le réseau ne sait pas qui est le vainqueur
        p1_is_winner = np.random.random() < 0.5
        if p1_is_winner:
            p1, p2 = winner, loser
            rank_p1, rank_p2 = wr, lr
            elo_p1, elo_p2 = elo_w, elo_l
            odds_p1, odds_p2 = b365w_raw, b365l_raw
            ps_p1, ps_p2 = psw_raw, psl_raw
            gp1, gp2 = gw, gl
            sp1, sp2 = sw, sl
            s1p1, s1p2 = s1w, s1l
        else:
            p1, p2 = loser, winner
            rank_p1, rank_p2 = lr, wr
            elo_p1, elo_p2 = elo_l, elo_w
            odds_p1, odds_p2 = b365l_raw, b365w_raw
            ps_p1, ps_p2 = psl_raw, psw_raw
            gp1, gp2 = gl, gw
            sp1, sp2 = sl, sw
            s1p1, s1p2 = s1l, s1w

        # ── Features (48 dims, perspective p1) ───────────────────────────────
        feats = []

        # Ranking
        feats.append(np.log1p(rank_p1) / np.log1p(2000))
        feats.append(np.log1p(rank_p2) / np.log1p(2000))
        feats.append((rank_p2 - rank_p1) / 2000.0)   # positif = p1 mieux classé

        # Elo
        feats.append(elo_p1 / 2500.0)
        feats.append(elo_p2 / 2500.0)
        feats.append((elo_p1 - elo_p2) / 800.0)

        # Forme récente
        for w in windows:
            feats.append(stats.win_rate(p1, w))
            feats.append(stats.win_rate(p2, w))

        # Forme sur surface
        for w in [5, 10]:
            feats.append(stats.win_rate(p1, w, surface_clean))
            feats.append(stats.win_rate(p2, w, surface_clean))

        # Ratios sets/jeux
        feats.append(stats.avg_sets_ratio(p1, 10))
        feats.append(stats.avg_sets_ratio(p2, 10))
        feats.append(stats.avg_games_ratio(p1, 10))
        feats.append(stats.avg_games_ratio(p2, 10))

        # H2H
        feats.append(h2h.win_rate_for(p1, p2))
        feats.append(h2h.total_meetings(p1, p2) / 20.0)

        # Surface one-hot
        for s in SURFACES:
            feats.append(1.0 if surface_clean == s else 0.0)

        # Round
        round_str = str(row.get("Round", "R32"))
        round_val = ROUNDS.index(round_str) if round_str in ROUNDS else 3
        feats.append(round_val / len(ROUNDS))

        # Probabilités bookmaker
        feats.append(_odds_to_prob(odds_p1))
        feats.append(_odds_to_prob(odds_p2))
        feats.append(_odds_to_prob(ps_p1))
        feats.append(_odds_to_prob(ps_p2))

        # Expérience
        feats.append(min(stats.matches_played(p1), 500) / 500.0)
        feats.append(min(stats.matches_played(p2), 500) / 500.0)

        while len(feats) < 48:
            feats.append(0.0)
        feats = feats[:48]

        record = {
            "date": row.get("Date"),
            "tour": row.get("Tour", "ATP"),
            "surface": surface_clean,
            "home_won": bool(p1_is_winner),   # vérité terrain
            "odds_p1": odds_p1,
            "odds_p2": odds_p2,
            "games_p1": gp1,
            "games_p2": gp2,
            "sets_p1": sp1,
            "sets_p2": sp2,
            "set1_p1": s1p1,
            "set1_p2": s1p2,
            **{f"f{i:02d}": v for i, v in enumerate(feats)},
        }
        records.append(record)

        # Mise à jour des trackers APRÈS
        stats.add(winner, row.get("Date"), True, surface_clean, sw, sl, gw, gl)
        stats.add(loser, row.get("Date"), False, surface_clean, sl, sw, gl, gw)
        h2h.add(winner, loser)
        elo.update(winner, loser)

    return pd.DataFrame(records)


def get_feature_columns() -> list[str]:
    """Retourne les 48 features de base + 3 colonnes signal erreur bookmaker (= 51 total)."""
    base = [f"f{i:02d}" for i in range(48)]
    signal = ["err_signal", "err_edge", "err_conf"]
    return base + signal


def save_features(df: pd.DataFrame, config: dict | None = None):
    if config is None:
        config = load_config()
    path = Path(config["data"]["processed_dir"]) / "features.parquet"
    df.to_parquet(path, index=False)
    print(f"✓ {len(df)} matchs avec features → {path}")


def load_features(config: dict | None = None) -> pd.DataFrame:
    if config is None:
        config = load_config()
    processed_dir = Path(config["data"]["processed_dir"])
    # Priorite au dataset enrichi avec signal d'erreur bookmaker
    enriched = processed_dir / "features_with_signal.parquet"
    base     = processed_dir / "features.parquet"
    if enriched.exists():
        return pd.read_parquet(enriched)
    if base.exists():
        return pd.read_parquet(base)
    raise FileNotFoundError("Features non calculees. Lance build_feature_matrix() d'abord.")


if __name__ == "__main__":
    from data.collector import load_processed
    raw = load_processed()
    print(f"Calcul des features sur {len(raw)} matchs...")
    feat_df = build_feature_matrix(raw)
    save_features(feat_df)
    print(feat_df[get_feature_columns()].describe())
