"""
Génome = réseau neuronal + stratégie de mise. Base de l'algo génétique.

Architecture output (basée recherche) :
  - Un seul softmax sur 7 actions (skip inclus) → évite le skip dominance
  - Sigmoid séparé pour la taille de mise
  - Biais d'initialisation : skip légèrement pénalisé pour forcer l'exploration
"""

import numpy as np
import pickle
from pathlib import Path
import yaml


def load_config() -> dict:
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


# Actions possibles (index 0 = skip)
ACTIONS = {
    0: "skip",
    1: "p1_wins_match",
    2: "p2_wins_match",
    3: "over_games",
    4: "under_games",
    5: "p1_wins_set1",
    6: "p2_wins_set1",
}
N_ACTIONS = len(ACTIONS)


class Layer:
    def __init__(self, in_size: int, out_size: int, activation: str = "relu"):
        # He initialization
        scale = np.sqrt(2.0 / in_size)
        self.W = np.random.randn(in_size, out_size) * scale
        self.b = np.zeros(out_size)
        self.activation = activation

    def forward(self, x: np.ndarray) -> np.ndarray:
        z = x @ self.W + self.b
        if self.activation == "relu":
            return np.maximum(0, z)
        if self.activation == "sigmoid":
            return 1 / (1 + np.exp(-np.clip(z, -20, 20)))
        if self.activation == "tanh":
            return np.tanh(z)
        if self.activation == "softmax":
            e = np.exp(z - z.max())
            return e / e.sum()
        return z

    def clone(self) -> "Layer":
        l = Layer.__new__(Layer)
        l.W = self.W.copy()
        l.b = self.b.copy()
        l.activation = self.activation
        return l

    def flat_params(self) -> np.ndarray:
        return np.concatenate([self.W.flatten(), self.b])

    def set_flat_params(self, params: np.ndarray):
        n_w = self.W.size
        self.W = params[:n_w].reshape(self.W.shape)
        self.b = params[n_w:n_w + self.b.size]


class BettingNetwork:
    """
    Input  : 51 features match (48 + 3 signal erreur bookmaker)
             + 19 features état global = 70 dims

    Les 19 features de contexte :
      [0-5]   état session (bankroll ratio, position, win rate, loss rate, streak, freq)
      [6-11]  win rate glissant par type de pari (fenêtre 50 paris)
      [12-17] count normalisé par type (0=aucun historique, 1=fenêtre pleine)
      [18]    drawdown courant vs peak bankroll

    Le réseau apprend à lire ces signaux pour décider QUAND et COMBIEN miser —
    c'est lui qui fait le bankroll management, pas des règles hardcodées.

    Output :
      - action_head  : softmax sur 7 actions (0=skip, 1-6=types de paris)
      - stake_head   : sigmoid → fraction de bankroll à miser
    """

    SESSION_FEATURES = 19
    MATCH_FEATURES = 51

    def __init__(self, config: dict | None = None):
        if config is None:
            config = load_config()

        net_cfg = config["network"]
        ev_cfg = config["evolution"]

        self.input_size = self.MATCH_FEATURES + self.SESSION_FEATURES
        self.hidden = net_cfg["hidden_layers"]
        self.min_stake = ev_cfg["min_stake_pct"]
        self.max_stake = ev_cfg["max_stake_pct"]

        sizes = [self.input_size] + self.hidden
        self.layers: list[Layer] = []
        for i in range(len(sizes) - 1):
            self.layers.append(Layer(sizes[i], sizes[i + 1], "relu"))

        last = self.hidden[-1]
        self.action_head = Layer(last, N_ACTIONS, "softmax")
        self.stake_head = Layer(last, 1, "sigmoid")

        # Biais skip à 0 : pas d'a priori, la fitness pénalise bets>9 et bets<2
        # Le réseau apprend naturellement le taux de sélectivité optimal
        self.action_head.b[0] = 0.0

        self.fitness: float = -999.0
        self.generation: int = 0

    def forward(self, match_features: np.ndarray,
                session_state: np.ndarray) -> dict:
        x = np.concatenate([match_features[:self.MATCH_FEATURES], session_state])

        for layer in self.layers:
            x = layer.forward(x)

        action_probs = self.action_head.forward(x)
        stake_raw = float(self.stake_head.forward(x)[0])

        action = int(np.argmax(action_probs))
        stake_pct = self.min_stake + stake_raw * (self.max_stake - self.min_stake)

        return {
            "action": action,
            "action_name": ACTIONS[action],
            "action_probs": action_probs,
            "stake_pct": stake_pct,
            "should_bet": action != 0,
            "skip_prob": float(action_probs[0]),
        }

    # ── Génétique ────────────────────────────────────────────────────────────

    def flat_params(self) -> np.ndarray:
        parts = [l.flat_params() for l in self.layers]
        parts.append(self.action_head.flat_params())
        parts.append(self.stake_head.flat_params())
        return np.concatenate(parts)

    def set_flat_params(self, params: np.ndarray):
        idx = 0
        for l in self.layers + [self.action_head, self.stake_head]:
            n = l.W.size + l.b.size
            l.set_flat_params(params[idx:idx + n])
            idx += n

    def clone(self) -> "BettingNetwork":
        child = BettingNetwork.__new__(BettingNetwork)
        child.input_size = self.input_size
        child.hidden = self.hidden[:]
        child.min_stake = self.min_stake
        child.max_stake = self.max_stake
        child.layers = [l.clone() for l in self.layers]
        child.action_head = self.action_head.clone()
        child.stake_head = self.stake_head.clone()
        child.fitness = self.fitness
        child.generation = self.generation
        return child

    def mutate(self, rate: float, strength: float) -> "BettingNetwork":
        child = self.clone()
        params = child.flat_params()
        mask = np.random.random(len(params)) < rate
        params[mask] += np.random.randn(mask.sum()) * strength
        child.set_flat_params(params)
        return child

    def crossover(self, other: "BettingNetwork") -> "BettingNetwork":
        child = self.clone()
        p1 = self.flat_params()
        p2 = other.flat_params()
        mask = np.random.random(len(p1)) < 0.5
        child.set_flat_params(np.where(mask, p1, p2))
        return child

    def n_params(self) -> int:
        return len(self.flat_params())

    # ── Persistance ──────────────────────────────────────────────────────────

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "BettingNetwork":
        with open(path, "rb") as f:
            return pickle.load(f)


def make_population(size: int, config: dict | None = None) -> list[BettingNetwork]:
    return [BettingNetwork(config) for _ in range(size)]


def tournament_select(population: list[BettingNetwork], k: int) -> BettingNetwork:
    contestants = np.random.choice(len(population), size=min(k, len(population)), replace=False)
    best_idx = max(contestants, key=lambda i: population[i].fitness)
    return population[best_idx].clone()
