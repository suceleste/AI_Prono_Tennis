"""
Gestionnaire de bankroll dynamique — couche séparée du prédicteur.

Le réseau décide QUEL pari placer.
Le BankrollManager décide COMBIEN miser, basé sur :
  1. L'edge observé par type de pari (Kelly fractionnel glissant)
  2. Le drawdown courant par rapport au peak bankroll
"""

from collections import deque


class BankrollManager:
    """
    Adapte les mises en temps réel selon l'historique glissant par type de pari
    et l'état du drawdown. Persist sur toute la durée du backtest.
    """

    def __init__(self, config: dict):
        bm = config.get("bankroll_manager", {})
        ev = config["evolution"]

        self.window: int = bm.get("window", 50)
        self.kelly_fraction: float = bm.get("kelly_fraction", 0.25)
        self.min_history: int = bm.get("min_history", 15)
        self.dd_soft: float = bm.get("dd_soft_threshold", 0.05)
        self.dd_hard: float = bm.get("dd_hard_threshold", 0.10)
        self.min_stake_pct: float = ev["min_stake_pct"]
        self.max_stake_pct: float = ev["max_stake_pct"]

        # Historique glissant : True/False (gagné/perdu) par type de pari
        self._history: dict[int, deque] = {a: deque(maxlen=self.window) for a in range(1, 7)}
        self._peak: float = 0.0
        self._bankroll: float = 0.0

    def reset(self, initial_bankroll: float) -> None:
        """Initialise le peak et la bankroll. L'historique par type est conservé."""
        self._peak = initial_bankroll
        self._bankroll = initial_bankroll

    def _kelly_signed(self, action: int, odds: float) -> float:
        """
        Kelly fractionnel basé sur le win rate observé sur la fenêtre glissante.
        Retourne :
          -999  si pas assez d'historique (signal : utiliser la mise réseau)
          valeur négative si edge négatif → skip recommandé
          0 → seuil de rentabilité exact
          valeur positive → edge positif, Kelly fractionnel
        """
        history = self._history[action]
        if len(history) < self.min_history:
            return -999.0
        p = sum(history) / len(history)
        b = odds - 1.0
        if b <= 0:
            return -1.0
        q = 1.0 - p
        kelly = (b * p - q) / b
        return kelly * self.kelly_fraction

    def _drawdown_mult(self) -> float:
        """Réduit les mises progressivement selon le drawdown vs peak."""
        if self._peak <= 0:
            return 1.0
        dd = (self._peak - self._bankroll) / self._peak
        if dd < self.dd_soft:
            return 1.0
        if dd < self.dd_hard:
            return 0.5
        return 0.25

    def should_skip(self, action: int, odds: float) -> bool:
        """
        True si le BM recommande de ne pas miser :
        - assez d'historique ET edge observé négatif ou nul.
        Si pas assez d'historique, laisse passer (le réseau décide).
        """
        kelly = self._kelly_signed(action, odds)
        if kelly == -999.0:
            return False  # pas assez de données, on ne bloque pas
        return kelly <= 0.0

    def get_stake_pct(self, action: int, odds: float, base_stake_pct: float) -> float:
        """
        Retourne le % de bankroll à miser, ajusté par l'edge observé et le drawdown.
        - Edge positif connu  : Kelly fractionnel × DD multiplier
        - Pas assez d'histo   : mise réseau × DD multiplier (fallback)
        Appeler should_skip() avant pour éviter les paris à edge négatif.
        """
        kelly = self._kelly_signed(action, odds)
        dd_mult = self._drawdown_mult()

        if kelly <= -999.0:
            pct = base_stake_pct * dd_mult
        else:
            pct = max(0.0, kelly) * dd_mult

        return max(self.min_stake_pct, min(pct, self.max_stake_pct))

    def record(self, action: int, won: bool, bankroll_after: float) -> None:
        """Enregistre le résultat d'un pari et met à jour bankroll/peak."""
        self._history[action].append(won)
        self._bankroll = bankroll_after
        if bankroll_after > self._peak:
            self._peak = bankroll_after

    def edge_summary(self) -> dict[int, dict]:
        """Résumé de l'edge estimé par type de pari (pour affichage backtest)."""
        summary = {}
        for action, history in self._history.items():
            n = len(history)
            if n == 0:
                continue
            wins = sum(history)
            wr = wins / n
            summary[action] = {
                "n": n,
                "win_rate": round(wr, 3),
                "edge_est": round(wr - (1 - wr), 3),
            }
        return summary
