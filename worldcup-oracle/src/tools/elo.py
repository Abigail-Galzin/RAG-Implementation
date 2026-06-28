"""
ELO Rating Engine for WorldCup Oracle.
Computes dynamic ELO ratings from historical match data,
applying tournament-weight multipliers (k-factors).
"""
import pandas as pd
import math
from functools import lru_cache
from typing import Dict, Tuple

# K-factor (sensitivity) by tournament type
K_FACTORS = {
    "FIFA World Cup": 60,
    "UEFA Nations League": 40,
    "CONMEBOL WCQ": 40,
    "AFC WCQ": 40,
    "CAF WCQ": 40,
    "CONCACAF WCQ": 40,
    "Friendly": 20,
}
DEFAULT_ELO = 1500
HOME_ADVANTAGE = 100  # ELO points added for home side

class EloEngine:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path, parse_dates=["date"])
        self.ratings: Dict[str, float] = {}
        self._computed = False

    def _expected_score(self, rating_a: float, rating_b: float) -> float:
        """Compute expected win probability via logistic function."""
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

    def _k_factor(self, tournament: str) -> int:
        return K_FACTORS.get(tournament, 30)

    def compute_all(self) -> Dict[str, float]:
        """Replay entire match history to derive current ELO ratings."""
        for _, row in self.df.sort_values("date").iterrows():
            home, away = row["home_team"], row["away_team"]
            r_home = self.ratings.get(home, DEFAULT_ELO)
            r_away = self.ratings.get(away, DEFAULT_ELO)

            # Apply home advantage unless neutral venue
            if not row.get("neutral", 0):
                r_home_adj = r_home + HOME_ADVANTAGE
            else:
                r_home_adj = r_home

            exp_home = self._expected_score(r_home_adj, r_away)
            exp_away = 1 - exp_home

            # Actual scores: 1=win, 0.5=draw, 0=loss
            if row["home_score"] > row["away_score"]:
                act_home, act_away = 1.0, 0.0
            elif row["home_score"] == row["away_score"]:
                act_home, act_away = 0.5, 0.5
            else:
                act_home, act_away = 0.0, 1.0

            k = self._k_factor(row["tournament"])
            self.ratings[home] = r_home + k * (act_home - exp_home)
            self.ratings[away] = r_away + k * (act_away - exp_away)

        self._computed = True
        return self.ratings

    def get_rating(self, team: str) -> float:
        if not self._computed:
            self.compute_all()
        return self.ratings.get(team, DEFAULT_ELO)

    def predict_match(self, team_a: str, team_b: str, neutral: bool = True) -> Dict:
        """
        Predict match outcome probabilities between two teams.
        Returns dict with win/draw/loss probabilities and ELO ratings.
        """
        if not self._computed:
            self.compute_all()

        r_a = self.get_rating(team_a)
        r_b = self.get_rating(team_b)

        if not neutral:
            r_a_adj = r_a + HOME_ADVANTAGE
        else:
            r_a_adj = r_a

        exp_a = self._expected_score(r_a_adj, r_b)

        # Dixon-Coles adjustment for draw probability
        # Draw probability peaks when teams are evenly matched
        diff_abs = abs(r_a - r_b)
        draw_base = 0.28 * math.exp(-diff_abs / 800)
        p_win_a = exp_a * (1 - draw_base / 2)
        p_win_b = (1 - exp_a) * (1 - draw_base / 2)

        return {
            "team_a": team_a,
            "team_b": team_b,
            "elo_a": round(r_a, 1),
            "elo_b": round(r_b, 1),
            "p_win_a": round(p_win_a, 4),
            "p_draw": round(draw_base, 4),
            "p_win_b": round(p_win_b, 4),
            "elo_advantage": round(r_a - r_b, 1),
        }

    def top_teams(self, n: int = 20):
        if not self._computed:
            self.compute_all()
        sorted_teams = sorted(self.ratings.items(), key=lambda x: x[1], reverse=True)
        return sorted_teams[:n]
