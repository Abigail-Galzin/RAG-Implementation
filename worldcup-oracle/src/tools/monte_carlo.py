"""
Monte Carlo Simulation Engine for WorldCup Oracle.
Runs N=10,000 stochastic tournament simulations to generate
empirical probability distributions for advancement stages.
"""
import random
import json
from typing import Dict, List, Tuple
from collections import defaultdict

random.seed(None)  # True randomness per run

# 2026 World Cup Group Stage (simplified assignment)
GROUPS_2026 = {
    "A": ["USA", "Mexico", "Canada", "Poland"],
    "B": ["Brazil", "Switzerland", "Serbia", "Cameroon"],
    "C": ["Argentina", "Morocco", "Croatia", "Ecuador"],
    "D": ["France", "Australia", "Denmark", "Tunisia"],
    "E": ["Spain", "South Korea", "Japan", "Chile"],
    "F": ["Germany", "Portugal", "Ghana", "Iran"],
    "G": ["England", "Netherlands", "Senegal", "Uruguay"],
    "H": ["Belgium", "Colombia", "Italy", "Costa Rica"],
    "I": ["Turkey", "Peru", "Saudi Arabia", "Austria"],
    "J": ["Ukraine", "Nigeria", "South Africa", "Jamaica"],
    "K": ["Greece", "Ivory Coast", "Algeria", "Panama"],
    "L": ["Egypt", "Czechia", "Slovakia", "Trinidad and Tobago"],
}

class MonteCarloSimulator:
    """
    Stochastic tournament simulator using ELO-based win probabilities.
    Each simulation runs through groups, round of 32, 16, QF, SF, and Final.
    """
    def __init__(self, elo_ratings: Dict[str, float], n_simulations: int = 10_000):
        self.ratings = elo_ratings
        self.n = n_simulations
        self.groups = GROUPS_2026

    def _elo_prob(self, team_a: str, team_b: str) -> Tuple[float, float, float]:
        """Return (p_win_a, p_draw, p_win_b) from ELO delta."""
        r_a = self.ratings.get(team_a, 1500)
        r_b = self.ratings.get(team_b, 1500)
        exp_a = 1 / (1 + 10 ** ((r_b - r_a) / 400))
        p_draw = 0.26 * (1 - abs(exp_a - 0.5))
        p_win_a = exp_a * (1 - p_draw)
        p_win_b = (1 - exp_a) * (1 - p_draw)
        return p_win_a, p_draw, p_win_b

    def _simulate_match(self, team_a: str, team_b: str, allow_draw: bool = True) -> str:
        """Simulate a single match; in knockouts, draws go to penalties (coin flip)."""
        p_a, p_d, p_b = self._elo_prob(team_a, team_b)
        r = random.random()
        if r < p_a:
            return team_a
        elif r < p_a + p_d and allow_draw:
            return "draw"
        else:
            if not allow_draw and r < p_a + p_d:
                # Penalty shootout: roughly 50/50 with slight ELO bias
                return team_a if random.random() < 0.52 else team_b
            return team_b

    def _simulate_group(self, teams: List[str]) -> List[str]:
        """Round-robin group stage; top 2 advance."""
        points = defaultdict(int)
        gd = defaultdict(int)

        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                result = self._simulate_match(teams[i], teams[j], allow_draw=True)
                if result == teams[i]:
                    points[teams[i]] += 3
                    gd[teams[i]] += 1; gd[teams[j]] -= 1
                elif result == teams[j]:
                    points[teams[j]] += 3
                    gd[teams[j]] += 1; gd[teams[i]] -= 1
                else:
                    points[teams[i]] += 1
                    points[teams[j]] += 1

        ranked = sorted(teams, key=lambda t: (points[t], gd[t]), reverse=True)
        return ranked[:2]

    def _simulate_knockout(self, bracket: List[str]) -> str:
        """Simulate a single-elimination bracket; returns champion."""
        while len(bracket) > 1:
            next_round = []
            for i in range(0, len(bracket), 2):
                if i + 1 < len(bracket):
                    winner = self._simulate_match(bracket[i], bracket[i+1], allow_draw=False)
                    next_round.append(winner)
                else:
                    next_round.append(bracket[i])
            bracket = next_round
        return bracket[0]

    def run(self, focus_teams: List[str] = None) -> Dict:
        """
        Run N simulations and aggregate advancement probabilities.
        Returns probability of each team reaching: R32, R16, QF, SF, Final, Champion.
        """
        stages = ["round_of_32", "round_of_16", "quarterfinal", "semifinal", "final", "champion"]
        counts = defaultdict(lambda: defaultdict(int))

        for _ in range(self.n):
            # Group stage
            qualifiers = []
            for group_name, teams in self.groups.items():
                top2 = self._simulate_group(teams)
                qualifiers.extend(top2)

            # Pad to 32 if needed
            while len(qualifiers) < 32:
                qualifiers.append(random.choice(list(self.ratings.keys())))

            random.shuffle(qualifiers)

            # Track round of 32 entrants
            for t in qualifiers:
                counts[t]["round_of_32"] += 1

            # Knockout rounds
            bracket = qualifiers[:]
            round_names = ["round_of_16", "quarterfinal", "semifinal", "final"]
            for round_name in round_names:
                next_bracket = []
                for i in range(0, len(bracket), 2):
                    if i + 1 < len(bracket):
                        winner = self._simulate_match(bracket[i], bracket[i+1], allow_draw=False)
                        next_bracket.append(winner)
                bracket = next_bracket
                for t in bracket:
                    counts[t][round_name] += 1

            if bracket:
                counts[bracket[0]]["champion"] += 1

        # Convert to probabilities
        results = {}
        teams_to_report = focus_teams if focus_teams else list(self.ratings.keys())
        for team in teams_to_report:
            results[team] = {
                stage: round(counts[team][stage] / self.n, 4)
                for stage in stages
            }

        # Sort by champion probability
        results = dict(sorted(results.items(), key=lambda x: x[1].get("champion", 0), reverse=True))
        return results

    def predict_specific_match(self, team_a: str, team_b: str, n: int = 10_000) -> Dict:
        """Run N simulations for a specific match."""
        results = {"win_a": 0, "draw": 0, "win_b": 0}
        for _ in range(n):
            outcome = self._simulate_match(team_a, team_b, allow_draw=True)
            if outcome == team_a:
                results["win_a"] += 1
            elif outcome == "draw":
                results["draw"] += 1
            else:
                results["win_b"] += 1
        return {
            "team_a": team_a, "team_b": team_b,
            "p_win_a": round(results["win_a"] / n, 4),
            "p_draw": round(results["draw"] / n, 4),
            "p_win_b": round(results["win_b"] / n, 4),
            "simulations": n,
        }
