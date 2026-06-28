"""
Recent Form Analyzer for WorldCup Oracle.
Calculates a weighted form score from the last N matches,
giving higher weight to more recent results and tournament importance.
"""
import pandas as pd
from typing import Dict, List

TOURNAMENT_WEIGHT = {
    "FIFA World Cup": 3.0,
    "CONMEBOL WCQ": 2.5, "UEFA Nations League": 2.5,
    "AFC WCQ": 2.5, "CAF WCQ": 2.5, "CONCACAF WCQ": 2.5,
    "Friendly": 1.0,
}

class FormAnalyzer:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path, parse_dates=["date"])

    def get_recent_matches(self, team: str, n: int = 10) -> pd.DataFrame:
        """Retrieve the N most recent matches for a team."""
        mask = (self.df["home_team"] == team) | (self.df["away_team"] == team)
        return self.df[mask].sort_values("date", ascending=False).head(n)

    def compute_form_score(self, team: str, n: int = 10) -> Dict:
        """
        Compute a weighted form score (0-100) incorporating:
        - Result (W=3, D=1, L=0 points)
        - Tournament importance multiplier
        - Recency decay (more recent = higher weight)
        - Goal difference bonus
        """
        matches = self.get_recent_matches(team, n)
        if matches.empty:
            return {"form_score": 50.0, "form_string": "N/A", "matches_analyzed": 0}

        total_weight = 0.0
        weighted_points = 0.0
        form_chars = []

        for i, (_, row) in enumerate(matches.iterrows()):
            recency_weight = 1.0 / (i + 1)  # Exponential decay
            tournament_w = TOURNAMENT_WEIGHT.get(row["tournament"], 1.5)
            weight = recency_weight * tournament_w

            is_home = row["home_team"] == team
            goals_for = row["home_score"] if is_home else row["away_score"]
            goals_against = row["away_score"] if is_home else row["home_score"]
            gd = goals_for - goals_against

            if gd > 0:
                result_pts = 3 + min(gd * 0.2, 1.0)  # Bonus for big wins
                form_chars.append("W")
            elif gd == 0:
                result_pts = 1.0
                form_chars.append("D")
            else:
                result_pts = max(0, 0.5 + gd * 0.1)  # Partial credit for narrow losses
                form_chars.append("L")

            weighted_points += result_pts * weight
            total_weight += 3.0 * weight  # Max possible points

        form_score = (weighted_points / total_weight) * 100 if total_weight > 0 else 50.0

        return {
            "team": team,
            "form_score": round(form_score, 2),
            "form_string": "".join(form_chars),
            "matches_analyzed": len(matches),
            "wins": form_chars.count("W"),
            "draws": form_chars.count("D"),
            "losses": form_chars.count("L"),
        }

    def compare_form(self, team_a: str, team_b: str) -> Dict:
        form_a = self.compute_form_score(team_a)
        form_b = self.compute_form_score(team_b)
        return {
            "team_a": form_a,
            "team_b": form_b,
            "form_advantage": team_a if form_a["form_score"] > form_b["form_score"] else team_b,
            "form_gap": round(abs(form_a["form_score"] - form_b["form_score"]), 2),
        }
