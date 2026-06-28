"""
Head-to-Head (H2H) Historical Analyzer for WorldCup Oracle.
Retrieves and summarizes all prior encounters between two teams,
weighted by recency and tournament significance.
"""
import pandas as pd
from typing import Dict, List

class H2HAnalyzer:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path, parse_dates=["date"])

    def get_h2h_matches(self, team_a: str, team_b: str) -> pd.DataFrame:
        """Retrieve all historical encounters between two teams."""
        mask = (
            ((self.df["home_team"] == team_a) & (self.df["away_team"] == team_b)) |
            ((self.df["home_team"] == team_b) & (self.df["away_team"] == team_a))
        )
        return self.df[mask].sort_values("date", ascending=False)

    def analyze(self, team_a: str, team_b: str, last_n: int = 10) -> Dict:
        """
        Compute comprehensive H2H statistics including:
        - Win/draw/loss record
        - Goals scored/conceded
        - Recent trend (last N matches)
        - Psychological advantage indicator
        """
        matches = self.get_h2h_matches(team_a, team_b).head(last_n)

        if matches.empty:
            return {
                "team_a": team_a, "team_b": team_b,
                "total_matches": 0,
                "note": "No historical H2H data available for this fixture.",
            }

        wins_a = draws = wins_b = 0
        goals_a = goals_b = 0
        results_list: List[Dict] = []

        for _, row in matches.iterrows():
            if row["home_team"] == team_a:
                ga, gb = row["home_score"], row["away_score"]
            else:
                ga, gb = row["away_score"], row["home_score"]

            goals_a += ga
            goals_b += gb

            if ga > gb:
                wins_a += 1
                result = f"{team_a} {ga}-{gb} {team_b}"
            elif ga == gb:
                draws += 1
                result = f"{team_a} {ga}-{gb} {team_b} (Draw)"
            else:
                wins_b += 1
                result = f"{team_b} {gb}-{ga} {team_a}"

            results_list.append({
                "date": str(row["date"].date()),
                "result": result,
                "tournament": row["tournament"],
            })

        total = len(matches)
        dominance_score = (wins_a - wins_b) / total  # [-1, 1] range

        return {
            "team_a": team_a,
            "team_b": team_b,
            "total_matches": total,
            "wins_a": wins_a,
            "draws": draws,
            "wins_b": wins_b,
            "goals_a": goals_a,
            "goals_b": goals_b,
            "avg_goals_a": round(goals_a / total, 2),
            "avg_goals_b": round(goals_b / total, 2),
            "dominance_score": round(dominance_score, 3),
            "dominant_team": team_a if dominance_score > 0.1 else (
                team_b if dominance_score < -0.1 else "Balanced"
            ),
            "recent_results": results_list[:5],
        }
