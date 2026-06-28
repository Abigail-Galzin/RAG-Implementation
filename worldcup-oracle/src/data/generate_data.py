"""
Data generator: Creates synthetic-but-realistic historical match data
and team/player metadata for the WorldCup Oracle system.
"""
import json
import random
import csv
from datetime import datetime, timedelta

random.seed(42)

# 32 traditional + 16 new teams for 2026 (48 total)
TEAMS = [
    # Traditional powerhouses
    "Brazil", "Argentina", "Germany", "France", "Spain", "Italy",
    "England", "Portugal", "Netherlands", "Belgium",
    # Strong contenders
    "Uruguay", "Colombia", "Mexico", "USA", "Canada",
    "Croatia", "Denmark", "Switzerland", "Poland", "Senegal",
    "Morocco", "Japan", "South Korea", "Australia",
    # Qualified nations
    "Ecuador", "Chile", "Peru", "Venezuela", "Costa Rica",
    "Panama", "Jamaica", "Trinidad and Tobago",
    "Saudi Arabia", "Iran", "Qatar", "Iraq",
    "Nigeria", "Ghana", "Cameroon", "Ivory Coast",
    "Tunisia", "Algeria", "Egypt", "South Africa",
    "Serbia", "Austria", "Czechia", "Slovakia",
    "Turkey", "Ukraine", "Greece"
][:48]

# ELO base ratings (realistic approximations)
ELO_BASE = {
    "Brazil": 2080, "Argentina": 2140, "France": 2050, "Germany": 1990,
    "Spain": 1990, "England": 1960, "Portugal": 1950, "Netherlands": 1940,
    "Belgium": 1920, "Italy": 1910, "Croatia": 1870, "Uruguay": 1860,
    "Colombia": 1820, "Denmark": 1840, "Switzerland": 1830, "Senegal": 1810,
    "Morocco": 1800, "Japan": 1790, "USA": 1780, "Mexico": 1790,
    "South Korea": 1770, "Poland": 1770, "Canada": 1760, "Australia": 1750,
    "Ecuador": 1720, "Nigeria": 1730, "Chile": 1710, "Iran": 1700,
    "Serbia": 1720, "Turkey": 1700, "Austria": 1710, "Ukraine": 1690,
}

def get_elo(team):
    return ELO_BASE.get(team, 1650 + random.randint(-50, 50))

def simulate_match(home, away, date):
    """Simulate a realistic match result based on ELO difference."""
    elo_h = get_elo(home)
    elo_a = get_elo(away)
    diff = (elo_h - elo_a) / 400
    p_home_win = 1 / (1 + 10 ** (-diff))
    
    rand = random.random()
    if rand < p_home_win * 0.6:
        # Home win
        goals_h = random.choices([1,2,3,4], weights=[3,4,2,1])[0]
        goals_a = random.randint(0, goals_h - 1)
    elif rand < p_home_win * 0.6 + 0.28:
        # Draw
        goals = random.choices([0,1,2,3], weights=[2,4,3,1])[0]
        goals_h = goals_a = goals
    else:
        # Away win
        goals_a = random.choices([1,2,3,4], weights=[3,4,2,1])[0]
        goals_h = random.randint(0, goals_a - 1)
    
    return {
        "date": date.strftime("%Y-%m-%d"),
        "home_team": home,
        "away_team": away,
        "home_score": goals_h,
        "away_score": goals_a,
        "tournament": random.choice(["FIFA World Cup", "Friendly", "UEFA Nations League",
                                      "CONMEBOL WCQ", "AFC WCQ", "CAF WCQ", "CONCACAF WCQ"]),
        "neutral": random.choice([0, 0, 1]),
    }

def generate_matches(n=3000):
    matches = []
    start = datetime(2010, 1, 1)
    end = datetime(2025, 12, 1)
    
    for _ in range(n):
        home, away = random.sample(TEAMS, 2)
        days = (end - start).days
        date = start + timedelta(days=random.randint(0, days))
        matches.append(simulate_match(home, away, date))
    
    # Sort chronologically
    matches.sort(key=lambda x: x["date"])
    return matches

def generate_player_stats():
    players = {}
    key_players = {
        "Argentina": [("L. Messi", 37, 95), ("J. Álvarez", 24, 82), ("Lautaro Martínez", 27, 85)],
        "France": [("K. Mbappé", 26, 93), ("A. Griezmann", 33, 84), ("A. Tchouaméni", 25, 80)],
        "Brazil": [("Vinicius Jr.", 25, 91), ("Rodrygo", 24, 83), ("Lucas Paquetá", 27, 81)],
        "England": [("J. Bellingham", 22, 88), ("H. Kane", 32, 86), ("B. Saka", 24, 84)],
        "Portugal": [("B. Silva", 30, 87), ("R. Leão", 26, 83), ("Diogo Costa", 26, 80)],
        "Germany": [("J. Musiala", 22, 87), ("F. Wirtz", 22, 86), ("K. Havertz", 26, 81)],
        "Spain": [("L. Yamal", 18, 88), ("P. Pedri", 23, 86), ("M. Morata", 32, 80)],
        "Netherlands": [("V. Dijk", 34, 85), ("X. Simons", 22, 84), ("C. Gakpo", 25, 82)],
    }
    for team, player_list in key_players.items():
        players[team] = []
        for name, age, rating in player_list:
            players[team].append({
                "name": name,
                "age": age,
                "overall_rating": rating,
                "position": random.choice(["FW", "MF", "MF", "DF"]),
                "goals_2025": random.randint(5, 35),
                "assists_2025": random.randint(3, 20),
                "injury_status": random.choice(["fit", "fit", "fit", "doubtful", "out"]),
                "form_score": round(random.uniform(6.5, 9.5), 1)
            })
    return players

def generate_team_metadata():
    meta = {}
    for team in TEAMS:
        meta[team] = {
            "elo_rating": get_elo(team),
            "fifa_ranking": random.randint(1, 60),
            "confederation": get_confederation(team),
            "world_cup_titles": get_titles(team),
            "avg_age_squad": round(random.uniform(23, 30), 1),
            "coach": f"Coach of {team}",
            "home_stadium": f"National Stadium of {team}",
            "recent_form": random.choice(["WWWWW", "WWWDL", "WWDLL", "WDLWW", "DLWWW"]),
        }
    return meta

def get_confederation(team):
    uefa = ["Germany","France","Spain","Italy","England","Portugal","Netherlands",
            "Belgium","Croatia","Denmark","Switzerland","Poland","Serbia","Austria",
            "Czechia","Slovakia","Turkey","Ukraine","Greece"]
    conmebol = ["Brazil","Argentina","Uruguay","Colombia","Ecuador","Chile","Peru","Venezuela"]
    concacaf = ["USA","Mexico","Canada","Costa Rica","Panama","Jamaica","Trinidad and Tobago"]
    afc = ["Japan","South Korea","Australia","Saudi Arabia","Iran","Qatar","Iraq"]
    caf = ["Senegal","Morocco","Nigeria","Ghana","Cameroon","Ivory Coast","Tunisia","Algeria","Egypt","South Africa"]
    if team in uefa: return "UEFA"
    if team in conmebol: return "CONMEBOL"
    if team in concacaf: return "CONCACAF"
    if team in afc: return "AFC"
    if team in caf: return "CAF"
    return "OFC"

def get_titles(team):
    titles = {"Brazil": 5, "Germany": 4, "Italy": 4, "Argentina": 3,
              "France": 2, "Uruguay": 2, "England": 1, "Spain": 1}
    return titles.get(team, 0)

if __name__ == "__main__":
    import os
    out_dir = os.path.dirname(__file__)
    
    # Generate match history
    matches = generate_matches(3000)
    csv_path = os.path.join(out_dir, "match_history.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=matches[0].keys())
        writer.writeheader()
        writer.writerows(matches)
    print(f"✅ Generated {len(matches)} matches → {csv_path}")
    
    # Generate player stats
    players = generate_player_stats()
    players_path = os.path.join(out_dir, "player_stats.json")
    with open(players_path, "w") as f:
        json.dump(players, f, indent=2)
    print(f"✅ Generated player stats → {players_path}")
    
    # Generate team metadata
    meta = generate_team_metadata()
    meta_path = os.path.join(out_dir, "teams_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"✅ Generated team metadata → {meta_path}")
