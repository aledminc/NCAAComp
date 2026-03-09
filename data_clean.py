import pandas as pd
import re
from difflib import SequenceMatcher
from seaborn import heatmap
import matplotlib.pyplot as plt

# Merging Outside Datasets

STATS_FILE  = "import_data/24-25_Adv.csv"
#NET_FILE    = "original_data/NCAA_Seed_Training_Set.csv"
#OUTPUT_FILE = "proc_data/stats_train.csv"
NET_FILE    = "original_data/NCAA_Seed_Test_Set.csv"
OUTPUT_FILE = "proc_data/stats_test.csv"
SEASON      = "2024-25"

MANUAL_MAPPINGS = {
    # "State" vs "St."
    "Arizona State":        "Arizona St.",
    "Arkansas State":       "Arkansas St.",
    "Ball State":           "Ball St.",
    "Boise State":          "Boise St.",
    "Boston University": "Boston U.",
    "Colorado State":       "Colorado St.",
    "Fresno State":         "Fresno St.",
    "Georgia State":        "Georgia St.",
    "Georgia Southern":     "Ga. Southern",
    "Iowa State":           "Iowa St.",
    "Kansas State":         "Kansas St.",
    "Kennesaw State":       "Kennesaw St.",
    "Kent State":           "Kent St.",
    "Michigan State":       "Michigan St.",
    "Mississippi State":    "Mississippi St.",
    "Mississippi Valley State": "Mississippi Val.",
    "Montana State":        "Montana St.",
    "Murray State":         "Murray St.",
    "Norfolk State":        "Norfolk St.",
    "Northern Kentucky":    "Northern Ky.",
    "Eastern Washington":   "Eastern Wash.",
    "Eastern Illinois": "Eastern Ill.",
    "North Carolina State": "NC State",
    "North Carolina Central": "N.C. Central",
    "North Carolina A&T":   "N.C. A&T",
    "Ohio State":           "Ohio St.",
    "Oklahoma State":       "Oklahoma St.",
    "Oregon State":         "Oregon St.",
    "Penn State":           "Penn St.",
    "Portland State":       "Portland St.",
    "Sacramento State":     "Sacramento St.",
    "San Diego State":      "San Diego St.",
    "San Jose State":       "San Jose St.",
    "South Dakota State":   "South Dakota St.",
    "North Dakota State":   "North Dakota St.",
    "Utah State":           "Utah St.",
    "Washington State":     "Washington St.",
    "Weber State":          "Weber St.",
    "Wichita State":        "Wichita St.",
    "Wright State":         "Wright St.",
    "Youngstown State":     "Youngstown St.",
    "Appalachian State":    "App State",
    "Alcorn State":         "Alcorn St.",
    "Coppin State":         "Coppin St.",
    "Delaware State":       "Delaware St.",
    "Grambling State":      "Grambling St.",
    "Idaho State":          "Idaho St.",
    "Jackson State":        "Jackson St.",
    "McNeese State":        "McNeese",
    "Morgan State":         "Morgan St.",
    "Morehead State":       "Morehead St.",
    "Nicholls State":       "Nicholls",
    "Savannah State":       "Savannah St.",
    "Tarleton State":       "Tarleton St.",
    "Texas State":          "Texas St.",
    "Valdosta State":       "Valdosta St.",
    "Cleveland State":      "Cleveland St.",
    "Albany (NY)":          "UAlbany",
    "North Carolina":       "North Carolina",
    "UNC Greensboro":       "UNC Greensboro",
    "UNC Wilmington":       "UNCW",
    "Connecticut":          "UConn",
    "Louisiana-Lafayette":  "Louisiana",
    "Incarnate Word": "UIW",
    "Loyola (IL)":          "Loyola Chicago",
    "Loyola (MD)":          "Loyola Maryland",
    "Loyola (LA)":          "Loyola (LA)",
    "Saint Joseph's":       "Saint Joseph's",
    "Saint Mary's (CA)":    "Saint Mary's",
    "Saint Peter's":        "Saint Peter's",
    "Texas A&M-Corpus Christi": "Texas A&M-CC",
    "Texas-Rio Grande Valley":  "UTRGV",
    "Central Connecticut":  "Central Conn. St.",
    "Central Connecticut State": "Central Conn. St.",
    "Southeast Missouri State": "Southeast Mo. St.",
    "Southern Mississippi":  "Southern Miss.",
    "Southern Methodist":    "SMU",
    "South Florida":         "South Fla.",
    "Brigham Young":         "BYU",
    "St. Francis (NY)": "St. Francis Brooklyn",
    "Virginia Commonwealth": "VCU",
    "Pennsylvania":          "Penn",
    "Louisiana State":       "LSU",
    "Louisiana-Monroe":      "ULM",
    "Texas Christian":       "TCU",
    "Southern California":   "USC",
    "Massachusetts":         "UMass",
    "Massachusetts-Lowell":  "UMass Lowell",
    "Middle Tennessee":      "Middle Tenn.",
    "Middle Tennessee State": "Middle Tenn.",
    "Long Island University":"LIU",
    "Florida International": "FIU",
    "Florida Gulf Coast":    "FGCU",
    "Texas-Arlington":       "UT Arlington",
    "Texas-San Antonio":     "UTSA",
    "Texas-El Paso":         "UTEP",
    "Arkansas-Little Rock":  "Little Rock",
    "Southeastern Louisiana":   "Southeastern La.",
    "Stephen F. Austin":     "SFA",
    "Cal State Bakersfield": "CSU Bakersfield",
    "Cal State Fullerton":   "CSU Fullerton",
    "Cal State Northridge":  "CSUN",
    "Eastern Kentucky":      "Eastern Ky.",
    "Western Kentucky":      "Western Ky.",
    "Western Illinois": "Western Ill.",
    "College of Charleston": "Charleston",
    "Charleston Southern":   "Charleston So.",
    "Mississippi":           "Ole Miss",
    "East Tennessee State":  "ETSU",
    "Maryland-Eastern Shore": "UMES",
    "Maryland-Baltimore County": "UMBC",
    "Army":                  "Army West Point",
    "Illinois-Chicago":      "UIC",
    "Lamar":                 "Lamar University",
    "Northern Iowa":         "UNI",
    "Nevada-Las Vegas":      "UNLV",
    "Tennessee-Martin":      "UT Martin",
    "Central Arkansas":      "Central Ark.",
    "South Carolina Upstate":"USC Upstate",
    "North Alabama":         "North Ala.",
    "Alcorn State":          "Alcorn",
    "SIU Edwardsville":      "SIUE",
    "Loyola Marymount":      "LMU (CA)",
    "Northern Illinois": "NIU",
}

def normalize(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"\s*\(.*?\)\s*", " ", name)
    name = re.sub(r"[''`.,-]", "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name

def build_lookup(names):
    lookup = {}
    for n in names:
        lookup[normalize(n)] = n
    return lookup

def fuzzy_score(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()

def match_teams(stats_schools, net_teams, threshold=0.82):
    matched = {}
    used_net = set()
    net_lookup = build_lookup(net_teams)
    stats_lookup = build_lookup(stats_schools)

    for school in stats_schools:
        if school in MANUAL_MAPPINGS:
            mapped = MANUAL_MAPPINGS[school]
            if mapped in net_teams:
                matched[school] = mapped
                used_net.add(mapped)

    for school in stats_schools:
        if school in matched:
            continue
        norm_s = normalize(school)
        if norm_s in net_lookup:
            target = net_lookup[norm_s]
            if target not in used_net:
                matched[school] = target
                used_net.add(target)

    for school in stats_schools:
        if school in matched:
            continue
        variant = school.replace(" State", " St.")
        norm_v = normalize(variant)
        if norm_v in net_lookup:
            target = net_lookup[norm_v]
            if target not in used_net:
                matched[school] = target
                used_net.add(target)
                continue
        variant2 = school.replace(" St.", " State")
        norm_v2 = normalize(variant2)
        if norm_v2 in net_lookup:
            target = net_lookup[norm_v2]
            if target not in used_net:
                matched[school] = target
                used_net.add(target)

    remaining_stats = [s for s in stats_schools if s not in matched]
    remaining_net = [t for t in net_teams if t not in used_net]

    for school in remaining_stats:
        best_score = 0
        best_match = None
        for team in remaining_net:
            score = fuzzy_score(school, team)
            if score > best_score:
                best_score = score
                best_match = team
        if best_score >= threshold and best_match not in used_net:
            matched[school] = best_match
            used_net.add(best_match)

    unmatched_stats = [s for s in stats_schools if s not in matched]
    unmatched_net = [t for t in net_teams if t not in used_net]

    return matched, unmatched_stats, unmatched_net

def combine_sets():
    out_df = pd.read_csv(STATS_FILE)
    orig_df = pd.read_csv(NET_FILE)
    orig_df = orig_df[orig_df["Season"] == SEASON].copy()

    out_schools = out_df["School"].dropna().unique().tolist()
    orig_teams = orig_df["Team"].dropna().unique().tolist()
    matched, unmatched_out, unmatched_orig = match_teams(out_schools, orig_teams)
    
    print(f"Matched: {len(matched)}")
    print("Teams Not Found:")
    print(unmatched_orig + unmatched_out)

    out_df["_key"] = out_df["School"].map({s: m for s, m in matched.items()})
    out_cols = [c for c in out_df.columns if c not in ("School", "_key")]
    merged = orig_df.merge(out_df[["_key"] + out_cols], left_on="Team", right_on="_key", how="left")
    merged.drop(columns=["_key"], inplace=True)
    try:
        existing_df = pd.read_csv(OUTPUT_FILE)
        combined = pd.concat([existing_df, merged], ignore_index=True)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        combined = merged

    combined.to_csv(OUTPUT_FILE, index=False)

# Encode Conferences (Average SRS Score of each Conf team for that Season)

def encode_conferences():
    train_df = pd.read_csv('proc_data/stats_train.csv')
    test_df = pd.read_csv('proc_data/stats_test.csv')
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    seasons = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
    
    # (season, conference) -> avg_srs
    conf_encodings = {}
    for season in seasons:
        season_data = combined_df[combined_df['Season'] == season]
        conf_groups = season_data.groupby('Conference')['SRS'].mean()
        for conf, avg_srs in conf_groups.items():  
            conf_encodings[(season, conf)] = avg_srs

    def map_conference(row):
        key = (row['Season'], row['Conference'])
        return conf_encodings.get(key, row['Conference'])

    train_df['Conference'] = train_df.apply(map_conference, axis=1)
    test_df['Conference'] = test_df.apply(map_conference, axis=1)
    train_df.to_csv('proc_data/stats_train.csv', index=False)
    test_df.to_csv('proc_data/stats_test.csv', index=False)


# Change AL -> 1 and AQ -> 0

def encode_bid_type():
    train_df = pd.read_csv('proc_data/stats_train.csv')
    test_df = pd.read_csv('proc_data/stats_test.csv')
    bid_mapping = {'AL': 1, 'AQ': 0}
    train_df['Bid Type'] = train_df['Bid Type'].map(bid_mapping)
    test_df['Bid Type'] = test_df['Bid Type'].map(bid_mapping)
    train_df.to_csv('proc_data/stats_train.csv', index=False)
    test_df.to_csv('proc_data/stats_test.csv', index=False)


# Split all Quad-X WL to Win and Loss separately
# Convert WL, Conf.Record, Non-ConferenceRecord, RoadWL to %

def parse_record(record_str):

    if pd.isna(record_str):
        return None, None

    record_str = str(record_str).strip()

    month_map = {
        'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
        'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12,
        'January': 1, 'February': 2, 'March': 3, 'April': 4, 'May': 5, 'June': 6,
        'July': 7, 'August': 8, 'September': 9, 'October': 10, 'November': 11, 'December': 12
    }

    parts = record_str.split('-')
    if len(parts) != 2:
        return None, None

    first, second = parts
    if first in month_map:
        wins = month_map[first]
        losses = int(second) if second.isdigit() else 0
    elif second in month_map:
        wins = int(first) if first.isdigit() else 0
        losses = month_map[second]
    else:
        try:
            wins = int(first)
            losses = int(second)
        except ValueError:
            return None, None

    return wins, losses


def process_records():
    train_df = pd.read_csv('proc_data/stats_train.csv')
    test_df = pd.read_csv('proc_data/stats_test.csv')

    for df in [train_df, test_df]:
        quadrant_cols = ['Quadrant1', 'Quadrant2', 'Quadrant3', 'Quadrant4']
        for i, quad_col in enumerate(quadrant_cols, 1):
            if quad_col in df.columns:
                parsed = df[quad_col].apply(parse_record)
                df[f'Q{i}_W'] = parsed.apply(lambda x: x[0])
                df[f'Q{i}_L'] = parsed.apply(lambda x: x[1])
                df.drop(columns=[quad_col], inplace=True)

        pct_cols = ['WL', 'Conf.Record', 'Non-ConferenceRecord', 'RoadWL']
        for col in pct_cols:
            if col in df.columns:
                parsed = df[col].apply(parse_record)
                wins = parsed.apply(lambda x: x[0])
                losses = parsed.apply(lambda x: x[1])
                total_games = wins + losses
                df[col] = wins / total_games
                df[col] = df[col].fillna(0)

    train_df.to_csv('proc_data/stats_train.csv', index=False)
    test_df.to_csv('proc_data/stats_test.csv', index=False)

def colCorr():
    train_df = pd.read_csv('proc_data/stats_train.csv')
    heatmap(train_df.drop(columns=['RecordID','Season','Team']).corr())
    plt.show()


if __name__ == "__main__":
    #combine_sets()  
    #encode_conferences()  
    #encode_bid_type()
    #process_records()
    #colCorr()

    # quick null check
    data = pd.read_csv('proc_data/stats_train.csv')
    nulls = pd.DataFrame({
        "null_count": data.isnull().sum(),
        "null_%": (data.isnull().sum() / len(data) * 100).round(2)
    }).sort_values("null_%", ascending=False)
    print(nulls)