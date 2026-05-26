import json
import pandas as pd
from collections import defaultdict
from sklearn.preprocessing import RobustScaler, StandardScaler



# takes 13 imported json files, separates each by team by year
# creates dataframe with col = COLUMNS and rows = team by year 
def groupSets():
    COLUMNS = ["rank","team","conf","record","adjoe","oe Rank","adjde","de Rank","barthag","rank1","proj. W","Proj. L","Pro Con W","Pro Con L","Con Rec.","sos","ncsos","consos","Proj. SOS","Proj. Noncon SOS","Proj. Con SOS","elite SOS","elite noncon SOS","Opp OE","Opp DE","Opp Proj. OE","Opp Proj DE","Con Adj OE","Con Adj DE","Qual O","Qual D","Qual Barthag","Qual Games","FUN","ConPF","ConPA","ConPoss","ConOE","ConDE","ConSOSRemain","Conf Win%","WAB","WAB Rk","Fun Rk","adjt"]
    df = defaultdict(list)
    for year in [2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]:
        with open(f'import_data/torvik/{year}_team_results.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
            for team in data:
                team[1] = f"{team[1]}-{year}"
                for col, stat in zip(COLUMNS, team):
                    df[col].append(stat)

    pd.DataFrame(df).to_csv('proc_data/model2_data/torvik_full.csv', index=False)

def targEnc(train, test):
    conf_means = (
        train.groupby("conf")["rank"]
             .mean()
    )
    train = train.copy()
    train["conf_enc"] = train["conf"].map(conf_means)
    test = test.copy()
    test["conf_enc"] = test["conf"].map(conf_means)
    train = train.drop(columns=["conf"])
    test = test.drop(columns=["conf"])
    return train, test

def addWDiff(df):
    rec = (
        df['record']
        .astype(str)
        .str.replace(r'[^0-9\-]', '', regex=True)
        .str.strip()
    )
    wins_losses = rec.str.split('-', n=1, expand=True)
    wins = pd.to_numeric(wins_losses[0], errors='coerce').fillna(0).astype(int)
    losses = pd.to_numeric(wins_losses[1], errors='coerce').fillna(0).astype(int)
    df['WinDiff'] = wins - losses
    return df


def scale_by_skew(train, test, skip, skew_thresh=1.0):
    numeric_cols = train.select_dtypes(include="number").columns.tolist()
    cols_to_scale = [c for c in numeric_cols if c not in skip]
    skewness = train[cols_to_scale].skew()
    robust_cols   = skewness[skewness.abs() > skew_thresh].index.tolist()
    standard_cols = skewness[skewness.abs() <= skew_thresh].index.tolist()

    rob = RobustScaler()
    std = StandardScaler()

    train[robust_cols]   = rob.fit_transform(train[robust_cols])
    train[standard_cols] = std.fit_transform(train[standard_cols])
    test[robust_cols]    = rob.transform(test[robust_cols])
    test[standard_cols]  = std.transform(test[standard_cols])

    return train, test

if __name__ == "__main__":
    #groupSets()
    data = pd.read_csv('proc_data/model2_data/torvik_train.csv')
    test = pd.read_csv('proc_data/model2_data/torvik_test.csv')

    # target encode conferences with rank
    # data, test = targEnc(data, test)

    # # transform W-L to Win Differential
    # data = addWDiff(data)
    # test = addWDiff(test)

    # # remove useless columns
    # cols = ["team", "proj. W", "Proj. L", "Con Rec.", "rank1", "Conf Win%",
    #         "oe Rank", "de Rank", "WAB Rk", "Fun Rk", "FUN", "Proj. SOS", 
    #         "Proj. Con SOS", "Proj. Noncon SOS", "ConSOSRemain", "rank", "record"]
    # data.drop(columns=cols, inplace=True)
    # test.drop(columns=cols, inplace=True)

    # # scale certain columns
    # data, test = scale_by_skew(data, test, ['auto_bid', 'seed'])

    # data.to_csv('proc_data/model2_data/torvik_train1.csv', index=False)
    # test.to_csv('proc_data/model2_data/torvik_test1.csv', index=False)


    # theres like 4-5 teams mislabeled autobid, probably should fix at some point
    # auto_bid_counts = seeds.groupby('year')['auto_bid'].sum()
    # for year, count in auto_bid_counts.items():
    #     print(f"Year {year}: {count} auto-bids")



