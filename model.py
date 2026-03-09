from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix
import pandas as pd
import numpy as np
import subprocess


def make_tourney(X, y):
    for col in X.select_dtypes(include='object').columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    
    clf = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
    
    scores = cross_val_score(clf, X, y, cv=5, scoring='f1')
    print(f"CV F1: {scores.mean():.3f} +/- {scores.std():.3f}")
    
    clf.fit(X, y)
    y_pred = clf.predict(X)
    return clf, y_pred


def predict_seeds(X_train, y_train, X_test):
    for col in X_train.select_dtypes(include='object').columns:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        X_test[col] = le.transform(X_test[col].astype(str))

    X_train = X_train.fillna(X_train.median())
    X_test = X_test.fillna(X_train.median())

    reg = GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42)
    reg.fit(X_train, y_train)

    preds = reg.predict(X_test)
    return np.clip(preds, 1, 68).round().astype(int)


def check(y, y_pred):
    cm = confusion_matrix(y, y_pred)
    print("Confusion Matrix:")
    print(f"True Negatives (correctly predicted non-tourney): {cm[0][0]}")
    print(f"False Positives (predicted tourney, actually not): {cm[0][1]}")
    print(f"True Positives (correctly predicted tourney): {cm[1][1]}")
    print(f"False Negatives (predicted non-tourney, actually tourney): {cm[1][0]}")


if __name__ == "__main__":
    train_df = pd.read_csv('proc_data/stats_train.csv')
    test_df  = pd.read_csv('proc_data/stats_test.csv')

    # Stage 1: tournament classifier
    test_df['made_tournament'] = test_df['Bid Type'].notna().astype(int)
    X_test = test_df.drop(columns=['Bid Type', 'made_tournament', 'Overall Seed'], errors='ignore')
    y_test = test_df['made_tournament']

    _, tourney_predictions = make_tourney(X_test.copy(), y_test)
    check(y_test, tourney_predictions)

    tourney_mask = tourney_predictions == 1

    # Stage 2: seed regressor — train only on tourney teams
    train_tourney = train_df[train_df['Bid Type'].notna()].copy()
    X_train = train_tourney.drop(columns=['Bid Type', 'Overall Seed', 'Conference'], errors='ignore')
    y_train = train_tourney['Overall Seed']
    X_test_seeds = X_test[tourney_mask].drop(columns=['Conference'], errors='ignore')

    seed_preds = predict_seeds(X_train.copy(), y_train, X_test_seeds.copy())

    # Build submission
    test_df['predicted_seed'] = 0
    test_df.loc[tourney_mask, 'predicted_seed'] = seed_preds

    submission = pd.read_csv('submission.csv')
    submission['Overall Seed'] = test_df['predicted_seed'].values
    submission.to_csv('submission.csv', index=False)

    print("Submission written.")
    subprocess.run(['python', 'calculator.py'])