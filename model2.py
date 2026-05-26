import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV


# ── Load ──────────────────────────────────────────────────────────────────
data = pd.read_csv('proc_data/model2_data/torvik_train.csv')
test = pd.read_csv('proc_data/model2_data/torvik_test.csv')
submission = pd.read_csv('submission3.csv')

# ── Features / targets ───────────────────────────────────────────────────
tourney_mask_train = data['seed'] > 0
tourney_mask_test  = test['Bid Type'].notna()

FEATURES = [c for c in data.columns if c != 'seed']

X_train = data.loc[tourney_mask_train, FEATURES]
y_train = data.loc[tourney_mask_train, 'seed']
X_test  = test.drop(columns=['Bid Type'])

# ── Grid search ───────────────────────────────────────────────────────────
param_grid = {
    'n_estimators':     [200, 300, 500],
    'learning_rate':    [0.01, 0.05, 0.1],
    'max_depth':        [3, 4, 5],
    'subsample':        [0.7, 0.8, 1.0],
    'colsample_bytree': [0.7, 0.8, 1.0],
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    XGBRegressor(random_state=42, verbosity=0, eval_metric='mae'),
    param_grid,
    cv=kf,
    scoring='neg_mean_absolute_error',
    n_jobs=-1,
    verbose=1,
)
grid.fit(X_train, y_train)

print(f"\n=== Grid Search Results ===")
print(f"Best params : {grid.best_params_}")
print(f"Best CV MAE : {-grid.best_score_:.3f}")

# ── Train / validation loss curve ─────────────────────────────────────────
# Use first CV fold as a held-out validation set
tr_idx, val_idx = list(kf.split(X_train))[0]
X_tr,  X_val  = X_train.iloc[tr_idx],  X_train.iloc[val_idx]
y_tr,  y_val  = y_train.iloc[tr_idx],  y_train.iloc[val_idx]

reg_eval = XGBRegressor(**grid.best_params_, random_state=42, verbosity=0, eval_metric='mae')
reg_eval.fit(
    X_tr, y_tr,
    eval_set=[(X_tr, y_tr), (X_val, y_val)],
    verbose=False,
)

train_maes = reg_eval.evals_result()['validation_0']['mae']
val_maes   = reg_eval.evals_result()['validation_1']['mae']

print(f"\n=== Train vs Validation MAE ===")
print(f"{'Epoch':<8} {'Train MAE':<14} {'Val MAE'}")
for i in range(0, len(train_maes), 50):
    print(f"{i:<8} {train_maes[i]:<14.3f} {val_maes[i]:.3f}")
print(f"{len(train_maes)-1:<8} {train_maes[-1]:<14.3f} {val_maes[-1]:.3f}")

# ── Final model on full training set ─────────────────────────────────────
reg = XGBRegressor(**grid.best_params_, random_state=42, verbosity=0, eval_metric='mae')
reg.fit(X_train, y_train)

print(f"\n=== Final Model ===")
print(f"Train MAE : {mean_absolute_error(y_train, reg.predict(X_train)):.3f}")
cv_mae = -cross_val_score(reg, X_train, y_train, cv=kf, scoring='neg_mean_absolute_error')
print(f"CV MAE    : {cv_mae.mean():.3f} +/- {cv_mae.std():.3f}")

# ── Predict seeds ─────────────────────────────────────────────────────────
test_seeds = np.zeros(len(test), dtype=float)
raw_preds  = reg.predict(X_test[tourney_mask_test])
test_seeds[tourney_mask_test] = np.clip(np.round(raw_preds), 1, 68)

# ── Write submission ───────────────────────────────────────────────────────
submission['Overall Seed'] = test_seeds.astype(int)
submission.to_csv('submission3.csv', index=False)

print(f"\n=== Submission ===")
print(f"Tourney teams : {tourney_mask_test.sum()}")
print(f"Non-tourney   : {(~tourney_mask_test).sum()}")
print(f"Seed distribution:\n{pd.Series(test_seeds[tourney_mask_test].astype(int)).value_counts().sort_index().to_string()}")
print("\nsubmission2.csv updated.")