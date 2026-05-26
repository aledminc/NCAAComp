import pandas as pd
import math

true = pd.read_csv("original_data/true_seeds.csv")
guess = pd.read_csv("submission3.csv")

# Use correct seeds to calculate RMSE for model predictions
# We're not submitting until we pass benchmark for added aura

def score():
    n = len(true['Overall Seed'].tolist())
    rmse = 0
    for tr, gs in zip(true['Overall Seed'].tolist(), guess['Overall Seed'].tolist()):
        rmse += ((gs - tr)**2)/n

    print(f"SCORE = {math.sqrt(rmse)}\nBest Score = 2.87045")

def debug(df, col):
    print(f"\n--- Distribution for {col} ---")
    print(df[col].describe())
    print()

    # Value counts (top 20 for readability)
    print("Value counts:")
    print(df[col].value_counts().head(20))
    print()

    # Zero vs non-zero
    zeros = (df[col] == 0).sum()
    nonzeros = (df[col] != 0).sum()

    print(f"Zeros: {zeros}")
    print(f"Non-zeros: {nonzeros}")

if __name__ == "__main__":
    score()