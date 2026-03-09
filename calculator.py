import pandas as pd
import math

true = pd.read_csv("original_data/true_seeds.csv")
guess = pd.read_csv("submission.csv")

# Use correct seeds to calculate RMSE for model predictions
# We're not submitting until we pass benchmark for added aura

def score():
    n = len(true['Overall Seed'].tolist())
    rmse = 0
    for tr, gs in zip(true['Overall Seed'].tolist(), guess['Overall Seed'].tolist()):
        rmse += ((gs - tr)**2)/n

    print(f"SCORE = {math.sqrt(rmse)}\nBenchmark = 4.73568")

if __name__ == "__main__":
    score()