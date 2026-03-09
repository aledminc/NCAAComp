## Current Progress:

Did some small data adds, not even anything advanced, used a simple GradBoostRegressor, truly as bare bones simple as it gets. 2.06774 RMSE on first try with simplest set up possible. This could be free.

The pipeline is use classifier to guess which teams make tourney, then predict on mad-tourney-teams what their overall seed might be. 

## Issues:

They pick a random subset of tourney teams for each season, so the model is forced to guess off raw stats what seed a team is. This is really hard because it somehow has to differentiate between an overall seed of 1 and 2, even though those are essentially the same thing (both 1 seeds in the tournament). Could add complete set of tourney teams (excluding those in test) so that the model can learn more of what makes each seed. 

Also, BartTorvik has great stats that would probably help. Should probably try revamping our dataset.

-xander