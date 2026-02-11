### Initial Issues
-xander

1. Data Cleaning: For Q1-4, RoadWL etc, their data values got miscontrued. 

    **KEY:** May-00 -> 5-0, 1-Jul -> 1-7
2. Deciding encodings for categorical features
    - `Bid Type`
    - `Conference`
    - Possibly `Team Name`

3. Need encodings for records as well. Conversion to winning percentage is not good enough, because scale matters. A team who went 3-6 (33%) in Quad 1 is likely higher valued than a team that went 1-0 (100%), because having 3 wins against top teams matters more than 1.
    

### Potential Strategies
-xander

1. Rank all teams based on some sort of model/ensemble/formula based method, assign seeds as the list goes down. 
2. Group teams into potential seeds based on clustering method (4 teams per seed)
3. Make some sort of model that gives confidence values for each seed per team. For each seed, Top 4 teams with highest confidence values get chosen and removed from pool. 
