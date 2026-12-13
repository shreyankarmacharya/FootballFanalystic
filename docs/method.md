# Method

**Question:** in Messi's La Liga starts, when he completed more dribbles than normal, did he also create more for his teammates?

## Matches

- 442 matches: every start of at least 60 minutes in the 15 seasons from 2006/07 to 2020/21. These are the seasons with at least 20 starts.
- The free data does not include every match. Only 2014/15 and 2015/16 have all 38.
- In one match (ID 70284) the data shows him leaving at 67 minutes and then lists him again later. He is counted up to 67 minutes ([the correction](https://github.com/shreyankarmacharya/FootballFanalystic/blob/main/manifests/exposure_overrides.csv)).

## What is measured in each match

- **Dribbling:** completed dribbles per 90 minutes.
- **Creation:** the expected goals (xG) of the shots that came from his passes, per 90 minutes. Penalties and chances from corner and free-kick moves are left out. Throw-in moves are kept.
- **Minutes** include stoppage time.
- **Opponent strength:** the opponent's points per game that season, leaving out its matches against Barcelona. Points are counted from match results, so points deductions are not applied.

## Comparison

1. Fit a straight-line model, weighted by minutes: creation = a level for each season + home advantage + opponent strength + dribbling.
2. Express the dribbling effect as the change for two extra completed dribbles per 90, as a percentage of his average creation.
3. Get a 95% range by redrawing the matches within each season 10,000 times (with a fixed random seed) and fitting the model again each time.

## Verdict

The 10% line was chosen as the smallest change that would matter.

| Verdict | Rule |
| --- | --- |
| It matters | The change is at least 10% and its range does not include zero |
| Too small to matter | The whole range lies between −10% and +10% |
| Can't tell | Anything else |

## Extra checks

The comparison is repeated without match 70284, leaving out one season at a time, without the home and opponent adjustments, and with corners and free kicks included. The results are in [the article's methods section](https://footballfanalystic.vercel.app/#methods).

## Splitting the change in two

Creation is also split into passes made after he had completed a dribble in the same spell on the ball ("dribble-led"), and all his other passes. The two parts add up to the main answer. The dribble-led part tends to rise partly by definition, so the other part tells more. Neither part gets its own verdict.

## Limits

- This shows what happened together, not that dribbling caused anything.
- A shot's xG does not show how much of the work the pass did.
- The rules above were fixed before the final analysis was run, but earlier, rougher versions of the comparison had already been run, so this was not a blind test.
