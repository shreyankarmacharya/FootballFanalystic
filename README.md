# Did Messi create more when he dribbled more?

A look at Lionel Messi's league matches for Barcelona: on days he got past more players with the ball, did he also set up better chances for his teammates?

**[Read the article](https://footballfanalystic.vercel.app/)**

## What was the answer?

**Not by much, if at all.** When Messi completed two extra dribbles per 90 minutes, the chances from his passes were estimated to be about **1.8% better**, measured against his average. The 95% interval runs from 4.5% worse to 8.3% better, so it could be a slight increase or a slight decrease.

<img src="docs/chart-phone.svg" alt="Scatter plot of 442 matches with an almost flat line. The estimate is +1.8%, with a 95% interval from -4.5% to +8.3%. The matches at Almería and Betis are labelled." width="390">

Keep in mind:

- This shows what happened together, not that dribbling caused anything.
- It covers 442 La Liga matches from 2006–07 to 2020–21 in which Messi started and played at least an hour. The free data does not include every match.
- A "chance" here is a pass that led to a shot, scored by how good the shot was. That score does not show how much of the work Messi's pass did. Corners, free kicks and penalties are left out.
- One check came out differently: without the 2009–10 season, the data cannot say either way.
- Earlier, rougher versions of this comparison had been run before the rules were fixed, so this was not a blind test.

## How does it work?

1. Take Barcelona's league matches from StatsBomb's free match data.
2. For each match, count Messi's successful dribbles and add up the "expected goals" of the shots from his passes. Expected goals is a score for how likely a shot was to go in.
3. Compare each match with what was normal for him that season, at home or away, against an opponent that strong.
4. See whether the two rose together, then reshuffle the matches 10,000 times to see how much luck could change the answer.

The exact rules are in [the method](docs/method.md). [Look up the 442 matches and all 15 season checks](https://footballfanalystic.vercel.app/chart-data/) or [download the chart data](docs/chart-data/matches.csv). The two numbers for each dot are the differences from what the model expected, per 90 minutes.

## What is in each folder?

| Folder | What it holds |
| --- | --- |
| `docs/` | The article, its chart, the numbers behind each dot and the method |
| `results/` | The numbers behind the answer, and a second calculation of them |
| `scripts/` | The code that goes from match data to the chart |
| `manifests/` | The list of source files and one hand correction to a match |
| `tests/` | Automatic checks on the data code |

## How do I run it?

This was run on a Mac with Python 3.13. The match data download is about 1.6 GB.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_statsbomb.py
.venv/bin/python scripts/verify_statsbomb.py
.venv/bin/python scripts/prepare_messi.py
.venv/bin/python scripts/measures/build_measures.py
```

The next step needs two sets of files that you download yourself, for each season from 2006–07 to 2020–21:

- [Football-Data's](https://www.football-data.co.uk/spainm.php) La Liga results, saved as `data/external/football-data/0607/SP1.csv` (then `0708`, and so on).
- The season's Wikipedia page from its [parse API](https://en.wikipedia.org/w/api.php?action=parse&page=2006%E2%80%9307_La_Liga&redirects=1&format=json), saved as `data/external/wikipedia/2006–07_La_Liga.json`.

```sh
.venv/bin/python scripts/opponent-strength/build_opponent_strength.py
.venv/bin/python scripts/analysis/build_sample.py
.venv/bin/python scripts/analysis/run_analysis.py
.venv/bin/python scripts/analysis/verify.py
.venv/bin/python scripts/make_chart.py
.venv/bin/python -m unittest discover -s tests
```

Downloaded and built data go in `data/`, and data checks in `reports/`. Both stay on your computer. Running these also rewrites `results/` and the charts, match tables and CSV in `docs/`.

## How do I check the website?

Vercel serves `docs/` directly. To preview it locally, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory docs` and open [the article](http://127.0.0.1:8000/) or [the chart data](http://127.0.0.1:8000/chart-data/). The Vercel redirects and headers are in `vercel.json`.

Run `python3 -m unittest discover -s tests -p test_site.py` to check the published files without downloading match data. The chart script replaces the marked sections in `docs/chart-data/index.html` and writes `matches.csv` using the same points as the charts. Edit the surrounding text in HTML and leave the generated rows to the script.

## Where does the data come from?

<a href="https://github.com/statsbomb/open-data"><img src="https://raw.githubusercontent.com/hudl/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png" alt="StatsBomb" width="240"></a>

- Match events: [StatsBomb Open Data](https://github.com/statsbomb/open-data).
- League results, used to judge how strong each opponent was: [Football-Data.co.uk](https://www.football-data.co.uk/).
- Final league tables, used to double-check those results: Wikipedia.
