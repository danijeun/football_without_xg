# Football Without xG

**Predicting expected goals, player position and goal contributions in Europe's top five football leagues from the basic statistics that survived the loss of advanced data.**

DS675 Machine Learning, New Jersey Institute of Technology, Fall 2026

[![CI](https://github.com/danijeun/football_without_xg/actions/workflows/ci.yml/badge.svg)](https://github.com/danijeun/football_without_xg/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

[Overview](#overview) · [Results](#results) · [Quick start](#quick-start) · [Data](#data) · [Repository layout](#repository-layout) · [Methodology](#methodology) · [Team](#team)

## Overview

On January 20, 2026, Stats Perform ended Opta's data feed to FBref, and FBref removed every advanced statistic the same day. The public Kaggle dataset we study, *Football Players Stats (2025/2026)* by Hubert Sidorowicz, shrank from 267 columns to 102. Expected goals (xG), progressive passing, defensive actions and possession data were all gone halfway through the season.

Every public Kaggle model on this data was built before the cut, and most of them stop working without it. Our review of that prior work also found target leakage, a sign error in a feature filter and no held out evaluation. This project asks a simple question: **how much of what the advanced data told us can still be learned from the basic numbers that remain?**

We study three tasks.

| Task | Question | Type | Main metric |
|:-----|:---------|:-----|:------------|
| **A. xG recovery** | Can a model trained on 2024/25, when xG existed, estimate xG from shots, penalties, crosses, minutes and league? | Regression | R², MAE |
| **B. Position from play** | How close can basic stats get to advanced stats when predicting whether a player is a forward, midfielder or defender? | Multiclass classification | Macro F1 |
| **C. Goal contributions** | Can goals plus assists be predicted without any output column, treating the target as a count? | Count regression | MAE, Poisson deviance |

Three rules apply to every model in this repository.

1. **No leakage.** No feature is the target or is computed from it. A test enforces it.
2. **Season holdout.** Models train on 2024/25 and are tested on 2025/26, a season they never saw.
3. **Baselines first.** Every model is reported next to a naive baseline.

## Results

Current baselines. Training set: 1,827 outfield players from 2024/25 with at least 450 minutes. Test set: 1,407 players from 2025/26 version 25 for tasks A and B, and 1,860 players from the final version 36 for task C.

| Task | Model | Features | Result |
|:-----|:------|:---------|:-------|
| A. xG | Shots × league xG per shot | baseline | R² 0.701, MAE 0.613 |
| A. xG | Linear regression | basic, with goals | R² 0.881, MAE 0.432 |
| A. xG | Linear regression | basic, without goals | R² 0.857, MAE 0.469 |
| B. Position | Majority class | baseline | macro F1 0.196 |
| B. Position | Logistic regression | basic (102 column file) | macro F1 0.723 |
| B. Position | Gradient boosting | advanced (267 column file) | macro F1 0.911 |
| C. G+A | League rate × minutes | baseline | MAE 3.05, R² 0.134, deviance 3.44 |
| C. G+A | Linear regression | basic, no output columns | MAE 1.86, R² 0.667, deviance 3.52 |
| C. G+A | Gradient boosting, Poisson loss | basic, no output columns | **MAE 1.64, R² 0.728, deviance 1.25** |

Lower is better for MAE and deviance. These numbers include the `Fld` fix from Milestone 4 (see [`docs/decisions.md`](docs/decisions.md)); the submitted Milestone 2 report keeps its original numbers. The full table, with every model and metric, is [`results/metrics.csv`](results/metrics.csv), and `make reproduce` regenerates it.

### Milestone 4

Every model trains on past seasons and is scored once on a season it never saw: 2025/26 and the first 14 matchdays of 2026/27 (version 14). Hyperparameters come from 5 fold cross validation grouped by player; every number has a 95% bootstrap interval. `make m4` reruns everything.

**Final report:** [`reports/milestone4/Milestone4_Report.pdf`](reports/milestone4/Milestone4_Report.pdf) (8 pages, as submitted). **Video:** [Google Drive](https://drive.google.com/file/d/1p2cr9SjlRIXXm5ZMs9cODUCvHs62_mM4/view?usp=sharing). The `.docx` next to it is the generated draft (`make report_m4`), before the team added the contributions and the video link.

| Result | Ours | Reference |
|:-------|:-----|:----------|
| A. xG recovered from basic stats, 2025/26 | R² 0.867 (ridge) | shot count baseline 0.701 |
| B. Position from basic stats, 2025/26 / 2026/27 | macro F1 0.701 / 0.724 | all 267 columns 0.911 |
| C. Goals plus assists, 2026/27 | R² 0.579 (Poisson GLM), 0.570 (Poisson boosting) | baseline 0.022 |
| Top third classifier, `sistemas-notebook44` test rows | ROC AUC 0.822 | their best 0.596 |
| Goals, `ardabaranbaytar` 2026/27 test rows | R² 0.621, never saw 2026/27 | their best 0.657, trained in season (tie) |

Full tables: [`results/milestone4/metrics.csv`](results/milestone4/metrics.csv) and [`head_to_head.csv`](results/milestone4/head_to_head.csv).

## Quick start

Requirements: Python 3.11 or newer, `make`, and a free Kaggle account for the data download.

```bash
git clone https://github.com/danijeun/football_without_xg.git
cd football_without_xg
make setup        # creates .venv and installs the pinned requirements
make data         # downloads the exact Kaggle versions and verifies checksums
make reproduce    # reruns every baseline and writes results/metrics.csv
make test         # leakage, population and reproduction tests
```

**Kaggle credentials.** Generate an API token in your Kaggle account settings, then either export it as `KAGGLE_API_TOKEN` or save it in the file `~/.kaggle/access_token`. A legacy `~/.kaggle/kaggle.json` also works. No credential is ever stored in this repository.

All commands (`make help` prints them):

| Command | What it does |
|:--------|:-------------|
| `make setup` | Creates `.venv`, installs pinned requirements and the project package |
| `make data` | Downloads the three data files into `data/raw/` and checks their MD5 |
| `make reproduce` | Reruns every baseline and writes `results/metrics.csv` |
| `make prior_work` | Reruns our audit of the four reviewed Kaggle notebooks |
| `make test` | Runs the test suite |
| `make lint` | Checks code style with ruff |
| `make format` | Applies ruff fixes and formatting |
| `make report` | Builds the Milestone 2 PDF with pandoc and XeLaTeX |
| `make clean` | Removes caches and build leftovers |

## Data

| File | Source | Kaggle version | Rows | Columns | Role |
|:-----|:-------|---------------:|-----:|--------:|:-----|
| `s2425.csv` | Football Players Stats (2024/2025) | 43 | 2,854 | 267 | Training season |
| `v25.csv` | Football Players Stats (2025/2026) | 25, Jan 12 2026 | 2,433 | 267 | Test season, last version with xG |
| `v36.csv` | Football Players Stats (2025/2026) | 36, final | 2,839 | 102 | Test season, full year, basic stats only |

Each row is one player at one club, so a January transfer appears twice. Both datasets are published under the MIT license. The files are downloaded, never edited by hand, and not committed. [`data/README.md`](data/README.md) explains missing values, repeated columns and lists all 165 columns removed in January 2026.

## Repository layout

```text
football_without_xg/
├── football_without_xg/      Python package with all reusable project code
│   ├── config.py             paths, seed, the 450 minute threshold, data versions and checksums
│   ├── dataset.py            loading and the evaluation population
│   ├── features.py           column groups, per 90 conversion, leakage guard
│   ├── evaluate.py           metrics as rows of one results table
│   └── modeling/             xg.py (task A), position.py (task B), output.py (task C)
├── experiments/
│   ├── milestone2/           baselines.py, the source of the results table
│   └── prior_work/           reruns of the four reviewed Kaggle notebooks
├── scripts/download_data.py  versioned Kaggle download with checksum checks
├── data/                     raw and processed data (downloaded, not in git)
├── results/metrics.csv       every baseline number, committed
├── reports/                  Milestone 1 and 2 reports, LaTeX template
├── notebooks/                exploration only
├── tests/                    leakage, population and reproduction tests
├── docs/decisions.md         design decisions and why
├── Makefile
├── pyproject.toml
└── requirements.txt
```

Notebooks are for exploration. Any number reported in a milestone, in the final report or in this README comes from code in the package or in `experiments/`, so it can be rerun from the command line.

## Methodology

**Population.** Outfield players with at least 450 minutes. Below that, per 90 rates are too noisy to model. Goalkeepers are left out of tasks A to C because their statistics are a separate table.

**Features.** Counts become per 90 rates; rates and percentages are kept as they are. Feature sets for output targets pass through `assert_no_leakage`, which rejects goals, assists, penalties scored, on pitch goal columns and anything computed from them.

**Evaluation.** One fixed holdout: train on 2024/25, test on 2025/26. Model selection uses cross validation inside the training season only, so the test season is used once per final model.

**What we found in the prior work.** The Milestone 2 review reran four public notebooks with each author's own split and seed.

| Notebook | Task | Reported | Issue found |
|:---------|:-----|:---------|:------------|
| devraai | Goals from xG, linear regression | R² 0.766 | Breaks on the current file, xG no longer exists |
| patilaakash619 | Goals per 90, random forest | R² 0.978 | Target leakage. Without goal columns R² falls below zero |
| daniel9348597 | Output by position, log log OLS | R² up to 0.999 | `tvalues > abs(1.95)` drops every significant negative coefficient |
| meherajhossain95 | Similar players, PCA and cosine kNN | no metric | Deduplicating by name deletes January transfers |

The full review is in [`reports/milestone2/`](reports/milestone2/). Design choices are explained in [`docs/decisions.md`](docs/decisions.md).

## Roadmap

* [x] Milestone 1: dataset proposal
* [x] Milestone 2: review of existing work, reruns and first baselines
* [x] Task A: gradient boosting, shot and position interactions, quantile intervals for each xG estimate
* [x] Task B: engineered features from basic columns, stacked xG estimate from task A, confusion matrix analysis
* [x] Task C: negative binomial and Poisson models with a log minutes offset
* [x] Milestone 4 report (`reports/milestone4/`)
* [x] Video presentation

## Team

* Daniel Jeun
* Nidhi Sakpal
* Bhavyaa Saxena

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the branch, review and results workflow.

## License

Code is released under the [MIT License](LICENSE). The data belongs to its publishers and is not redistributed here.

## References

1. H. Sidorowicz, [Football Players Stats (2025/2026)](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026), Kaggle, versions 25 and 36.
2. H. Sidorowicz, [Football Players Stats (2024/2025)](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2024-2025), Kaggle, version 43.
3. The IX, [FBref's loss of advanced stats is a blow to women's soccer data accessibility](https://www.theixsports.com/the-ix-soccer/fbrefs-loss-advanced-stats-womens-soccer-data-accessibility/), Feb. 4, 2026.
4. Reviewed notebooks: [devraai](https://www.kaggle.com/code/devraai/football-players-stats-eda-goal-prediction-202526), [patilaakash619](https://www.kaggle.com/code/patilaakash619/football-players-goal-prediction-analysis), [daniel9348597](https://www.kaggle.com/code/daniel9348597/best-football-team-with-log-log-regression), [meherajhossain95](https://www.kaggle.com/code/meherajhossain95/football-player-similarity-search).

## Acknowledgments

Thanks to Hubert Sidorowicz for publishing and versioning the dataset, to FBref for the original tables, and to the DS675 course staff at NJIT.
