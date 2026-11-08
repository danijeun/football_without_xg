---
numbersections: true
---

\begin{center}
{\LARGE\bfseries\color{headblue} Milestone 2: Review of Existing Work}\\[6pt]
{\large Football Players Stats 2025/26, Top 5 European Leagues}\\[6pt]
{\small DS675 Machine Learning \quad October 18, 2026}
\end{center}

# The dataset

I am working with *Football Players Stats (2025/2026)*, published on Kaggle by Hubert Sidorowicz under the MIT license [1]. Each row is one player at one club, for every player who appeared in the Premier League, La Liga, Serie A, Bundesliga or Ligue 1 during the season. The author scraped FBref and refreshed the file about once a week, so there are 36 versions. The last one (June 1, 2026) covers the full season. It has 2,839 rows from 96 clubs and 115 nationalities. There is also a 2024/25 edition by the same author with the same layout [2], which matters for this review because most of the modeling work was done there.

My Milestone 1 description is now out of date. I described a file with more than 250 columns, including expected goals (xG), passing, defending and possession stats. That was true until version 25 (January 12, 2026). On January 20, Opta's owner Stats Perform cut FBref's data feed after a contract dispute, and FBref removed every advanced stat that same day [3]. From version 26 on, the full file has 102 columns instead of 267. All 165 removed columns were advanced metrics: xG, npxG, xAG, progressive passes and carries, shot and goal creating actions, tackles by zone, touches, and the advanced goalkeeper stats. Table 1 shows what is left.

| | Version 25 (Jan 2026) | Version 36 (final) |
|---|---|---|
| Rows (player and club stints) | 2,433 | 2,839 |
| Columns, full file | 267 | 102 |
| Columns after removing repeats | 149 | 62 |
| Types (int / float / text) | 121 / 101 / 45 | 40 / 45 / 17 |
| xG, passing, defense, possession | yes | no |
| Maximum minutes played | 1,890 (half season) | 3,420 (full season) |

: Two versions of the 2025/26 file. Many columns repeat because each FBref table brings its own copy of Rk, Nation, Pos, Squad, Age and Born, with suffixes such as `_stats_shooting`.

The columns still available cover identity (player, nation, position, club, league, age), playing time (matches, starts, minutes, substitute appearances), output (goals, assists, penalties, cards, and team goals while the player is on the pitch: `onG`, `onGA`, `+/-`), shooting (shots, shots on target, conversion rates) and a few counts such as tackles won, interceptions, crosses, fouls and offsides. Goalkeepers also have saves, goals against and clean sheets.

Before using the data I checked a few things myself.

* Missing values are mostly structural. The 25 goalkeeper columns are empty for the 2,645 outfield players, and rates such as `G/SoT` are empty when a player never took a shot. Only 2 ages and 3 nations are truly missing. Filling everything with the column mean, which some notebooks do, puts goalkeeper numbers on strikers.
* There is no unique key by name. 152 names appear twice, and 149 of them share the same birth year, so these are mostly January transfers with one row per club, not duplicates.
* Positions are often compound. 620 players are listed as `MF,FW`, `FW,MF`, `DF,MF` and similar. Taking the first role gives 1,254 MF, 849 DF, 542 FW and 194 GK.
* Output is skewed and full of zeros. Half of all players scored no goals, and G+A has a mean of 2.8 against a variance near 17. 840 players played under 450 minutes, which makes per 90 rates very noisy for them.

My two tasks from Milestone 1 still make sense, but they have to change. The first is regression of a player's goals plus assists (G+A) from how they play, without using any output column. The second is multiclass classification of position (FW, MF, DF) from on pitch numbers. Both are now harder because most "how they play" columns are gone, and that gap is the main idea behind my proposal in Section 4.

# Existing work on Kaggle

There are 15 public notebooks on the 2025/26 dataset [4]. Most are exploratory, such as top scorer charts or profiles of one position. Only one trains a model on this data (devraai), and a second notebook copies that model cell for cell. Four others list the dataset as an input but build their models from international match results and EA FC ratings. I mention those briefly in Section 3. To find real modeling work I also read the 24 notebooks on the 2024/25 edition [2], which has the same columns as version 25. I chose four notebooks to review, one per approach. Kaggle's API returns the code without saved outputs, so I reran each model with the author's own split and seed. Every number below is from my rerun, and the scripts are in the `experiments/` folder of this repository.

## devraai: predicting goals from expected goals [5]

Regression of total goals (`Gls`) for every player in the 2025/26 file.

The notebook loads both CSVs, prints missing value counts, drops exact duplicate rows, and draws a correlation heatmap of all numeric columns, a pair plot of age, matches, goals and xG, an age histogram and the ten most common nationalities. The plots are not discussed.

A linear regression on three features (Age, xG, npxG) with a 75/25 random split and seed 42. On version 25 I got a test R² of 0.766. The interesting part is the coefficients: xG gets +1.10, npxG gets −0.13 and age is close to zero. A negative weight on non penalty xG makes no football sense. It comes from collinearity, since xG and npxG correlate at 0.969 and the model splits their effect arbitrarily. Using xG alone gives the same R² (0.765), so the other two features add nothing.

It is a fair first model, and it shows that xG explains about three quarters of the variation in goals. It reports a single split with no baseline and does not explain why goals and xG differ. More important for my project, it no longer runs. On the current file it fails because xG and npxG do not exist.

## patilaakash619: goals per 90 with random forest [6]

Regression of goals per 90 minutes on the 2024/25 file.

Missing numbers are filled with the column mean and text with the mode. The author builds `goals_per_90 = Gls / 90s`, `shot_conversion = Gls / Sh × 100` and an assists rate, and draws box plots of each by position. To avoid dividing by zero, `90s` is replaced by 1 when it is 0, which quietly changes the value for 49 players.

Features are Age, MP, 90s, Gls, Ast, G+A, shot conversion and pass completion, standardized, with an 80/20 split. I reproduced the author's results: linear regression reaches R² 0.755 and random forest 0.978, with a 5 fold cross validation mean of 0.970.

The 0.978 comes from target leakage. The target is goals divided by 90s, and both goals and 90s are features, so the forest only has to learn a division. Shot conversion is also built from goals. These three features carry 98% of the forest's importance. When I removed Gls, G+A and shot conversion, the forest dropped to R² −0.05, worse than predicting the mean, and linear regression dropped to 0.241. Keeping only players with 450 minutes or more raised the forest to just 0.084. Without the goal columns, these features do not predict goals per 90.

## daniel9348597: log log regression by position [7]

One regression per position on the 2024/25 file: log goals for forwards, log goal creating actions for midfielders, log blocks for defenders and log saves for goalkeepers. The coefficients are then read as elasticities and used as weights in a player score to pick a "best team".

This notebook has the most careful preparation of the four. It removes repeated columns, splits the data by position, drops columns that are empty for that position and fills the rest with 0. It then removes predictors whose variance inflation factor (VIF) is above 2,000 and predictors whose summed correlation with the others is above 35. Count columns get a log(x + 1) transform, and difference columns such as `G-xG` and `+/-` are standardized instead.

Ordinary least squares in statsmodels with full inference tables. The author keeps coefficients whose t value passes 1.95, then refits. In my rerun the first stage models reach in sample R² of 0.948 (forwards, 1,003 rows, 76 predictors), 0.923 (midfielders), 0.987 (defenders) and 0.999 (goalkeepers, 212 rows and 108 predictors).

I found three problems. First, the filter is written `tvalues > abs(1.95)`. The absolute value is applied to the constant, not to the t values, so every significant negative coefficient is thrown away. That removed 6 significant predictors from each of the four models, between a fifth and two fifths of the ones that passed. Second, there is no test set, and an R² of 0.999 with 108 predictors on 212 goalkeepers is a sign of overfitting. Third, the forward model predicts goals from columns computed from goals, including `G+A-PK`, `G/Sh`, `G/SoT` and `G-xG`, which is the same leakage as above. Also, `str.contains` puts a `MF,FW` player in both the midfield and forward models. Even so, the idea of one model per position and the VIF screening were new to me and worth keeping.

## meherajhossain95: similar player search with PCA and kNN [8]

Unsupervised: given a player, return the three most similar players, separately for goalkeepers and outfield players. The output is a list of names, so there is no target to predict.

The author fixes wrong ages and nations for 10 players by hand, removes duplicate names, standardizes the features, fills gaps with the median, and keeps enough principal components to explain 95% of the variance (10 components for goalkeepers in my rerun). The search is an exact `NearestNeighbors` query with cosine distance, run once for goalkeepers and once for outfield players.

The pipeline is clean and the results look sensible, but there is no way to measure them because similarity has no label. One check would be whether a player's nearest neighbors share his position. The dedupe step `drop_duplicates(subset=["Player"])` removes 152 rows, and since 147 of them have the same name and birth year, it throws away one club stint of players who transferred midseason. Those rows are real and should be kept.

Table 2 sums up the four reviews. Three things are true of all of them. None compares against a simple baseline, none tests on a later season, and three of the four depend on advanced columns that the current file no longer has.

\needspace{10\baselineskip}

| Notebook | Data | Task and model | Result (rerun) | Main issue |
|----------------|-------|----------------------|-------------------|-------------|
| devraai [5] | v25 | Goals, linear regression | Test R² 0.766 | Fails on v36 |
| patilaakash619 [6] | 24/25 | Goals per 90, random forest | Test R² 0.978 | Target leakage |
| daniel9348597 [7] | 24/25 | Output by position, OLS | In sample R² 0.92 to 0.999 | t filter bug |
| meherajhossain95 [8] | 24/25 | Similar players, PCA + kNN | No metric | Drops transfers |

: Models reviewed. All results come from my reruns with the author's split and seed.

# Methods I had not seen in class

* **Variance inflation factor** (statsmodels) [7]. VIF measures how well each predictor is explained by the others, and the author used it to remove redundant columns before OLS. The hurdle of 2,000 is very loose compared with the usual 5 or 10.
* **Statistical inference with OLS** [7]. Using t values and p values to pick features, and log log models to read coefficients as percentage effects.
* **PCA followed by cosine nearest neighbor search** [8], used as a recommender instead of a classifier.
* **Elo ratings and class weights** [9, 10]. Two notebooks predict win, draw or loss for national teams. One builds Elo ratings, updated after every match, and feeds them to logistic regression, random forest and XGBoost. The other uses recent form and FIFA ranking in a Keras network with `compute_class_weight`, because draws are rare. Neither uses the player stats from this dataset.

# My proposed contributions

The data change opens a task nobody on Kaggle has tried, since every notebook predates it. All three proposals follow the same rules, which are taken from the problems above. No feature is the target or is computed from it. Players need at least 450 minutes, and counts are turned into per 90 rates. Models are trained on 2024/25 and tested on 2025/26, so the test set is a season the models never saw. Every model is compared with a naive baseline. I already ran first versions of each task (`experiments/milestone2/baselines.py`, 1,827 training and 1,407 test outfield players). Table 3 shows the results.

**A. Recovering xG from the stats that survived.** xG, the most used metric in football analysis, left this dataset halfway through the season. I want to train a model on 2024/25, where xG exists, that predicts xG from the columns that still exist: shots, shots on target, penalties attempted, crosses, fouls drawn, offsides, minutes and league. I will test it on the first half of 2025/26 (version 25), where true xG is still available. If it works, I can fill in xG for the full 2025/26 season and the new 2026/27 edition. The naive baseline multiplies a player's shots by his league's average xG per shot. A first linear model already beats it clearly. One risk is circularity, since goals are a strong input for xG but xG is meant to measure chance quality apart from finishing. That is why I report the model with and without goals. Next I will try gradient boosting, interaction terms between shots and position, and quantile regression to give each estimate an interval.

**B. Position classification with basic stats.** This is my Milestone 1 classification task, now with a measurable goal. On the 2025/26 test season, macro F1 is 0.906 with the 103 advanced features of version 25 and only 0.708 with the 30 basic features left in version 36. My contribution is to close as much of that 0.2 gap as possible with features I engineer from the basic columns: shot share against crosses and fouls, interceptions per tackle, offsides per 90 as a sign of a striker, and estimated xG from task A as a stacked feature. I will compare logistic regression, gradient boosting and a small neural network. The confusion matrix matters as much as the score, because midfielders who play like forwards are useful for scouting. Macro F1 is the metric because the three classes are not balanced (586 DF, 481 MF, 340 FW).

**C. Leak free G+A with count models.** This is my Milestone 1 regression task. Goals plus assists are counts, and the target is overdispersed: variance 20.7 against a mean of 4.2 for regular players. Linear regression ignores this and can predict negative values, so I will use count models instead. Poisson and negative binomial regression will use log minutes as the exposure offset, and gradient boosting will use a Poisson loss. All features exclude goals, assists, penalties scored and on pitch goal columns. Measures are mean absolute error, R² and mean Poisson deviance, against a baseline of the league average rate times minutes. In the first run, gradient boosting with a Poisson loss is best on every measure. The plain Poisson GLM has a low R², likely because extreme per 90 values from short spells distort it, which negative binomial and better scaling should fix.

\needspace{10\baselineskip}

| Task | Model | Features | Result |
|-----------|---------------------|-----------------|-----------------------|
| A. xG | Shots × league xG per shot | baseline | R² 0.701, MAE 0.613 |
| A. xG | Linear regression | basic, with goals | R² 0.881, MAE 0.432 |
| A. xG | Linear regression | basic, without goals | R² 0.857, MAE 0.468 |
| B. Position | Majority class | baseline | macro F1 0.196 |
| B. Position | Gradient boosting | advanced (v25) | macro F1 0.906 |
| B. Position | Logistic regression | basic (v36) | macro F1 0.709 |
| C. G+A | League rate × minutes | baseline | MAE 3.05, R² 0.134, dev. 3.44 |
| C. G+A | Linear regression | basic, no output | MAE 1.79, R² 0.680, dev. 4.64 |
| C. G+A | Poisson GLM | basic, no output | MAE 1.98, R² 0.344, dev. 1.51 |
| C. G+A | Gradient boosting, Poisson loss | basic, no output | MAE 1.63, R² 0.727, dev. 1.27 |

: First baselines for the proposals. Train on 2024/25, test on 2025/26 (version 25 for A and B, version 36 for C). Dev. is mean Poisson deviance. Lower is better for MAE and deviance.

All three tasks beat their baselines with room left to improve. The final project will be judged on how far each model improves on these numbers for the held out season.

# References

\begingroup\small\setstretch{1.0}\setlist{itemsep=2pt}

1. H. Sidorowicz, *Football Players Stats (2025/2026)*, Kaggle, versions 25 and 36. \href{https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026}{\nolinkurl{kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026}}
2. H. Sidorowicz, *Football Players Stats (2024/2025)*, Kaggle. \href{https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2024-2025}{\nolinkurl{kaggle.com/datasets/hubertsidorowicz/football-players-stats-2024-2025}}
3. The IX, "FBref's loss of advanced stats is a blow to women's soccer data accessibility," Feb. 4, 2026. \href{https://www.theixsports.com/the-ix-soccer/fbrefs-loss-advanced-stats-womens-soccer-data-accessibility/}{\nolinkurl{theixsports.com/the-ix-soccer/fbrefs-loss-advanced-stats-womens-soccer-data-accessibility}}
4. Kaggle, notebooks on the 2025/26 dataset, listed under the Code tab of [1].
5. devraai, *Football Players Stats EDA Goal Prediction 202526*. \href{https://www.kaggle.com/code/devraai/football-players-stats-eda-goal-prediction-202526}{\nolinkurl{kaggle.com/code/devraai/football-players-stats-eda-goal-prediction-202526}}
6. patilaakash619, *Football Players Goal Prediction Analysis*. \href{https://www.kaggle.com/code/patilaakash619/football-players-goal-prediction-analysis}{\nolinkurl{kaggle.com/code/patilaakash619/football-players-goal-prediction-analysis}}
7. daniel9348597, *Best football team with Log-Log regression*. \href{https://www.kaggle.com/code/daniel9348597/best-football-team-with-log-log-regression}{\nolinkurl{kaggle.com/code/daniel9348597/best-football-team-with-log-log-regression}}
8. meherajhossain95, *Football Player Similarity Search*. \href{https://www.kaggle.com/code/meherajhossain95/football-player-similarity-search}{\nolinkurl{kaggle.com/code/meherajhossain95/football-player-similarity-search}}
9. mdbayzidibrahim, *FIFA WC 2026 Predictions*. \href{https://www.kaggle.com/code/mdbayzidibrahim/fifa-wc-2026-predictions}{\nolinkurl{kaggle.com/code/mdbayzidibrahim/fifa-wc-2026-predictions}}
10. vthintrng, *TH DL* (Vietnamese title, "football score prediction"). \href{https://www.kaggle.com/code/vthintrng/th-dl-d-o-n-t-s-b-ng}{\nolinkurl{kaggle.com/code/vthintrng/th-dl-d-o-n-t-s-b-ng}}

\endgroup
