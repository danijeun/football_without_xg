# Design decisions

Short record of choices that shape every result, and why. Add a dated entry when a decision changes.

**Season holdout (2026, Milestone 2).** Models train on 2024/25 and are tested on 2025/26. A random split would let a player's own season leak between train and test, and it would not answer the real question, which is whether a model built before the data cut still works after it.

**450 minute threshold.** Below five full matches, per 90 rates swing wildly (one goal in 30 minutes is 3 goals per 90). The threshold removes 840 of 2,839 players in the final file and keeps every regular.

**Outfield only for tasks A to C.** Goalkeeper statistics are a separate table and are empty for everyone else.

**Per 90 rates for counts, raw values for rates.** Counts depend on minutes played; rates and percentages already do not.

**Macro F1 for position.** The classes are unbalanced (586 DF, 481 MF, 340 FW in the test season) and every position matters equally.

**Count models for goals plus assists.** The target is a non negative count with variance about five times its mean. Poisson loss, deviance and a minutes exposure term fit that shape; plain least squares does not.

**No goal columns in the xG "without goals" set.** The Milestone 2 version of this set still contained `PK` (penalties scored). It was removed when the leakage test was written. R² is unchanged at 0.857; linear regression MAE moved from 0.468 to 0.469. The submitted Milestone 2 report keeps its original numbers.

**Data downloaded, not committed.** The Kaggle files are MIT licensed, but the numbers come from FBref and Opta. Downloading exact versions with checksums keeps the repository small and avoids redistributing their data.

**Metrics, not model files.** Every model trains in seconds, so `results/metrics.csv` is committed and models are retrained on demand.

**`Fld` means one statistic everywhere (December 2026, Milestone 4).** In the 267 column files plain `Fld` is shot creating actions from fouls drawn (about 1 per season) and all fouls drawn are in `Fld_stats_misc` (about 14). The 102 column files keep only all fouls drawn, under the plain name. `dataset.harmonize()` now maps `Fld_stats_misc` to `Fld` on load (old column kept as `Fld_sca`), tested in `tests/test_schema.py`. `results/metrics.csv` was regenerated: position with basic columns and the GLM for task C changed most. The submitted Milestone 2 report keeps its original numbers.

**2026/27 version 14 as a second test season (December 2026).** The file updates weekly, so version 14 (November 30, 2026, 14 matchdays) is pinned with its MD5. Models tested on it are retrained on 2024/25 plus 2025/26.

**Recovered xG for task B has no position input (December 2026).** The task A model uses position (dummies and shot by position terms). Stacking its output into the position classifier leaked the target and inflated macro F1 to 0.84. Task B now uses a separate ridge model without position; `ablation_position.py` shows recovered xG then adds nothing.

**Head to head on the authors' rows.** The two newest Kaggle notebooks are vendored unchanged in `experiments/prior_work/vendor/` and rerun with only the input path changed, so our models are scored on their exact targets, thresholds and test rows. Their best model is picked on the test rows, which favors them.

**MLP without early stopping.** scikit-learn 1.8 fails inside `MLPClassifier` early stopping when class labels are strings, so the perceptron trains to `max_iter` and relies on the tuned L2 penalty.
