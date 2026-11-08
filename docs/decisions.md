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
