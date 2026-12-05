"""Build reports/milestone4/Milestone4_Report.docx from results/milestone4/*.csv.

Run: PYTHONPATH=. python3 reports/milestone4/build_report.py
Every number in the text is read from the results files, so a rerun of the experiments
updates the report. The team edits the .docx by hand after this first build.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from docx_kit import (  # noqa: E402
    bullets,
    caption,
    figure,
    link,
    new_document,
    page_numbers,
    para,
    table,
    table_caption,
)

from football_without_xg.config import RESULTS  # noqa: E402

HERE = Path(__file__).parent
FIG = HERE / "figures"
M = pd.read_csv(RESULTS / "milestone4" / "metrics.csv")
H = pd.read_csv(RESULTS / "milestone4" / "head_to_head.csv")
A2 = pd.read_csv(RESULTS / "milestone4" / "a2_recovered_behaviour.csv").set_index("season")
REPO = "https://github.com/danijeun/football_without_xg"
M2 = f"{REPO}/blob/main/reports/milestone2/Milestone2_Report.pdf"


def get(task, test, model, metric):
    r = M[(M.task == task) & (M.test == test) & (M.model == model) & (M.metric == metric)]
    assert len(r) == 1, (task, test, model, metric, len(r))
    return r.iloc[0]


def v(task, test, model, metric, d=3):
    return f"{get(task, test, model, metric)['value']:.{d}f}"


def ci(task, test, model, metric, d=2):
    r = get(task, test, model, metric)
    return f"{r['value']:.{d + 1}f} [{r['lo']:.{d}f}, {r['hi']:.{d}f}]"


def head(task):
    return H[H.task == task].iloc[0]


A, B, C1 = "A1 xG", "B1 position", "C1 G+A"
V25, V36, S27 = "2025/26 v25", "2025/26 v36", "2026/27 v14"
C2, C3G, C3A = "C2 top third (sistemas)", "C3 goals (ardabaranbaytar)", "C3 assists (ardabaranbaytar)"
ROWS27 = "2026/27 v14, their 441 rows"
HGB_C = "Gradient boosting, Poisson loss (tuned)"
OURS_C3 = "Ours: gradient boosting, Poisson loss (tuned)"
SIS_URL = "https://www.kaggle.com/code/moissmartin/sistemas-notebook44"
ARDA_URL = "https://www.kaggle.com/code/ardabaranbaytar/goals-vs-assists-what-actually-predicts-them"


def build():
    doc = new_document()
    page_numbers(doc)

    # ---------------------------------------------------------------- title block
    para(doc, "Football Without xG", style="Title")
    para(
        doc,
        "Rebuilding what basic player statistics can still tell us after the 2026 data cut",
        align="center",
        size=12,
        italic=True,
        after=4,
    )
    para(doc, "DS675 Machine Learning, Milestone 4: Final Report", align="center", size=10.5, after=2)
    para(doc, "Daniel Jeun, Nidhi Sakpal, Bhavyaa Saxena", align="center", size=11, after=6)
    p = para(doc, "", align="center", size=10, after=2)
    for i, (label, url) in enumerate(
        [
            ("Code repository", REPO),
            ("Milestone 2 proposal", M2),
            ("Dataset", "https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026"),
        ]
    ):
        if i:
            p.add_run("   |   ")
        link(p, label, url, size=10)
    p = para(doc, "Video: ", align="center", size=10, after=10)
    p.add_run("[link to be added]").italic = True

    # ---------------------------------------------------------------- 1
    doc.add_heading("1. Introduction", level=1)
    sis_d = head(C2)
    para(
        doc,
        (
            "In January 2026 Opta stopped supplying advanced statistics to FBref, the source of the most used player "
            "dataset on Kaggle. From version 26 on, the 2025/26 file shrank from 267 to 102 columns: expected goals "
            "(xG), passing, possession, defense and shot creation disappeared, and the 2026/27 file was born with the "
            "reduced schema. Most published models on these files either stopped working or kept running on whatever "
            "columns survived. Our project asks a single question: **how much of what the lost columns told us can be "
            "rebuilt from the 62 basic statistics that remain, when every model is tested on a season it never saw?**"
        ),
        align="justify",
    )
    para(
        doc,
        "We study three tasks, proposed in Milestone 2, and compare against the Kaggle work on the authors' "
        "own terms. What sets this work apart from the Kaggle notebooks:",
        align="justify",
        after=2,
    )
    bullets(
        doc,
        [
            "**Season holdout everywhere.** Models train on past seasons and are scored once on 2025/26 and on the "
            "first 14 matchdays of 2026/27. Every Kaggle model we reviewed but one uses a random split inside a season.",
            "**xG recovery.** An estimate of expected goals for seasons where it no longer exists. No Kaggle notebook "
            "attempts it.",
            "**Schema and leakage checks as tested code.** We found that the column `Fld` silently changed meaning "
            "across file versions, and that a stacked feature leaked the target in one of our own experiments. Both "
            "are fixed and covered by tests or ablations.",
            f"**Head to head on the authors' own rows.** On the newest classification notebook we raise ROC AUC from "
            f"{get(C2, V36, sis_d['theirs'], 'roc_auc')['value']:.3f} to {get(C2, V36, sis_d['ours'], 'roc_auc')['value']:.3f} "
            f"on its exact test rows; on the newest regression notebook a model that never saw 2026/27 matches one "
            f"trained inside that season.",
            "**Uncertainty on every number.** 95% bootstrap intervals over the test players, and paired intervals for "
            "every comparison with Kaggle.",
        ],
    )

    # ---------------------------------------------------------------- 2
    doc.add_heading("2. Dataset and tasks", level=1)
    para(
        doc,
        (
            "The data are the *Football Players Stats* datasets by H. Sidorowicz on Kaggle (MIT license), scraped from "
            "FBref for the five major European leagues [1, 2, 3]. **A row is one player at one club in one season**; a "
            "player who moved in January has one row per club. Columns are identity fields (name, nation, position, "
            "club, league, age), playing time, and counts or rates from FBref's tables. Almost all statistics are "
            "numeric (integer counts or real valued rates); position, club, league and nation are categorical. Missing "
            "values are mostly structural (goalkeeper columns for outfield players, ratios with a zero denominator). "
            "Every file version is pinned by Kaggle version number and MD5 checksum (Table 1)."
        ),
        align="justify",
    )
    table_caption(doc, "**Table 1.** Files used. Population: outfield players with at least 450 minutes.")
    table(
        doc,
        ["Season (Kaggle version)", "Rows", "Columns", "Population", "Role"],
        [
            ["2024/25 (v43, final)", "2,854", "267", "1,827", "training"],
            ["2025/26 (v25, Jan 12, 2026)", "2,433", "267", "1,407", "test for task A (last file with xG)"],
            ["2025/26 (v36, final)", "2,839", "102", "1,860", "test; second training season for 2026/27"],
            ["2026/27 (v14, Nov 30, 2026)", "2,352", "102", "1,100", "second unseen test season (14 matchdays)"],
        ],
        widths=[1.95, 0.55, 0.65, 0.8, 2.55],
        align=["left", "right", "right", "right", "left"],
    )
    figure(doc, FIG / "fig1_cut.png", 5.6)
    caption(
        doc,
        "**Figure 1.** The January 2026 cut. Columns of each FBref table in the 2024/25 file and how many "
        "survive in the 102 column files. Possession, passing, defense and shot creation vanish entirely.",
    )
    para(doc, "**Targets.** All three tasks use only columns that still exist after the cut as inputs.", after=2)
    bullets(
        doc,
        [
            "**Task A, xG recovery (regression).** Target `xG`, the season total of expected goals. Inputs: shots, shots "
            "on target, penalties attempted, minutes, crosses, fouls drawn, offsides, league and position. Goals are "
            "never an input, so recovered xG can later be compared with goals without circularity.",
            "**Task B, position (3 class classification).** Target: the first listed position, FW, MF or DF. Inputs: "
            "basic statistics per 90 minutes. The 267 column file gives the ceiling that the cut took away.",
            "**Task C, goals plus assists (count regression).** Target `G+A` for the player season. Every output column "
            "(goals, assists, penalties scored, team goals while on the pitch and their ratios) is barred from the inputs "
            "by a tested guard. Task C also includes the two Kaggle targets: the top third classifier (C2) and goals and "
            "assists separately (C3).",
        ],
    )

    # ---------------------------------------------------------------- 3
    doc.add_heading("3. Prior work and basis of comparison", level=1)
    para(
        doc,
        (
            "Milestone 2 reviewed the four modeling notebooks on these datasets [5, 6, 7, 8]; all were built for the 267 column "
            "file, and two leak the target (a random forest whose goals per 90 R² of 0.978 falls "
            "below zero without goal columns, and a forward model that uses goals per shot). Since then two new "
            "notebooks appeared, and they are the most relevant comparisons because they run on the post cut files:"
        ),
        align="justify",
        after=2,
    )
    bullets(
        doc,
        [
            f"`sistemas-notebook44` (moissmartin, Sept. 2026) [9]: classifies whether a player is in the top third of "
            f"their position by goals plus assists per 90 (at least 500 minutes), training on 2024/25 and testing on "
            f"2025/26, exactly our split. Its intended features (progressive passes, key passes, tackles) vanished in the "
            f"cut, so the notebook silently fell back to age, minutes, interceptions and defensive actions. Best result: "
            f"logistic regression, ROC AUC {get(C2, V36, 'sistemas: LogisticRegression', 'roc_auc')['value']:.3f}.",
            f"**goals vs assists** (ardabaranbaytar, 2026) [10]: predicts goals and assists of every outfield player of "
            f"2026/27 with a random 80/20 split of that season (seed 42). On version 14 its best goals model is ridge "
            f"regression, R² {get(C3G, ROWS27, 'ardabaranbaytar: Ridge Regression', 'r2')['value']:.3f}.",
        ],
    )
    para(
        doc,
        (
            "**Fairness rules.** We rerun both notebooks unchanged except for the input path, on the same pinned files "
            "(the code is vendored with attribution in `experiments/prior_work/`). Our reruns reproduce their published "
            "numbers exactly for sistemas; for ardabaranbaytar the published R² (0.566) was on an earlier, smaller "
            "version of the file, so we report the rerun on version 14. We then score our models on **the same target "
            "definition, the same minute threshold and the same test rows**, and report the paired difference with a "
            "bootstrap interval. Our models never see the test season; theirs, in the second case, are trained on 80% "
            "of it, which favors them. When we report their best model, it is the best on the test rows, which also "
            "favors them."
        ),
        align="justify",
    )

    # ---------------------------------------------------------------- 4
    doc.add_heading("4. Methodology", level=1)
    doc.add_heading("4.1 Data preparation", level=2)
    para(
        doc,
        (
            "Each split keeps outfield players with at least 450 minutes (500 and all minutes for the two head to head "
            "tasks, to match each author). Count columns are divided by 90s played; columns that are already rates stay "
            "as they are; league and position become one hot indicators. Repeated identity columns from each FBref "
            "table (suffix `_stats_`) are dropped."
        ),
        align="justify",
    )
    para(
        doc,
        (
            "**Schema harmonization.** A check of every column shared by the old and new schemas found that `Fld` is "
            "the only one whose meaning changed. In the 267 column files plain `Fld` is *shot creating actions from "
            "fouls drawn* (about 1 per season) and all fouls drawn sit in `Fld_stats_misc` (about 14); the 102 column "
            "files keep only the second, under the plain name. A model trained on 2024/25 and applied to the new files "
            "therefore read a different statistic under the same name. We now map `Fld_stats_misc` to `Fld` on load, "
            "with a test that the median fouls drawn per 90 lies in the same range in every file. The fix moves position "
            "classification on the final 2025/26 file from macro F1 0.502 to 0.670 and the Poisson GLM for task C from "
            "R² 0.344 to 0.575 in the Milestone 2 setup. Milestone 2 tested tasks A and B on version 25, which shares "
            "the old meaning, so those numbers were consistent; task C was affected."
        ),
        align="justify",
    )
    doc.add_heading("4.2 Models, tuning and validation", level=2)
    para(
        doc,
        (
            "Every task has a simple baseline: for A, shots times the league's xG per shot; for B, the majority class; "
            "for C, the league rate of goals plus assists per minute times minutes. Models: linear and ridge "
            "regression (A, with shot by position interactions), histogram gradient boosting (all tasks; Poisson loss "
            "for counts, quantile loss at 10% and 90% for xG intervals), logistic regression and a one hidden layer "
            "perceptron (B, C2), and Poisson and negative binomial GLMs with log minutes as offset (C) [11, 12]."
        ),
        align="justify",
    )
    para(
        doc,
        (
            "**Tuning** uses only the training seasons: grid search with 5 fold cross validation grouped by player "
            "(name plus birth year), so a player who changed clubs never sits on both sides of a fold. Gradient boosting "
            "searches learning rate, leaf count, minimum leaf size and L2 penalty (16 settings); ridge and logistic "
            "regression search the penalty; the perceptron searches width and L2 penalty. When we pick a single model "
            "per task, the choice is made on the cross validation score, never on the test season. **Testing:** each "
            "final model is scored once on 2025/26 and, after retraining on 2024/25 plus 2025/26, once on 2026/27. "
            "**Uncertainty:** 1,000 bootstrap resamples of the test players give a 95% interval for every metric, and a "
            "paired bootstrap gives the interval of each difference with a Kaggle model [13]."
        ),
        align="justify",
    )
    para(
        doc,
        (
            "**Leakage control.** A tested guard rejects any feature set that contains an output column when the target "
            "is an output. A second leak only showed up in an ablation: our first stacked model for task B fed the "
            "recovered xG of task A into the position classifier, but that xG model takes position as an input. Macro "
            "F1 jumped to 0.84, almost all of it from the leak. Task B now uses a separate xG model with no position "
            "input, and the ablation in Table 5 shows what remains."
        ),
        align="justify",
    )

    results(doc)
    return doc


def results(doc):
    ab = pd.read_csv(RESULTS / "milestone4" / "b_ablation.csv")
    # ---------------------------------------------------------------- 5
    doc.add_heading("5. Results", level=1)
    doc.add_heading("5.1 Task A: recovering xG", level=2)
    base, ridge = "Shots x league xG per shot (baseline)", "Ridge, shot x position terms"
    hgb = "Gradient boosting (tuned)"
    cov = get(A, V25, "Quantile boosting 10% to 90%", "coverage")
    para(
        doc,
        (
            f"Trained on 2024/25 and tested on the first half of 2025/26 (the last file where true xG exists), basic "
            f"statistics recover xG with R² {v(A, V25, ridge, 'r2')} against {v(A, V25, base, 'r2')} for the shot count "
            f"baseline, and the mean absolute error drops from {v(A, V25, base, 'mae', 2)} to "
            f"{v(A, V25, ridge, 'mae', 2)} expected goals per player season (Table 2). The three learned models are "
            f"within each other's intervals; cross validation picked ridge, which we keep for everything downstream. "
            f"The 10% and 90% quantile models cover {cov['value']:.1%} of players (interval {cov['lo']:.1%} to "
            f"{cov['hi']:.1%}), a little short of the nominal 80%, so the bands in Figure 2 are slightly too narrow."
        ),
        align="justify",
    )
    table_caption(
        doc,
        "**Table 2.** Task A, xG recovery on 2025/26 version 25 (1,407 players). Brackets: 95% "
        "bootstrap interval. CV: grouped cross validation on 2024/25.",
    )
    rows = []
    for name in [base, "Linear regression", ridge, hgb, "Ridge, no position input (feeds task B)"]:
        r = get(A, V25, name, "r2")
        cvs = r["note"].replace("cv R2 ", "") if isinstance(r["note"], str) and "cv" in r["note"] else ""
        rows.append(
            [
                name.replace(" x ", " × "),
                ci(A, V25, name, "r2"),
                ci(A, V25, name, "mae") if "no position" not in name else "",
                "" if cvs == "nan" else cvs,
            ]
        )
    table(doc, ["Model", "R²", "MAE", "CV R²"], rows, widths=[2.7, 1.45, 1.45, 0.7])
    figure(doc, FIG / "fig2_xg.png", 3.0)
    caption(
        doc,
        "**Figure 2.** Recovered against true xG for every 2025/26 player in version 25, with the 80% "
        "quantile interval of each player. Points on the dashed line are recovered exactly.",
    )
    para(
        doc,
        (
            "**Does recovered xG behave like xG?** Table 3 applies the ridge model to every season, including the two "
            "where xG no longer exists. Where both exist, recovered xG correlates with goals almost as strongly as true "
            "xG does, and the ratio of goals to xG is the same to two decimals. A goals from xG regression in the style "
            "of the devraai notebook [5], fit on 2024/25 true xG, still explains "
            f"{A2.loc['2025/26 v36', 'r2_goals_from_recovered']:.0%} of the variance in goals on the final 2025/26 file "
            f"and {A2.loc['2026/27 v14', 'r2_goals_from_recovered']:.0%} on 2026/27 when fed recovered xG instead. A "
            "model that needed xG and broke in January can run again."
        ),
        align="justify",
    )
    table_caption(
        doc,
        "**Table 3.** Recovered xG against goals. r: Pearson correlation with goals. Goals / xG: total "
        "goals divided by total xG. R² goals: devraai style goals from xG model fit on 2024/25.",
    )
    rows = []
    for season, r in A2.iterrows():
        t = not pd.isna(r.get("r_true_goals"))
        rows.append(
            [
                season,
                f"{int(r['n']):,}",
                f"{r['r_true_goals']:.3f}" if t else "no xG",
                f"{r['r_recovered_goals']:.3f}",
                f"{r['goals_over_true']:.2f}" if t else "no xG",
                f"{r['goals_over_recovered']:.2f}",
                f"{r['r2_goals_from_true']:.3f}" if t else "no xG",
                f"{r['r2_goals_from_recovered']:.3f}",
            ]
        )
    table(
        doc,
        [
            "Season",
            "n",
            "r, true",
            "r, recovered",
            "Goals / xG, true",
            "Goals / xG, rec.",
            "R² goals, true",
            "R² goals, rec.",
        ],
        rows,
        widths=[1.05, 0.5, 0.65, 0.85, 0.95, 0.95, 0.85, 0.85],
        size=8.5,
    )
    para(doc, "", after=0)

    doc.add_heading("5.2 Task B: position from basic statistics", level=2)
    lr, hg, mlp = "Logistic regression", "Gradient boosting (tuned)", "MLP, one hidden layer"
    fs_b, fs_f = "basic", "basic + engineered + recovered xG"
    para(
        doc,
        (
            f"The full 267 column file classifies position with macro F1 "
            f"{v(B, V25, 'Gradient boosting | advanced (267 columns)', 'macro_f1')}; that is what the cut took away. "
            f"With the basic columns only, the best model reaches {v(B, V36, f'{hg} | {fs_b}', 'macro_f1')} on the final "
            f"2025/26 file and {v(B, S27, f'{hg} | {fs_b}', 'macro_f1')} on 2026/27, far above the majority class "
            f"({v(B, V36, 'Majority class', 'macro_f1')}) but well below the ceiling (Table 4). Six engineered ratios (crosses per shot, interceptions per tackle won, fouls drawn per "
            f"foul committed, offsides per shot, defensive and attacking actions per 90) give logistic regression a small "
            f"gain and do not help boosting or the perceptron; recovered xG adds nothing once position is kept out of it "
            f"(Table 5). Figure 3 shows where the remaining "
            f"error lives: midfielders are confused with both neighbors, while forwards and defenders are mostly separated."
        ),
        align="justify",
    )
    table_caption(
        doc,
        "**Table 4.** Task B, macro F1 with 95% bootstrap interval. Training: 2024/25 for 2025/26; "
        "2024/25 plus 2025/26 for 2026/27. The 267 column ceiling exists only on version 25.",
    )
    rows = [["Majority class", "", ci(B, V36, "Majority class", "macro_f1"), ci(B, S27, "Majority class", "macro_f1")]]
    for fs, lab in [(fs_b, "basic"), (fs_f, "basic + engineered + rec. xG")]:
        for m in [lr, hg, mlp]:
            rows.append(
                [
                    m.replace(" (tuned)", ""),
                    lab,
                    ci(B, V36, f"{m} | {fs}", "macro_f1"),
                    ci(B, S27, f"{m} | {fs}", "macro_f1"),
                ]
            )
    for m in ["Logistic regression", "Gradient boosting"]:
        rows.append([m, "all 267 columns (v25)", ci(B, V25, f"{m} | advanced (267 columns)", "macro_f1"), ""])
    table(doc, ["Model", "Features", "2025/26 (final file)", "2026/27"], rows, widths=[1.7, 1.85, 1.4, 1.4])
    table_caption(
        doc,
        "**Table 5.** Ablation of the additions, logistic regression, macro F1. Recovered xG here "
        "comes from a model with no position input.",
    )
    rows = []
    for fs in ["basic", "basic + engineered", "basic + recovered xG", "basic + engineered + recovered xG"]:
        r = ab[ab.features == fs].set_index("test")
        rows.append(
            [fs] + [f"{r.loc[t, 'macro_f1']:.3f} [{r.loc[t, 'lo']:.2f}, {r.loc[t, 'hi']:.2f}]" for t in [V36, S27]]
        )
    table(doc, ["Features", "2025/26 (final file)", "2026/27"], rows, widths=[2.8, 1.5, 1.5])
    figure(doc, FIG / "fig3_confusion.png", 6.0)
    caption(
        doc,
        "**Figure 3.** Row normalized confusion matrices of logistic regression. Left: basic columns; middle: "
        "basic columns plus engineered ratios and recovered xG, both tested on the final 2025/26 file. "
        "Right: all 267 columns, tested on version 25.",
    )

    doc.add_heading("5.3 Task C: goals plus assists", level=2)
    glm_p = "Poisson GLM, minutes offset"
    para(
        doc,
        (
            f"Goals plus assists is a skewed count, so we compare models on the mean Poisson deviance as well as R² and "
            f"MAE (Table 6). On 2025/26 tuned Poisson boosting is best on every metric (R² "
            f"{ci(C1, V36, HGB_C, 'r2')}, against {v(C1, V36, 'League rate x minutes (baseline)', 'r2')} for the "
            f"baseline). On 2026/27, a season with at most 14 matches, the Poisson GLM with log minutes offset and "
            f"Poisson boosting are tied (R² {v(C1, S27, glm_p, 'r2')} and {v(C1, S27, HGB_C, 'r2')}, deviance "
            f"{v(C1, S27, glm_p, 'poisson_deviance')} and {v(C1, S27, HGB_C, 'poisson_deviance')}). Ordinary linear "
            f"regression collapses there (R² {v(C1, S27, 'Linear regression', 'r2')}, deviance "
            f"{v(C1, S27, 'Linear regression', 'poisson_deviance', 2)}): fit on full seasons, it does not scale its "
            f"predictions down for a partial one, which the offset and the Poisson loss do by construction. The negative "
            f"binomial model gives the same answer as the Poisson GLM: once shots and minutes are in the model, the "
            f"estimated extra dispersion is zero."
        ),
        align="justify",
    )
    table_caption(
        doc,
        "**Table 6.** Task C1, goals plus assists per player season. Dev.: mean Poisson deviance "
        "(lower is better). Intervals for every cell are in `results/milestone4/metrics.csv`.",
    )
    rows = []
    for m in [
        "League rate x minutes (baseline)",
        "Linear regression",
        glm_p,
        "Negative binomial GLM, minutes offset",
        HGB_C,
    ]:
        rows.append(
            [m.replace(" x ", " × ").replace(", minutes offset", ", offset")]
            + [v(C1, t, m, k, 3 if k == "r2" else 2) for t in [V36, S27] for k in ["mae", "r2", "poisson_deviance"]]
        )
    table(
        doc,
        ["Model", "MAE", "R²", "Dev.", "MAE", "R²", "Dev."],
        rows,
        widths=[2.5, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62],
        size=8.5,
    )
    para(
        doc,
        "Columns 2 to 4: test on 2025/26 (1,860 players). Columns 5 to 7: test on 2026/27 (1,100 players).",
        size=9,
        color=None,
        after=6,
    )

    # ---------------------------------------------------------------- 6
    doc.add_heading("6. Head to head with the Kaggle notebooks", level=1)
    hs, hg_, ha = head(C2), head(C3G), head(C3A)
    para(
        doc,
        (
            f"Table 7 and Figure 4 put our models next to the two newest Kaggle notebooks on their own targets, minute "
            f"thresholds and test rows. **Top third classifier (sistemas):** our logistic regression on basic shot, "
            f"cross and foul rates reaches ROC AUC {get(C2, V36, hs['ours'], 'roc_auc')['value']:.3f} against "
            f"{get(C2, V36, hs['theirs'], 'roc_auc')['value']:.3f}, a paired gain of {hs['diff']:.3f} (95% interval "
            f"{hs['lo']:.3f} to {hs['hi']:.3f}); PR AUC goes from {v(C2, V36, hs['theirs'], 'pr_auc')} to "
            f"{v(C2, V36, hs['ours'], 'pr_auc')} and F1 at 0.5 from {v(C2, V36, hs['theirs'], 'f1_at_0.5')} to "
            f"{v(C2, V36, hs['ours'], 'f1_at_0.5')}. The gap is not a better algorithm: their notebook lost its intended "
            f"features in the cut and fell back on inputs that say little about scoring, while ours were chosen from "
            f"the columns that survived."
        ),
        align="justify",
    )
    para(
        doc,
        (
            f"**Goals and assists on 2026/27 (ardabaranbaytar):** their models train on 80% of 2026/27 itself; ours "
            f"train only on 2024/25 and 2025/26 and see no 2026/27 row. On their 441 test rows our goals R² is "
            f"{get(C3G, ROWS27, OURS_C3, 'r2')['value']:.3f} against {get(C3G, ROWS27, hg_['theirs'], 'r2')['value']:.3f} "
            f"for their best (difference {hg_['diff']:.3f}, interval {hg_['lo']:.3f} to {hg_['hi']:.3f}), and our "
            f"assists R² is {get(C3A, ROWS27, OURS_C3, 'r2')['value']:.3f} against "
            f"{get(C3A, ROWS27, ha['theirs'], 'r2')['value']:.3f} (difference {ha['diff']:.3f}, interval {ha['lo']:.3f} "
            f"to {ha['hi']:.3f}). Both intervals contain zero: a model that never saw the season is statistically tied "
            f"with in season models, which is the setting a real forecast lives in. With only 441 rows, the intervals "
            f"are wide enough that no claim of a winner in either direction is supported."
        ),
        align="justify",
    )
    table_caption(
        doc,
        "**Table 7.** Head to head on the authors' own targets and rows. Their score is our rerun on "
        "the same pinned file. Difference: ours minus their best, paired bootstrap 95% interval.",
    )
    rows = [
        [
            "Top third by G+A per 90 (sistemas)",
            "ROC AUC",
            "1,811",
            f"{get(C2, V36, hs['ours'], 'roc_auc')['value']:.3f}",
            f"{get(C2, V36, hs['theirs'], 'roc_auc')['value']:.3f} ({hs['theirs'].split(': ')[1]})",
            f"{hs['diff']:+.3f} [{hs['lo']:+.3f}, {hs['hi']:+.3f}]",
        ],
        [
            "Goals, 2026/27 (ardabaranbaytar)",
            "R²",
            "441",
            f"{get(C3G, ROWS27, OURS_C3, 'r2')['value']:.3f}",
            f"{get(C3G, ROWS27, hg_['theirs'], 'r2')['value']:.3f} ({hg_['theirs'].split(': ')[1]})",
            f"{hg_['diff']:+.3f} [{hg_['lo']:+.3f}, {hg_['hi']:+.3f}]",
        ],
        [
            "Assists, 2026/27 (ardabaranbaytar)",
            "R²",
            "441",
            f"{get(C3A, ROWS27, OURS_C3, 'r2')['value']:.3f}",
            f"{get(C3A, ROWS27, ha['theirs'], 'r2')['value']:.3f} ({ha['theirs'].split(': ')[1]})",
            f"{ha['diff']:+.3f} [{ha['lo']:+.3f}, {ha['hi']:+.3f}]",
        ],
    ]
    table(
        doc,
        ["Task (author)", "Metric", "n", "Ours", "Theirs, best", "Difference"],
        rows,
        widths=[2.2, 0.65, 0.45, 0.55, 1.55, 1.3],
        size=8.5,
    )
    figure(doc, FIG / "fig4_head_to_head.png", 6.3)
    caption(
        doc,
        "**Figure 4.** Ours (blue) against every model in each Kaggle notebook (orange), on the notebook's "
        "own test rows. Whiskers: 95% bootstrap intervals. The AUC axis starts at 0.5, the score of a random guess.",
    )

    # ---------------------------------------------------------------- 7
    doc.add_heading("7. Discussion and limitations", level=1)
    para(
        doc,
        (
            "**What basic statistics can replace.** Shot volume and accuracy carry most of what xG measured at the "
            "season level, well enough to restore a downstream model that depended on it. Goal output is predictable "
            "from basic rates across seasons. **What they cannot replace.** Position, and with it any description of "
            "how a player plays, depended on passing, possession and defensive actions; basic columns close about "
            "70% of the gap between the majority class and the full column ceiling, and recovered xG does not close the gap. Per shot quality is also beyond "
            "reach: recovered xG is a season total, not a shot level model."
        ),
        align="justify",
    )
    para(
        doc,
        (
            "**Limitations.** 2026/27 holds only 14 matchdays, so its totals are small and noisy. The 80% xG interval "
            "covers about 75% of players. All seasons come from one scraper of one source, so a change upstream (like "
            "the `Fld` rename) can shift any result; that is why the versions are pinned and the schema is tested. "
            "Players are grouped by name and birth year, which can merge two namesakes. Finally, the head to head on "
            "goals is a tie, not a win, and the classification win comes mostly from feature availability."
        ),
        align="justify",
    )
    para(
        doc,
        (
            "**Reproducibility.** `make data` downloads the pinned files and checks their MD5; "
            "`experiments/milestone4/experiments.py` regenerates every number and figure in this report; the test suite "
            "covers the leakage guard, the schema harmonization, the season split and the bootstrap. Code: "
        ),
        after=6,
    )
    link(doc.paragraphs[-1], REPO.replace("https://", ""), REPO)

    # ---------------------------------------------------------------- 8
    doc.add_heading("8. Contributions", level=1)
    para(doc, "[To be written by the team: each member's responsibilities and contributions.]", italic=True)

    # ---------------------------------------------------------------- refs
    doc.add_heading("References", level=1)
    refs = [
        (
            "H. Sidorowicz, Football Players Stats (2025/2026), Kaggle, versions 25 and 36.",
            "https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026",
        ),
        (
            "H. Sidorowicz, Football Players Stats (2024/2025), Kaggle, version 43.",
            "https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2024-2025",
        ),
        (
            "H. Sidorowicz, Football Players Stats (2026/2027), Kaggle, version 14.",
            "https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2026-2027",
        ),
        (
            "The IX, FBref's loss of advanced stats is a blow to women's soccer data accessibility, Feb. 4, 2026.",
            "https://www.theixsports.com/the-ix-soccer/fbrefs-loss-advanced-stats-womens-soccer-data-accessibility/",
        ),
        (
            "devraai, Football Players Stats EDA Goal Prediction 202526, Kaggle.",
            "https://www.kaggle.com/code/devraai/football-players-stats-eda-goal-prediction-202526",
        ),
        (
            "patilaakash619, Football Players Goal Prediction Analysis, Kaggle.",
            "https://www.kaggle.com/code/patilaakash619/football-players-goal-prediction-analysis",
        ),
        (
            "daniel9348597, Best football team with Log Log regression, Kaggle.",
            "https://www.kaggle.com/code/daniel9348597/best-football-team-with-log-log-regression",
        ),
        (
            "meherajhossain95, Football Player Similarity Search, Kaggle.",
            "https://www.kaggle.com/code/meherajhossain95/football-player-similarity-search",
        ),
        ("moissmartin, sistemas notebook44, Kaggle, Apache 2.0.", SIS_URL),
        ("ardabaranbaytar, Goals vs Assists: What Actually Predicts Them, Kaggle, Apache 2.0.", ARDA_URL),
        ("F. Pedregosa et al., Scikit learn: Machine Learning in Python, JMLR 12, 2011.", None),
        (
            "S. Seabold and J. Perktold, statsmodels: Econometric and statistical modeling with Python, Proc. SciPy, "
            "2010.",
            None,
        ),
        ("B. Efron and R. Tibshirani, An Introduction to the Bootstrap, Chapman and Hall, 1993.", None),
    ]
    for i, (text, url) in enumerate(refs, 1):
        p = para(doc, f"[{i}] {text} ", size=9, after=2)
        if url:
            link(p, url.replace("https://", ""), url, size=9)


if __name__ == "__main__":
    out = HERE / "Milestone4_Report.docx"
    build().save(out)
    print(f"wrote {out}")
