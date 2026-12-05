# Code cells of the Kaggle notebook by ardabaranbaytar, Goals vs Assists: What Actually Predicts Them?, https://www.kaggle.com/code/ardabaranbaytar/goals-vs-assists-what-actually-predicts-them
# Copied unchanged (public Kaggle notebooks are released under Apache 2.0). Cells are separated by "# ----".
# Run through experiments/prior_work/rerun_kaggle_2026.py, which only redirects the data and output paths.
# ruff: noqa
# ----
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_theme(style="whitegrid")

# This dataset is a snapshot of the current season and contains
# player-level statistics aggregated across matches, shooting,
# playing time, and miscellaneous categories
players = pd.read_csv("/kaggle/input/datasets/hubertsidorowicz/football-players-stats-2026-2027/players_data_light-2026_2027.csv")

print(players.shape)
players.head()
# ----
# A broad first pass over the data helps to spot structural issues
# before any cleaning or feature work begins
print("Last rows of the dataset")
print(players.tail())

print("\nColumn data types")
print(players.dtypes)

print("\nSummary statistics for numeric columns")
print(players.describe())

print("\nSummary statistics for categorical columns")
print(players.describe(include="object"))

print("\nMissing value count per column")
print(players.isna().sum().sort_values(ascending=False))

print("\nNumber of duplicate player rows")
print(players.duplicated(subset=["Player", "Squad"]).sum())
# ----
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Position and league composition set the context for how the
# target variables are likely to be distributed across the squad
sns.countplot(data=players, y="Pos", order=players["Pos"].value_counts().index, ax=axes[0, 0])
axes[0, 0].set_title("Player Count by Position")

sns.countplot(data=players, y="Comp", order=players["Comp"].value_counts().index, ax=axes[0, 1])
axes[0, 1].set_title("Player Count by League")

# Both targets are heavily right skewed with a large mass at zero,
# which is expected given how few matches have been played so far
sns.histplot(players["Gls"], bins=range(0, 8), discrete=True, ax=axes[1, 0])
axes[1, 0].set_title("Distribution of Goals (Gls)")

sns.histplot(players["Ast"], bins=range(0, 6), discrete=True, ax=axes[1, 1])
axes[1, 1].set_title("Distribution of Assists (Ast)")

plt.tight_layout()
plt.show()
# ----
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Shot volume is expected to be one of the strongest predictors of
# goals, since a player cannot score without taking shots
sns.scatterplot(data=players, x="Sh", y="Gls", hue="Pos", alpha=0.6, ax=axes[0])
axes[0].set_title("Shots vs Goals by Position")

# Minutes played sets the opportunity a player has had to
# accumulate any statistic, so it is worth checking on its own
sns.histplot(players["Min"], bins=30, ax=axes[1])
axes[1].set_title("Distribution of Minutes Played")

# Age can carry a role signal too, since attacking players tend to
# peak at different ages than defenders
sns.boxplot(data=players, x="Pos", y="Age", order=players["Pos"].value_counts().index, ax=axes[2])
axes[2].set_title("Age by Position")
axes[2].tick_params(axis="x", rotation=90)

plt.tight_layout()
plt.show()

print("Correlation between Sh and Gls:", players["Sh"].corr(players["Gls"]))
print("Correlation between SoT and Gls:", players["SoT"].corr(players["Gls"]))
print("Correlation between Crs and Ast:", players["Crs"].corr(players["Ast"]))
# ----
# Only outfield players are relevant for goal and assist modeling,
# so goalkeepers are removed before any further processing
outfield = players[players["Pos"] != "GK"].copy()

# Some players carry a combined position label such as "FW,MF",
# so the first listed position is taken as the primary role
outfield["PrimaryPos"] = outfield["Pos"].str.split(",").str[0]

print("Primary position counts")
print(outfield["PrimaryPos"].value_counts())

print("\nRemaining rows after removing goalkeepers:", outfield.shape[0])
# ----
# G/Sh, G/SoT and SoT% are undefined when a player has taken zero
# shots, which is a real state rather than missing information, so
# these are filled with zero instead of being imputed statistically
shot_quality_cols = ["SoT%", "G/Sh", "G/SoT"]
outfield[shot_quality_cols] = outfield[shot_quality_cols].fillna(0)

# A handful of rows are missing Age, Born or Nation, and dropping
# them has negligible impact on a dataset of this size
outfield = outfield.dropna(subset=["Age", "Born", "Nation"])

print("Remaining missing values in the working columns:")
print(outfield[shot_quality_cols + ["Age", "Born", "Nation"]].isna().sum())

print("\nFinal row count:", outfield.shape[0])
# ----
# The feature set is built from process-level statistics that are
# available before knowing how many goals or assists resulted,
# rather than from stats that are downstream of scoring itself
feature_cols = [
    "Age", "Min", "Starts", "90s",
    "Sh", "SoT", "SoT%", "Sh/90", "SoT/90", "G/Sh", "G/SoT",
    "Crs", "TklW", "Int", "Fld", "Fls",
    "PrimaryPos", "Comp"
]

model_df = outfield[feature_cols + ["Gls", "Ast"]].copy()

# Categorical variables are one-hot encoded so that position and
# league can be used as numeric inputs without implying any order
model_df = pd.get_dummies(model_df, columns=["PrimaryPos", "Comp"], drop_first=True)

print("Final feature matrix shape:", model_df.shape)
print("\nColumns:")
print(list(model_df.columns))
# ----
# G/Sh and G/SoT are goals divided by shots, which makes them a
# direct function of the Gls target and therefore a leakage risk.
# They are dropped from the feature set for both targets to keep
# the comparison between the two models consistent
model_df = model_df.drop(columns=["G/Sh", "G/SoT"])

X = model_df.drop(columns=["Gls", "Ast"])
y_gls = model_df["Gls"]
y_ast = model_df["Ast"]

print("Feature matrix shape:", X.shape)
print("\nFeature columns:")
print(list(X.columns))
# ----
# The same split indices are reused for both targets so that the
# two models are compared on identical train and test rows
X_train, X_test, y_gls_train, y_gls_test, y_ast_train, y_ast_test = train_test_split(
    X, y_gls, y_ast, test_size=0.2, random_state=42
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)
# ----
# Three models of increasing flexibility are trained on the same
# split so that their errors can be compared on equal footing
gls_models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42)
}

gls_results = {}

for name, model in gls_models.items():
    model.fit(X_train, y_gls_train)
    preds = model.predict(X_test)
    gls_results[name] = {
        "MAE": mean_absolute_error(y_gls_test, preds),
        "RMSE": mean_squared_error(y_gls_test, preds) ** 0.5,
        "R2": r2_score(y_gls_test, preds)
    }

gls_results_df = pd.DataFrame(gls_results).T
print(gls_results_df)
# ----
best_gls_model = gls_models["Random Forest"]

importances = pd.Series(
    best_gls_model.feature_importances_, index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=importances.values, y=importances.index)
plt.title("Feature Importance for Goals (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

print(importances)
# ----
ast_models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42)
}

ast_results = {}

for name, model in ast_models.items():
    model.fit(X_train, y_ast_train)
    preds = model.predict(X_test)
    ast_results[name] = {
        "MAE": mean_absolute_error(y_ast_test, preds),
        "RMSE": mean_squared_error(y_ast_test, preds) ** 0.5,
        "R2": r2_score(y_ast_test, preds)
    }

ast_results_df = pd.DataFrame(ast_results).T
print(ast_results_df)
# ----
best_ast_model = ast_models["Ridge Regression"]

coefficients = pd.Series(
    best_ast_model.coef_, index=X.columns
).sort_values(key=abs, ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=coefficients.values, y=coefficients.index)
plt.title("Ridge Coefficients for Assists")
plt.xlabel("Coefficient value")
plt.tight_layout()
plt.show()

print(coefficients)
# ----
comparison = pd.DataFrame({
    "Gls (Random Forest)": gls_results_df.loc["Random Forest"],
    "Ast (Ridge Regression)": ast_results_df.loc["Ridge Regression"]
})

print(comparison)
# ----
# The models are now applied to every outfield player, not just the
# test split, so that predicted output can be compared to actual
# output across the full dataset
outfield["Predicted_Gls"] = best_gls_model.predict(X)
outfield["Predicted_Ast"] = best_ast_model.predict(X)

outfield["Gls_Diff"] = outfield["Gls"] - outfield["Predicted_Gls"]
outfield["Ast_Diff"] = outfield["Ast"] - outfield["Predicted_Ast"]

predictions_view = outfield[[
    "Player", "Squad", "Comp", "PrimaryPos", "Min",
    "Gls", "Predicted_Gls", "Gls_Diff",
    "Ast", "Predicted_Ast", "Ast_Diff"
]].round(2)

predictions_view.head(10)
# ----
# A minimum minutes threshold filters out players whose sample size
# is too small for the difference between actual and predicted
# output to mean anything
regular_players = outfield[outfield["Min"] >= 150].copy()

print("Top 10 goal overperformers (scoring more than the shot-based model expects)")
print(regular_players.sort_values("Gls_Diff", ascending=False)[
    ["Player", "Squad", "Gls", "Predicted_Gls", "Gls_Diff"]
].head(10).round(2))

print("\nTop 10 goal underperformers (scoring less than the shot-based model expects)")
print(regular_players.sort_values("Gls_Diff")[
    ["Player", "Squad", "Gls", "Predicted_Gls", "Gls_Diff"]
].head(10).round(2))

print("\nTop 10 assist overperformers")
print(regular_players.sort_values("Ast_Diff", ascending=False)[
    ["Player", "Squad", "Ast", "Predicted_Ast", "Ast_Diff"]
].head(10).round(2))
# ----
# Cross-validation is run on the full feature set X and target y
# rather than only the training split, since the goal here is to
# estimate generalization error rather than to select a final split
cv_results = {}

for target_name, y_target in [("Gls", y_gls), ("Ast", y_ast)]:
    for model_name, model in gls_models.items():
        scores = cross_val_score(model, X, y_target, cv=5, scoring="neg_mean_absolute_error")
        cv_results[f"{target_name} - {model_name}"] = -scores.mean()

cv_results_df = pd.Series(cv_results, name="Mean MAE (5-fold CV)").sort_values()
print(cv_results_df)
# ----
# The grid is kept small and focused on parameters that control
# overfitting, since the dataset is small and a large search would
# risk fitting noise in the cross-validation folds themselves
rf_param_grid = {
    "n_estimators": [200, 300, 500],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 3, 5]
}

rf_grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    rf_param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

rf_grid_search.fit(X_train, y_gls_train)

print("Best parameters:", rf_grid_search.best_params_)
print("Best CV MAE:", -rf_grid_search.best_score_)

tuned_gls_model = rf_grid_search.best_estimator_
test_preds = tuned_gls_model.predict(X_test)
print("\nTest set performance with tuned model:")
print("MAE:", mean_absolute_error(y_gls_test, test_preds))
print("R2:", r2_score(y_gls_test, test_preds))
# ----
# Ridge only has one meaningful hyperparameter to tune here, so the
# search covers a wide range of regularization strengths to see
# whether stronger or weaker regularization helps with the
# multicollinearity seen earlier between minutes, starts and 90s
ridge_param_grid = {
    "alpha": [0.1, 1.0, 5.0, 10.0, 50.0, 100.0]
}

ridge_grid_search = GridSearchCV(
    Ridge(),
    ridge_param_grid,
    cv=5,
    scoring="neg_mean_absolute_error"
)

ridge_grid_search.fit(X_train, y_ast_train)

print("Best parameters:", ridge_grid_search.best_params_)
print("Best CV MAE:", -ridge_grid_search.best_score_)

tuned_ast_model = ridge_grid_search.best_estimator_
test_preds = tuned_ast_model.predict(X_test)
print("\nTest set performance with tuned model:")
print("MAE:", mean_absolute_error(y_ast_test, test_preds))
print("R2:", r2_score(y_ast_test, test_preds))
# ----
# The tuned models replace the earlier best-performing models for
# the final prediction step, since they showed equal or better
# generalization in both cross-validation and the held-out test set
best_gls_model = tuned_gls_model
best_ast_model = tuned_ast_model

outfield["Predicted_Gls"] = best_gls_model.predict(X)
outfield["Predicted_Ast"] = best_ast_model.predict(X)

outfield["Gls_Diff"] = outfield["Gls"] - outfield["Predicted_Gls"]
outfield["Ast_Diff"] = outfield["Ast"] - outfield["Predicted_Ast"]

regular_players = outfield[outfield["Min"] >= 150].copy()

print("Top 10 goal overperformers (tuned model)")
print(regular_players.sort_values("Gls_Diff", ascending=False)[
    ["Player", "Squad", "Gls", "Predicted_Gls", "Gls_Diff"]
].head(10).round(2))