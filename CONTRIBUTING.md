# Contributing

## Setup

```bash
make setup     # virtual environment, pinned requirements, project package, notebook output stripping
make data      # needs a Kaggle API token, see the README
make test
```

## Workflow

1. **Open an issue** for each piece of work and assign it to yourself.
2. **Branch from `main`** using `type/short_name`, for example `feat/xg_quantiles`, `fix/per90_zero_minutes` or `docs/data_dictionary`.
3. **Commit small** with a type prefix and an imperative message: `feat: add quantile xG model`, `fix: keep transfer rows`, `docs: explain the 450 minute rule`.
4. **Open a pull request** that links its issue with `Closes #N`, and fill in the checklist.
5. **Get one review** from a teammate. Pull requests are squash merged, so `main` reads as one commit per change.

Nobody pushes directly to `main`.

## Rules for results

* A number that appears in a report or in the README must come from code in `football_without_xg/` or `experiments/`, never from a notebook alone.
* No feature may be the target or be computed from it. Use `assert_no_leakage` from `football_without_xg.features`.
* Train on 2024/25, test on 2025/26. Model selection uses cross validation inside the training season only.
* If a pull request changes a number, it also commits the new `results/metrics.csv`, so reviewers see the change in the diff.

## Notebooks

Exploration only. Name them with a number and your initials, for example `03_ns_position_errors.ipynb`, and do not edit someone else's notebook. Outputs are stripped on commit. Move any code that others need into the package first.

## Style

`make format` before committing; `make lint` must pass. Ruff settings are in `pyproject.toml`.

## Secrets

Never commit a Kaggle token or any other credential. Tokens belong in `~/.kaggle/access_token` locally and in the `KAGGLE_API_TOKEN` repository secret for CI.
