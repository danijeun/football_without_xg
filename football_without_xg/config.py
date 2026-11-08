"""Project wide settings: paths, the evaluation population and the exact data versions."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

SEED = 0

# Players below this many minutes have per 90 rates that are too noisy to model.
MIN_MINUTES = 450

# Local name -> (Kaggle dataset, version, file inside the zip, MD5 of that file).
# 2024/25 is the training season. 2025/26 version 25 is the last file with xG,
# version 36 is the final file after FBref removed the advanced stats.
DATASETS = {
    "s2425": (
        "hubertsidorowicz/football-players-stats-2024-2025",
        43,
        "players_data-2024_2025.csv",
        "418051046ff9cf76fa37a70506b325cf",
    ),
    "v25": (
        "hubertsidorowicz/football-players-stats-2025-2026",
        25,
        "players_data-2025_2026.csv",
        "87128c8f0861d0fa562904af9e012b15",
    ),
    "v36": (
        "hubertsidorowicz/football-players-stats-2025-2026",
        36,
        "players_data-2025_2026.csv",
        "94d01ccc45a45545feeebda46f3f0fe0",
    ),
}
