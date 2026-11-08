# Data

Nothing in `raw/` or `processed/` is committed. Run `make data` to download the exact versions below; the script checks every file against its MD5 and refuses to save a file that does not match.

## Files

| File | Kaggle dataset | Version | Rows | Columns | MD5 |
|:-----|:---------------|--------:|-----:|--------:|:----|
| `raw/s2425.csv` | [Football Players Stats (2024/2025)](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2024-2025) | 43 | 2,854 | 267 | `418051046ff9cf76fa37a70506b325cf` |
| `raw/v25.csv` | [Football Players Stats (2025/2026)](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026) | 25 | 2,433 | 267 | `87128c8f0861d0fa562904af9e012b15` |
| `raw/v36.csv` | [Football Players Stats (2025/2026)](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026) | 36 | 2,839 | 102 | `94d01ccc45a45545feeebda46f3f0fe0` |

Each file is the full table (`players_data`), not the light one. Both datasets are published by Hubert Sidorowicz under the MIT license and were scraped from FBref. Versions, checksums and file names live in one place: `football_without_xg/config.py`.

## What a row is

One player at one club in one season. A player who moved in January has one row per club, so names repeat (152 repeated names in the final file, 149 of them with the same birth year). Do not deduplicate by name.

## Missing values

Mostly structural. Goalkeeper columns are empty for outfield players, and ratios such as `G/SoT` are empty when the denominator is zero. Only 2 ages and 3 nations are truly missing in the final file. Do not fill everything with column means.

## Repeated columns

Each FBref table brings its own copy of `Rk`, `Nation`, `Pos`, `Squad`, `Age` and `Born`, so many columns appear again with a suffix such as `_stats_shooting`. The project code ignores every column with `_stats_` in its name.

## What disappeared in January 2026

Version 25 (January 12, 2026) is the last file with the advanced statistics. From version 26 on, 165 columns are gone: 87 distinct statistics plus their repeated copies (17 possession, 15 advanced goalkeeping, 10 passing, 10 pass types, 10 defense, 8 shot and goal creation, 6 miscellaneous, 2 shooting).

**Removed statistics (87):** `xG`, `npxG`, `xAG`, `npxG+xAG`, `PrgC`, `PrgP`, `PrgR`, `xG+xAG`, `Dist`, `FK`, `npxG/Sh`, `G-xG`, `np:G-xG`, `Cmp`, `Att`, `Cmp%`, `TotDist`, `PrgDist`, `xA`, `A-xAG`, `KP`, `1/3`, `PPA`, `CrsPA`, `Live`, `Dead`, `TB`, `Sw`, `TI`, `CK`, `In`, `Out`, `Str`, `Blocks`, `SCA`, `SCA90`, `PassLive`, `PassDead`, `TO`, `Def`, `GCA`, `GCA90`, `Tkl`, `Def 3rd`, `Mid 3rd`, `Att 3rd`, `Tkl%`, `Lost`, `Pass`, `Tkl+Int`, `Clr`, `Err`, `Touches`, `Def Pen`, `Att Pen`, `Succ`, `Succ%`, `Tkld`, `Tkld%`, `Carries`, `CPA`, `Mis`, `Dis`, `Rec`, `onxG`, `onxGA`, `xG+/-`, `xG+/-90`, `PKwon`, `PKcon`, `Recov`, `Won`, `Won%`, `PSxG`, `PSxG/SoT`, `PSxG+/-`, `/90`, `Att (GK)`, `Thr`, `Launch%`, `AvgLen`, `Opp`, `Stp`, `Stp%`, `#OPA`, `#OPA/90`, `AvgDist`

**Still available (62 distinct):** `Rk`, `Player`, `Nation`, `Pos`, `Squad`, `Comp`, `Age`, `Born`, `MP`, `Starts`, `Min`, `90s`, `Gls`, `Ast`, `G+A`, `G-PK`, `PK`, `PKatt`, `CrdY`, `CrdR`, `G+A-PK`, `GA`, `GA90`, `SoTA`, `Saves`, `Save%`, `W`, `D`, `L`, `CS`, `CS%`, `PKA`, `PKsv`, `PKm`, `Sh`, `SoT`, `SoT%`, `Sh/90`, `SoT/90`, `G/Sh`, `G/SoT`, `Mn/MP`, `Min%`, `Mn/Start`, `Compl`, `Subs`, `Mn/Sub`, `unSub`, `PPM`, `onG`, `onGA`, `+/-`, `+/-90`, `On-Off`, `2CrdY`, `Fls`, `Fld`, `Off`, `Crs`, `Int`, `TklW`, `OG`

Column names are FBref's own abbreviations; the FBref glossary on any player page explains each one.
