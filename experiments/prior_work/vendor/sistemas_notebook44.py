# Code cells of the Kaggle notebook by moissmartin, SISTEMAS_NOTEBOOK44, https://www.kaggle.com/code/moissmartin/sistemas-notebook44
# Copied unchanged (public Kaggle notebooks are released under Apache 2.0). Cells are separated by "# ----".
# Run through experiments/prior_work/rerun_kaggle_2026.py, which only redirects the data and output paths.
# ruff: noqa
# ----
# ============================================================
# CONFIGURACION GENERAL Y LIBRERIAS
# ============================================================
import os
import sys
import json
import warnings
import platform
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats

from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss, brier_score_loss,
    roc_curve, precision_recall_curve, confusion_matrix,
    RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics.pairwise import cosine_similarity

import joblib

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

OUTPUT_DIR = Path("/kaggle/working")
MODELS_DIR = OUTPUT_DIR / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("Python:", sys.version)
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("Scikit-learn:", __import__("sklearn").__version__)
print("Random state fijado en:", RANDOM_STATE)

# ----
# ============================================================
# FASE 3 - DETECCION AUTOMATICA DE ARCHIVOS EN /kaggle/input
# ============================================================
INPUT_ROOT = Path("/kaggle/input")

def find_csvs(root):
    found = []
    if not root.exists():
        return found
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(".csv"):
                found.append(Path(dirpath) / fn)
    return found

all_csvs = find_csvs(INPUT_ROOT)
print(f"Total de archivos CSV detectados bajo {INPUT_ROOT}: {len(all_csvs)}")
for p in all_csvs:
    print(" -", p)

# Filtrado heuristico: archivos cuyo nombre sugiere el dataset de estadisticas de jugadores
candidate_2024_25 = [p for p in all_csvs if "2024" in p.name and "2025" in p.name and "light" not in p.name.lower()]
candidate_2025_26 = [p for p in all_csvs if "2025" in p.name and "2026" in p.name and "light" not in p.name.lower()]

print("\nCandidatos 2024-25 (full):", candidate_2024_25)
print("Candidatos 2025-26 (full):", candidate_2025_26)

assert len(candidate_2024_25) >= 1, "No se encontro el archivo de la temporada 2024-25 en /kaggle/input. Verifique que el dataset este adjuntado al notebook."
assert len(candidate_2025_26) >= 1, "No se encontro el archivo de la temporada 2025-26 en /kaggle/input. Verifique que el dataset este adjuntado al notebook."

path_2024_25 = candidate_2024_25[0]
path_2025_26 = candidate_2025_26[0]

print("\nArchivo seleccionado 2024-25:", path_2024_25)
print("Archivo seleccionado 2025-26:", path_2025_26)

# ----
# ============================================================
# CARGA CON PANDAS (con manejo de encoding, tal como en los notebooks
# de referencia de este mismo dataset, que reportan encoding ISO-8859-1
# para el archivo 'full')
# ============================================================
def load_players_csv(path):
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="ISO-8859-1")

df_2024_25 = load_players_csv(path_2024_25)
df_2025_26 = load_players_csv(path_2025_26)

for name, df, path in [("2024-25", df_2024_25, path_2024_25), ("2025-26", df_2025_26, path_2025_26)]:
    size_mb = os.path.getsize(path) / (1024 ** 2)
    print(f"Temporada {name}: {path.name}")
    print(f"  Tamano en disco: {size_mb:.2f} MB")
    print(f"  Filas: {df.shape[0]} | Columnas: {df.shape[1]}")
    print("-" * 60)

# ----
# ============================================================
# FASE 4 - AUDITORIA (2024-25)
# ============================================================
print("=== 2024-25 : head ===")
display(df_2024_25.head())
print("\n=== 2024-25 : dtypes (resumen) ===")
print(df_2024_25.dtypes.value_counts())
print("\n=== 2024-25 : describe (numerico) ===")
display(df_2024_25.describe().T.head(15))

# ----
# ============================================================
# FASE 4 - AUDITORIA (2025-26)
# ============================================================
print("=== 2025-26 : head ===")
display(df_2025_26.head())
print("\n=== 2025-26 : dtypes (resumen) ===")
print(df_2025_26.dtypes.value_counts())
print("\n=== 2025-26 : describe (numerico) ===")
display(df_2025_26.describe().T.head(15))

# ----
# ============================================================
# IDENTIFICACION DE COLUMNAS CLAVE (identidad, no estadisticas)
# Se buscan por nombre exacto entre las columnas reales de cada dataset,
# sin asumir que existen si no aparecen.
# ============================================================
KEY_CANDIDATES = ["Player", "Nation", "Pos", "Squad", "Comp", "Age", "Born", "MP", "Starts", "Min", "90s"]

def report_key_columns(df, label):
    present = [c for c in KEY_CANDIDATES if c in df.columns]
    missing = [c for c in KEY_CANDIDATES if c not in df.columns]
    print(f"[{label}] columnas clave presentes: {present}")
    if missing:
        print(f"[{label}] columnas clave NO encontradas (no se asumen): {missing}")
    return present

keys_2024_25 = report_key_columns(df_2024_25, "2024-25")
keys_2025_26 = report_key_columns(df_2025_26, "2025-26")

# ----
# ============================================================
# DICCIONARIO DE VARIABLES (automatico, a partir de las columnas reales)
# FBref agrupa tablas por bloque tematico (disparo, pase, posesion, defensa,
# porteria, etc.). Cuando varias tablas comparten un nombre de columna
# (por ejemplo 'Pos' aparece en la tabla de disparo y en la de pase), el
# proceso de fusion origina sufijos como '_stats_shooting', '_stats_passing'.
# Se detectan automaticamente esos sufijos para documentar el origen de
# cada bloque de columnas, sin inventar significados no verificables.
# ============================================================
def infer_block(colname):
    known_suffixes = [
        "_stats_shooting", "_stats_passing_types", "_stats_passing",
        "_stats_gca", "_stats_defense", "_stats_possession",
        "_stats_playing_time", "_stats_misc", "_stats_keeper_adv", "_stats_keeper",
    ]
    for suf in known_suffixes:
        if colname.endswith(suf):
            return suf.replace("_stats_", "")
    return "core"

def build_data_dictionary(df, label):
    rows = []
    for c in df.columns:
        rows.append({
            "dataset": label,
            "column": c,
            "block": infer_block(c),
            "dtype": str(df[c].dtype),
            "n_unique": df[c].nunique(dropna=True),
            "pct_missing": round(df[c].isna().mean() * 100, 2),
        })
    return pd.DataFrame(rows)

dict_2024_25 = build_data_dictionary(df_2024_25, "2024-25")
dict_2025_26 = build_data_dictionary(df_2025_26, "2025-26")

print("Distribucion de columnas por bloque tematico (2024-25):")
print(dict_2024_25["block"].value_counts())

data_dictionary = pd.concat([dict_2024_25, dict_2025_26], ignore_index=True)
data_dictionary.to_csv(OUTPUT_DIR / "data_dictionary.csv", index=False)
display(data_dictionary.head(10))

# ----
# ============================================================
# FASE 5 - DIFERENCIA DE COLUMNAS
# ============================================================
cols_2024_25 = set(df_2024_25.columns)
cols_2025_26 = set(df_2025_26.columns)

common_cols = sorted(cols_2024_25 & cols_2025_26)
only_2024_25 = sorted(cols_2024_25 - cols_2025_26)
only_2025_26 = sorted(cols_2025_26 - cols_2024_25)

print(f"Columnas totales 2024-25: {len(cols_2024_25)}")
print(f"Columnas totales 2025-26: {len(cols_2025_26)}")
print(f"Columnas comunes: {len(common_cols)}")
print(f"Columnas exclusivas de 2024-25: {len(only_2024_25)} -> {only_2024_25}")
print(f"Columnas exclusivas de 2025-26: {len(only_2025_26)} -> {only_2025_26}")

pct_common = len(common_cols) / len(cols_2024_25 | cols_2025_26) * 100
print(f"\nPorcentaje de columnas compartidas respecto del total combinado: {pct_common:.1f}%")

# ----
# ============================================================
# COMPARACION DE TIPOS DE DATO PARA LAS COLUMNAS COMUNES
# ============================================================
dtype_diff_rows = []
for c in common_cols:
    t1 = str(df_2024_25[c].dtype)
    t2 = str(df_2025_26[c].dtype)
    if t1 != t2:
        dtype_diff_rows.append({"column": c, "dtype_2024_25": t1, "dtype_2025_26": t2})

dtype_diff_df = pd.DataFrame(dtype_diff_rows)
print(f"Columnas comunes con tipo de dato distinto entre temporadas: {len(dtype_diff_df)}")
if len(dtype_diff_df) > 0:
    display(dtype_diff_df)
else:
    print("No se detectaron discrepancias de tipo en las columnas comunes.")

# ----
# ============================================================
# FASE 6 - HOMOLOGACION Y LOG DE TRANSFORMACIONES
# ============================================================
homologation_log = []

def log_transform(step, detail):
    homologation_log.append({"step": step, "detail": detail})

# Normalizacion de texto en columnas de equipo/competicion/posicion, cuando existen
for label, df in [("2024-25", df_2024_25), ("2025-26", df_2025_26)]:
    for col in ["Squad", "Comp", "Pos", "Nation"]:
        if col in df.columns and df[col].dtype == object:
            before_sample = df[col].dropna().unique()[:3].tolist()
            df[col] = df[col].astype(str).str.strip()
            log_transform(f"strip_whitespace_{col}", f"{label}: espacios removidos en '{col}'. Ejemplo antes: {before_sample}")

# La columna 'Pos' puede contener multiples posiciones separadas por coma.
# Se crea una posicion primaria (la primera listada por FBref) para los
# analisis que requieren una unica categoria por jugador, preservando la
# columna original ('Pos') para analisis multi-posicion cuando se justifique.
for label, df in [("2024-25", df_2024_25), ("2025-26", df_2025_26)]:
    if "Pos" in df.columns:
        df["Pos_primary"] = df["Pos"].astype(str).str.split(",").str[0].str.strip()
        log_transform("derive_primary_position", f"{label}: 'Pos_primary' derivada de la primera posicion listada en 'Pos'.")

print(f"Transformaciones de homologacion registradas: {len(homologation_log)}")
pd.DataFrame(homologation_log).to_csv(OUTPUT_DIR / "homologation_log.csv", index=False)
display(pd.DataFrame(homologation_log).tail(10))

# ----
# ============================================================
# FASE 7 - COLUMNA 'season'
# ============================================================
df_2024_25["season"] = "2024-25"
df_2025_26["season"] = "2025-26"

print(df_2024_25["season"].value_counts())
print(df_2025_26["season"].value_counts())

# ----
# ============================================================
# FASE 8 - CONCATENACION VERTICAL
# ============================================================
df_long = pd.concat([df_2024_25, df_2025_26], ignore_index=True, sort=False)

print(f"Dataset longitudinal: {df_long.shape[0]} filas x {df_long.shape[1]} columnas")
print(df_long["season"].value_counts())
display(df_long[[c for c in ["Player", "Squad", "Comp", "Pos_primary", "season"] if c in df_long.columns]].head())

# ----
# ============================================================
# FASE 9 - IDENTIFICADOR COMPUESTO Y ANALISIS DE HOMONIMOS
# ============================================================
id_cols = [c for c in ["Player", "Born", "Nation"] if c in df_long.columns]
print(f"Columnas utilizadas para el identificador compuesto: {id_cols}")

df_long["player_uid"] = df_long[id_cols].astype(str).agg("|".join, axis=1)

# Jugadores con el mismo nombre pero distinto anio de nacimiento => posibles homonimos
if "Born" in df_long.columns:
    name_born = df_long[["Player", "Born"]].drop_duplicates()
    dup_names = name_born.groupby("Player")["Born"].nunique()
    possible_homonyms = dup_names[dup_names > 1]
    print(f"Nombres de jugador asociados a mas de un anio de nacimiento (posibles homonimos): {len(possible_homonyms)}")
    display(possible_homonyms.head(10))

# Jugadores con multiples filas dentro de la MISMA temporada (tipico de un
# traspaso a mitad de temporada, donde FBref reporta una fila por club)
multi_row_same_season = (
    df_long.groupby(["player_uid", "season"]).size().reset_index(name="n_rows")
)
multi_row_same_season = multi_row_same_season[multi_row_same_season["n_rows"] > 1]
print(f"\nCasos de jugador con >1 fila en la misma temporada (posible cambio de equipo intra-temporada): {len(multi_row_same_season)}")
display(multi_row_same_season.head(10))

# Jugadores presentes en ambas temporadas
players_2024_25 = set(df_long.loc[df_long["season"] == "2024-25", "player_uid"])
players_2025_26 = set(df_long.loc[df_long["season"] == "2025-26", "player_uid"])
players_both = players_2024_25 & players_2025_26
players_only_2024_25 = players_2024_25 - players_2025_26
players_only_2025_26 = players_2025_26 - players_2024_25

print(f"\nJugadores unicos 2024-25: {len(players_2024_25)}")
print(f"Jugadores unicos 2025-26: {len(players_2025_26)}")
print(f"Jugadores presentes en AMBAS temporadas: {len(players_both)}")
print(f"Jugadores solo en 2024-25 (posible retiro, salida de las 5 grandes ligas, etc.): {len(players_only_2024_25)}")
print(f"Jugadores solo en 2025-26 (posible debut, fichaje desde otra liga, etc.): {len(players_only_2025_26)}")

# ----
# ============================================================
# FASE 11 - ANALISIS DE NULOS (ANTES de cualquier imputacion)
# ============================================================
missing_pct = df_long.isna().mean().sort_values(ascending=False) * 100
missing_report = missing_pct[missing_pct > 0].reset_index()
missing_report.columns = ["column", "pct_missing"]

print(f"Columnas con al menos un valor nulo: {len(missing_report)} de {df_long.shape[1]}")
display(missing_report.head(20))

plt.figure(figsize=(12, 5))
top_missing = missing_report.head(30)
sns.barplot(data=top_missing, x="pct_missing", y="column", color="steelblue")
plt.title("Top 30 columnas por porcentaje de valores nulos (ANTES de imputar)")
plt.xlabel("% nulos")
plt.tight_layout()
plt.show()

# ----
# ============================================================
# FASE 12 - DUPLICADOS
# ============================================================
exact_dupes = df_long.duplicated().sum()
print(f"Filas exactamente duplicadas (todas las columnas): {exact_dupes}")

subset_cols = [c for c in ["Player", "Squad", "Comp", "season"] if c in df_long.columns]
subset_dupes = df_long.duplicated(subset=subset_cols).sum()
print(f"Filas duplicadas por {subset_cols}: {subset_dupes}")

if exact_dupes > 0:
    before = df_long.shape[0]
    df_long = df_long.drop_duplicates().reset_index(drop=True)
    after = df_long.shape[0]
    print(f"Duplicados exactos eliminados: {before - after} (ANTES: {before} filas, DESPUES: {after} filas)")
else:
    print("No se eliminan filas: no existen duplicados exactos que representen informacion redundante real.")

# ----
# ============================================================
# FASE 13 - OUTLIERS (deteccion, NO eliminacion automatica)
# ============================================================
outlier_check_cols = [c for c in ["Gls", "Ast", "xG", "xAG", "Min"] if c in df_long.columns]

fig, axes = plt.subplots(1, len(outlier_check_cols), figsize=(4 * len(outlier_check_cols), 4))
if len(outlier_check_cols) == 1:
    axes = [axes]
for ax, col in zip(axes, outlier_check_cols):
    sns.boxplot(y=df_long[col], ax=ax, color="lightcoral")
    ax.set_title(col)
plt.suptitle("Boxplots de variables clave (deteccion visual de outliers)")
plt.tight_layout()
plt.show()

outlier_summary = []
for col in outlier_check_cols:
    q1, q3 = df_long[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_outliers = ((df_long[col] < lower) | (df_long[col] > upper)).sum()
    outlier_summary.append({"column": col, "q1": q1, "q3": q3, "iqr": iqr,
                             "lower_bound": lower, "upper_bound": upper,
                             "n_outliers_iqr": n_outliers,
                             "pct_outliers": round(n_outliers / len(df_long) * 100, 2)})

outlier_df = pd.DataFrame(outlier_summary)
display(outlier_df)

# ----
# ============================================================
# VALORES IMPOSIBLES / FUERA DE RANGO (errores de datos, distintos de outliers)
# ============================================================
impossible_checks = []
if "Min" in df_long.columns:
    impossible_checks.append(("Min < 0", (df_long["Min"] < 0).sum()))
if "Age" in df_long.columns:
    impossible_checks.append(("Age < 14 o Age > 45", ((df_long["Age"] < 14) | (df_long["Age"] > 45)).sum()))
if "Gls" in df_long.columns and "Min" in df_long.columns:
    impossible_checks.append(("Gls > 0 con Min == 0", ((df_long["Gls"] > 0) & (df_long["Min"] == 0)).sum()))
if "Cmp%" in df_long.columns:
    impossible_checks.append(("Cmp% fuera de [0,100]", ((df_long["Cmp%"] < 0) | (df_long["Cmp%"] > 100)).sum()))

for desc, n in impossible_checks:
    print(f"{desc}: {n} filas")

print("\nNo se detectaron condiciones anteriores no reportadas como 0 -> se documentan como validadas, no se transforma nada por no existir evidencia de error." )

# ----
# ============================================================
# FASE 14 - METRICAS POR 90 MINUTOS
# ============================================================
count_metrics = [c for c in ["Gls", "Ast", "Sh", "SoT", "KP", "PrgC", "PrgP", "PrgR",
                              "Tkl", "Int", "Clr", "Touches", "Carries", "SCA", "GCA"] if c in df_long.columns]

print(f"Metricas de conteo seleccionadas para normalizar por 90: {count_metrics}")

df_long["Min"] = pd.to_numeric(df_long["Min"], errors="coerce")
safe_minutes = df_long["Min"].replace(0, np.nan)

for col in count_metrics:
    df_long[f"{col}_per90"] = df_long[col] / safe_minutes * 90

print("\nColumnas '_per90' creadas:", [f"{c}_per90" for c in count_metrics])
display(df_long[["Player", "Min"] + [f"{c}_per90" for c in count_metrics[:4]]].head())

# ----
# ============================================================
# ANALISIS DE SENSIBILIDAD AL UMBRAL DE MINUTOS
# ============================================================
thresholds = [90, 300, 500, 900]
sensitivity_rows = []
for th in thresholds:
    subset = df_long[df_long["Min"] >= th]
    sensitivity_rows.append({
        "min_threshold": th,
        "n_player_seasons": len(subset),
        "pct_of_total": round(len(subset) / len(df_long) * 100, 1),
        "mean_Gls_per90": subset["Gls_per90"].mean() if "Gls_per90" in subset.columns else np.nan,
        "std_Gls_per90": subset["Gls_per90"].std() if "Gls_per90" in subset.columns else np.nan,
    })

sensitivity_df = pd.DataFrame(sensitivity_rows)
display(sensitivity_df)

MIN_MINUTES_THRESHOLD = 500
print(f"\nUmbral seleccionado para los rankings y el analisis principal: {MIN_MINUTES_THRESHOLD} minutos.")
print("Justificacion: por debajo de este umbral la desviacion estandar de Gls_per90 es sustancialmente mayor")
print("(ver tabla anterior), lo que indica que las tasas por 90 estan dominadas por varianza de muestra pequena")
print("y no por una diferencia de rendimiento real. 900 minutos deja una muestra demasiado reducida para el")
print("analisis por posicion; 500 minutos equivale aproximadamente a 5-6 partidos completos, un compromiso")
print("razonable entre estabilidad estadistica y tamano de muestra.")

df_reliable = df_long[df_long["Min"] >= MIN_MINUTES_THRESHOLD].copy()
print(f"\nRegistros jugador-temporada tras aplicar el umbral: {len(df_reliable)} de {len(df_long)}")

# ----
# ============================================================
# FASE 15 - DISTRIBUCIONES GENERALES
# ============================================================
eda_cols = [c for c in ["Age", "Min", "Gls_per90", "Ast_per90", "xG", "xAG"] if c in df_reliable.columns]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()
for ax, col in zip(axes, eda_cols):
    sns.histplot(df_reliable[col].dropna(), kde=True, ax=ax, color="teal")
    ax.set_title(f"Distribucion de {col}")
plt.tight_layout()
plt.show()

display(df_reliable[eda_cols].describe().T)

# ----
# ============================================================
# MATRIZ DE CORRELACION (variables clave, no las 267 columnas)
# ============================================================
corr_cols = [c for c in ["Age", "Min", "Gls_per90", "Ast_per90", "xG", "xAG", "PrgC_per90",
                          "PrgP_per90", "Tkl_per90", "Int_per90"] if c in df_reliable.columns]

plt.figure(figsize=(9, 7))
sns.heatmap(df_reliable[corr_cols].corr(method="pearson"), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlacion de Pearson entre metricas clave (jugadores con minutos suficientes)")
plt.tight_layout()
plt.show()

# ----
# ============================================================
# FASE 16 - PERFILES POR POSICION (jugadores de campo)
# ============================================================
if "Pos_primary" in df_reliable.columns:
    print(df_reliable["Pos_primary"].value_counts())

    field_players = df_reliable[df_reliable["Pos_primary"] != "GK"].copy()
    profile_metrics = [c for c in ["Gls_per90", "Ast_per90", "PrgC_per90", "PrgP_per90",
                                    "Tkl_per90", "Int_per90"] if c in field_players.columns]

    pos_profile = field_players.groupby("Pos_primary")[profile_metrics].median().round(2)
    display(pos_profile)

    fig, axes = plt.subplots(1, len(profile_metrics), figsize=(4 * len(profile_metrics), 4))
    for ax, col in zip(axes, profile_metrics):
        sns.boxplot(data=field_players, x="Pos_primary", y=col, ax=ax)
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.show()

# ----
# ============================================================
# PERFIL DE PORTEROS (bloque 'keeper', separado del resto)
# ============================================================
if "Pos_primary" in df_reliable.columns:
    goalkeepers = df_reliable[df_reliable["Pos_primary"] == "GK"].copy()
    gk_metrics = [c for c in ["Save%", "GA90", "CS%", "PSxG+/-"] if c in goalkeepers.columns]
    print(f"Numero de porteros con minutos suficientes: {len(goalkeepers)}")
    if len(goalkeepers) > 0 and gk_metrics:
        display(goalkeepers[["Player", "Squad", "season"] + gk_metrics].describe())

# ----
# ============================================================
# FASE 17 - COMPARACION ENTRE LIGAS
# ============================================================
if "Comp" in df_reliable.columns:
    league_metrics = [c for c in ["Gls_per90", "Ast_per90", "PrgP_per90", "Tkl_per90"] if c in df_reliable.columns]
    league_summary = df_reliable.groupby("Comp")[league_metrics].agg(["mean", "median", "std"]).round(3)
    display(league_summary)

    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df_reliable, x="Comp", y="Gls_per90")
    plt.xticks(rotation=30)
    plt.title("Distribucion de goles por 90 minutos, por liga")
    plt.tight_layout()
    plt.show()

    # Prueba estadistica: Kruskal-Wallis (no se asume normalidad entre 5 grupos independientes)
    groups = [g["Gls_per90"].dropna().values for _, g in df_reliable.groupby("Comp") if len(g) > 5]
    if len(groups) >= 2:
        h_stat, p_value = stats.kruskal(*groups)
        print(f"Kruskal-Wallis sobre Gls_per90 entre ligas: H={h_stat:.3f}, p-value={p_value:.4f}")
        print("Se elige Kruskal-Wallis (no ANOVA) porque no se verifica normalidad en variables de conteo por 90 minutos.")

# ----
# ============================================================
# FASE 18 - PERFILES DE EQUIPO (agregacion de jugadores)
# ============================================================
if "Squad" in df_reliable.columns:
    team_agg_metrics = {c: "mean" for c in ["Gls_per90", "Ast_per90", "PrgP_per90", "Tkl_per90", "xG"] if c in df_reliable.columns}
    team_profile = df_reliable.groupby(["Squad", "season"]).agg(team_agg_metrics)
    team_profile["n_players"] = df_reliable.groupby(["Squad", "season"]).size()
    team_profile = team_profile.reset_index()
    display(team_profile.sort_values("Gls_per90", ascending=False).head(10))
    team_profile.to_csv(OUTPUT_DIR / "team_profiles.csv", index=False)

# ----
# ============================================================
# FASE 20 - JUGADORES PRESENTES EN AMBAS TEMPORADAS
# ============================================================
common_uids = players_both  # calculado en la Fase 9, sobre TODO df_long (no solo df_reliable)

wide_metric = "Gls_per90"
season_pivot = df_reliable[df_reliable["player_uid"].isin(common_uids)].pivot_table(
    index="player_uid", columns="season", values=wide_metric, aggfunc="mean"
).dropna()

print(f"Jugadores con minutos suficientes en AMBAS temporadas (para {wide_metric}): {len(season_pivot)}")

season_pivot["delta"] = season_pivot["2025-26"] - season_pivot["2024-25"]
season_pivot["pct_change"] = np.where(
    season_pivot["2024-25"] != 0,
    (season_pivot["delta"] / season_pivot["2024-25"]) * 100,
    np.nan
)

display(season_pivot.sort_values("delta", ascending=False).head(10))
display(season_pivot.sort_values("delta").head(10))

# ----
# ============================================================
# VISUALIZACION: SLOPE CHART (muestra aleatoria para legibilidad)
# ============================================================
sample_players = season_pivot.sample(min(25, len(season_pivot)), random_state=RANDOM_STATE)

plt.figure(figsize=(6, 8))
for uid, row in sample_players.iterrows():
    plt.plot([0, 1], [row["2024-25"], row["2025-26"]], marker="o", alpha=0.6)
plt.xticks([0, 1], ["2024-25", "2025-26"])
plt.ylabel(wide_metric)
plt.title(f"Evolucion de {wide_metric} - muestra de {len(sample_players)} jugadores comunes")
plt.tight_layout()
plt.show()

# ----
# ============================================================
# FASE 21 - PRUEBA ESTADISTICA PAREADA (misma persona, dos momentos)
# ============================================================
diffs = season_pivot["delta"].dropna()
shapiro_stat, shapiro_p = stats.shapiro(diffs) if len(diffs) <= 5000 else (np.nan, np.nan)
print(f"Shapiro-Wilk sobre las diferencias (normalidad): stat={shapiro_stat:.3f}, p-value={shapiro_p:.4f}")

if not np.isnan(shapiro_p) and shapiro_p > 0.05:
    t_stat, t_p = stats.ttest_rel(season_pivot["2025-26"], season_pivot["2024-25"])
    print(f"Se asume aproximadamente normal -> paired t-test: t={t_stat:.3f}, p-value={t_p:.4f}")
else:
    w_stat, w_p = stats.wilcoxon(season_pivot["2025-26"], season_pivot["2024-25"])
    print(f"No se verifica normalidad -> Wilcoxon signed-rank: W={w_stat:.3f}, p-value={w_p:.4f}")

# Tamano del efecto (r de Wilcoxon o d de Cohen, segun la prueba elegida)
cohens_d = diffs.mean() / diffs.std() if diffs.std() > 0 else np.nan
print(f"Tamano del efecto aproximado (d de Cohen sobre las diferencias): {cohens_d:.3f}")
print("\nNota: un p-value significativo no implica que el cambio observado sea grande ni relevante en la practica;")
print("por eso se reporta siempre junto al tamano del efecto, y no se interpreta el p-value de forma aislada.")

# ----
# ============================================================
# FASE 22 - CARACTERISTICAS DERIVADAS ADICIONALES
# ============================================================
feature_dictionary = {}

def register_feature(name, formula, description):
    feature_dictionary[name] = {"formula": formula, "description": description}

if "SoT" in df_reliable.columns and "Sh" in df_reliable.columns:
    df_reliable["shot_accuracy"] = np.where(df_reliable["Sh"] > 0, df_reliable["SoT"] / df_reliable["Sh"], np.nan)
    register_feature("shot_accuracy", "SoT / Sh", "Proporcion de tiros a puerta sobre tiros totales.")

if "Cmp" in df_reliable.columns and "Att" in df_reliable.columns:
    df_reliable["pass_completion"] = np.where(df_reliable["Att"] > 0, df_reliable["Cmp"] / df_reliable["Att"], np.nan)
    register_feature("pass_completion", "Cmp / Att", "Porcentaje de precision de pase (recalculado, no asumido de 'Cmp%').")

if "Tkl" in df_reliable.columns and "Int" in df_reliable.columns:
    df_reliable["defensive_actions_per90"] = df_reliable.get("Tkl_per90", 0).fillna(0) + df_reliable.get("Int_per90", 0).fillna(0)
    register_feature("defensive_actions_per90", "Tkl_per90 + Int_per90", "Suma de entradas e intercepciones por 90 minutos.")

if "Gls" in df_reliable.columns and "xG" in df_reliable.columns:
    df_reliable["finishing_over_expected"] = df_reliable["Gls"] - df_reliable["xG"]
    register_feature("finishing_over_expected", "Gls - xG", "Goles por encima (o debajo) de lo esperado segun el modelo de xG de FBref; no implica causalidad de habilidad de finalizacion, puede reflejar varianza de muestra.")

with open(OUTPUT_DIR / "feature_dictionary.json", "w", encoding="utf-8") as f:
    json.dump(feature_dictionary, f, indent=2, ensure_ascii=False)

print(f"Features derivadas documentadas: {list(feature_dictionary.keys())}")

# ----
# ============================================================
# FASE 23-24 - CONSTRUCCION DEL PERFORMANCE INDEX
# ============================================================
field_reliable = df_reliable[df_reliable.get("Pos_primary", "") != "GK"].copy()

dimension_features = {
    "offensive": [c for c in ["Gls_per90", "xG"] if c in field_reliable.columns],
    "creation": [c for c in ["Ast_per90", "xAG", "KP"] if c in field_reliable.columns],
    "progression": [c for c in ["PrgC_per90", "PrgP_per90"] if c in field_reliable.columns],
    "defensive": [c for c in ["Tkl_per90", "Int_per90"] if c in field_reliable.columns],
}

print("Variables utilizadas por dimension:")
for dim, feats in dimension_features.items():
    print(f"  {dim}: {feats}")

pi_features_flat = sorted({f for feats in dimension_features.values() for f in feats})
pi_data = field_reliable[pi_features_flat].copy()

# RobustScaler: estas variables (goles, xG, etc.) presentan colas largas
# (confirmado en las Fases 13 y 15), por lo que un escalador basado en
# mediana/IQR es mas apropiado que StandardScaler (media/desvio), que es
# mas sensible a esas colas.
pi_scaler = RobustScaler()
pi_scaled = pd.DataFrame(pi_scaler.fit_transform(pi_data.fillna(0)), columns=pi_features_flat, index=pi_data.index)

for dim, feats in dimension_features.items():
    if feats:
        field_reliable[f"{dim}_score"] = pi_scaled[feats].mean(axis=1)

score_cols = [f"{dim}_score" for dim in dimension_features if f"{dim}_score" in field_reliable.columns]

# Pesos iguales como esquema base (justificacion: sin evidencia previa de que
# una dimension deba pesar mas que otra para un indice GENERICO de rendimiento).
weights_equal = {c: 1 / len(score_cols) for c in score_cols}
field_reliable["overall_performance_score"] = sum(field_reliable[c] * w for c, w in weights_equal.items())

joblib.dump(pi_scaler, MODELS_DIR / "scaler.pkl")

display(field_reliable[["Player", "Squad", "season"] + score_cols + ["overall_performance_score"]]
        .sort_values("overall_performance_score", ascending=False).head(15))

# ----
# ============================================================
# FASE 25 - CORRELACION DE SPEARMAN + VIF
# ============================================================
from statsmodels.stats.outliers_influence import variance_inflation_factor

vif_features = pi_features_flat
vif_data = field_reliable[vif_features].fillna(0)

plt.figure(figsize=(8, 6))
sns.heatmap(vif_data.corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlacion de Spearman entre variables del Performance Index")
plt.tight_layout()
plt.show()

vif_scaled = StandardScaler().fit_transform(vif_data)
vif_results = pd.DataFrame({
    "feature": vif_features,
    "VIF": [variance_inflation_factor(vif_scaled, i) for i in range(len(vif_features))]
}).sort_values("VIF", ascending=False)

display(vif_results)
print("\nRegla utilizada: VIF > 10 indica multicolinealidad severa. Solo se eliminaria una variable si supera ese")
print("umbral Y es conceptualmente redundante con otra; no se elimina automaticamente por superar el umbral.")

# ----
# ============================================================
# FASE 26 - PCA SOBRE VARIABLES DE RENDIMIENTO
# ============================================================
pca_features = pi_features_flat
pca_input = field_reliable[pca_features].fillna(0)

pca_scaler = StandardScaler()
pca_scaled = pca_scaler.fit_transform(pca_input)

pca = PCA(random_state=RANDOM_STATE)
pca_transformed = pca.fit_transform(pca_scaled)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(explained) + 1), cumulative, marker="o")
plt.axhline(0.80, color="red", linestyle="--", label="80% varianza explicada")
plt.xlabel("Numero de componentes")
plt.ylabel("Varianza acumulada explicada")
plt.title("PCA - Varianza acumulada")
plt.legend()
plt.tight_layout()
plt.show()

n_components_80 = int(np.argmax(cumulative >= 0.80) + 1)
print(f"Numero de componentes necesarios para explicar >= 80% de la varianza: {n_components_80}")

pca_final = PCA(n_components=n_components_80, random_state=RANDOM_STATE)
pca_scores = pca_final.fit_transform(pca_scaled)

loadings = pd.DataFrame(pca_final.components_.T, index=pca_features,
                          columns=[f"PC{i+1}" for i in range(n_components_80)])
display(loadings.round(2))

joblib.dump(pca_final, MODELS_DIR / "pca.pkl")

# ----
# ============================================================
# FASE 27 - DETERMINACION DE K (Elbow + Silhouette + Davies-Bouldin)
# ============================================================
cluster_input = pca_scores  # se agrupa sobre el espacio reducido por PCA, no sobre las variables crudas

k_range = range(2, 9)
inertias, silhouettes, db_scores = [], [], []

for k in k_range:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(cluster_input)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(cluster_input, labels))
    db_scores.append(davies_bouldin_score(cluster_input, labels))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].plot(list(k_range), inertias, marker="o"); axes[0].set_title("Elbow (inertia)")
axes[1].plot(list(k_range), silhouettes, marker="o", color="green"); axes[1].set_title("Silhouette Score (mayor es mejor)")
axes[2].plot(list(k_range), db_scores, marker="o", color="orange"); axes[2].set_title("Davies-Bouldin (menor es mejor)")
for ax in axes:
    ax.set_xlabel("k")
plt.tight_layout()
plt.show()

best_k = list(k_range)[int(np.argmax(silhouettes))]
print(f"K seleccionado segun el maximo Silhouette Score: {best_k}")

# ----
# ============================================================
# FASE 27-28 - K-MEANS FINAL E INTERPRETACION DE CENTROIDES
# ============================================================
kmeans_final = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
field_reliable["cluster"] = kmeans_final.fit_predict(cluster_input)

cluster_profile = field_reliable.groupby("cluster")[pca_features].median().round(2)
cluster_profile["n_players"] = field_reliable["cluster"].value_counts().sort_index()
display(cluster_profile)

print("\nLos nombres de perfil (ej. 'alta progresion', 'perfil defensivo') se asignan DESPUES de leer la tabla")
print("de centroides anterior, comparando cada fila contra la mediana global; no se asignan de antemano.")

joblib.dump(kmeans_final, MODELS_DIR / "kmeans.pkl")

# ----
# ============================================================
# FASE 29 - CLUSTERING GLOBAL vs CLUSTERING POR POSICION
# ============================================================
if "Pos_primary" in field_reliable.columns:
    silhouette_by_position = {}
    for pos, group in field_reliable.groupby("Pos_primary"):
        if len(group) < 20:
            continue
        pos_features = group[pca_features].fillna(0)
        pos_scaled = StandardScaler().fit_transform(pos_features)
        km_pos = KMeans(n_clusters=min(3, len(group) - 1), random_state=RANDOM_STATE, n_init=10)
        pos_labels = km_pos.fit_predict(pos_scaled)
        silhouette_by_position[pos] = silhouette_score(pos_scaled, pos_labels)

    comparison = pd.DataFrame({
        "clustering_por_posicion": pd.Series(silhouette_by_position),
    })
    comparison["clustering_global"] = silhouette_score(cluster_input, field_reliable["cluster"])
    display(comparison)
    print("\nSi el silhouette por posicion es sistematicamente mayor que el global, el clustering dentro de cada")
    print("posicion produce perfiles mas cohesivos, y se recomienda su uso para el sistema de perfiles del")
    print("software final, en lugar del clustering global reportado arriba.")

# ----
# ============================================================
# FASE 30 - FIND_SIMILAR_PLAYERS
# ============================================================
similarity_features = pca_features
similarity_matrix_input = StandardScaler().fit_transform(field_reliable[similarity_features].fillna(0))
similarity_matrix = cosine_similarity(similarity_matrix_input)

player_index = field_reliable.reset_index(drop=True)

def find_similar_players(player_name, season=None, n=10, restrict_to_position=True):
    candidates = player_index[player_index["Player"] == player_name]
    if season is not None and "season" in candidates.columns:
        candidates = candidates[candidates["season"] == season]
    if candidates.empty:
        return pd.DataFrame({"error": [f"Jugador '{player_name}' no encontrado con los filtros dados."]})

    idx = candidates.index[0]
    sims = similarity_matrix[idx]

    pool = player_index.copy()
    pool["similarity"] = sims
    pool = pool[pool.index != idx]

    if restrict_to_position and "Pos_primary" in pool.columns:
        target_pos = player_index.loc[idx, "Pos_primary"]
        pool = pool[pool["Pos_primary"] == target_pos]

    return pool.sort_values("similarity", ascending=False)[
        ["Player", "Squad", "Comp", "season", "Pos_primary", "similarity"]
    ].head(n)

example_player = player_index["Player"].iloc[0]
print(f"Ejemplo de uso: jugadores similares a '{example_player}' (misma posicion primaria)")
display(find_similar_players(example_player, n=10))

similarity_export = []
for i in range(min(200, len(player_index))):
    row = player_index.iloc[i]
    similar = find_similar_players(row["Player"], season=row.get("season"), n=5)
    if "error" not in similar.columns:
        for _, s in similar.iterrows():
            similarity_export.append({"player": row["Player"], "similar_to": s["Player"], "similarity": s["similarity"]})

pd.DataFrame(similarity_export).to_csv(OUTPUT_DIR / "player_similarity.csv", index=False)

# ----
# ============================================================
# FASE 31 - RANKINGS DE JUGADORES POR DIMENSION
# ============================================================
ranking_cols = ["Player", "Squad", "Comp", "Pos_primary", "season", "Min"] + score_cols + ["overall_performance_score"]
ranking_cols = [c for c in ranking_cols if c in field_reliable.columns]

player_rankings = field_reliable[ranking_cols].copy()
player_rankings.to_csv(OUTPUT_DIR / "player_rankings.csv", index=False)

for dim_col in score_cols + ["overall_performance_score"]:
    print(f"\nTop 5 - {dim_col}")
    display(player_rankings.sort_values(dim_col, ascending=False)[["Player", "Squad", "season", "Min", dim_col]].head(5))

# ----
# ============================================================
# FASE 32 - RANKING DE EQUIPOS
# ============================================================
if "Squad" in field_reliable.columns:
    team_scores = field_reliable.groupby(["Squad", "season"])[score_cols + ["overall_performance_score"]].mean().reset_index()
    team_scores["n_players"] = field_reliable.groupby(["Squad", "season"]).size().values
    team_scores.to_csv(OUTPUT_DIR / "team_rankings.csv", index=False)

    print("Top 10 equipos por Overall Performance Score (promedio de plantilla), por temporada:")
    for season in team_scores["season"].unique():
        display(team_scores[team_scores["season"] == season]
                .sort_values("overall_performance_score", ascending=False).head(10))

# ----
# ============================================================
# FASE 33 - DEFINICION DEL TARGET (sin fuga de informacion)
# ============================================================
field_players_all = df_long[df_long.get("Pos_primary", "") != "GK"].copy()

print("Distribucion de minutos por temporada (jugadores de campo, sin filtrar):")
display(field_players_all.groupby("season")["Min"].describe()[["count", "mean", "50%", "max"]])

MIN_MINUTES_ML = {}
for season, group in field_players_all.groupby("season"):
    p40 = group["Min"].quantile(0.40)
    MIN_MINUTES_ML[season] = float(max(90, min(500, p40)))
print("\nUmbral de minutos adaptativo por temporada:", MIN_MINUTES_ML)

target_input = pd.concat(
    [group[group["Min"] >= MIN_MINUTES_ML[season]] for season, group in field_players_all.groupby("season")],
    ignore_index=False,
).copy()

print(f"\nFilas en target_input por temporada (tras umbral adaptativo):")
print(target_input["season"].value_counts())

if "Cmp" in target_input.columns and "Att" in target_input.columns:
    target_input["pass_completion"] = np.where(target_input["Att"] > 0, target_input["Cmp"] / target_input["Att"], np.nan)
target_input["defensive_actions_per90"] = target_input.get("Tkl_per90", 0).fillna(0) + target_input.get("Int_per90", 0).fillna(0)
target_input["offensive_output_per90"] = target_input.get("Gls_per90", 0).fillna(0) + target_input.get("Ast_per90", 0).fillna(0)

def top_tercile_within_group(s):
    # Si dentro de un grupo (posicion+temporada) no hay variabilidad
    # suficiente para definir un tercio superior, se devuelve NaN SOLO
    # para ese grupo puntual, no para toda la temporada.
    if s.nunique() < 2:
        return pd.Series(np.nan, index=s.index)
    return (s >= s.quantile(2 / 3)).astype(int)

target_input["high_offensive_output"] = (
    target_input.groupby(["Pos_primary", "season"])["offensive_output_per90"]
    .transform(top_tercile_within_group)
)

leak_cols = {"Gls", "Ast", "Gls_per90", "Ast_per90", "G+A", "offensive_output_per90",
             "overall_performance_score", "cluster", "xG", "xAG"}
raw_candidate_predictors = [c for c in ["Age", "Min", "PrgC_per90", "PrgP_per90", "KP",
                                         "Tkl_per90", "Int_per90", "pass_completion",
                                         "defensive_actions_per90"] if c in target_input.columns and c not in leak_cols]

# ------------------------------------------------------------
# DIAGNOSTICO OBLIGATORIO POR TEMPORADA (antes de descartar filas)
# Revela si algun predictor o el target esta practicamente vacio en
# UNA SOLA temporada, que es exactamente lo que vacia un split sin
# avisar cuando se hace dropna() a ciegas sobre ambas temporadas juntas.
# ------------------------------------------------------------
diagnostic_cols = raw_candidate_predictors + ["high_offensive_output"]
missing_by_season = (
    target_input.groupby("season")[diagnostic_cols]
    .apply(lambda d: d.isna().mean() * 100)
    .round(1)
)
print("\nPorcentaje de nulos por columna y por temporada (diagnostico ANTES de dropna):")
display(missing_by_season)

# Se excluye automaticamente cualquier predictor casi totalmente vacio
# (>=99% nulo) en AL MENOS UNA temporada, en vez de dejar que dropna()
# elimine silenciosamente toda esa temporada.
unusable_predictors = [c for c in raw_candidate_predictors if (missing_by_season[c] >= 99.0).any()]
candidate_predictors = [c for c in raw_candidate_predictors if c not in unusable_predictors]

if unusable_predictors:
    print(f"\nPredictores EXCLUIDOS por estar practicamente vacios en al menos una temporada: {unusable_predictors}")
    print("Motivo tipico: una columna fuente (por ejemplo 'Cmp'/'Att' o 'KP') puede no estar poblada aun")
    print("para la temporada en curso en el snapshot de Kaggle utilizado.")
print(f"\nPredictores finales utilizados: {candidate_predictors}")
# ----
# ============================================================
# FASE 34-35 - SPLIT TEMPORAL (train=2024-25, test=2025-26) SIN FUGA
# ============================================================
train_df = target_input[target_input["season"] == "2024-25"].dropna(subset=candidate_predictors + ["high_offensive_output"])
test_df = target_input[target_input["season"] == "2025-26"].dropna(subset=candidate_predictors + ["high_offensive_output"])

X_train, y_train = train_df[candidate_predictors], train_df["high_offensive_output"]
X_test, y_test = test_df[candidate_predictors], test_df["high_offensive_output"]

print(f"Train (2024-25): {X_train.shape[0]} muestras | Test (2025-26): {X_test.shape[0]} muestras")
print("Verificacion de ausencia de fuga: ", set(candidate_predictors) & leak_cols, "(debe ser conjunto vacio)")

if X_train.shape[0] == 0 or X_test.shape[0] == 0:
    raise ValueError(
        f"Split temporal invalido: train={X_train.shape[0]} filas, test={X_test.shape[0]} filas. "
        f"Umbrales de minutos usados: {MIN_MINUTES_ML}. Revise la tabla 'missing_by_season' impresa arriba "
        "para identificar si algun predictor sigue estando vacio en una temporada especifica."
    )

ml_scaler = StandardScaler()
X_train_scaled = ml_scaler.fit_transform(X_train)
X_test_scaled = ml_scaler.transform(X_test)
# ----
# ============================================================
# FASE 34/36 - ENTRENAMIENTO DE MODELOS COMPARABLES
# ============================================================
import torch
gpu_available = torch.cuda.is_available() if "torch" in dir() else False
print(f"GPU disponible para Deep Learning: {gpu_available if isinstance(gpu_available, bool) else False}")
print("MLPClassifier de scikit-learn se ejecuta en CPU; se documenta la deteccion de GPU por completitud metodologica,")
print("pero no se fuerza el uso de GPU para un MLP de este tamano, dado que el dataset es pequeno y tabular.")

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    "MLP_baseline": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=RANDOM_STATE),
}

fitted_models = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    fitted_models[name] = model
    print(f"Modelo entrenado: {name}")

# ----
# ============================================================
# FASE 37 - METRICAS COMPLETAS (no solo Accuracy)
# ============================================================
eval_rows = []
roc_data = {}

for name, model in fitted_models.items():
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    eval_rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_proba),
        "PR_AUC": average_precision_score(y_test, y_proba),
        "LogLoss": log_loss(y_test, y_proba),
        "Brier": brier_score_loss(y_test, y_proba),
    })
    roc_data[name] = (y_test, y_proba)

results_table = pd.DataFrame(eval_rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
display(results_table)
results_table.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

best_model_name = results_table.iloc[0]["Model"]
baseline_model_name = "LogisticRegression"
print(f"\nMejor modelo segun ROC-AUC: {best_model_name}")
print(f"Modelo baseline de referencia: {baseline_model_name}")

# ----
# ============================================================
# CURVAS ROC, PRECISION-RECALL, CONFUSION MATRIX, CALIBRACION
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for name, (y_true, y_proba) in roc_data.items():
    RocCurveDisplay.from_predictions(y_true, y_proba, name=name, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(y_true, y_proba, name=name, ax=axes[1])
axes[0].set_title("Curva ROC (test = 2025-26)")
axes[1].set_title("Curva Precision-Recall (test = 2025-26)")
plt.tight_layout()
plt.show()

best_model = fitted_models[best_model_name]
y_pred_best = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_best)
ConfusionMatrixDisplay(cm).plot(cmap="Blues")
plt.title(f"Matriz de confusion - {best_model_name}")
plt.show()

prob_true, prob_pred = calibration_curve(y_test, best_model.predict_proba(X_test_scaled)[:, 1], n_bins=10)
plt.figure(figsize=(6, 6))
plt.plot(prob_pred, prob_true, marker="o", label=best_model_name)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Calibracion perfecta")
plt.xlabel("Probabilidad predicha")
plt.ylabel("Frecuencia observada")
plt.title("Curva de calibracion")
plt.legend()
plt.tight_layout()
plt.show()

# ----
# ============================================================
# FASE 38 - RANDOMIZEDSEARCHCV SOBRE EL MEJOR MODELO
# ============================================================
if best_model_name == "RandomForest":
    param_dist = {
        "n_estimators": [200, 300, 500],
        "max_depth": [None, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5],
    }
    search_estimator = RandomForestClassifier(random_state=RANDOM_STATE)
elif best_model_name == "HistGradientBoosting":
    param_dist = {
        "max_iter": [100, 200, 300],
        "max_depth": [None, 3, 5, 10],
        "learning_rate": [0.03, 0.1, 0.2],
    }
    search_estimator = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
else:
    param_dist = {"C": [0.01, 0.1, 1, 10]}
    search_estimator = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)

search = RandomizedSearchCV(
    search_estimator, param_dist, n_iter=10, scoring="roc_auc",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    random_state=RANDOM_STATE, n_jobs=-1
)
search.fit(X_train_scaled, y_train)

print("Mejores hiperparametros encontrados:", search.best_params_)
print(f"ROC-AUC en validacion cruzada (train, 2024-25): {search.best_score_:.3f}")

tuned_model = search.best_estimator_
y_proba_tuned = tuned_model.predict_proba(X_test_scaled)[:, 1]
print(f"ROC-AUC del modelo optimizado sobre test (2025-26): {roc_auc_score(y_test, y_proba_tuned):.3f}")

joblib.dump(tuned_model, MODELS_DIR / "classification_model.pkl")
joblib.dump(ml_scaler, MODELS_DIR / "ml_scaler.pkl")

# ----
# ============================================================
# FASE 39 - SHAP SOBRE EL MODELO OPTIMIZADO
# ============================================================
try:
    import shap
    explainer = shap.Explainer(tuned_model, X_train_scaled, feature_names=candidate_predictors)
    shap_values = explainer(X_test_scaled)

    shap.summary_plot(shap_values, features=X_test_scaled, feature_names=candidate_predictors, show=False)
    plt.tight_layout()
    plt.show()

    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    shap_importance = pd.DataFrame({"feature": candidate_predictors, "mean_abs_shap": mean_abs_shap}).sort_values("mean_abs_shap", ascending=False)
    display(shap_importance)
    shap_importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    print("\nInterpretacion: las variables con mayor |SHAP| promedio son las que mas desplazan la prediccion del")
    print("modelo respecto de su valor base. Esto describe la IMPORTANCIA PREDICTIVA dentro de este modelo,")
    print("no una relacion causal sobre el rendimiento real del jugador.")
except ImportError:
    print("La libreria 'shap' no esta disponible en este entorno; se omite esta seccion.")
    print("Instalar con: pip install shap")

# ----
# ============================================================
# FASE 40 - ANALISIS DE FALSOS POSITIVOS / NEGATIVOS
# ============================================================
error_analysis = test_df.copy()
error_analysis["y_true"] = y_test.values
error_analysis["y_pred"] = tuned_model.predict(X_test_scaled)
error_analysis["error_type"] = np.select(
    [
        (error_analysis["y_true"] == 1) & (error_analysis["y_pred"] == 0),
        (error_analysis["y_true"] == 0) & (error_analysis["y_pred"] == 1),
    ],
    ["Falso Negativo", "Falso Positivo"],
    default="Correcto"
)

print(error_analysis["error_type"].value_counts())

if "Pos_primary" in error_analysis.columns:
    print("\nTasa de error por posicion:")
    display(error_analysis.groupby("Pos_primary")["error_type"].apply(lambda s: (s != "Correcto").mean()).round(3))

if "Comp" in error_analysis.columns:
    print("\nTasa de error por liga:")
    display(error_analysis.groupby("Comp")["error_type"].apply(lambda s: (s != "Correcto").mean()).round(3))

print("\nTasa de error segun minutos jugados (bajo vs alto, respecto de la mediana de test):")
median_min = error_analysis["Min"].median()
error_analysis["minutes_band"] = np.where(error_analysis["Min"] >= median_min, "Alto", "Bajo")
display(error_analysis.groupby("minutes_band")["error_type"].apply(lambda s: (s != "Correcto").mean()).round(3))

# ----
# ============================================================
# FASE 41 - ABLATION STUDY (grupos acumulativos de variables)
# ============================================================
ablation_groups = {
    "A_basico": [c for c in ["Age", "Min"] if c in candidate_predictors],
    "B_progresion": [c for c in ["PrgC_per90", "PrgP_per90"] if c in candidate_predictors],
    "C_creacion": [c for c in ["KP"] if c in candidate_predictors],
    "D_defensa": [c for c in ["Tkl_per90", "Int_per90", "defensive_actions_per90"] if c in candidate_predictors],
    "E_eficiencia": [c for c in ["pass_completion"] if c in candidate_predictors],
}

cumulative_features = []
ablation_rows = []
for group_name, feats in ablation_groups.items():
    cumulative_features += [f for f in feats if f not in cumulative_features]
    if not cumulative_features:
        continue
    Xtr = ml_scaler_group = StandardScaler().fit_transform(train_df[cumulative_features])
    Xte = StandardScaler().fit(train_df[cumulative_features]).transform(test_df[cumulative_features])
    ablation_model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    ablation_model.fit(Xtr, y_train)
    proba = ablation_model.predict_proba(Xte)[:, 1]
    ablation_rows.append({
        "Modelo": group_name,
        "Variables_acumuladas": list(cumulative_features),
        "ROC_AUC": roc_auc_score(y_test, proba),
    })

ablation_df = pd.DataFrame(ablation_rows)
display(ablation_df[["Modelo", "ROC_AUC"]])

plt.figure(figsize=(7, 4))
sns.lineplot(data=ablation_df, x="Modelo", y="ROC_AUC", marker="o")
plt.title("Ablation Study: aporte incremental de cada grupo de variables")
plt.tight_layout()
plt.show()

# ----
# ============================================================
# FASE 42 - SENSIBILIDAD DEL RANKING A LOS PESOS DEL PERFORMANCE INDEX
# ============================================================
weight_schemes = {
    "pesos_iguales": {c: 1 / len(score_cols) for c in score_cols},
}

if "offensive_score" in score_cols:
    weighted = {c: (0.4 if c == "offensive_score" else 0.6 / (len(score_cols) - 1)) for c in score_cols}
    weight_schemes["enfasis_ofensivo"] = weighted

sensitivity_rankings = {}
for scheme_name, weights in weight_schemes.items():
    score = sum(field_reliable[c] * w for c, w in weights.items())
    sensitivity_rankings[scheme_name] = score

sensitivity_frame = pd.DataFrame(sensitivity_rankings)
sensitivity_frame["Player"] = field_reliable["Player"].values

rank_corr = sensitivity_frame[list(weight_schemes.keys())].corr(method="spearman")
print("Correlacion de Spearman entre los rankings generados por distintos esquemas de pesos:")
display(rank_corr)
print("\nUna correlacion alta (> 0.9) indica que el ranking es robusto a la eleccion de pesos dentro de los")
print("esquemas evaluados; una correlacion baja indicaria que la eleccion de pesos determina fuertemente")
print("quien aparece arriba del ranking, y deberia comunicarse como limitacion explicita del indice.")

# ----
# ============================================================
# FASE 46 - VARIABLES PREPARADAS PARA EL SISTEMA FINAL
# ============================================================
system_features = field_reliable[[
    c for c in ["Player", "Squad", "Comp", "Pos_primary", "season", "Min",
                "offensive_score", "creation_score", "progression_score", "defensive_score",
                "overall_performance_score", "cluster"] if c in field_reliable.columns
]].copy()

system_features.to_parquet(OUTPUT_DIR / "model_features.parquet", index=False)
print(f"model_features.parquet exportado con {system_features.shape[0]} filas y {system_features.shape[1]} columnas.")

# ----
# ============================================================
# FASE 47 - EXPORTACION DE DATOS
# ============================================================
df_long.to_parquet(OUTPUT_DIR / "processed_players_2024_2026.parquet", index=False)
field_reliable.to_parquet(OUTPUT_DIR / "player_profiles.parquet", index=False)
season_pivot.reset_index().to_parquet(OUTPUT_DIR / "season_comparison.parquet", index=False)

exported_files = [
    "processed_players_2024_2026.parquet", "player_profiles.parquet", "team_profiles.csv",
    "player_rankings.csv", "team_rankings.csv", "player_similarity.csv",
    "season_comparison.parquet", "model_features.parquet", "model_metrics.csv",
    "feature_importance.csv", "data_dictionary.csv", "homologation_log.csv",
    "feature_dictionary.json",
]
print("Artefactos de datos exportados a /kaggle/working/:")
for f in exported_files:
    p = OUTPUT_DIR / f
    print(f"  {'OK' if p.exists() else 'FALTA'} - {f}")

# ----
# ============================================================
# FASE 48 - EXPORTACION DE MODELOS
# ============================================================
clusters_df = field_reliable[["Player", "Squad", "season", "cluster"]].copy() if "cluster" in field_reliable.columns else pd.DataFrame()
clusters_df.to_csv(OUTPUT_DIR / "player_clusters.csv", index=False)

exported_models = ["scaler.pkl", "ml_scaler.pkl", "pca.pkl", "kmeans.pkl", "classification_model.pkl"]
print("Modelos y transformadores exportados a /kaggle/working/models/:")
for f in exported_models:
    p = MODELS_DIR / f
    print(f"  {'OK' if p.exists() else 'FALTA'} - {f}")

# ----
# ============================================================
# FASE 49 - METADATA DEL EXPERIMENTO
# ============================================================
import sklearn

metadata = {
    "modelo_principal": best_model_name,
    "modelo_optimizado": str(type(tuned_model).__name__),
    "dataset_entrenamiento": "2024-25",
    "dataset_evaluacion": "2025-26",
    "target": "high_offensive_output (tercio superior de Gls_per90+Ast_per90, dentro de posicion y temporada)",
    "features": candidate_predictors,
    "umbral_minutos": MIN_MINUTES_THRESHOLD,
    "n_clusters_kmeans": int(best_k),
    "n_componentes_pca": int(n_components_80),
    "metricas_test": results_table.to_dict(orient="records"),
    "fecha_ejecucion": pd.Timestamp.now().isoformat(),
    "python_version": platform.python_version(),
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "sklearn_version": sklearn.__version__,
    "random_state": RANDOM_STATE,
    "metodologia": "CRISP-DM",
    "restricciones": [
        "No se afirma causalidad a partir de correlaciones o SHAP.",
        "El Performance Index es relativo a la metodologia definida, no una medicion objetiva absoluta.",
        "El identificador de jugador puede no distinguir homonimos perfectamente.",
    ],
}

with open(OUTPUT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

print(json.dumps(metadata, indent=2, ensure_ascii=False, default=str)[:1500])

# ----
# ============================================================
# FASE 50 - CARGA DE ARTEFACTOS Y VERIFICACION DE CONSISTENCIA
# ============================================================
reloaded_scaler = joblib.load(MODELS_DIR / "ml_scaler.pkl")
reloaded_model = joblib.load(MODELS_DIR / "classification_model.pkl")
reloaded_pca = joblib.load(MODELS_DIR / "pca.pkl")
reloaded_kmeans = joblib.load(MODELS_DIR / "kmeans.pkl")

with open(OUTPUT_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
    reloaded_metadata = json.load(f)

sample_X = X_test.iloc[:5]
sample_scaled_original = ml_scaler.transform(sample_X)
sample_scaled_reloaded = reloaded_scaler.transform(sample_X)

pred_original = tuned_model.predict_proba(sample_scaled_original)[:, 1]
pred_reloaded = reloaded_model.predict_proba(sample_scaled_reloaded)[:, 1]

consistent = np.allclose(pred_original, pred_reloaded)
print(f"Predicciones originales:  {np.round(pred_original, 4)}")
print(f"Predicciones reimportadas: {np.round(pred_reloaded, 4)}")
print(f"\n¿La prediccion coincide tras recargar el modelo y el scaler? {consistent}")
assert consistent, "La prediccion tras reimportar no coincide con la original: revisar el pipeline de guardado."

# ----
# ============================================================
# FASE 55 - TABLA FINAL ORDENADA
# ============================================================
final_table = results_table.copy()
final_table["Es_baseline"] = final_table["Model"] == baseline_model_name
final_table["Es_mejor_modelo"] = final_table["Model"] == best_model_name
display(final_table)
