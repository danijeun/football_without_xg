"""daniel9348597 notebook code cells, run as is up to the first OLS fit, then an audit of the t value filter.
The only change to the author code is the data path, which now comes from the project config."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show=lambda *a,**k: None
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

warnings.filterwarnings("ignore")

from football_without_xg.config import DATA_RAW
df = pd.read_csv(DATA_RAW / 's2425.csv')

df.info()

# return columns that contain duplicated values then later filter those

print(df.T.duplicated().sum())

df = df.loc[:, ~df.T.duplicated()]

df.info()

# histogram summaries for skew and kurtosis

fig, axs = plt.subplots(5, 38, figsize=(30, 20))
for i, col in enumerate(df.columns):
    try:
        axs[i // 38, i % 38].hist(df[col])
        axs[i // 38, i % 38].set_title(col)
        axs[i // 38, i % 38].tick_params(axis='y', which='both', left=True, right=True, direction='inout')
    except:
        continue
plt.tight_layout()
plt.show()

# return datatypes in population

print(df.dtypes.value_counts().to_dict())

# We isolate separate parts of the population according to GK - Goal Keeper, DF - Defence, MF - Midfielder, FW - Forward 

df_GK = df[df['Pos'] == 'GK']

df_DF = df[df['Pos'].str.contains('DF')]

df_MF = df[df['Pos'].str.contains('MF')]

df_FW = df[df['Pos'].str.contains('FW')]

df_GK.info()
df_DF.info()
df_MF.info()
df_FW.info()

# we drop not applicable columns after the filtrations are done per DataFrame by identifying NaN columns equal to the number of rows 
def drop_nans(*dfs):
    for df in dfs:
        df.drop(columns=df.columns[df.isna().sum() == len(df)], inplace=True)

# we set the remaining nans to 0
def fillna(*dfs):
    for df in dfs:
        df.fillna(0, inplace=True)

# return no nan
def count_nans(*dfs):
    for df in dfs:
        print('NaN: ' + str(df.isna().sum().sum()) + ' across colums: ' +str(df.columns[df.isna().sum() > 0].shape[0]))
    for df in dfs:
        print('Inf: ' + str(np.isinf(df.select_dtypes(include=['int64', 'float64'])).sum().sum()) + ' across columns: ' +str(df.columns[np.isinf(df).sum() > 0].shape[0]))

# we use VIF to assess multicollinearity among independent variables
def vif(df):

    vif_data = pd.DataFrame()
    for i, col in enumerate(df.select_dtypes(include=['int64', 'float64']).columns):
        try:
            vif_data.loc[i, 'feature'] = col
            vif_data.loc[i, 'VIF'] = variance_inflation_factor(df.select_dtypes(include=['int64', 'float64']).values, i)
            print(vif_data.loc[i, 'feature'], vif_data.loc[i, 'VIF'])
        except:
            continue

# we then procedurally drop independent variables above a hurdle rate, preserving the dependent variable
def drop_vif(df, hurdle, exception_col, nan=True, inf=True):
    import warnings
    warnings.filterwarnings("ignore")

    print('columns before :' + str(len(df.columns)))
    vif_data = pd.DataFrame()
    for i, col in enumerate(df.select_dtypes(include=['int64', 'float64']).columns):
        if col != exception_col:
            try:
                vif_data.loc[i, 'feature'] = col
                vif_data.loc[i, 'VIF'] = variance_inflation_factor(df.select_dtypes(include=['int64', 'float64']).values, i)
                if vif_data.loc[i, 'VIF'] > hurdle:
                    df.drop(columns=col, inplace=True)
                if nan:
                    df.drop(columns=df.columns[df.isna().sum() > 0], inplace=True)
                if inf:
                    df.drop(columns=df.columns[np.isinf(df).sum() > 0], inplace=True)
            except:
                continue
    print('columns after :' + str(len(df.columns)))

# we see a number of names with large skew and many 0 numbers, where Log(0) is not defined
def skew_zero(df):
    skews = df.select_dtypes(include=['int64', 'float64']).skew()
    for name, skew in skews.items():
        print(name, skew, (df[name] == 0).sum())

# we zero the variable for the means to clear previous runs
df_means_std = 0

# gather means and standard deviations into a dataframe to denormalise data later
def means_std(df):
    import warnings
    global df_means_std
    df_means_std = pd.DataFrame()

    warnings.filterwarnings("ignore")
    scaler = StandardScaler()

    for name in df.select_dtypes(include=['int64', 'float64']).columns:
        if 'x' in name or '+/' in name:
            if name not in df_means_std.columns:
                df_means_std[name] = df[name].describe().loc[['mean', 'std']]

# normalisations and standardisations
def normalise_log_1(df):
    from sklearn.preprocessing import StandardScaler
    import warnings

    warnings.filterwarnings("ignore")
    scaler = StandardScaler()
    skews = df.select_dtypes(include=['int64', 'float64']).skew()
    
    # we perform plus 1 on all columns where there is at least one zero value for log transformation
    for name, skew in skews.items():
        if (df[name] == 0).sum() > 0 and 'x' not in name and '+/' not in name:
            df[name] += 1

    # we transform on a 0-mean, 1-stdev scale all columns which denote a change (in expectations of performance)
    # then transform to a Log(1 + x) all other columns
    for name in df.select_dtypes(include=['int64', 'float64']).columns:
        if 'x' in name or '+/' in name:
            df['std_' + name] = scaler.fit_transform(df[[name]])
            df.drop(columns=name, inplace=True)

        else:
            df['log_' + name] = np.log(df[name])
            df.drop(columns=name, inplace=True)

# further correlation analysis following data transformations
# columns whose correlation coefficients vis-a-vis the other independent variables in .corr() add up to more than |hurdle| are deleted

def corr_columns(df):
    import warnings
    warnings.filterwarnings("ignore")

    for col in df.select_dtypes(include=['int64', 'float64']).columns:
        print(df.corr()[col].sum(), col)

def corr_columns_drop(df, hurdle, exception_col):
    import warnings
    warnings.filterwarnings("ignore")

    print('columns before :' + str(len(df.columns)))

    for col in df.select_dtypes(include=['int64', 'float64']).columns:
        if abs(df.corr()[col].sum()) > hurdle and col != exception_col:
            df.drop(columns=col, inplace=True)

    print('columns after :' + str(len(df.columns)))

# after obtaining the robust regression, we denormalise any variables that we have previously normalised (non-Log)
def destandardise(df_means_std, col, integer):
    return integer * (df_means_std.loc['std', col] / df_means_std.loc['mean', col])

# we save the means and standard deviations of the dataset columns into a df_means_std dataframe

means_std(df_FW)
means_std(df_MF)
means_std(df_DF)
means_std(df_GK)

# alternatively to VIF, we can drop columns with high VIF manually to allow qualitative coefficient review
# also allows understanding of coefficient sum or factor columns of other variables

# df_GK.drop(columns=[
#    'Born', 'Starts', '90s', 'Gls', 'G+A', 'G-PK', 'PK', 'PKatt',
#    'xG', 'npxG', 'xAG', 'npxG+xAG', 'SoT', 'SoT%', 'Sh/90', 'SoT/90',
#    'G/Sh', 'G/SoT', 'Dist', 'FK', 'npxG/Sh', 'G-xG', 'np:G-xG',
#    'G+A-PK', 'xG+xAG', 'G-xG', 'np:G-xG', 'A-xAG', 'Cmp', 'Att',
#    'CrsPA', 'Dead', 'FK_stats_passing_types', 'Crs', 'TI', 'CK', 'In', 'Out', 'Str', 'Off',
#    'SCA90', 'PassDead', 'TO', 'Sh_stats_gca', 'Fld', 'Def', 'Tkl', 'Def 3rd',
#    'GCA90', 'Tkl+Int', 'Mid 3rd', 'Att 3rd', 'Att_stats_defense', 'Blocks_stats_defense',
#    'Sh_stats_defense', 'Int', 'Tkl+Int', 'Touches', 'Def 3rd_stats_possession',
#    'Live_stats_possession', 'Succ', 'Tkld', '1/3_stats_possession', 'CPA', 'Rec', 'MP_stats_playing_time',
#    '90s_stats_playing_time', 'Subs', 'onG', 'onGA', '+/-', 'onxG', 'onxGA', 'xG+/-', '2CrdY', 'Off_stats_misc',
#    'PKwon', 'Born_stats_keeper', 'Starts_stats_keeper', '90s_stats_keeper', 'GA', 'SoTA', 'Save%', 'W', 'D', 'L',
#    'PKatt_stats_keeper', 'PKsv', 'OG_stats_keeper_adv', 'PSxG', 'PSxG+/-', 'Att (GK)'], inplace=True)

# isolate float64 and int64 datatypes

df_GK = df_GK.select_dtypes(include=['int64', 'float64'])
df_DF = df_DF.select_dtypes(include=['int64', 'float64'])
df_MF = df_MF.select_dtypes(include=['int64', 'float64'])
df_FW = df_FW.select_dtypes(include=['int64', 'float64'])

drop_nans(df_GK, df_DF, df_MF, df_FW)

fillna(df_GK, df_DF, df_MF, df_FW)

count_nans(df_GK, df_DF, df_MF, df_FW)

# to compact the output, we only visualise Midfielders

vif(df_MF)

# we set a high VIF limit of 2000 and define the y variables to exclude

drop_vif(df_MF, 2000, 'GCA', nan=True, inf=True)
drop_vif(df_GK, 2000, 'Saves', nan=True, inf=True)
drop_vif(df_FW, 2000, 'Gls', nan=True, inf=True)
drop_vif(df_DF, 2000, 'Block_stats_defense', nan=True, inf=True)

# column names, skews and 0-values, visualised only for Midfield

skew_zero(df_MF)

# sum across correlation columns visualised only for Forward

corr_columns(df_FW)

# dropping columns that show high additive correlations with the other variables while preserving the independent variables

corr_columns_drop(df_MF, 35 , 'GCA')
corr_columns_drop(df_FW, 35 , 'Gls')
corr_columns_drop(df_DF, 35 , 'Blocks_stats_defense')
corr_columns_drop(df_GK, 35 , 'Saves')

# we log normalise the data and where changes (in expectations) are an IV, we use normalisation around 0 mean
# we preserve the original means and standard deviations for denormalisation later

normalise_log_1(df_MF)
normalise_log_1(df_DF)
normalise_log_1(df_FW)
normalise_log_1(df_GK)

count_nans(df_GK, df_DF, df_MF, df_FW)

# drop remaining NaN and inf values

df_MF.drop(columns=df_MF.columns[df_MF.isna().sum() > 0], inplace=True)
df_MF.drop(columns=df_MF.columns[np.isinf(df_MF).sum() > 0], inplace=True)

df_FW.drop(columns=df_FW.columns[df_FW.isna().sum() > 0], inplace=True)
df_FW.drop(columns=df_FW.columns[np.isinf(df_FW).sum() > 0], inplace=True)

df_DF.drop(columns=df_DF.columns[df_DF.isna().sum() > 0], inplace=True)
df_DF.drop(columns=df_DF.columns[np.isinf(df_DF).sum() > 0], inplace=True)

df_GK.drop(columns=df_GK.columns[df_GK.isna().sum() > 0], inplace=True)
df_GK.drop(columns=df_GK.columns[np.isinf(df_GK).sum() > 0], inplace=True)

# the four regressions

# Midfield
X = sm.add_constant(df_MF.drop(columns='log_GCA'))
y = df_MF['log_GCA']
model = sm.OLS(y, X)
results_MF = model.fit()

# Forward
X = sm.add_constant(df_FW.drop(columns='log_Gls'))
y = df_FW['log_Gls']
model = sm.OLS(y, X)
results_FW = model.fit()

# Defence
X = sm.add_constant(df_DF.drop(columns='log_Blocks_stats_defense'))
y = df_DF['log_Blocks_stats_defense']
model = sm.OLS(y, X)
results_DF = model.fit()

# Goalkeeper
X = sm.add_constant(df_GK.drop(columns='log_Saves'))
y = df_GK['log_Saves']
model = sm.OLS(y, X)
results_GK = model.fit()
print("==== AUDIT (first stage OLS, before the t filter)")
for pos, res in [("FW", results_FW), ("MF", results_MF), ("DF", results_DF), ("GK", results_GK)]:
    t = res.tvalues.drop("const", errors="ignore")
    print(f"{pos}: n={int(res.nobs)} predictors={len(t)} R2={res.rsquared:.3f} kept_by_author={(t > abs(1.95)).sum()} kept_with_abs={(t.abs() > 1.95).sum()} negative_significant_dropped={(t < -1.95).sum()}")
    print("   dropped:", list(t[t < -1.95].index)[:8])
goalish = [c for c in results_FW.params.index if any(k in c for k in ["G-PK", "G/Sh", "G/SoT", "G+A", "Gls", "onG", "G-xG", "PK"])]
print("FW predictors built from goals:", goalish)
