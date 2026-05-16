# %%
import utils.http_session
import utils.transport
import utils.session
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)

print("Libraries loaded successfully")

# %%
file_path = "../data/petroleum_production_bigdata_assignment.csv"

# %%
df = pd.read_csv(
    file_path,
    low_memory=False
)

print("Dataset loaded successfully!")

# %%
print("Dataset Shape:")
print(df.shape)

# %%
df.head()

# %%
df.tail()

# %%
df.dtypes

# %%
df.info()

# %%
memory_usage = df.memory_usage(deep=True).sum() / 1024**2

print(f"Total Memory Usage: {memory_usage:.2f} MB")

# %%
missing_values = df.isnull().sum().sort_values(ascending=False)

missing_values.head(15)

# %%
duplicate_count = df.duplicated().sum()

print(f"Total Duplicate Rows: {duplicate_count}")

# %% [markdown]
# # Initial Observation
# 
# - Dataset contains petroleum production data.
# - Some columns contain missing values.
# - Duplicate rows exist in the dataset.
# - Several operational and engineering variables are available.
# - Date column may require preprocessing.
# - Dataset is large and requires memory-conscious processing.

# %%
print(df['production_date'].dtype)

# %%
df['production_date'] = pd.to_datetime(
    df['production_date'],
    errors='coerce'
)

# %%
print(df['production_date'].dtype)

# %%
invalid_dates = df['production_date'].isna().sum()

print(f"Invalid Date Records: {invalid_dates}")

# %%
invalid_date_rows = df[df['production_date'].isna()]

invalid_date_rows.head()

# %%
df['year'] = df['production_date'].dt.year
df['month'] = df['production_date'].dt.month
df['day'] = df['production_date'].dt.day

# %%
df['year_month'] = df['production_date'].dt.to_period('M')

# %%
df[['production_date', 'year', 'month', 'year_month']].head()

# %%
df.dtypes

# %% [markdown]
# # Date Parsing Observation
# 
# - production_date successfully converted to datetime format.
# - Invalid or malformed dates were converted to NaT.
# - Additional temporal features were created for future aggregation and visualization tasks.

# %%
total_missing = df.isnull().sum().sum()

print(f"Total Missing Values in Dataset: {total_missing}")

# %%
missing_values = df.isnull().sum()

missing_values

# %%
missing_values_sorted = missing_values.sort_values(ascending=False)

missing_values_sorted

# %%
missing_percentage = (
    df.isnull().sum() / len(df)
) * 100

missing_percentage = missing_percentage.sort_values(
    ascending=False
)

missing_percentage

# %%
missing_summary = pd.DataFrame({
    'Missing_Count': df.isnull().sum(),
    'Missing_Percentage': (
        df.isnull().sum() / len(df)
    ) * 100
})

missing_summary = missing_summary.sort_values(
    by='Missing_Count',
    ascending=False
)

missing_summary.head(15)

# %%
missing_summary.to_csv(
    "../outputs/missing_value_summary.csv"
)

print("Missing value summary saved successfully!")

# %%
plt.figure(figsize=(12,6))

missing_summary['Missing_Percentage'].head(15).plot(
    kind='bar'
)

plt.title('Top 15 Columns by Missing Percentage')
plt.ylabel('Missing Percentage')
plt.xlabel('Columns')
plt.xticks(rotation=45)

plt.show()

# %% [markdown]
# # Missing Value Observation
# 
# - Several engineering variables contain missing values.
# - Pressure-related variables appear to have higher missing percentages.
# - Missing data may represent sensor issues, shut-in periods, operational interruptions, or incomplete records.
# - Missing values were analyzed but not blindly removed.

# %%
duplicate_count = df.duplicated().sum()

print(f"Total Exact Duplicate Rows: {duplicate_count}")

# %%
duplicate_rows = df[df.duplicated()]

duplicate_rows.head()

# %%
print("Shape Before Removing Duplicates:")
print(df.shape)

# %%
df_cleaned = df.drop_duplicates()

# %%
remaining_duplicates = df_cleaned.duplicated().sum()

print(f"Remaining Duplicates: {remaining_duplicates}")

# %%
print("Shape After Removing Duplicates:")
print(df_cleaned.shape)

# %%
removed_rows = len(df) - len(df_cleaned)

print(f"Removed Duplicate Rows: {removed_rows}")

# %%
df = df_cleaned.copy()

# %%
duplicate_rows.to_csv(
    "../outputs/duplicate_records.csv",
    index=False
)

print("Duplicate records exported successfully!")

# %% [markdown]
# # Duplicate Handling Observation
# 
# - Exact duplicate rows were identified and counted before removal.
# - Duplicate records may result from repeated logging or data integration issues.
# - Only exact duplicate rows were removed.
# - No partial or suspicious engineering records were deleted automatically.

# %%
negative_oil = df[df['oil_sm3_day'] < 0]

print(f"Negative Oil Records: {len(negative_oil)}")

# %%
negative_gas = df[df['gas_sm3_day'] < 0]

print(f"Negative Gas Records: {len(negative_gas)}")

# %%
negative_water = df[df['water_sm3_day'] < 0]

print(f"Negative Water Records: {len(negative_water)}")

# %%
df['flag_negative_production'] = (
    (df['oil_sm3_day'] < 0) |
    (df['gas_sm3_day'] < 0) |
    (df['water_sm3_day'] < 0)
)

# %%
negative_total = df['flag_negative_production'].sum()

print(f"Total Negative Production Records: {negative_total}")

# %%
negative_records = df[
    df['flag_negative_production'] == True
]

negative_records.head()

# %%
negative_records.to_csv(
    "../outputs/negative_production_records.csv",
    index=False
)

print("Negative production records exported!")

# %%
anomaly_summary = pd.DataFrame({
    'Anomaly_Type': [
        'Negative Oil',
        'Negative Gas',
        'Negative Water',
        'Total Negative Production'
    ],
    'Count': [
        len(negative_oil),
        len(negative_gas),
        len(negative_water),
        negative_total
    ]
})

anomaly_summary

# %%
anomaly_summary.to_csv(
    "../outputs/anomaly_summary.csv",
    index=False
)

print("Anomaly summary saved successfully!")

# %%
plt.figure(figsize=(8,5))

anomaly_summary.set_index('Anomaly_Type')['Count'].plot(
    kind='bar'
)

plt.title('Negative Production Anomalies')
plt.ylabel('Count')
plt.xticks(rotation=0)

plt.show()

# %% [markdown]
# # Negative Production Observation
# 
# - Negative production values were identified in oil, gas, and water variables.
# - These records were flagged as anomalies instead of being removed directly.
# - Negative production may indicate sensor errors, logging inconsistencies, correction records, or operational reporting issues.
# - Further engineering validation would be required before deciding whether to exclude these records from analysis.

# %%
zero_oil = df[df['oil_sm3_day'] == 0]

print(f"Zero Oil Records: {len(zero_oil)}")

# %%
zero_production = df[
    (df['oil_sm3_day'] == 0) &
    (df['gas_sm3_day'] == 0) &
    (df['water_sm3_day'] == 0)
]

print(f"Full Zero Production Records: {len(zero_production)}")

# %%
df['flag_zero_production'] = (
    (df['oil_sm3_day'] == 0) &
    (df['gas_sm3_day'] == 0) &
    (df['water_sm3_day'] == 0)
)

# %%
zero_flag_count = df['flag_zero_production'].sum()

print(f"Total Flagged Zero Production Records: {zero_flag_count}")

# %%
zero_production.head()

# %%
zero_production['status'].value_counts()

# %%
zero_production.to_csv(
    "../outputs/zero_production_records.csv",
    index=False
)

print("Zero production records exported successfully!")

# %%
zero_production['well_id'].value_counts().head(10)

# %%
top_zero_wells = (
    zero_production['well_id']
    .value_counts()
    .head(10)
)

plt.figure(figsize=(10,5))

top_zero_wells.plot(kind='bar')

plt.title('Top 10 Wells with Zero Production Records')
plt.ylabel('Count')
plt.xlabel('Well ID')

plt.xticks(rotation=45)

plt.show()

# %% [markdown]
# # Zero Production Observation
# 
# - Zero-production periods were identified and flagged.
# - These records may represent shut-in periods, maintenance operations, startup/shutdown conditions, or operational interruptions.
# - Zero-production records were preserved for engineering interpretation instead of being removed.
# - Additional operational context would be required to confirm the cause of shutdown behavior.

# %%
pressure_missing = df[
    df[
        ['bhp_bar', 'whp_bar', 'tubing_pressure_bar']
    ].isnull().any(axis=1)
]

print(f"Records with Missing Pressure Values: {len(pressure_missing)}")

# %%
negative_pressure = df[
    (df['bhp_bar'] < 0) |
    (df['whp_bar'] < 0) |
    (df['tubing_pressure_bar'] < 0)
]

print(f"Negative Pressure Records: {len(negative_pressure)}")

# %%
high_pressure = df[
    (df['bhp_bar'] > 1000) |
    (df['whp_bar'] > 1000) |
    (df['tubing_pressure_bar'] > 1000)
]

print(f"Extremely High Pressure Records: {len(high_pressure)}")

# %%
df['flag_pressure_issue'] = (
    df[
        ['bhp_bar', 'whp_bar', 'tubing_pressure_bar']
    ].isnull().any(axis=1)
) | (
    (df['bhp_bar'] < 0) |
    (df['whp_bar'] < 0) |
    (df['tubing_pressure_bar'] < 0)
) | (
    (df['bhp_bar'] > 1000) |
    (df['whp_bar'] > 1000) |
    (df['tubing_pressure_bar'] > 1000)
)

# %%
pressure_issue_count = df['flag_pressure_issue'].sum()

print(f"Total Pressure Quality Issues: {pressure_issue_count}")

# %%
pressure_quality_records = df[
    df['flag_pressure_issue'] == True
]

pressure_quality_records.head()

# %%
pressure_quality_records.to_csv(
    "../outputs/pressure_quality_records.csv",
    index=False
)

print("Pressure quality records exported successfully!")

# %%
df[
    ['bhp_bar', 'whp_bar', 'tubing_pressure_bar']
].describe()

# %%
plt.figure(figsize=(10,6))

df['bhp_bar'].hist(bins=50)

plt.title('Bottom Hole Pressure Distribution')
plt.xlabel('BHP (bar)')
plt.ylabel('Frequency')

plt.show()

# %% [markdown]
# # Pressure Quality Observation
# 
# - Pressure-related variables contain missing and potentially suspicious records.
# - Pressure anomalies may result from sensor malfunction, operational interruptions, shut-in conditions, or logging inconsistencies.
# - Pressure quality issues were flagged and preserved for engineering interpretation.
# - Additional operational and reservoir context would be required before removing abnormal pressure records.

# %%
print("Final Cleaned Dataset Shape:")
print(df.shape)

# %%
print("Remaining Duplicates:")
print(df.duplicated().sum())

# %%
flag_columns = [
    'flag_negative_production',
    'flag_zero_production',
    'flag_pressure_issue'
]

df[flag_columns].head()

# %%
preprocessing_summary = pd.DataFrame({
    'Issue_Type': [
        'Negative Production',
        'Zero Production',
        'Pressure Issues'
    ],
    'Count': [
        df['flag_negative_production'].sum(),
        df['flag_zero_production'].sum(),
        df['flag_pressure_issue'].sum()
    ]
})

preprocessing_summary

# %%
preprocessing_summary.to_csv(
    "../outputs/preprocessing_summary.csv",
    index=False
)

print("Preprocessing summary exported!")

# %%
df.to_csv(
    "../outputs/cleaned_production_data.csv",
    index=False
)

print("Cleaned production dataset saved successfully!")

# %%
import os

os.path.exists(
    "../outputs/cleaned_production_data.csv"
)

# %% [markdown]
# # Preprocessing Completion Summary
# 
# The dataset was successfully preprocessed through:
# 
# - datetime conversion
# - missing value analysis
# - duplicate removal
# - negative production flagging
# - zero-production detection
# - pressure quality analysis
# 
# Suspicious engineering records were flagged instead of blindly removed to preserve operational context and support engineering interpretation.


