# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)

print("Libraries loaded successfully")

# %%
df = pd.read_csv(
    "../outputs/cleaned_production_data.csv",
    low_memory=False
)

print(df.shape)

# %%
df['production_date'] = pd.to_datetime(
    df['production_date'],
    errors='coerce'
)

# %%
df['total_liquid_calculated'] = (
    df['oil_sm3_day'] +
    df['water_sm3_day']
)

# %%
df['water_cut_calculated'] = (
    df['water_sm3_day'] /
    (
        df['oil_sm3_day'] +
        df['water_sm3_day'] +
        1e-6
    )
)

# %%
df['gor_calculated'] = (
    df['gas_sm3_day'] /
    (
        df['oil_sm3_day'] +
        1e-6
    )
)

# %%
df[
    [
        'oil_sm3_day',
        'water_sm3_day',
        'gas_sm3_day',
        'total_liquid_calculated',
        'water_cut_calculated',
        'gor_calculated'
    ]
].head()

# %%
total_liquid_difference = (
    df['total_liquid_sm3'] -
    df['total_liquid_calculated']
)

total_liquid_difference.describe()

# %%
water_cut_difference = (
    df['water_cut'] -
    df['water_cut_calculated']
)

water_cut_difference.describe()

# %%
gor_difference = (
    df['gor_sm3_per_sm3'] -
    df['gor_calculated']
)

gor_difference.describe()

# %%
large_total_liquid_diff = df[
    total_liquid_difference.abs() > 1
]

print(
    f"Large Total Liquid Differences: "
    f"{len(large_total_liquid_diff)}"
)

# %%
df[
    [
        'total_liquid_calculated',
        'water_cut_calculated',
        'gor_calculated'
    ]
].describe()

# %%
plt.figure(figsize=(10,5))

df['water_cut_calculated'].hist(
    bins=50
)

plt.title('Water Cut Distribution')
plt.xlabel('Water Cut')
plt.ylabel('Frequency')

plt.show()

# %%
plt.figure(figsize=(10,5))

df['gor_calculated'].hist(
    bins=50
)

plt.title('GOR Distribution')
plt.xlabel('GOR')
plt.ylabel('Frequency')

plt.show()

# %% [markdown]
# # Feature Engineering Observation
# 
# - Core petroleum engineering variables were recalculated using production data.
# - Calculated values were compared against provided dataset values.
# - Small differences may result from rounding, preprocessing logic, or measurement precision.
# - Water cut and GOR distributions provide insight into production behavior and reservoir performance.

# %%
df = df.sort_values(
    by=['well_id', 'production_date']
)

# %%
df['oil_7d_avg'] = (
    df.groupby('well_id')['oil_sm3_day']
    .transform(
        lambda x: x.rolling(
            window=7,
            min_periods=1
        ).mean()
    )
)

# %%
df[
    [
        'well_id',
        'production_date',
        'oil_sm3_day',
        'oil_7d_avg'
    ]
].head(15)

# %%
well_summary = df.groupby('well_id')[
    [
        'oil_sm3_day',
        'gas_sm3_day',
        'water_sm3_day',
        'total_liquid_calculated'
    ]
].agg(
    ['mean', 'max', 'min', 'sum', 'std']
)

# %%
well_summary.columns = [
    '_'.join(col)
    for col in well_summary.columns
]

# %%
well_summary = well_summary.reset_index()

# %%
well_summary.head()

# %%
top_oil_wells = (
    well_summary.sort_values(
        by='oil_sm3_day_sum',
        ascending=False
    )
)

top_oil_wells[
    ['well_id', 'oil_sm3_day_sum']
].head(10)

# %%
well_summary.to_csv(
    "../outputs/well_summary.csv",
    index=False
)

print("Well summary exported successfully!")

# %%
top10 = top_oil_wells.head(10)

plt.figure(figsize=(12,6))

plt.bar(
    top10['well_id'],
    top10['oil_sm3_day_sum']
)

plt.title('Top 10 Oil Producing Wells')
plt.xlabel('Well ID')
plt.ylabel('Cumulative Oil Production')

plt.xticks(rotation=45)

plt.show()

# %%
sample_well = df['well_id'].iloc[0]

sample_data = df[
    df['well_id'] == sample_well
]

# %%
plt.figure(figsize=(14,6))

plt.plot(
    sample_data['production_date'],
    sample_data['oil_sm3_day'],
    label='Daily Oil Production'
)

plt.plot(
    sample_data['production_date'],
    sample_data['oil_7d_avg'],
    label='7-Day Rolling Average'
)

plt.title(f'Oil Production Trend - {sample_well}')
plt.xlabel('Production Date')
plt.ylabel('Oil Production')

plt.legend()

plt.show()

# %% [markdown]
# # Rolling Average and Well Summary Observation
# 
# - A 7-day rolling oil-production average was created to smooth short-term fluctuations.
# - Well-level engineering summaries were generated using statistical aggregation.
# - Production behavior varies significantly across wells.
# - Rolling averages provide clearer production trends than raw daily fluctuations.

# %%
df['year_month'] = (
    df['production_date']
    .dt.to_period('M')
)

# %%
field_monthly_summary = (
    df.groupby(
        ['field_name', 'year_month']
    )[
        [
            'oil_sm3_day',
            'gas_sm3_day',
            'water_sm3_day',
            'total_liquid_calculated'
        ]
    ]
    .sum()
    .reset_index()
)

# %%
field_monthly_summary.head()

# %%
field_monthly_summary['year_month'] = (
    field_monthly_summary['year_month']
    .astype(str)
)

# %%
field_monthly_summary.to_csv(
    "../outputs/field_monthly_summary.csv",
    index=False
)

print("Field monthly summary exported!")

# %%
top_fields = (
    field_monthly_summary.groupby('field_name')[
        'oil_sm3_day'
    ]
    .sum()
    .sort_values(ascending=False)
)

top_fields.head(10)

# %%
top10_fields = top_fields.head(10)

plt.figure(figsize=(12,6))

top10_fields.plot(kind='bar')

plt.title('Top 10 Oil Producing Fields')
plt.xlabel('Field Name')
plt.ylabel('Total Oil Production')

plt.xticks(rotation=45)

plt.show()

# %%
sample_field = field_monthly_summary[
    'field_name'
].iloc[0]

field_data = field_monthly_summary[
    field_monthly_summary['field_name']
    == sample_field
]

# %%
plt.figure(figsize=(14,6))

plt.plot(
    field_data['year_month'],
    field_data['oil_sm3_day']
)

plt.title(
    f'Monthly Oil Production Trend - {sample_field}'
)

plt.xlabel('Year-Month')
plt.ylabel('Oil Production')

plt.xticks(rotation=45)

plt.show()

# %%
plt.figure(figsize=(14,6))

plt.plot(
    field_data['year_month'],
    field_data['water_sm3_day']
)

plt.title(
    f'Monthly Water Production Trend - {sample_field}'
)

plt.xlabel('Year-Month')
plt.ylabel('Water Production')

plt.xticks(rotation=45)

plt.show()

# %%
plt.figure(figsize=(14,6))

plt.plot(
    field_data['year_month'],
    field_data['oil_sm3_day'],
    label='Oil Production'
)

plt.plot(
    field_data['year_month'],
    field_data['water_sm3_day'],
    label='Water Production'
)

plt.title(
    f'Oil vs Water Production - {sample_field}'
)

plt.xlabel('Year-Month')
plt.ylabel('Production')

plt.legend()

plt.xticks(rotation=45)

plt.show()

# %% [markdown]
# # Field-Level Monthly Aggregation Observation
# 
# - Monthly production summaries were created at the field level.
# - Field aggregation provides a higher-level view of production behavior compared to well-level analysis.
# - Some fields show significantly higher cumulative production than others.
# - Monthly trends help identify production decline, stability, and water-production behavior.

# %%
numerical_columns = [
    'oil_sm3_day',
    'gas_sm3_day',
    'water_sm3_day',
    'total_liquid_calculated',
    'water_cut_calculated',
    'gor_calculated',
    'bhp_bar',
    'whp_bar',
    'tubing_pressure_bar',
    'choke_pct',
    'pump_current_a',
    'temperature_c',
    'oil_7d_avg'
]

# %%
correlation_matrix = df[
    numerical_columns
].corr()

# %%
correlation_matrix

# %%
plt.figure(figsize=(14,10))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap='coolwarm'
)

plt.title('Correlation Heatmap of Engineering Variables')

plt.show()

# %%
plt.figure(figsize=(14,10))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap='coolwarm'
)

plt.title('Correlation Heatmap of Engineering Variables')

plt.savefig(
    "../figures/fig5_correlation_heatmap.png",
    bbox_inches='tight'
)

plt.show()

# %%
plt.figure(figsize=(10,6))

plt.scatter(
    df['oil_sm3_day'],
    df['water_sm3_day'],
    alpha=0.3
)

plt.title('Oil Production vs Water Production')
plt.xlabel('Oil Production')
plt.ylabel('Water Production')

plt.show()

# %%
plt.figure(figsize=(10,6))

plt.scatter(
    df['choke_pct'],
    df['oil_sm3_day'],
    alpha=0.3
)

plt.title('Choke Percentage vs Oil Production')
plt.xlabel('Choke Percentage')
plt.ylabel('Oil Production')

plt.show()

# %%
plt.figure(figsize=(10,6))

plt.scatter(
    df['whp_bar'],
    df['oil_sm3_day'],
    alpha=0.3
)

plt.title('Wellhead Pressure vs Oil Production')
plt.xlabel('WHP (bar)')
plt.ylabel('Oil Production')

plt.show()

# %%
plt.figure(figsize=(10,6))

plt.scatter(
    df['water_cut_calculated'],
    df['oil_sm3_day'],
    alpha=0.3
)

plt.title('Water Cut vs Oil Production')
plt.xlabel('Water Cut')
plt.ylabel('Oil Production')

plt.show()

# %%
oil_correlations = (
    correlation_matrix['oil_sm3_day']
    .sort_values(ascending=False)
)

oil_correlations

# %% [markdown]
# # Correlation Analysis Observation
# 
# - Strong relationships exist among several production and operational variables.
# - Oil production appears positively related to total liquid production and rolling production averages.
# - Pressure and choke variables may influence production behavior.
# - Water-cut relationships may indicate reservoir maturity and increasing water production.
# - Correlation does not necessarily imply causation and requires engineering interpretation.


