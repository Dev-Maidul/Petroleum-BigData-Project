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

df['water_cut_calculated'] = (
    df['water_sm3_day'] /
    (
        df['oil_sm3_day'] +
        df['water_sm3_day'] +
        1e-6
    )
)

df['gor_calculated'] = (
    df['gas_sm3_day'] /
    (
        df['oil_sm3_day'] +
        1e-6
    )
)

# %%
top_wells = (
    df.groupby('well_id')['oil_sm3_day']
    .sum()
    .sort_values(ascending=False)
    .head(3)
    .index
)

top_wells

# %%
plt.figure(figsize=(14,6))

for well in top_wells:
    
    well_data = df[
        df['well_id'] == well
    ]
    
    plt.plot(
        well_data['production_date'],
        well_data['oil_sm3_day'],
        label=well
    )

plt.title('Figure 1: Oil Production Trend by Selected Wells')

plt.xlabel('Production Date')
plt.ylabel('Oil Production')

plt.legend()

plt.show()

# %%
plt.figure(figsize=(14,6))

for well in top_wells:
    
    well_data = df[
        df['well_id'] == well
    ]
    
    plt.plot(
        well_data['production_date'],
        well_data['oil_sm3_day'],
        label=well
    )

plt.title('Figure 1: Oil Production Trend by Selected Wells')

plt.xlabel('Production Date')
plt.ylabel('Oil Production')

plt.legend()

plt.savefig(
    "../figures/fig1_oil_trend.png",
    bbox_inches='tight'
)

plt.show()

# %%
plt.figure(figsize=(14,6))

for well in top_wells:
    
    well_data = df[
        df['well_id'] == well
    ]
    
    plt.plot(
        well_data['production_date'],
        well_data['water_cut_calculated'],
        label=well
    )

plt.title('Figure 2: Water Cut Trend by Selected Wells')

plt.xlabel('Production Date')
plt.ylabel('Water Cut')

plt.legend()

plt.savefig(
    "../figures/fig2_water_cut_trend.png",
    bbox_inches='tight'
)

plt.show()

# %%
sample_well = top_wells[0]

sample_data = df[
    df['well_id'] == sample_well
]

# %%
plt.figure(figsize=(14,6))

plt.plot(
    sample_data['production_date'],
    sample_data['oil_sm3_day'],
    label='Oil'
)

plt.plot(
    sample_data['production_date'],
    sample_data['gas_sm3_day'],
    label='Gas'
)

plt.plot(
    sample_data['production_date'],
    sample_data['water_sm3_day'],
    label='Water'
)

plt.title(
    f'Figure 3: Multiphase Production - {sample_well}'
)

plt.xlabel('Production Date')
plt.ylabel('Production')

plt.legend()

plt.savefig(
    "../figures/fig3_phase_production.png",
    bbox_inches='tight'
)

plt.show()

# %%
plt.figure(figsize=(12,6))

sns.boxplot(
    x='field_name',
    y='oil_sm3_day',
    data=df
)

plt.title('Figure 4: Oil Production Distribution by Field')

plt.xticks(rotation=90)

plt.savefig(
    "../figures/fig4_oil_boxplot.png",
    bbox_inches='tight'
)

plt.show()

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
    'temperature_c'
]

# %%
correlation_matrix = df[
    numerical_columns
].corr()

# %%
plt.figure(figsize=(14,10))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap='coolwarm'
)

plt.title(
    'Figure 5: Correlation Heatmap of Engineering Variables'
)

plt.savefig(
    "../figures/fig5_correlation_heatmap.png",
    bbox_inches='tight'
)

plt.show()

# %%
df['flag_negative_production'] = (
    (df['oil_sm3_day'] < 0) |
    (df['gas_sm3_day'] < 0) |
    (df['water_sm3_day'] < 0)
)

df['flag_zero_production'] = (
    (df['oil_sm3_day'] == 0) &
    (df['gas_sm3_day'] == 0) &
    (df['water_sm3_day'] == 0)
)

# %%
anomaly_counts = pd.DataFrame({
    'Anomaly_Type': [
        'Negative Production',
        'Zero Production'
    ],
    'Count': [
        df['flag_negative_production'].sum(),
        df['flag_zero_production'].sum()
    ]
})

anomaly_counts

# %%
plt.figure(figsize=(8,5))

plt.bar(
    anomaly_counts['Anomaly_Type'],
    anomaly_counts['Count']
)

plt.title('Figure 6: Production Anomalies')

plt.ylabel('Count')

plt.savefig(
    "../figures/fig6_anomaly_plot.png",
    bbox_inches='tight'
)

plt.show()

# %%
df['year_month'] = (
    df['production_date']
    .dt.to_period('M')
)

field_monthly = (
    df.groupby(
        ['field_name', 'year_month']
    )[
        [
            'oil_sm3_day',
            'water_sm3_day',
            'gas_sm3_day'
        ]
    ]
    .sum()
    .reset_index()
)

# %%
field_monthly['year_month'] = (
    field_monthly['year_month']
    .astype(str)
)

# %%
top_field = (
    field_monthly.groupby('field_name')[
        'oil_sm3_day'
    ]
    .sum()
    .sort_values(ascending=False)
    .index[0]
)

top_field

# %%
top_field_data = field_monthly[
    field_monthly['field_name'] == top_field
]

# %%
plt.figure(figsize=(14,6))

plt.plot(
    top_field_data['year_month'],
    top_field_data['oil_sm3_day'],
    label='Oil'
)

plt.plot(
    top_field_data['year_month'],
    top_field_data['water_sm3_day'],
    label='Water'
)

plt.plot(
    top_field_data['year_month'],
    top_field_data['gas_sm3_day'],
    label='Gas'
)

plt.title(
    f'Figure 7: Monthly Production Summary - {top_field}'
)

plt.xlabel('Year-Month')
plt.ylabel('Production')

plt.legend()

plt.xticks(rotation=45)

plt.savefig(
    "../figures/fig7_field_monthly_summary.png",
    bbox_inches='tight'
)

plt.show()

# %%
import os

figure_files = os.listdir("../figures")

figure_files

# %% [markdown]
# # Visualization Summary
# 
# - Production trends vary significantly across wells and fields.
# - Water-cut behavior suggests varying reservoir maturity conditions.
# - Correlation analysis highlights relationships among operational and production variables.
# - Anomaly plots help connect data quality issues with operational behavior.
# - Monthly field aggregation provides a broader engineering perspective compared to row-level analysis.


