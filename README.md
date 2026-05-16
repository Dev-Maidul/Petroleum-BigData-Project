# Petroleum Production Big Data Project

## Project Overview

This project presents a complete petroleum production data-analysis workflow using a large petroleum-production dataset. The project focuses on data preprocessing, feature engineering, visualization, anomaly detection, and engineering interpretation using Python-based data-analysis tools.

The dataset contains petroleum production records from multiple Norwegian offshore petroleum fields and includes production variables, pressure variables, operational parameters, and anomaly-related information.

The project was completed as part of the **Big Data in Petroleum Engineering** course.

---

# Dataset Information

- Dataset Name: `petroleum_production_bigdata_assignment.csv`
- Approximate Size: 220 MB
- Total Rows: ~442,337
- Data Type: Petroleum production data
- Data Source Context:
  - Equinor Volve Dataset
  - Norwegian Offshore Directorate Open Data

The dataset contains:
- Oil production
- Gas production
- Water production
- Pressure variables
- Operational parameters
- Well information
- Field information
- Event notes
- Quality-control indicators

---

# Project Objectives

The main objectives of this project are:

- Load and inspect a large petroleum-production dataset
- Perform data preprocessing and cleaning
- Detect operational anomalies
- Create petroleum engineering features
- Analyze production behavior
- Generate engineering visualizations
- Interpret production trends and operational patterns

---

# Technologies Used

- Python
- pandas
- NumPy
- matplotlib
- seaborn
- Jupyter Notebook
- VS Code

---

# Project Structure

```text
Petroleum_Big_Data_Project/
│
├── code/
│   ├── 1_data_preprocessing.py
│   ├── 2_data_processing.py
│   └── 3_visualization.py
│
├── notebooks/
│   ├── 01_data_loading_and_preprocessing.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_visualization.ipynb
│   └── 04_engineering_interpretation_and_report.ipynb
│
├── outputs/
│   ├── cleaned_production_data.csv
│   ├── well_summary.csv
│   ├── field_monthly_summary.csv
│   ├── anomaly_summary.csv
│   ├── preprocessing_summary.csv
│   └── missing_value_summary.csv
│
├── figures/
│   ├── fig1_oil_trend.png
│   ├── fig2_water_cut_trend.png
│   ├── fig3_phase_production.png
│   ├── fig4_oil_boxplot.png
│   ├── fig5_correlation_heatmap.png
│   ├── fig6_anomaly_plot.png
│   └── fig7_field_monthly_summary.png
│
├── report/
│   └── report.pdf
│
├── README.md
└── ai_assistance_statement.md
```

---

# Data Preprocessing Tasks

The preprocessing workflow included:

- Missing value analysis
- Duplicate detection and removal
- Date parsing and datetime conversion
- Negative production anomaly detection
- Zero-production (shut-in) detection
- Pressure-quality analysis
- Data-quality flagging

Suspicious engineering records were flagged instead of blindly removed.

---

# Feature Engineering

The following petroleum engineering features were created:

- Total liquid production
- Water cut
- Gas-oil ratio (GOR)
- 7-day rolling oil-production average
- Well-level production summaries
- Field-level monthly summaries

---

# Visualization Tasks

The project includes multiple engineering visualizations such as:

- Oil production trends
- Water-cut trends
- Multiphase production comparison
- Production-distribution analysis
- Correlation heatmap
- Anomaly visualization
- Monthly field-level production trends

---

# Engineering Analysis

The analysis focused on:

- High-producing wells and fields
- Water-cut behavior
- Production instability
- Shut-in periods
- Operational anomalies
- Pressure-production relationships
- Reservoir-performance indicators

---

# How to Run the Project

## 1. Clone or Download the Project

Place the dataset file inside the `data/` folder.

## 2. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn jupyter openpyxl
```

## 3. Run Notebooks Sequentially

Run notebooks in the following order:

1. `01_data_loading_and_preprocessing.ipynb`
2. `02_feature_engineering.ipynb`
3. `03_visualization.ipynb`
4. `04_engineering_interpretation_and_report.ipynb`

---

# Important Notes

- The dataset is a teaching-expanded dataset and not a direct operational production database.
- Engineering conclusions should be interpreted cautiously.
- Correlation does not imply causation.
- Additional reservoir and geological data would be required for operational decision-making.

---

# References

- Equinor Volve Data Sharing
- Norwegian Offshore Directorate Open Data
- pandas Documentation
- NumPy Documentation
- Matplotlib Documentation
- Seaborn Documentation

---

# Author

Md Maidul Islam  
BSc Computer Science and Engineering  
China University of Petroleum, Beijing

```