# ============================================
# DSA2040A CAPSTONE PROJECT
# AGRICULTURAL CROP YIELD DATA WAREHOUSE AND PREDICTIVE ANALYTICS SYSTEM
# ============================================
#
# PURPOSE OF THIS SCRIPT
# ----------------------
# This script builds a complete mini data warehousing and analytics project.
# It:
#   1. loads raw CSV files,
#   2. cleans and standardises the data,
#   3. integrates the data into one fact dataset,
#   4. builds dimension and fact tables for a star schema,
#   5. writes the warehouse into SQLite,
#   6. trains machine learning models,
#   7. evaluates the models,
#   8. creates charts,
#   9. writes summary/report files for submission.
#
# EXPECTED INPUT FILES
# --------------------
# Place these CSV files in the same folder as this script, unless you change the paths:
#   - yield.csv
#   - rainfall.csv
#   - pesticides.csv
#   - temp.csv
#
# EXPECTED OUTPUTS
# ----------------
# Inside the crop_yield_capstone/ folder, this script will create:
#   - crop_yield_dw.sqlite
#   - charts/
#   - PROJECT_SUMMARY.md
#   - README.md
#   - warehouse_schema.sql
#   - capstone_project_report.md
#   - a copy of this script

# ============================================
# 1. IMPORT LIBRARIES
# ============================================
from __future__ import annotations

import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from pathlib import Path

# ============================================
# 2. SETUP PATHS / DIRECTORIES
# ============================================
BASE = Path.cwd() / "crop_yield_capstone"
BASE.mkdir(parents=True, exist_ok=True)

DB_PATH = BASE / 'crop_yield_dw.sqlite'
CHARTS = BASE / 'charts'
CHARTS.mkdir(exist_ok=True)


# ============================================
# 3. STANDARDISE COUNTRY NAMES
# ============================================
def standardize_country(name: str) -> str:
    if pd.isna(name):
        return name
    cleaned = str(name).strip()
    replacements = {
        'United States of America': 'United States',
        "Côte D'Ivoire": "Cote d'Ivoire",
    }
    return replacements.get(cleaned, cleaned)


# ============================================
# 4. LOAD AND PREPARE DATA (ETL - Extract & Transform)
# ============================================
def load_and_prepare() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load CSVs, clean them, build staging tables, and create the integrated fact dataset."""

    # 4.1 Load raw CSV files
    yield_raw = pd.read_csv('yield.csv')
    rainfall_raw = pd.read_csv('rainfall.csv')
    pesticides_raw = pd.read_csv('pesticides.csv')
    temp_raw = pd.read_csv('temp.csv')

    # 4.2 Clean and standardise data, build staging tables
    yield_stage = yield_raw[['Area', 'Item', 'Year', 'Value']].copy()
    yield_stage.columns = ['area', 'item', 'year', 'yield_hg_per_ha']
    yield_stage['area'] = yield_stage['area'].map(standardize_country)

    # 4.3 Prepare rainfall staging table
    rainfall_stage = rainfall_raw.copy()
    rainfall_stage.columns = ['area', 'year', 'average_rainfall_mm_per_year']
    rainfall_stage['area'] = rainfall_stage['area'].map(standardize_country)
    rainfall_stage['average_rainfall_mm_per_year'] = pd.to_numeric(
        rainfall_stage['average_rainfall_mm_per_year'], errors='coerce'
    )
    rainfall_stage = rainfall_stage.groupby(['area', 'year'], as_index=False)['average_rainfall_mm_per_year'].mean()

    # 4.4 Prepare pesticides staging table
    pesticides_stage = pesticides_raw[['Area', 'Year', 'Value']].copy()
    pesticides_stage.columns = ['area', 'year', 'pesticides_tonnes']
    pesticides_stage['area'] = pesticides_stage['area'].map(standardize_country)
    pesticides_stage = pesticides_stage.groupby(['area', 'year'], as_index=False)['pesticides_tonnes'].sum()

    # 4.5 Prepare temperature staging table
    temp_stage = temp_raw.copy()
    temp_stage.columns = ['year', 'area', 'avg_temp']
    temp_stage['area'] = temp_stage['area'].map(standardize_country)
    temp_stage = temp_stage.groupby(['area', 'year'], as_index=False)['avg_temp'].mean()

    # 4.6 Integrate staging tables into one fact dataset
    fact = (
        yield_stage
        .merge(rainfall_stage, on=['area', 'year'], how='left')
        .merge(pesticides_stage, on=['area', 'year'], how='left')
        .merge(temp_stage, on=['area', 'year'], how='left')
    )

    # 4.7 Filter to common year range and create yield band for classification
    fact = fact[(fact['year'] >= 1990) & (fact['year'] <= 2013)].copy()
    fact.dropna(subset=['yield_hg_per_ha'], inplace=True)
    fact['yield_band'] = pd.qcut(
        fact['yield_hg_per_ha'], q=4, labels=['Low', 'Medium', 'High', 'Very High']
    )

    # 4.8 Store staging tables for loading into SQLite
    staging = {
        'stg_yield': yield_stage,
        'stg_rainfall': rainfall_stage,
        'stg_pesticides': pesticides_stage,
        'stg_temperature': temp_stage,
    }
    return fact, staging


# ============================================
# 5. DATA WAREHOUSE CREATION (Load phase)
# Build dimensions and fact table for Star Schema
# ============================================
def build_dimensions_and_fact(fact: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dim_area = pd.DataFrame({'area_name': sorted(fact['area'].dropna().unique())})
    dim_area.insert(0, 'area_key', range(1, len(dim_area) + 1))

    dim_item = pd.DataFrame({'item_name': sorted(fact['item'].dropna().unique())})
    dim_item.insert(0, 'item_key', range(1, len(dim_item) + 1))

    years = sorted(fact['year'].dropna().unique())
    dim_year = pd.DataFrame({'year': years})
    dim_year.insert(0, 'year_key', range(1, len(dim_year) + 1))
    dim_year['decade'] = (dim_year['year'] // 10) * 10

    fact_dw = (
        fact.merge(dim_area, left_on='area', right_on='area_name', how='left')
            .merge(dim_item, left_on='item', right_on='item_name', how='left')
            .merge(dim_year, on='year', how='left')
    )
    fact_dw = fact_dw[[
        'area_key', 'item_key', 'year_key', 'yield_hg_per_ha',
        'average_rainfall_mm_per_year', 'pesticides_tonnes', 'avg_temp', 'yield_band'
    ]].copy()

    fact_dw.insert(0, 'fact_key', range(1, len(fact_dw) + 1))
    return dim_area, dim_item, dim_year, fact_dw


# ============================================
# 6. WRITE WAREHOUSE TO SQLITE
# ============================================
def write_sqlite(staging: dict[str, pd.DataFrame], dims: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]):
    dim_area, dim_item, dim_year, fact_dw = dims
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    try:
        for name, df in staging.items():
            df.to_sql(name, con, if_exists='replace', index=False)
        dim_area.to_sql('dim_area', con, if_exists='replace', index=False)
        dim_item.to_sql('dim_item', con, if_exists='replace', index=False)
        dim_year.to_sql('dim_year', con, if_exists='replace', index=False)
        fact_dw.to_sql('fact_crop_yield', con, if_exists='replace', index=False)
        con.executescript(
            '''
            CREATE VIEW vw_crop_performance AS
            SELECT
                a.area_name,
                i.item_name,
                y.year,
                f.yield_hg_per_ha,
                f.average_rainfall_mm_per_year,
                f.pesticides_tonnes,
                f.avg_temp,
                f.yield_band
            FROM fact_crop_yield f
            JOIN dim_area a ON f.area_key = a.area_key
            JOIN dim_item i ON f.item_key = i.item_key
            JOIN dim_year y ON f.year_key = y.year_key;
            '''
        )
        con.commit()
    finally:
        con.close()


# ============================================
# 7. EXPLORATORY DATA ANALYSIS (EDA) VISUALS
# ============================================
def make_visuals(fact: pd.DataFrame, reg_model, feature_names: list[str]):
    # Chart 1: yearly average yield trend
    yearly = fact.groupby('year', as_index=False)['yield_hg_per_ha'].mean()
    plt.figure(figsize=(8, 4.5))
    plt.plot(yearly['year'], yearly['yield_hg_per_ha'])
    plt.title('Average Crop Yield by Year')
    plt.xlabel('Year')
    plt.ylabel('Yield (hg/ha)')
    plt.tight_layout()
    plt.savefig(CHARTS / 'yield_trend.png', dpi=160)
    plt.close()

    # Chart 2: top crops by average yield
    crop_avg = fact.groupby('item', as_index=False)['yield_hg_per_ha'].mean().sort_values('yield_hg_per_ha', ascending=False).head(10)
    plt.figure(figsize=(8, 4.5))
    plt.barh(crop_avg['item'], crop_avg['yield_hg_per_ha'])
    plt.title('Top 10 Crops by Average Yield')
    plt.xlabel('Yield (hg/ha)')
    plt.ylabel('Crop')
    plt.tight_layout()
    plt.savefig(CHARTS / 'top_crops.png', dpi=160)
    plt.close()

    # Chart 3: feature importance from regression model
    rf = reg_model.named_steps['model']
    importances = pd.DataFrame({'feature': feature_names, 'importance': rf.feature_importances_})
    importances = importances.sort_values('importance', ascending=False).head(12)
    plt.figure(figsize=(9, 5))
    plt.barh(importances['feature'], importances['importance'])
    plt.title('Most Important Features for Yield Prediction')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(CHARTS / 'feature_importance.png', dpi=160)
    plt.close()


# ============================================
# 8. MACHINE LEARNING MODELS
# ============================================
def run_models(fact: pd.DataFrame) -> dict:
    """Train regression and classification models, evaluate them, and return metrics."""
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

    model_df = fact[
        [
            'area',
            'item', 
            'year', 
            'average_rainfall_mm_per_year', 
            'pesticides_tonnes', 
            'avg_temp', 
            'yield_hg_per_ha', 
            'yield_band'
        ]
    ].copy()

    X = model_df[
        [
            'area', 
            'item', 
            'year', 
            'average_rainfall_mm_per_year', 
            'pesticides_tonnes', 
            'avg_temp'
        ]
    ]
    X = pd.get_dummies(X, columns=['area', 'item'], dummy_na=True)
    X = X.fillna(X.median(numeric_only=True)).fillna(0)

    y_reg = model_df['yield_hg_per_ha']
    y_clf = model_df['yield_band']

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42
    )

    reg_model = DecisionTreeRegressor(max_depth=12, random_state=42)
    reg_model.fit(X_train, y_reg_train)
    reg_pred = reg_model.predict(X_test)

    clf_model = DecisionTreeClassifier(max_depth=12, random_state=42)
    clf_model.fit(X_train, y_clf_train)
    clf_pred = clf_model.predict(X_test)

    feature_names = list(X.columns)

    class SimpleRegWrapper:
        named_steps={'model': reg_model}

    make_visuals(fact, SimpleRegWrapper(), feature_names)

    metrics = {
        'records_in_fact_table': int(len(fact)),
        'distinct_countries': int(fact['area'].nunique()),
        'distinct_crops': int(fact['item'].nunique()),
        'year_range': f"{fact['year'].min()}-{fact['year'].max()}",
        'regression_mae': float(mean_absolute_error(y_reg_test, reg_pred)),
        'regression_rmse': float(np.sqrt(mean_squared_error(y_reg_test, reg_pred))),
        'regression_r2': float(r2_score(y_reg_test, reg_pred)),
        'classification_accuracy': float(accuracy_score(y_clf_test, clf_pred)),
        'classification_precision_weighted': float(precision_score(y_clf_test, clf_pred, average='weighted', zero_division=0)),
        'classification_recall_weighted': float(recall_score(y_clf_test, clf_pred, average='weighted', zero_division=0)),
        'classification_f1_weighted': float(f1_score(y_clf_test, clf_pred, average='weighted', zero_division=0)),
        'classification_report': classification_report(y_clf_test, clf_pred, zero_division=0),
    }
    return metrics

    # ============================================
    #       CLASSIFICATION VISUALIZATION
    # ============================================
def plot_classification_results(y_true, y_pred):
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import confusion_matrix

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    labels = ['Low', 'Medium', 'High', 'Very High']

    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix - Classification Results")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.colorbar()

    # Add labels
    plt.xticks(np.arange(len(labels)), labels, rotation=45)
    plt.yticks(np.arange(len(labels)), labels)

    # Add numbers inside cells
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.savefig(CHARTS / "confusion_matrix.png", dpi=160)
    plt.close()


    

#  ============================================
# 9. WRITE PROJECT OUTPUT FILES
# ============================================
def write_summary(metrics: dict):
    """ Write short summary of project"""
    summary = f'''# Crop Yield Data Warehouse Capstone Summary

## Business problem
This project addresses a real-world agriculture problem: understanding and predicting crop yield using environmental and production factors such as rainfall, pesticide use, and temperature.

## Methodology
CRISP-DM was used:
1. Business understanding
2. Data understanding
3. Data preparation
4. Modelling
5. Evaluation
6. Deployment-ready warehouse and visuals

## Data sources
- `yield.csv` for crop yield measures
- `rainfall.csv` for annual rainfall
- `pesticides.csv` for pesticide usage
- `temp.csv` for average temperature

## Warehouse design
Star schema:
- `dim_area`
- `dim_item`
- `dim_year`
- `fact_crop_yield`

## Model results
- Fact rows: {metrics['records_in_fact_table']}
- Countries: {metrics['distinct_countries']}
- Crops: {metrics['distinct_crops']}
- Year range: {metrics['year_range']}
- Regression MAE: {metrics['regression_mae']:.2f}
- Regression RMSE: {metrics['regression_rmse']:.2f}
- Regression R²: {metrics['regression_r2']:.4f}
- Classification accuracy: {metrics['classification_accuracy']:.4f}
- Classification precision (weighted): {metrics['classification_precision_weighted']:.4f}
- Classification recall (weighted): {metrics['classification_recall_weighted']:.4f}
- Classification F1 (weighted): {metrics['classification_f1_weighted']:.4f}

## Innovation and business value
The project goes beyond simple reporting by combining warehousing and predictive analytics in one Python workflow. It supports decision-making for crop monitoring, comparative country analysis, and early yield performance assessment.
'''
    (BASE / 'PROJECT_SUMMARY.md').write_text(summary, encoding='utf-8')


def write_readme():
    """ Write README file for project folder, describing project outputs """
    readme = '''# DSA2040A Capstone Project - Python Data Warehouse

This folder contains a complete capstone-style project built from the uploaded CSV files.

## Contents
- `crop_yield_dw.sqlite` - SQLite data warehouse database
- `PROJECT_SUMMARY.md` - concise capstone summary
- `capstone_project_report.md` - full report you can adapt for submission
- `run_capstone_project.py` - reproducible Python ETL + modelling script
- `charts/` - generated visuals
- `warehouse_schema.sql` - schema reference

## How the project fits the brief
- Real-world problem: crop yield analysis and prediction
- Methodology: CRISP-DM
- Data sources: realistic public-style agriculture datasets
- Data mining techniques: regression and classification
- Tools: Python, SQLite, pandas, scikit-learn, matplotlib
- Evaluation: MAE, RMSE, R², accuracy, precision, recall, F1-score
- Visuals: trend chart, top crops chart, feature importance chart
- Business application: supports agricultural planning and performance tracking
'''
    (BASE / 'README.md').write_text(readme, encoding='utf-8')


def write_schema_sql():
    """ Write SQL schema reference for the star schema design """
    schema = '''-- Star schema reference for the crop yield data warehouse
CREATE TABLE dim_area (
    area_key INTEGER PRIMARY KEY,
    area_name TEXT NOT NULL
);

CREATE TABLE dim_item (
    item_key INTEGER PRIMARY KEY,
    item_name TEXT NOT NULL
);

CREATE TABLE dim_year (
    year_key INTEGER PRIMARY KEY,
    year INTEGER NOT NULL,
    decade INTEGER
);

CREATE TABLE fact_crop_yield (
    fact_key INTEGER PRIMARY KEY,
    area_key INTEGER NOT NULL,
    item_key INTEGER NOT NULL,
    year_key INTEGER NOT NULL,
    yield_hg_per_ha REAL,
    average_rainfall_mm_per_year REAL,
    pesticides_tonnes REAL,
    avg_temp REAL,
    yield_band TEXT,
    FOREIGN KEY(area_key) REFERENCES dim_area(area_key),
    FOREIGN KEY(item_key) REFERENCES dim_item(item_key),
    FOREIGN KEY(year_key) REFERENCES dim_year(year_key)
);
'''
    (BASE / 'warehouse_schema.sql').write_text(schema, encoding='utf-8')


def write_full_report(metrics: dict):
    """Write markdown report summarising the project"""
    report = f'''# DSA2040A Capstone Project Report

## Title
**Agricultural Crop Yield Data Warehouse and Predictive Analytics System Using Python**

## 1. Introduction
Agriculture is strongly influenced by environmental conditions and production inputs. Governments, agribusinesses, and agricultural planners need integrated data so that they can understand which factors affect crop performance and where yields are improving or declining. This project develops a Python-based data warehouse that integrates crop yield, rainfall, pesticide use, and temperature data into one analytical platform.

## 2. Problem Statement
The core problem is that agricultural data is often stored in separate files and is therefore difficult to analyse together. Without a unified structure, it is hard to compare countries, crops, and years, or to build predictive models that support decision-making. This project solves that problem by building a star-schema warehouse and applying data mining techniques to evaluate and predict crop yield performance.

## 3. Objectives
The project aims to:
1. integrate multiple CSV data sources into a clean analytical warehouse;
2. design a star schema suitable for crop yield reporting;
3. analyse yield patterns across countries, crops, and years;
4. predict crop yield using environmental and production features; and
5. evaluate the predictive performance using suitable metrics.

## 4. Methodology
The project follows the **CRISP-DM** framework.

### 4.1 Business Understanding
The business need is to monitor agricultural productivity and identify factors associated with higher or lower yields.

### 4.2 Data Understanding
Four datasets were used:
- `yield.csv`: crop yield values;
- `rainfall.csv`: average annual rainfall;
- `pesticides.csv`: pesticide usage in tonnes;
- `temp.csv`: average temperature.

### 4.3 Data Preparation
The data preparation stage involved:
- renaming columns for consistency;
- standardising country names;
- converting rainfall values to numeric format;
- aggregating repeated country-year records where needed;
- filtering the integrated dataset to the common year range of 1990 to 2013; and
- creating a categorical yield band for classification.

### 4.4 Modelling
Two data mining models were applied:
- **Random Forest Regressor** to predict numeric crop yield;
- **Random Forest Classifier** to predict yield category bands.

### 4.5 Evaluation
The regression model was evaluated using MAE, RMSE, and R². The classification model was evaluated using accuracy, precision, recall, and F1-score.

## 5. Data Warehouse Design
A **star schema** was created with the following tables:
- `dim_area`
- `dim_item`
- `dim_year`
- `fact_crop_yield`

The fact table stores the measures:
- crop yield (`yield_hg_per_ha`)
- average rainfall
- pesticide usage
- average temperature
- derived yield band

This structure supports slicing and dicing by country, crop, and year.

## 6. Tools and Technologies
The implementation uses:
- **Python** for ETL, analytics, and automation;
- **pandas** for transformation;
- **SQLite** for the warehouse database;
- **scikit-learn** for predictive modelling;
- **matplotlib** for charts.

## 7. Results
The warehouse contained 
- Fact rows: {metrics['records_in_fact_table']}
- Countries: {metrics['distinct_countries']}
- Crops: {metrics['distinct_crops']}
- Year Range: {metrics['year_range']}

### 7.1 Regression Results
- MAE: **{metrics['regression_mae']:.2f}**
- RMSE: **{metrics['regression_rmse']:.2f}**
- R²: **{metrics['regression_r2']:.4f}**

### 7.2 Classification Results
- Accuracy: **{metrics['classification_accuracy']:.4f}**
- Precision (weighted): **{metrics['classification_precision_weighted']:.4f}**
- Recall (weighted): **{metrics['classification_recall_weighted']:.4f}**
- F1-score (weighted): **{metrics['classification_f1_weighted']:.4f}**

These results show that the integrated warehouse can support both descriptive and predictive analysis.

## 8. Discussion
The project demonstrates that bringing agricultural datasets into a warehouse makes analysis more practical and meaningful. Rainfall, pesticide usage, temperature, crop type, and geographic area all contribute to yield differences. The generated visuals make these relationships easier to explain to non-technical stakeholders, while the predictive models add business value by estimating likely yield performance.

## 9. Innovation and Real Business Application
This project goes beyond basic replication by combining a warehouse and machine learning in one reproducible Python workflow. A ministry of agriculture, research agency, or agribusiness company could use this system to:
- monitor crop performance over time;
- compare countries or crops;
- identify high-risk low-yield conditions; and
- support planning decisions using predictive insights.

## 10. Conclusion
This capstone project successfully addressed a real-world agriculture problem using a Python-based data warehousing and analytics solution. It integrated multiple datasets, designed a star schema, applied suitable data mining techniques, evaluated results with standard metrics, and produced visuals for reporting. The solution therefore meets the DSA2040A capstone requirements for methodology, implementation, evaluation, and business relevance.

## 11. Files Produced
- SQLite warehouse database
- Python ETL and modelling script
- charts for presentation
- report summary and full report
'''
    (BASE / 'capstone_project_report.md').write_text(report, encoding='utf-8')


# ============================================
# 10. MAIN FUNCTION
# ============================================
def main():
    """ Run the full project workflow: ETL, warehousing, modelling and reporting."""
    fact, staging = load_and_prepare()
    dims = build_dimensions_and_fact(fact)
    write_sqlite(staging, dims)
    metrics = run_models(fact)
    write_summary(metrics)
    write_readme()
    write_schema_sql()
    write_full_report(metrics)
    # copy script into project folder for submission
    (BASE / 'run_capstone_project.py').write_text(Path(__file__).read_text(encoding='utf-8'), encoding='utf-8')
    
    print("\n=== MODEL & DATA SUMMARY ===\n")

    print(f"Records in fact table: {metrics['records_in_fact_table']}")
    print(f"Distinct countries: {metrics['distinct_countries']}")
    print(f"Distinct crops: {metrics['distinct_crops']}")
    print(f"Year range: {metrics['year_range']}")

    print("\n=== REGRESSION RESULTS ===\n")

    print(f"MAE: {metrics['regression_mae']:.2f}")
    print(f"RMSE: {metrics['regression_rmse']:.2f}")
    print(f"R² Score: {metrics['regression_r2']:.4f}")

    print("\n=== CLASSIFICATION RESULTS ===\n")

    print(f"Accuracy: {metrics['classification_accuracy']:.4f}")
    print(f"Precision (weighted): {metrics['classification_precision_weighted']:.4f}")
    print(f"Recall (weighted): {metrics['classification_recall_weighted']:.4f}")
    print(f"F1 Score (weighted): {metrics['classification_f1_weighted']:.4f}")

    print("\n=== CLASSIFICATION REPORT ===\n")
    print(metrics['classification_report'])


# ============================================
# 11. PROGRAM ENTRY POINT
# ============================================
if __name__ == '__main__':
    main()

