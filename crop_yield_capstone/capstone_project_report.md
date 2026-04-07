# DSA2040A Capstone Project Report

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
- Fact rows: 26040
- Countries: 212
- Crops: 10
- Year Range: 1990-2013

### 7.1 Regression Results
- MAE: **19480.50**
- RMSE: **30616.93**
- R²: **0.8298**

### 7.2 Classification Results
- Accuracy: **0.6957**
- Precision (weighted): **0.6921**
- Recall (weighted): **0.6957**
- F1-score (weighted): **0.6923**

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
