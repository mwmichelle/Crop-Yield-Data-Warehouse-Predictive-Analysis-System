# Crop Yield Data Warehouse Capstone Summary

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
- Fact rows: 26040
- Countries: 212
- Crops: 10
- Year range: 1990-2013
- Regression MAE: 19480.50
- Regression RMSE: 30616.93
- Regression R²: 0.8298
- Classification accuracy: 0.6957
- Classification precision (weighted): 0.6921
- Classification recall (weighted): 0.6957
- Classification F1 (weighted): 0.6923

## Innovation and business value
The project goes beyond simple reporting by combining warehousing and predictive analytics in one Python workflow. It supports decision-making for crop monitoring, comparative country analysis, and early yield performance assessment.
