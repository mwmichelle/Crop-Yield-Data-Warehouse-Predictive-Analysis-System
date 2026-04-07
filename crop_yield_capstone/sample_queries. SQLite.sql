-- SQLite
# View sample data
SELECT * FROM fact_crop_yield LIMIT 10;

# Average yield by crop - which crops perform best on average?
SELECT i.item_name, AVG(f.yield_hg_per_ha) AS avg_yield
FROM fact_crop_yield f
JOIN dim_item i ON f.item_key = i.item_key
GROUP BY i.item_name
ORDER BY avg_yield DESC;

#Yield trend over time
SELECT y.year, AVG(f.yield_hg_per_ha) AS avg_yield
FROM fact_crop_yield f
JOIN dim_year y ON f.year_key = y.year_key
GROUP BY y.year
ORDER BY y.year;

#Top countries by yield - best performing countries
SELECT a.area_name, AVG(f.yield_hg_per_ha) AS avg_yield
FROM fact_crop_yield f
JOIN dim_area a ON f.area_key = a.area_key
GROUP BY a.area_name
ORDER BY avg_yield DESC
LIMIT 10;

#Check warehouse view
SELECT * FROM vw_crop_performance LIMIT 10;

