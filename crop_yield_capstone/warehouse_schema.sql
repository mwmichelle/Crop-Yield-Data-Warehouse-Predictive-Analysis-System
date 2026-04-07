-- Star schema reference for the crop yield data warehouse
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
