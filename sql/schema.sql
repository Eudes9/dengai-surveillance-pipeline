-- Schéma de la base de surveillance dengue
-- Inspiré de la structure type "site / observations climatiques / observations cas"
-- utilisée dans les systèmes de surveillance syndromique.

CREATE TABLE IF NOT EXISTS sites (
    site_code   VARCHAR(10) PRIMARY KEY,   -- ex: 'sj' (San Juan), 'iq' (Iquitos)
    site_name   VARCHAR(100) NOT NULL,
    country     VARCHAR(100) NOT NULL
);

CREATE TABLE IF NOT EXISTS climate_observations (
    id                  SERIAL PRIMARY KEY,
    site_code           VARCHAR(10) REFERENCES sites(site_code),
    year                INT NOT NULL,
    week_of_year        INT NOT NULL,
    week_start_date     DATE NOT NULL,
    ndvi_ne             DOUBLE PRECISION,
    ndvi_nw             DOUBLE PRECISION,
    ndvi_se             DOUBLE PRECISION,
    ndvi_sw             DOUBLE PRECISION,
    precipitation_mm    DOUBLE PRECISION,
    avg_temp_k          DOUBLE PRECISION,
    max_temp_k          DOUBLE PRECISION,
    min_temp_k          DOUBLE PRECISION,
    relative_humidity   DOUBLE PRECISION,
    UNIQUE (site_code, year, week_of_year)
);

CREATE TABLE IF NOT EXISTS case_observations (
    id                  SERIAL PRIMARY KEY,
    site_code           VARCHAR(10) REFERENCES sites(site_code),
    year                INT NOT NULL,
    week_of_year        INT NOT NULL,
    week_start_date     DATE NOT NULL,
    total_cases         INT NOT NULL,
    UNIQUE (site_code, year, week_of_year)
);

-- Table de sortie : alertes/signaux détectés (étape 4 du projet)
CREATE TABLE IF NOT EXISTS detected_signals (
    id                  SERIAL PRIMARY KEY,
    site_code           VARCHAR(10) REFERENCES sites(site_code),
    year                INT NOT NULL,
    week_of_year        INT NOT NULL,
    observed_cases      INT NOT NULL,
    expected_cases       DOUBLE PRECISION,
    threshold           DOUBLE PRECISION,
    is_alert            BOOLEAN NOT NULL DEFAULT FALSE,
    detection_method    VARCHAR(50)
);

INSERT INTO sites (site_code, site_name, country) VALUES
    ('sj', 'San Juan', 'Puerto Rico'),
    ('iq', 'Iquitos', 'Peru')
ON CONFLICT (site_code) DO NOTHING;
