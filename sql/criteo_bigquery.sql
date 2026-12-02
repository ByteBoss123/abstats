-- Criteo Uplift v2.1 (13.98M users) in BigQuery: per-arm raw and CUPED sufficient statistics.
-- Load: bq load --source_format=CSV --skip_leading_rows=1 abstats_demo.criteo gs://<bucket>/criteo.csv.gz \
--   f0:FLOAT64,...,f11:FLOAT64,treatment:INT64,conversion:INT64,visit:INT64,exposure:INT64
-- CUPED theta = OLS of each metric on the 12 pre-treatment features, pooled over both arms
-- (treatment excluded), fitted with BigQuery ML's exact normal-equation solver.
CREATE OR REPLACE MODEL abstats_demo.cuped_visit
OPTIONS(model_type='linear_reg', input_label_cols=['visit'], data_split_method='NO_SPLIT', optimize_strategy='NORMAL_EQUATION')
AS SELECT f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, visit FROM abstats_demo.criteo;

CREATE OR REPLACE MODEL abstats_demo.cuped_conversion
OPTIONS(model_type='linear_reg', input_label_cols=['conversion'], data_split_method='NO_SPLIT', optimize_strategy='NORMAL_EQUATION')
AS SELECT f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, conversion FROM abstats_demo.criteo;

CREATE OR REPLACE TABLE abstats_demo.criteo_suff_stats AS
WITH q AS (
  SELECT treatment, visit, conversion, predicted_visit AS pv, predicted_conversion AS pc
  FROM ML.PREDICT(MODEL abstats_demo.cuped_conversion,
       (SELECT * FROM ML.PREDICT(MODEL abstats_demo.cuped_visit, TABLE abstats_demo.criteo)))
)
SELECT treatment, COUNT(*) AS n,
  AVG(visit) AS visit_mean, VAR_SAMP(visit) AS visit_var,
  AVG(conversion) AS conv_mean, VAR_SAMP(conversion) AS conv_var,
  AVG(visit - pv) AS visit_resid_mean, VAR_SAMP(visit - pv) AS visit_resid_var,
  AVG(conversion - pc) AS conv_resid_mean, VAR_SAMP(conversion - pc) AS conv_resid_var
FROM q GROUP BY treatment;

SELECT * FROM abstats_demo.criteo_suff_stats ORDER BY treatment;

-- Covariate balance: standardized mean difference of each pre-treatment feature by arm
-- (shown for f0; the run repeats it for f0..f11 with UNION ALL). Feed to abstats.balance_from_smd.
SELECT 'f0' AS feature,
  (AVG(IF(treatment=1,f0,NULL)) - AVG(IF(treatment=0,f0,NULL)))
  / SQRT((VAR_SAMP(IF(treatment=1,f0,NULL)) + VAR_SAMP(IF(treatment=0,f0,NULL)))/2) AS smd
FROM abstats_demo.criteo;
