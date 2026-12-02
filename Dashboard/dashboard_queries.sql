-- Credit Risk Dashboard - datasets
-- In the dashboard's Data tab, add each query below as its own dataset (name in the comment).


-- 1. kpis
SELECT
  COUNT(*)                     AS applicants,
  ROUND(AVG(TARGET) * 100, 2)  AS default_rate_pct,
  ROUND(AVG(SCORE), 0)         AS avg_score
FROM workspace.credit_risk.gold_scored;


-- 2. band_summary  (test data only, so it's an honest check of the model)
SELECT
  RISK_BAND,
  COUNT(*)                     AS applicants,
  ROUND(AVG(TARGET) * 100, 2)  AS actual_default_pct,
  ROUND(AVG(PD) * 100, 2)      AS predicted_default_pct,
  MIN(SCORE)                   AS min_score,
  MAX(SCORE)                   AS max_score
FROM workspace.credit_risk.gold_scored
WHERE SPLIT = 'test'
GROUP BY RISK_BAND
ORDER BY RISK_BAND;


-- 3. score_distribution
SELECT
  FLOOR(SCORE / 10) * 10       AS score_bucket,
  COUNT(*)                     AS applicants,
  ROUND(AVG(TARGET) * 100, 2)  AS default_rate_pct
FROM workspace.credit_risk.gold_scored
GROUP BY 1
ORDER BY 1;


-- 4. segments  (default rate by age, income type, education)
SELECT 'Age band' AS segment_type, AGE_BAND AS segment,
       COUNT(*) AS applicants, ROUND(AVG(TARGET) * 100, 2) AS default_rate_pct
FROM workspace.credit_risk.gold_scored GROUP BY AGE_BAND
UNION ALL
SELECT 'Income type', NAME_INCOME_TYPE,
       COUNT(*), ROUND(AVG(TARGET) * 100, 2)
FROM workspace.credit_risk.gold_scored GROUP BY NAME_INCOME_TYPE
UNION ALL
SELECT 'Education', NAME_EDUCATION_TYPE,
       COUNT(*), ROUND(AVG(TARGET) * 100, 2)
FROM workspace.credit_risk.gold_scored GROUP BY NAME_EDUCATION_TYPE;


-- 5. model_metrics
SELECT metric, value FROM workspace.credit_risk.model_metrics;


-- 6. top_drivers
SELECT feature, ROUND(coefficient, 3) AS coefficient, direction
FROM workspace.credit_risk.feature_importance
ORDER BY abs_coefficient DESC
LIMIT 10;


-- 7. fairness_check  (gender is NOT a model input - this checks the outcome)
SELECT
  CODE_GENDER,
  COUNT(*)                     AS applicants,
  ROUND(AVG(TARGET) * 100, 2)  AS actual_default_pct,
  ROUND(AVG(PD) * 100, 2)      AS predicted_default_pct
FROM workspace.credit_risk.gold_scored
WHERE SPLIT = 'test'
GROUP BY CODE_GENDER;


-- 8. top_reasons  (most common #1 reason among high-risk applicants)
SELECT REASON_1 AS top_reason, COUNT(*) AS applicants
FROM workspace.credit_risk.gold_scored
WHERE RISK_BAND = 'E'
GROUP BY REASON_1
ORDER BY applicants DESC
LIMIT 8;
