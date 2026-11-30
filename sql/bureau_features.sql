-- Bureau aggregates: one row per applicant (SK_ID_CURR).
--
-- Input:  table `bureau` (Home Credit bureau.csv), one row per credit reported by the
--         credit bureau; SK_ID_BUREAU is unique. It must be registered in DuckDB under
--         that name before this query runs.
-- Output: SK_ID_CURR plus four features. Applicants with no bureau records get no row
--         here; the LEFT JOIN on SK_ID_CURR in Python leaves their features missing and
--         sets has_bureau.
--
-- No leakage across the train/valid/test split: every value comes from one applicant's
-- own credits and nothing is fitted on other applicants. Bureau records date from before
-- the application (DAYS_CREDIT <= 0).
--
-- Data quirks, kept as they are:
--   * AMT_CREDIT_SUM_DEBT is missing on part of the credits (SUM skips them; if all of an
--     applicant's values are missing, BUREAU_TOTAL_DEBT is NULL) and negative on a few.
--   * Amounts are summed across CREDIT_CURRENCY values; almost all credits are in
--     "currency 1".

SELECT
    SK_ID_CURR,
    COUNT(*)                                     AS BUREAU_CREDIT_COUNT,
    CAST(SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) AS BIGINT)
                                                 AS BUREAU_ACTIVE_COUNT,
    MAX(CREDIT_DAY_OVERDUE)                      AS BUREAU_MAX_OVERDUE_DAYS,
    SUM(AMT_CREDIT_SUM_DEBT)                     AS BUREAU_TOTAL_DEBT
FROM bureau
GROUP BY SK_ID_CURR
ORDER BY SK_ID_CURR
