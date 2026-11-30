# Decisions

Entries are added only after Andrew decides. Append each new entry at the end of this file, under Entries.

## Entry template

```text
### D-XX · <short title> · <YYYY-MM-DD>
- Options considered: …
- Choice (Andrew): …
- Why: …
- Effect on metrics, if measured: …
```

## Entries

### D-01 · KS and PR-AUC definitions · 2026-11-27

- Options considered: KS absolute max|TPR − FPR| vs signed max(TPR − FPR); PR-AUC as average precision vs trapezoidal area under the PR curve
- Choice (Andrew): absolute KS; average precision
- Why:
  - KS: the absolute definition is the standard two-sample KS used in credit scoring and matches scipy.stats.ks_2samp, so results are comparable. Direction is already visible from Gini; a signed KS would show 0 for a reversed model, which is misleading.
  - PR-AUC: average precision weights precision by recall increments, as in scikit-learn. Trapezoidal integration interpolates linearly between PR points and overstates the area.
- Effect on metrics, if measured: none, definitions only

### D-02 · DAYS_EMPLOYED placeholder 365243 · 2026-11-30

- Options considered: NaN; NaN + flag "is_placeholder"; keep as is; drop rows
- Choice (Andrew): NaN + flag "is_placeholder"
- Why:
  - 55,374 rows (18%) have DAYS_EMPLOYED = 365243; 55,352 of them are pensioners and 22 unemployed, so the value is a code for "not working", not a data error.
  - Their default rate is 5.4% vs 8.7% for everyone else. NaN alone would let the median imputer turn a pensioner into a typical employee and lose this difference; the flag keeps the group visible. Keeping the raw value would distort scaling and coefficients in logistic regression, and dropping the rows would leave the model unable to score pensioners at all.
  - The imputation median is fitted on train only, inside the sklearn Pipeline.
  - Limitation: the flag is strongly tied to age (pensioners are older), so SHAP may split credit between the two.
- Effect on metrics, if measured: not measured yet

### D-03 · Exclude CODE_GENDER · 2026-11-30

- Options considered: keep as a feature; exclude
- Choice (Andrew): exclude
- Why:
  - Men default more often than women in this data (10.1% vs 7.0%), so the feature would probably add a little AUC.
  - Sex is a protected attribute: its use in credit decisions is restricted or prohibited in many jurisdictions, and the LLM layer would repeat it to the analyst as a reason for a decision.
  - Limitation: dropping the column does not remove the information, because occupation, car ownership and similar features can act as proxies. This is stated in the README instead of claiming the model is fair.
- Effect on metrics, if measured: not measured yet

### D-04 · Ratio features: credit/income, annuity/income · 2026-11-30

- Options considered: add both; add one; none
- Choice (Andrew): add both
- Why:
  - Lenders judge affordability by ratios, not raw amounts: credit/income is debt-to-income, annuity/income is payment-to-income. A linear model cannot build a ratio from the raw columns.
  - Medians barely differ (credit/income 3.27 vs 3.25; annuity/income 0.162 vs 0.169), but quintiles show the shape: the default rate rises with annuity/income from 7.2% in the lowest quintile to 8.5-8.7% in the top two, while credit/income is an inverted U (7.3% → 8.9% → 7.3%). LightGBM can use that shape; logistic regression mostly cannot.
  - Limitations: the two ratios are strongly correlated (Spearman 0.79) and also correlated with the raw amounts, so SHAP will split credit between them. AMT_ANNUITY is missing in 12 rows, so annuity/income is NaN there and goes through the same imputer. Income has no zeros, so division is safe.
- Effect on metrics, if measured: logistic regression, valid: Gini 0.4961 with the ratios vs 0.4955 without (+0.0006), no measurable gain for a linear model, consistent with the inverted U shape of credit/income. To be re-measured with LightGBM in Stage 2.

### D-05 · Train/valid/test split · 2026-11-30

- Options considered: stratified 70/15/15; stratified 80/10/10; out-of-time split; 5-fold CV
- Choice (Andrew): stratified 70/15/15 by TARGET, seed 42
- Why:
  - Train fits the model, valid is used for every choice (model, calibration, cutoff), test is used once in P8, so the final estimate is not optimistic.
  - 70/15/15 leaves about 3,700 defaults in valid (vs about 2,500 at 80/10/10), which keeps AUC, calibration bins and the cutoff table stable; the extra 30k training rows would add little.
  - Stratification keeps the 8.07% default rate equal in all three parts. SK_ID_CURR is unique, so no client appears in two parts.
  - Limitation: the data has no application date, so an out-of-time split, the standard in banking, is not possible. Stated in the README.
- Effect on metrics, if measured: not measured yet

### D-06 · Class weights · 2026-11-30

- Options considered: class_weight=None; class_weight="balanced"
- Choice (Andrew): None, for both logistic regression and LightGBM
- Why:
  - The output must be a usable PD. With no weights the average prediction matches the real default rate; "balanced" weighs each default 11.4 times more and shifts predictions towards 50%, so they would need recalibration.
  - Weighting barely changes the ranking, so Gini and KS gain little.
  - Imbalance is handled elsewhere: threshold-free metrics (Gini, KS, PR-AUC) and an explicit cutoff chosen from the cutoff table.
- Effect on metrics, if measured: valid: Gini 0.4961 (None) vs 0.4963 (balanced); mean PD 0.0810 vs 0.4216 against an observed 0.0807; Brier 0.0683 vs 0.2035. Same ranking, unusable probabilities, so None stays.

### D-07 · Missing values: MISSING category and missing indicators · 2026-11-30

- Options considered: median + most-frequent, no indicators; MISSING category for categoricals only; MISSING category + median with add_indicator
- Choice (Andrew): categoricals get their own "MISSING" category; numerics get the median plus a missing indicator (add_indicator), except DAYS_EMPLOYED, which keeps only the D-02 flag
- Why:
  - Missingness carries signal. OCCUPATION_TYPE is missing for 31% of applicants (default 6.5%, 57% of them pensioners), and most-frequent would relabel them all as Laborers (default 10.6%). EXT_SOURCE_3 defaults 9.3% when missing vs 7.8% when present.
  - DAYS_EMPLOYED has no NaN in the raw data apart from the 365243 placeholder, so its indicator would duplicate the D-02 flag.
  - Imputers and indicators are fitted on train only, inside the Pipeline.
  - Limitation: many indicators duplicate each other (the AVG/MODE/MEDI building block shares one missingness pattern). The ANNUITY_TO_INCOME indicator duplicates the AMT_ANNUITY one (12 rows); kept, as it is harmless under L2.
- Effect on metrics, if measured: not measured separately; the number of indicator columns is reported in reports/metrics.json

### D-08 · Exclude NAME_FAMILY_STATUS and CNT_FAM_MEMBERS · 2026-11-30

- Options considered: CODE_GENDER only; plus NAME_FAMILY_STATUS; plus NAME_FAMILY_STATUS and CNT_FAM_MEMBERS; plus marital status, age and children
- Choice (Andrew): exclude CODE_GENDER, NAME_FAMILY_STATUS and CNT_FAM_MEMBERS; keep DAYS_BIRTH and CNT_CHILDREN
- Why:
  - Marital status is a prohibited basis for credit decisions in some jurisdictions (e.g. ECOA/Reg B in the US), and the LLM layer would repeat it to the analyst as a reason.
  - CNT_FAM_MEMBERS − CNT_CHILDREN is 2 for every married or civil-marriage applicant and 1 for everyone else (checked on the full table), so keeping CNT_FAM_MEMBERS would let the model rebuild marital status.
  - Age stays: the default rate falls from 11.4% at 20-30 to 4.9% at 60-70, the strongest pattern in the EDA. Under Reg B, age may be used in an empirically derived, statistically sound scoring system as long as older applicants are not given a negative value for age; here older applicants get a lower PD.
  - CNT_CHILDREN stays: dependents are a monthly expense, so the count speaks to affordability rather than to who the applicant is.
  - Limitation: younger applicants get a higher PD partly because of age, and weaker proxies remain (NAME_TYPE_SUITE = "Spouse, partner", age and income-type patterns). Stated in the README.
- Effect on metrics, if measured: not measured

### D-09 · Logistic regression regularisation: C = 1.0, no tuning · 2026-11-30

- Options considered: C = 1.0 (sklearn default); grid C ∈ {0.01, 0.1, 1, 10} picked by validation Gini
- Choice (Andrew): C = 1.0, no tuning
- Why: with ~215k training rows and scaled features, L2 at C = 1 is weak and tuning should change Gini little; validation stays clean for later choices.
- Effect on metrics, if measured: not measured

### D-10 · Baseline features from application_train only · 2026-11-30

- Options considered: application_train only; plus bureau aggregates now
- Choice (Andrew): application_train only
- Why: bureau aggregates need their own decisions (which aggregates, time windows, missing values for applicants without bureau history), so they get a separate stage. Keeping bureau out of the baseline also makes its effect a clean delta in Stage 3: same split and model, only the bureau features change.
- Effect on metrics, if measured: not measured
