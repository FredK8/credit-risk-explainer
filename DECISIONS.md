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
  - Lenders judge affordability by ratios, not raw amounts: credit/income is loan-to-income, annuity/income is payment-to-income. A linear model cannot build a ratio from the raw columns.
  - Medians barely differ (credit/income 3.27 vs 3.25; annuity/income 0.162 vs 0.169), but quintiles show the shape: the default rate rises with annuity/income from 7.2% in the lowest quintile to 8.5-8.7% in the top two, while credit/income is an inverted U (7.3% → 8.9% → 7.3%). LightGBM can use that shape; logistic regression mostly cannot.
  - Limitations: the two ratios are strongly correlated (Spearman 0.79) and also correlated with the raw amounts, so SHAP will split credit between them. AMT_ANNUITY is missing in 12 rows, so annuity/income is NaN there and goes through the same imputer. Income has no zeros, so division is safe.
- Effect on metrics, if measured: logistic regression, valid: Gini 0.4961 with the ratios vs 0.4955 without (+0.0006), no measurable gain for a linear model, consistent with the inverted U shape of credit/income. LightGBM, valid: Gini 0.5083 with the ratios vs 0.5110 without (-0.0027); paired bootstrap 95% CI [-0.0066, +0.0011]. All four bootstrap CIs (Gini, KS, PR-AUC, Brier) contain zero, so the ratios have no measurable effect on LightGBM's ranking or calibration either (see D-14). Kept for the explanation layer (see D-14).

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

### D-11 · LightGBM rows: fit, early stopping and calibration inside train · 2026-11-30

- Options considered: split the D-05 train part 80/10/10 into fit / early stopping / calibration; 85/15 with one holdout shared by early stopping and calibration; 5-fold CV inside train (early stopping per fold, refit with the mean best iteration, calibrator on out-of-fold predictions)
- Choice (Andrew): 80/10/10, stratified by TARGET, seed 42; the valid and test ids do not change
- Why:
  - Valid is for comparisons and choices only, and early stopping counts as fitting, so it needs rows outside valid.
  - Each step gets its own rows: the calibrator never sees the rows on which the number of trees was chosen, so its fit is not optimistic.
  - Simpler than CV: one model and one calibrator, and no gap between the fold models and a refit.
  - A single fitted model is also needed from Stage 4 onward: SHAP (P4) and the evaluation stage explain and score one specific model. 5-fold CV would leave either five models to choose from or a refit with no held-out rows left to check it against.
  - Logistic regression stays on the whole train part, as in Stage 1.
  - Limitations: LightGBM learns from 20% fewer rows than logistic regression, which makes the comparison conservative for LightGBM. The calibration rows hold about 1,700 defaults, a small sample for isotonic. The role ids are not saved: they follow from the saved train ids, the seed and the scikit-learn version pinned in uv.lock.
- Effect on metrics, if measured: fit 172,205 rows (13,902 defaults), early stopping 21,526 (1,738), calibration 21,526 (1,737), default rate 8.07% in each. Early stopping kept 342 trees for LightGBM with the ratios.

### D-12 · LightGBM categoricals: native categories · 2026-11-30

- Options considered: native pandas category; one-hot as for logistic regression; both, chosen on valid
- Choice (Andrew): native categories, fixed on the fit rows
- Why:
  - One feature per column under its raw name, so SHAP and the LLM layer cite ORGANIZATION_TYPE rather than one of its dummy columns.
  - One-hot names break LightGBM 4.7.0 (checked on toy data): ":" or "," in a feature name raises LightGBMError ("Trade: type 7", "Spouse, partner"), and spaces are silently replaced by "_", even in feature_names_in_. With native categories the values live inside the model and no name has to change.
  - The categories are learned from the fit rows only; a value not seen there becomes NaN, which LightGBM treats as missing.
  - Limitations: native splits on a column with many values (ORGANIZATION_TYPE, 58) can overfit; LightGBM's defaults (cat_smooth=10, min_data_per_group=100) and early stopping limit this. The comparison with logistic regression changes the learner and the encoding together.
- Effect on metrics, if measured: not measured separately (no one-hot LightGBM was fitted); LightGBM sees 120 features, 14 of them categorical, against 304 columns for logistic regression

### D-13 · LightGBM missing values: native NaN and a MISSING category · 2026-11-30

- Options considered: native NaN for numerics with a "MISSING" category for categoricals; the same as D-07 (median, missing indicators, "MISSING"); fully native (NaN left in the categoricals too)
- Choice (Andrew): native NaN for numerics, no imputation and no indicators; "MISSING" category for categoricals; the D-02 flag stays
- Why:
  - Trees learn at each split which side missing values go to, so the signal that motivated D-07 is kept without imputation or 61 indicator columns. Median imputation would put missing applicants into the median bin and leave the indicator to undo it.
  - In a categorical split LightGBM always sends NaN to the side of the categories it did not pick. An explicit "MISSING" category lets it group missing values (31% of OCCUPATION_TYPE) with any categories.
  - The D-02 flag stays. For trees it duplicates the NaN in DAYS_EMPLOYED, which is harmless, but SHAP may split credit between the two.
  - Limitation: missing values are handled differently in the two models.
- Effect on metrics, if measured: in the D-14 model the D-02 flag has 0 splits and 0 gain and its SHAP is 0 on all 46,127 valid rows. DAYS_EMPLOYED takes everything: on the 8,277 placeholder rows its mean SHAP is -0.064 (lowers risk). So an explanation for a pensioner names DAYS_EMPLOYED with the value missing, never the flag. The limitation "SHAP may split credit between the two" did not occur.

### D-14 · Model for the next stages: LightGBM with the ratios · 2026-11-30

- Options considered: logreg_baseline; lightgbm; lightgbm_no_ratios
- Choice (Andrew): lightgbm, with the two ratios
- Why:
  - On valid, LightGBM beats logistic regression although it trained on 20% fewer rows (D-11). Paired bootstrap (2,000 stratified resamples, seed 42, 95% CI): Gini +0.0122 [+0.0053, +0.0196], PR-AUC +0.0116 [+0.0056, +0.0184], Brier -0.00050 [-0.00075, -0.00027]. All three CIs stay on one side of zero.
  - KS +0.0079 [-0.0024, +0.0174] does not separate from zero. KS is a single-point statistic (the largest gap between the TPR and FPR curves), so it is noisier than area-based metrics such as Gini and PR-AUC.
  - With vs without the two ratios, all four metric CIs contain zero (D-04), so the ratios do not change LightGBM's ranking or calibration. They stay for the explanation layer: payment-to-income and loan-to-income are factors a credit analyst can read directly, unlike a tree split on a raw amount.
  - Trees give exact SHAP values, so the explanation layer does not add approximation error on top of the model.
  - Limitation: the paired bootstrap resamples valid rows only; it does not cover training randomness (the LightGBM seed, the D-11 role split, or the early-stopping point). The ratios are correlated with the raw amounts (D-04), so SHAP may still divide credit between them.
- Effect on metrics, if measured: paired bootstrap, lightgbm vs logreg_baseline on valid: Gini +0.0122 [+0.0053, +0.0196], PR-AUC +0.0116 [+0.0056, +0.0184], Brier -0.00050 [-0.00075, -0.00027], KS +0.0079 [-0.0024, +0.0174].

### D-15 · Calibration: none · 2026-11-30

- Options considered: no calibration; sigmoid (Platt scaling on the log-odds); isotonic
- Choice (Andrew): no calibration
- Why:
  - LightGBM is already close to calibrated on valid: mean predicted PD 0.0803 vs an observed default rate of 0.0807.
  - Sigmoid changes Brier by -0.000006, inside noise.
  - Isotonic improves on the calibration rows it was fitted on but worsens on valid, and its step function ties nearby scores together, which lowers ranking: PR-AUC falls from 0.2459 to 0.2290.
  - Limitation: the calibration rows (D-11) hold about 1,700 defaults, few for isotonic's step function. This does not rule out calibration helping after Stage 3 changes the score distribution, so it can be revisited then.
- Effect on metrics, if measured: valid Brier 0.067844 uncalibrated, 0.067838 sigmoid, 0.067902 isotonic; valid PR-AUC 0.2459 uncalibrated vs 0.2290 isotonic; mean PD 0.0803 uncalibrated vs observed 0.0807.

### D-16 · Fitted model: joblib artifact with a JSON card in models/ · 2026-11-30

- Options considered: saved artifact; deterministic refit at every start; hybrid (artifact with a fingerprint, refit on mismatch)
- Choice (Andrew): saved artifact, models/lightgbm.joblib plus models/lightgbm.json, both gitignored
- Why:
  - The explanations must describe the model whose metrics are reported. A refit probably gives the same model, but threads or machines can change trees slightly, and the Gini check catches only large differences.
  - Loading takes about a second, so the MCP server starts fast; a refit takes tens of seconds on every start.
  - A pickle depends on library versions, so the JSON card stores them and ModelStore.load stops with "rerun credit_risk.train" if they differ from the installed ones. The hybrid adds cache-invalidation code to guard against the same failure.
  - joblib.load runs code from the file, so only artifacts trained locally are loaded; models/ is in .gitignore.
  - Limitation: the artifact must be rebuilt with credit_risk.train after any change in data, features or package versions (after Stage 3 too). A stale one is caught by the version check and by the valid Gini check against metrics.json.
- Effect on metrics, if measured: none; valid Gini of the loaded model is 0.508311, equal to lightgbm.valid.gini in metrics.json, and rerunning train.py left reports/metrics.json unchanged.

### D-17 · Waterfall plots: feature values stay out of git · 2026-11-30

- Options considered: full plots in the repo; full plots only outside git; full plots local plus value-free versions in the repo
- Choice (Andrew): full plots in reports/figures/private/ (gitignored); in reports/figures/ the same plots without feature values (feature names, SHAP contributions, base value, f(x) and PD)
- Why:
  - A waterfall with values shows about ten fields of one Kaggle row, for three applicants. The project rule is not to publish raw rows, and Kaggle's rules restrict redistributing the data.
  - The value-free version still shows the method: which features raised or lowered one applicant's risk and by how much, so the README keeps a worked example.
  - The beeswarm shows only aggregates and is committed.
  - The SK_ID_CURR of the three applicants is published in metrics.json so the plots can be reproduced; an id alone reveals no feature values.
  - Limitation: a reader cannot see which value produced a contribution. The same rule applies to LLM answers shown in the README or the demo GIF.
- Effect on metrics, if measured: none

### D-18 · Affordability features: one factor in the explanation layer · 2026-11-30

- Options considered: report the six loan-size and income features one by one; change the model's features (for example a credit-to-goods ratio instead of the raw pair) and retrain; keep the D-14 model and report the six as one AFFORDABILITY factor in explain_decision
- Choice (Andrew): one AFFORDABILITY factor in explain_decision, made of AMT_CREDIT, AMT_GOODS_PRICE, AMT_ANNUITY, AMT_INCOME_TOTAL, CREDIT_TO_INCOME and ANNUITY_TO_INCOME; the members and their own SHAP values stay inside the factor; the model is unchanged
- Why:
  - AMT_CREDIT and AMT_GOODS_PRICE pull in opposite directions: on valid, the Spearman rho between their SHAP values is -0.56. Listed one by one, an analyst would read "the loan amount raises risk" and "the goods price lowers it" about what is one fact about the loan.
  - Most of the six features' attribution cancels: their mean |SHAP| summed feature by feature is 0.425, while the mean |SHAP| of their summed contribution is 0.153, so about 64% cancels within the group.
  - SHAP is additive, so the group's contribution is exactly the sum of its members, and the base value plus all factors still equals the model's log-odds.
  - Retraining with new features would change the D-14 model, its metrics and every stage built on it, for a problem that sits in the explanation, not in the ranking.
  - Limitation: the analyst sees one number for six inputs, and which member drove it is visible only inside the factor. The two ratios carry 14.6% of the group's mean |SHAP|, so the raw amounts dominate the group.
- Effect on metrics, if measured: none on the model (the group is a sum of existing SHAP values; the sum and additivity are tested). On valid, group mean |SHAP| 0.153 vs 0.425 summed over the members.

### D-19 · Bureau features: measured, not added to the model · 2026-11-30

- Options considered: keep the D-14 model; switch to lightgbm_with_bureau (D-14 settings plus the four aggregates from sql/bureau_features.sql and has_bureau). For the experiment itself: the values as the SQL returns them, or recoded (no records as zeros; negative or missing total debt as zero or missing)
- Choice (Andrew): keep the D-14 model; record the experiment with the values as the SQL returns them (no records: missing, with has_bureau = 0; negative total debt kept; total debt missing on all of an applicant's credits: missing)
- Why:
  - On valid the bureau model is ahead on every metric, but no paired bootstrap CI separates from zero (2,000 stratified resamples, seed 42): Gini +0.0035 [-0.0012, +0.0083], KS +0.0009 [-0.0065, +0.0087], PR-AUC +0.0011 [-0.0031, +0.0054], Brier -0.00009 [-0.00026, +0.00008].
  - Switching would mean recomputing SHAP, docs/factors.md, the cutoff table and the eval sample for a gain the data cannot distinguish from zero, so the simpler model stays and the experiment is reported as a measured null result. The unchanged model also keeps D-15 (no calibration) valid, since that check was made on it.
  - The values are kept as returned because each recoding merges groups with different default rates (train + valid, 261,384 applicants): negative total debt 1,103 applicants, 3.90%; zero debt 5.55%; debt missing on all credits 6.69%. Setting negative debt to zero or to missing would merge the lowest-risk group into one of the others. Applicants without records (37,448, 14.3%, default rate 10.22%) are kept apart by has_bureau.
  - Bureau rows are filtered to train and valid ids before DuckDB, so test rows are never read.
  - Limitation: four aggregates are a small part of what the bureau data holds (time windows, credit types and bureau_balance.csv were not tried), so this does not show that bureau data carries no signal. The bootstrap covers the sampling of valid rows, not training randomness.
- Effect on metrics, if measured: lightgbm_with_bureau on valid: Gini 0.5118, KS 0.3745, PR-AUC 0.2470, Brier 0.06775, vs the D-14 model: Gini 0.5083, KS 0.3736, PR-AUC 0.2459, Brier 0.06784.

### D-20 · Decision cutoff: approve when PD < 0.10 · 2026-11-30

- Options considered: 0.08 (about the mean PD and the observed default rate); 0.10; a break-even cutoff PD < m / (m + LGD) from an assumed margin m and loss given default
- Choice (Andrew): 0.10
- Why:
  - On valid (D-14 model), 0.10 approves 75.3% of applicants with a bad rate of 4.6% among the approved, against 8.07% overall, and rejects 57.6% of the defaulters. A 0.08 cutoff rejects more defaulters (66.5%) but approves 67.7%, turning away about one applicant in three for a bad rate of 4.0%.
  - Break-even view: a good loan earns the margin m and a defaulted one loses LGD, so a loan pays off when `(1 - PD) * m > PD * LGD`, that is PD < m / (m + LGD). A 0.10 cutoff corresponds to m = LGD / 9, for example a 5% margin at a 45% LGD. The data has no prices and the project does not model LGD, so these numbers are assumptions, not estimates; a lender would set the cutoff from its own margin and LGD.
  - The cutoff changes no model metric. It sets the decision returned by score_applicant and by the LLM, and the "near the cutoff" stratum of the eval sample.
  - It was chosen on valid; the test part stays untouched (D-05).
  - Limitation: one PD cutoff ignores loan size (EAD); a real policy would compare expected profit loan by loan.
- Effect on metrics, if measured: none on the model. At 0.10 on valid: approval rate 75.3%, bad rate among approved 4.6%, share of defaulters rejected 57.6% (reports/cutoff_table.md).

### D-21 · LLM run settings: gemini-3.6-flash, 3 attempts, valid applicants only · 2026-11-30

- Options considered: gemini-3.8-flash, gemini-3.6-flash or a flash-lite model; 1, 3 or 5 attempts per answer; tools serving valid applicants only, train + valid, or all labelled data after Stage 8
- Choice (Andrew): gemini-3.6-flash; MAX_ATTEMPTS = 3 (the first answer plus at most two repairs) and at most 6 tool calls per answer; the tools serve valid applicants only until Stage 8
- Why:
  - The eval needs about 60 answers (30 applicants, 2 prompt variants), so availability matters more than having the newest model: in the smoke test gemini-3.8-flash returned 503 "high demand", while gemini-3.6-flash completed function calling. Flash-lite models have higher limits but are weaker at strict JSON. Preview models are avoided because they are withdrawn.
  - Repairs fix the format only (keys, types, decision, direction, pd in [0, 1]); a hallucinated factor is never a reason to retry, because the eval measures it. The eval reports the valid-JSON rate both at the first attempt and after repairs, so the retries hide nothing.
  - Valid applicants were not used to fit the D-14 model, so the explanations are out of sample; the test part stays locked in code until Stage 8 (D-05).
  - Temperature 0 and seed 42, as in CLAUDE.md. Only public Kaggle data is sent: on the free tier Google may use the content to improve its products, which would not be acceptable for real bank data.
  - Limitation: Google recommends the default temperature of 1.0 for Gemini 3 models and warns that lower values can cause looping. If the eval shows repeats or loops, the temperature becomes a separate decision. Model availability on the free tier can change.
- Effect on metrics, if measured: none yet. Smoke test on one valid applicant with gemini-3.6-flash: the first request completed its tool calls; a 400 error on the "tool" role for function responses was found and fixed.

### D-22 · Final evaluation on the test part: once, reported as is · 2026-11-30

- Options considered: evaluate on test now, with the model frozen; wait until the eval of the LLM explanations has run; report valid numbers only
- Choice (Andrew): evaluate now, once; the result is reported whatever it is, and nothing in the model changes after it
- Why:
  - Every choice that changes the PDs is made: the model and its features (D-14, D-19), no calibration (D-15) and the cutoff (D-20). The eval of the explanations does not change the model, so waiting adds nothing.
  - Valid was used to choose the model, the calibration, the ratios, the bureau experiment and the cutoff, so its numbers are optimistic. Test has been untouched since D-05 and gives the unbiased estimate.
  - Reported on test: ROC-AUC, Gini, KS, PR-AUC and Brier, each with a 95% bootstrap interval (2,000 stratified resamples, seed 42); mean PD against the observed default rate; the 0.10 cutoff row (approval rate, bad rate among approved, share of defaulters rejected); and the paired difference against the logistic-regression baseline, refitted on train as in Stage 1 after its valid metrics are checked against metrics.json.
  - If test differs from valid by more than the intervals allow, the difference is reported and discussed in the README; it is not fixed by changing the model or the cutoff.
  - Limitation: one random split of one period, so this is not an out-of-time test (README, Limitations).
- Effect on metrics, if measured: D-14 model on test (46,127 rows): ROC-AUC 0.7577 [0.7500, 0.7657], Gini 0.5154 [0.5000, 0.5313], KS 0.3893 [0.3778, 0.4070], PR-AUC 0.2386 [0.2275, 0.2511], Brier 0.06806 [0.06752, 0.06860]; mean PD 0.0802 vs observed 0.0807. Cutoff 0.10 on test: approval rate 75.3%, bad rate among approved 4.4%, share of defaulters rejected 59.0%. Paired vs logreg_baseline on test: Gini +0.0218 [+0.0153, +0.0288], KS +0.0181 [+0.0089, +0.0289], PR-AUC +0.0137 [+0.0076, +0.0201], Brier -0.00054 [-0.00079, -0.00029]. Only the valid KS of the D-14 model (0.3736) lies outside its test interval, below it; the model and the cutoff were not changed after the run.

### D-23 · Pre-registered criteria for the explanation eval · 2026-12-28

- Options considered: valid JSON 0.90 or 0.95; top-3 recall 0.80 or 0.90; hallucinated factors 0.00 or 0.02; group members allowed or not; near band 0.01 or 0.02
- Choice (Andrew): valid JSON >= 0.95; top-3 recall >= 0.90; hallucinated factors <= 0.00; group members: no; low quantile 0.20, high quantile 0.80, near band 0.02
- Hypothesis for prompt B: B = A plus one example answer; I expect top-3 recall to rise by at least 0.05 with no hallucinated factors. Otherwise prompt A stays. If A already scores above 0.95, a gain of 0.05 is impossible, so the comparison is inconclusive and A stays as the simpler prompt. If neither prompt passes, that is the result; a revised prompt needs a new sample.
- Why:
  - Hallucinated factors, 0.00: imagine being refused a loan and given a reason the model never used. I don't want that to happen even once, so the limit is zero. I also know that a clean run on 30 people is not a guarantee: the real rate could still be as high as about 10% (rule of three).
  - Top-3 recall, 0.90: I want the LLM to say what really drove the decision, and in which direction. It can slip now and then: forgetting a factor is annoying, making one up is a lie. That is why I allow nine misses out of 90 here and none above. A broken answer costs three of the nine.
  - Valid JSON, 0.95: the LLM gets three tries to fill in the form correctly. If it still fails for more than one person in 30, I would not rely on it. This says nothing about honesty, though: a perfectly formatted answer can still be wrong.
  - Group members, no: a big loan pushes the risk up, an expensive purchase often pulls it back down, and about 64% of the group's effect cancels out (D-18). Saying "it's because of the loan amount" tells only half the story, so the LLM has to talk about AFFORDABILITY as a whole.
  - Sample: easy cases alone would prove little. So I take ten people the model clearly likes, ten it clearly doesn't, and ten close to the 0.10 cutoff, where a tiny change in PD flips the answer. Those last ten need a good explanation the most.

- Limitation: 30 applicants, one answer = 3.3 p.p., so small differences between A and B prove nothing.
- Effect on metrics, if measured: none yet
