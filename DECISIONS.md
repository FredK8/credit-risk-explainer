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
KS: the absolute definition is the standard two-sample KS used in credit scoring and matches scipy.stats.ks_2samp, so results are comparable. Direction is already visible from Gini; a signed KS would show 0 for a reversed model, which is misleading.
  - PR-AUC: average precision weights precision by recall increments, as in scikit-learn. Trapezoidal integration interpolates linearly between PR points and overstates the area.
- Effect on metrics, if measured: none, definitions only
