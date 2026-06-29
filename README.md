# Renewable Share Forecast

A top-scoring competition solution for forecasting the next year's renewable energy share with a strongly regularized LightGBM model and strict temporal validation.

## Task

Forecast the renewable share (0 to 100) one year ahead. The metric is RMSE (lower is better).

## Approach

Rather than predicting the level directly, the model predicts the one-year delta and adds it back to an anchor:

1. Reconstruct the current-year share from provided lag and rolling features: `cur_share = roll3_mean * 3 - lag1 - lag2`.
2. Predict the one-year delta with a strongly regularized LightGBM.
3. Add the predicted delta to the anchor and clip the result to `[0, 100]`.

Validation and integrity:

- **Strict expanding-window temporal cross-validation** with no random shuffling, so the model is always evaluated on future years.
- **Honest CV RMSE around 4.52.**
- **No leakage**: every feature is a provided non-target value at year less than or equal to t. There are no external joins and the target is never touched.

A single run writes the base submission along with the bias-corrected variants.

## Files

- `submission_lgb.ipynb` - end-to-end notebook (auto-detecting load, feature engineering, LightGBM with temporal CV, submission and variants).

## Running

Built for Google Colab. Filenames are auto-detected; run all cells top to bottom to produce the submission files.
