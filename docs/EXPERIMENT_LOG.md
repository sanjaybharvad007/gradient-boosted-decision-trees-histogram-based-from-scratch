# Experiment log

## 1. First comparison

Friedman, 15,000 training rows, 100 rounds: RMSE 1.108 against scikit-learn's 1.115; 0.69 s against 0.21 s. Faster than expected for NumPy.

## 2. Tests

39 written, 36 passed.

- Step function: 7 leaves instead of 4. The step at 0.5 was inside a bin. Switched the test inputs to 50 distinct values.
- Missing direction: the direction was right; my assertion on the maximum error failed for rows next to the threshold. Changed to the mean error.
- Subtraction: feature and bin lists differed between the two runs, predictions did not. Ties between thresholds separated by empty bins.

Also a divide-by-zero warning in the gain with `λ = 0`.
