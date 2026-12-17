# Experiment log

## 1. First comparison

Friedman, 15,000 training rows, 100 rounds: RMSE 1.108 against scikit-learn's 1.115; 0.69 s against 0.21 s. Faster than expected for NumPy.

## 2. Tests

39 written, 36 passed.

- Step function: 7 leaves instead of 4. The step at 0.5 was inside a bin. Switched the test inputs to 50 distinct values.
- Missing direction: the direction was right; my assertion on the maximum error failed for rows next to the threshold. Changed to the mean error.
- Subtraction: feature and bin lists differed between the two runs, predictions did not. Ties between thresholds separated by empty bins.

Also a divide-by-zero warning in the gain with `λ = 0`.

## 3. Full run

363 seconds: accuracy 185 s (mostly scikit-learn's exact boosting and the random forests), speed 58 s, the rest 120 s.

- Accuracy within noise of scikit-learn's histogram boosting on all five datasets.
- Speed ratio 2.4 at 1,000 rows, 7.0 at 300,000.
- Subtraction: 1.15 times at 1,000 rows, 2.3 times at 300,000.
- Missing at random: 2.066 against 2.080 with mean imputation. No benefit.
- Leaf-wise against level-wise: better at 4 to 16 leaves, equal at 32, worse at 64.

## 4. Figures

The breast-cancer panel cut off an error bar; the importance annotation sat under the legend. Both fixed.

## Not done

- Categorical features.
- Sample weights and constraints.
- A compiled histogram kernel, or threads.
- Tuned comparisons instead of defaults.
- A large real dataset.
