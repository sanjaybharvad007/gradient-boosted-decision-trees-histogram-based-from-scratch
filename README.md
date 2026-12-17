# Gradient-Boosted Decision Trees, Histogram-Based, From Scratch

**The algorithm behind XGBoost and LightGBM, implemented in NumPy: feature binning, gradient histograms, Newton leaf values, leaf-wise growth, learned handling of missing values, regression and classification. Compared with scikit-learn's implementations for accuracy and speed.**

![Accuracy on five datasets](results/figures/fig1_accuracy.png)

On tables of numbers (the kind of data most businesses have), gradient-boosted trees are still the method to beat. Libraries such as XGBoost, LightGBM and scikit-learn's `HistGradientBoosting` all use the same core idea: replace each feature by a small integer, so that finding the best split of a node means reading a histogram instead of sorting the data.

This repository implements that idea end to end with no tree or boosting library, and then checks it: the split search against exhaustive search, the gradients against finite differences, and the final accuracy against scikit-learn on five datasets.

Python and NumPy. About 1,200 lines including 39 tests.

| Question | Measured answer |
|---|---|
| Is it as accurate as scikit-learn's histogram boosting? | Within one standard deviation on all five datasets (for example RMSE 1.119 against 1.123, error 7.5% against 7.6%). |
| How fast is it? | 2.4 to 7 times slower than scikit-learn's compiled, multi-threaded version. 7 times faster than scikit-learn's exact boosting at 30,000 rows. |
| How many bins are needed? | 32 is enough (RMSE 1.166, against 1.153 with 255). |
| What is the histogram subtraction trick worth? | 2.3 times at 300,000 rows. |
| Does learned handling of missing values help? | Only when missingness carries information: 1.18 against 1.33. When values are missing at random, nothing. |

Datasets are scikit-learn's built-in ones and two synthetic problems. There is no large real-world benchmark here.

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [How it works](#2-how-it-works)
3. [Using it](#3-using-it)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [Testing](#9-testing)
10. [References](#10-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **Same accuracy as the reference implementation.** On two regression and three classification problems the difference from scikit-learn's histogram boosting is smaller than the variation between train/test splits. | §4.1 |
| 2 | **Histogram boosting beats exact boosting on accuracy too**, not just speed, at 20,000 rows: 1.12 against 1.27 RMSE, and 7.5% against 10.2% error. The exact version uses depth-3 trees by default; the histogram versions use 31 leaves. | §4.1 |
| 3 | **Boosting is not always the best tree method.** A random forest wins on digits (2.8% against 3.7%) and on the 442-row diabetes data. | §4.1 |
| 4 | **NumPy gets within 2.4 to 7 times of compiled code.** The gap widens with data size, as scikit-learn uses both cores and this does not. | §4.2 |
| 5 | **Coarse bins lose little.** From 255 bins down to 32 costs 1% in RMSE; 16 bins cost 6%; 4 bins cost 77%. | §4.3 |
| 6 | **Tree size is the overfitting knob.** With 127 leaves the training error falls to 0.40 (the noise level is 1.0) and the test error rises to 1.22. Sixteen leaves is best. | §4.3 |
| 7 | **Small learning rates win if given the rounds.** Rate 0.02 ends at 1.146 after 598 rounds; rate 0.1 at 1.159 after 142; rate 1.0 peaks at round 10 with 1.674. | §4.4 |
| 8 | **Leaf-wise growth helps small trees and not large ones.** With 8 leaves it is 9% better than level-wise growth; with 32 they are equal; with 64 it is slightly worse. | §4.5 |
| 9 | **Gain-based importance is clean, split-count importance is not.** Gain assigns 99.6% to the five real features; split counts give 18% to five features of pure noise. | §4.6 |

---

## 2. How it works

### 2.1 Boosting

The model is a sum of trees. Each new tree is fitted to make the current predictions better. "Better" is defined by a loss function, and all the tree learner needs from the loss is two numbers per sample: the gradient `g` (which way the prediction should move) and the hessian `h` (how confident that direction is).

| Task | Loss | `g` | `h` |
|---|---|---|---|
| Regression | squared error | `prediction − y` | 1 |
| Two classes | log loss on a log-odds score | `p − y` | `p (1 − p)` |
| `K` classes | cross-entropy, one score per class | `p_k − [y = k]` | `p_k (1 − p_k)` |

### 2.2 One tree

For a leaf whose samples have gradient sum `G` and hessian sum `H`, the best constant to add is the Newton step

    value = −G / (H + λ)

and adding it lowers the loss by `G² / (2 (H + λ))`. So a split is worth

    gain = ½ [ G_L² / (H_L + λ) + G_R² / (H_R + λ) − G² / (H + λ) ]

`λ` is an L2 penalty that shrinks leaf values.

### 2.3 Histograms

Before training, each feature is cut into at most 255 intervals at its quantiles and stored as one byte per value. A node's *histogram* is, for every feature and every bin, the sum of `g`, the sum of `h` and the number of samples. Then:

- **Finding the best split** is a cumulative sum along each feature's bins followed by the gain formula: 255 candidates per feature, evaluated for all features at once with array arithmetic.
- **Building the histogram** is one call to `np.bincount` over the node's samples.
- **Subtraction**: a parent's histogram is the sum of its children's. Build the smaller child's and subtract to get the larger one's, so each level of the tree touches at most half the data.

### 2.4 Missing values

Missing values get their own bin. Each candidate split is scored twice, once with the missing samples sent left and once right, and the better direction is stored in the node. If missingness is informative, the tree can use it.

### 2.5 Growing the tree

- **Leaf-wise** (the default, as in LightGBM): keep all current leaves in a priority queue and always split the one with the largest gain, until the leaf limit.
- **Level-wise**: split all leaves at one depth before going deeper.

More detail, with derivations: [`docs/ALGORITHM.md`](docs/ALGORITHM.md) and [`docs/DESIGN.md`](docs/DESIGN.md).

---

## 3. Using it

```python
from gbdt import GBDTClassifier, GBDTRegressor

model = GBDTRegressor(n_estimators=500, learning_rate=0.05, max_leaves=31, early_stopping_rounds=20)
model.fit(X_train, y_train, eval_set=(X_val, y_val))
prediction = model.predict(X_test)                # uses the best round found on the validation set
importance = model.feature_importances()          # share of total gain per feature

classifier = GBDTClassifier().fit(X_train, labels)   # two classes or many; any label type
probabilities = classifier.predict_proba(X_test)
```

Missing values (`NaN`) are accepted in training and prediction. Settings: `n_estimators`, `learning_rate`, `max_leaves`, `max_depth`, `min_samples_leaf`, `min_child_weight`, `reg_lambda`, `min_gain`, `max_bins`, `subsample`, `colsample`, `growth`, `early_stopping_rounds`. A runnable example: [`examples/quickstart.py`](examples/quickstart.py).

---

## 4. Results

Full tables: [`results/tables.md`](results/tables.md). All models use 100 rounds and their library defaults unless stated; this project's defaults (31 leaves, learning rate 0.1, at least 20 samples per leaf, 255 bins) are the same as scikit-learn's histogram boosting.

### 4.1 Accuracy

The figure at the top. Mean over five random 75/25 splits; standard deviation in brackets.

| Dataset | Metric | This project | scikit-learn histogram | scikit-learn exact | Random forest | Single tree |
|---|---|---:|---:|---:|---:|---:|
| Diabetes, 442 rows | RMSE | 60.7 (1.5) | 61.1 (1.3) | 60.5 (1.8) | **59.7** (2.2) | 72.1 |
| Friedman, 20,000 rows | RMSE | **1.119** (0.008) | 1.123 (0.007) | 1.272 | 1.408 | 1.959 |
| Breast cancer, 569 rows | error | 4.3% (0.5) | **3.9%** (1.3) | 5.0% | 5.5% | 6.9% |
| Digits, 10 classes, 1,797 rows | error | 3.7% (1.4) | 3.6% (0.9) | 4.7% | **2.8%** (0.8) | 16.1% |
| Synthetic classes, 20,000 rows | error | **7.5%** (0.3) | 7.6% (0.1) | 10.2% | 7.7% | 13.6% |

The two histogram implementations are not expected to agree exactly: they bin slightly differently and break ties differently. They agree to within the noise of the splits.

### 4.2 Speed

![Training time](results/figures/fig2_speed.png)

Seconds to fit 100 trees, 10 features:

| Rows | This project | Without subtraction | scikit-learn histogram | scikit-learn exact | Ratio to scikit-learn histogram |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.32 | 0.37 | 0.13 | 0.18 | 2.4 |
| 10,000 | 0.63 | 0.91 | 0.19 | 2.22 | 3.3 |
| 30,000 | 1.11 | 1.75 | 0.27 | 7.50 | 4.1 |
| 100,000 | 3.48 | 5.54 | 0.58 | – | 6.0 |
| 300,000 | 9.37 | 21.25 | 1.34 | – | 7.0 |

- **Why it is this close**: almost all the time is inside `np.bincount` and cumulative sums, which are compiled. Python only runs once per node.
- **Why it is not closer**: scikit-learn's version is Cython with OpenMP and used both cores; this is single-threaded, and `bincount` reads each gradient once per feature where a hand-written loop reads it once.
- **Many classes are the weak spot**: ten classes means ten trees per round, and digits took 6.4 s against 1.3 s.
- **Exact boosting sorts every feature at every node**, so its time grows faster; it is slower than this project from 3,000 rows up.

### 4.3 One setting at a time

![Settings](results/figures/fig3_settings.png)

Friedman problem, 6,000 training rows, noise standard deviation 1.0 (so no model can go below RMSE 1.0). The grey line is the error on the training data; the gap between the lines is overfitting.

| Setting | Too small | Default | Too large |
|---|---|---|---|
| Bins per feature | 4 → 2.04 | 255 → 1.153 | (32 → 1.166) |
| Leaves per tree | 2 → 2.21 | 31 → 1.153 (16 → 1.149) | 127 → 1.219 |
| Learning rate, 100 rounds | 0.01 → 2.79 | 0.1 → 1.153 | 1.0 → 1.97 |
| L2 penalty | 0 → 1.155 | 1 → 1.153 | 1,000 → 1.64 |
| Smallest leaf | 1 → 1.149 | 20 → 1.153 | 500 → 1.32 |
| Share of rows per tree | 0.1 → 1.25 | 1.0 → 1.153 | (0.5 → 1.154) |
| Share of features per tree | 0.2 → 1.96 | 1.0 → 1.153 | (0.8 → 1.136) |

- **Most settings have a wide flat region.** The L2 penalty does nothing between 0 and 10; the smallest leaf nothing between 1 and 100.
- **Using half the rows per tree costs nothing** in accuracy, and each tree is built faster.
- **Dropping features hurts here** because this target needs all five real features, two of them jointly. On data with many redundant features the result would differ.

### 4.4 Learning rate and early stopping

![Shrinkage](results/figures/fig4_shrinkage.png)

Up to 600 rounds, validation RMSE:

| Learning rate | Best round | RMSE there | RMSE at round 600 |
|---:|---:|---:|---:|
| 0.02 | 598 | 1.146 | 1.146 |
| 0.1 | 142 | 1.159 | 1.172 |
| 0.5 | 16 | 1.429 | 1.515 |
| 1.0 | 10 | 1.674 | 1.948 |

Large steps overfit within a few rounds and never recover. This is why the usual recipe is a small rate, many rounds and early stopping on a validation set.

### 4.5 Growth policy and missing values

![Growth and missing values](results/figures/fig5_growth_and_missing.png)

**Growth.** With the same number of leaves:

| Leaves | Leaf-wise | Level-wise | Mean depth, leaf-wise | Level-wise |
|---:|---:|---:|---:|---:|
| 4 | 1.428 | 1.599 | 2.9 | 2.0 |
| 8 | 1.174 | 1.295 | 4.9 | 3.1 |
| 16 | 1.149 | 1.178 | 7.3 | 4.6 |
| 32 | 1.156 | 1.154 | 9.8 | 6.2 |
| 64 | 1.179 | 1.168 | 13.5 | 8.5 |

Leaf-wise growth spends a small leaf budget where it lowers the loss most. With a large budget it builds deep, narrow branches and overfits slightly more.

**Missing values.**

| Which values are missing | Share | Tree routes them | Column mean filled in |
|---|---:|---:|---:|
| At random | 10% | 2.066 | 2.080 |
| At random | 30% | 3.071 | 3.074 |
| The largest in each column | 10% | 1.176 | 1.330 |
| The largest in each column | 30% | 1.610 | 1.660 |
| The largest in each column | 50% | 2.231 | 2.240 |

When values vanish at random there is nothing to learn from the fact, and both approaches lose the same information. When the largest values vanish, "missing" means "large", and the tree can send those samples the right way; filling in the mean tells the model they are average.

### 4.6 Feature importance

![Importance](results/figures/fig6_importance.png)

The target depends on `x0` to `x4`; `x5` to `x9` are noise. Gain gives the noise features 0.1% each. Split counts give them 3% to 4% each: late in training the trees split on noise for tiny gains, and a count treats every split alike.

---

## 5. What did not work

- **I expected the tree's own handling of missing values to beat mean imputation in general.** For values missing at random it does not, at any rate tried (§4.5).
- **I expected leaf-wise growth to be better across the board.** It is only better for small trees.
- **A test for "a tree fits a step function exactly" failed**: with continuous inputs the step at 0.5 falls inside a bin, not on an edge, and the tree needed extra leaves to approximate it. The test now uses inputs with 50 distinct values, each of which gets its own bin.
- **A test that histogram subtraction gives the identical tree failed.** Two thresholds separated only by empty bins produce the same partition and the same gain; rounding in the subtraction decides which is reported. The test now compares predictions.
- **Dividing by zero in the gain** when `λ = 0` and one side is empty produced warnings. Those candidates were already rejected by the minimum-leaf rule; the warning is now suppressed at that line.
- **It is not faster than scikit-learn anywhere**, and with ten classes it is five times slower.

---

## 6. Limitations

- **Single-threaded, and Python per node.** Fine for tens of thousands of rows; not competitive beyond that.
- **Numerical features only.** No native categorical splits; categories must be encoded first.
- **No sample weights, no monotonic or interaction constraints, no custom losses** beyond the three provided.
- **No gradient-based sampling (GOSS) or feature bundling**, LightGBM's two other speed-ups.
- **Small benchmarks.** The real datasets have 442 to 1,797 rows; the larger ones are synthetic. Nothing here establishes behaviour on wide, sparse or very large data.
- **Defaults, not tuned models.** The comparison in §4.1 uses each library's defaults at 100 rounds.
- **The settings study is on one synthetic problem**, so the particular best values (16 leaves, 80% of features) are specific to it.
- **Timings are from two shared CPU cores** and vary by about 10% between runs.

---

## 7. Reproducing

Requirements: Python 3.10 or later, NumPy, scikit-learn (datasets and the models compared against), Matplotlib, pytest.

```bash
pip install -r requirements.txt
python3 -m pytest -q               # 39 tests, about 7 seconds
python3 experiments/run_all.py     # about 6 minutes
python3 scripts/report.py
python3 examples/quickstart.py
```

`--quick` runs a reduced version in about 10 seconds. Accuracy numbers are seeded and reproduce exactly; timings depend on the machine.

---

## 8. Repository layout

```
gbdt/
  binning.py     features to bins; thresholds back to real values
  histogram.py   gradient histograms with np.bincount
  tree.py        split search, leaf-wise and level-wise growth, prediction
  losses.py      squared error, logistic, softmax
  booster.py     the boosting loop, early stopping, importances; regressor and classifier
experiments/
  run_all.py     seven experiments
scripts/
  report.py      figures and tables
examples/        a short program
tests/           39 tests
results/         measurements, tables, figures
docs/
  ALGORITHM.md       the derivations
  DESIGN.md          implementation notes
  EXPERIMENT_LOG.md  what was tried, in order
```

---

## 9. Testing

- **Split search equals exhaustive search**: on small random problems, with and without missing values, the gain found from histograms equals the best gain found by trying every feature, threshold and missing-value direction by direct summation.
- **Histograms equal a plain double loop**, sum to the node totals for every feature, and subtract correctly.
- **Gradients and hessians match finite differences** for all three losses.
- **Leaf values are the Newton step** for the samples that reach them.
- **Binning** preserves order, fills bins evenly, gives each distinct value its own bin when there are few, and its thresholds reproduce the split rule on raw values.
- **Growth limits** (leaves, depth, smallest leaf, minimum gain) are respected; leaf-wise growth reaches a training loss no higher than level-wise with the same leaves.
- **Boosting**: training loss falls every round; accuracy is within 5% of scikit-learn's on a held-out set; early stopping keeps exactly the best round; staged predictions end at the final prediction; the same seed gives the same model.
- **Classification**: probabilities sum to one; arbitrary label types work; ten classes produce ten trees per round.
- **Missing values** are routed to the helpful side in a constructed case and accepted at prediction time.

---

## 10. References

- Friedman. *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics, 2001.
- Chen, Guestrin. *XGBoost: A Scalable Tree Boosting System.* KDD 2016. (Newton boosting, the gain formula, learned missing-value directions.)
- Ke, Meng, Finley, Wang, Chen, Ma, Ye, Liu. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017. (Histograms, subtraction, leaf-wise growth.)
- Prokhorenkova, Gusev, Vorobev, Dorogush, Gulin. *CatBoost: Unbiased Boosting with Categorical Features.* NeurIPS 2018.
- Friedman. *Stochastic Gradient Boosting.* Computational Statistics & Data Analysis, 2002. (Row subsampling.)
- Grinsztajn, Oyallon, Varoquaux. *Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?* NeurIPS 2022.
- scikit-learn documentation, *Histogram-Based Gradient Boosting*.

## Licence

MIT. See [LICENSE](LICENSE).
