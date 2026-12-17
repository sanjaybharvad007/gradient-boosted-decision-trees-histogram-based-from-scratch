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
