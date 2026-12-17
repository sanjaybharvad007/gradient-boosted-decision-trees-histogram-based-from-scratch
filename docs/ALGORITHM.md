# The algorithm, derived

## Boosting as gradient descent on predictions

The model is `F(x) = F₀ + Σ_m η f_m(x)`, with each `f_m` a tree and `η` the learning rate. At round `m` we want the tree that most reduces the total loss `Σᵢ ℓ(yᵢ, F(xᵢ) + f(xᵢ))`.

## Second-order approximation

Expand each term around the current prediction:

    ℓ(yᵢ, Fᵢ + f) ≈ ℓ(yᵢ, Fᵢ) + gᵢ f + ½ hᵢ f²

with `gᵢ = ∂ℓ/∂F` and `hᵢ = ∂²ℓ/∂F²` evaluated at `Fᵢ`. The first term is fixed, so the tree should minimise `Σᵢ (gᵢ f(xᵢ) + ½ hᵢ f(xᵢ)²) + ½ λ Σ_leaves w²`.

## The best value of a leaf

A tree is constant on each leaf. For a leaf with value `w` holding a set of samples with `G = Σ g` and `H = Σ h`, the objective restricted to it is

    G w + ½ (H + λ) w²

minimised at `w* = −G / (H + λ)`, where it equals `−G² / (2 (H + λ))`.

## The gain of a split

Splitting a leaf into left and right replaces `−G²/(2(H+λ))` by the sum of the two children's values. The reduction is

    gain = ½ [ G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ) ]

It is never negative when `λ = 0`, which is why growth must be stopped by other rules: a leaf count, a depth, a minimum number of samples, a minimum hessian sum (`min_child_weight`), or a minimum gain.

## The three losses

**Squared error**, `ℓ = ½ (F − y)²`: `g = F − y`, `h = 1`. The Newton step is the mean residual (shrunk by `λ`). The starting value `F₀` is the mean of `y`.

**Logistic**, `ℓ = log(1 + e^F) − y F` with `p = σ(F)`: `g = p − y`, `h = p (1 − p)`. `F₀` is the log-odds of the positive rate. Samples the model is already sure about have small `h` and count for little.

**Softmax** with scores `F₁ … F_K` and `p = softmax(F)`: `g_k = p_k − [y = k]`, and the diagonal of the hessian is `h_k = p_k (1 − p_k)`. One tree per class per round is fitted to `(g_k, h_k)`; the off-diagonal terms are ignored, as in the standard libraries.

## Split search with histograms

For one feature with bins `0 … B−1`, let `g_b`, `h_b`, `c_b` be the sums over the node's samples in bin `b`. The split "bin ≤ t" has

    G_L(t) = Σ_{b ≤ t} g_b        (a cumulative sum)

and likewise for `H_L` and the count. `G_R = G − G_L`. All `B − 1` thresholds are scored by one cumulative sum and one evaluation of the gain formula on arrays.

With a missing-value bin holding `(g_m, h_m, c_m)`, there are two versions: missing goes right (as above), or missing goes left (`G_L(t) + g_m`). Both are evaluated and the larger gain wins.

## Why subtraction is valid

Every sample of a node is in exactly one child, and the histogram is a sum over samples. So `hist(parent) = hist(left) + hist(right)` entry by entry. Building only the smaller child directly costs at most half the parent's samples.

## Cost

With `n` samples, `F` features, `B` bins and `L` leaves: histogram building is `O(n F)` per level thanks to subtraction (and at most `O(n F · depth)` per tree); split search is `O(F B)` per node, `O(F B L)` per tree. Exact boosting instead sorts or scans all values at every node.
