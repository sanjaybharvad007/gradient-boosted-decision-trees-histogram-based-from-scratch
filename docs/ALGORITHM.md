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
