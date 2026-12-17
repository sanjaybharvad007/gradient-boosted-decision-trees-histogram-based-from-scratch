# Design

## Bins

- A feature with at most `max_bins` distinct values gets one bin per value, cut halfway between neighbours.
- Otherwise the cuts are the `1/max_bins … (max_bins−1)/max_bins` quantiles (on a subsample of 200,000 rows if there are more), de-duplicated.
- Bin `b` holds values in `(edge[b−1], edge[b]]`, so the split "bin ≤ t" is "x ≤ edge[t]" on raw values.
- Slot 255 is the missing bin for every feature, whatever `max_bins` is.

## One bincount

For the samples of a node, each (sample, feature) pair is mapped to `feature · 256 + bin`. One `np.bincount` over these with the gradients as weights gives all features' gradient histograms at once; a second gives the hessians; a third, unweighted, the counts. With squared error the hessian is 1, so the hessian histogram is the count histogram and one call is saved.

## Split search

Cumulative sums over the 255 real bins of every feature give left-side totals for all candidate thresholds. The gain array has shape (features, 255) and is computed twice (missing right, missing left). Candidates violating the minimum leaf size or minimum hessian are set to −∞ before the argmax. Features excluded by column subsampling are masked the same way.

## The tree

Nodes are parallel arrays: feature, bin, missing-goes-left, left child, right child, value, gain, count, depth. A leaf has feature −1.

Growth uses one priority queue for both policies. The priority is the negative gain (leaf-wise) or the depth (level-wise). A node enters the queue only if it has a valid split. When a node is split, its samples are partitioned by one comparison on one column, the smaller child's histogram is built, and the other is obtained by subtraction.

## Prediction

All rows start at the root. Each iteration moves every row that is not yet at a leaf one level down, using array indexing; the loop runs as many times as the tree is deep.

## Boosting loop

Per round: gradients and hessians from the current raw scores; optionally a row subsample and a feature subset; one tree per output; leaf values multiplied by the learning rate; raw scores updated for training and validation data. The validation loss decides the best round. `predict` uses trees up to the best round.

## What is deliberately simple

Tie-breaking between equal gains is whatever `argmax` returns. Row subsampling draws without replacement each round. There is no parallelism.
