# Design

## Bins

- A feature with at most `max_bins` distinct values gets one bin per value, cut halfway between neighbours.
- Otherwise the cuts are the `1/max_bins … (max_bins−1)/max_bins` quantiles (on a subsample of 200,000 rows if there are more), de-duplicated.
- Bin `b` holds values in `(edge[b−1], edge[b]]`, so the split "bin ≤ t" is "x ≤ edge[t]" on raw values.
- Slot 255 is the missing bin for every feature, whatever `max_bins` is.

## One bincount

For the samples of a node, each (sample, feature) pair is mapped to `feature · 256 + bin`. One `np.bincount` over these with the gradients as weights gives all features' gradient histograms at once; a second gives the hessians; a third, unweighted, the counts. With squared error the hessian is 1, so the hessian histogram is the count histogram and one call is saved.
