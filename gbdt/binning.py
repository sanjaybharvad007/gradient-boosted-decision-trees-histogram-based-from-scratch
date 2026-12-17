"""Turn real-valued features into small integers.

Tree learning only ever asks "is x below a threshold?", so each feature can be
replaced by the index of the interval it falls in. With at most 255 intervals
a feature fits in one byte, and finding the best split of a node means looking
at 255 candidates instead of every distinct value.
"""
import numpy as np

MISSING = 255   # the bin reserved for missing values, whatever max_bins is
