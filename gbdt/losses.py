"""Loss functions: the value, and the first and second derivatives with respect
to the raw score, which is all the tree learner needs."""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SquaredError:
    n_outputs, constant_hessian = 1, True
