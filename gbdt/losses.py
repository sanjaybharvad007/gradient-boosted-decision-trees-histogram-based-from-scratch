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

    def init(self, y):
        return np.array([y.mean()])

    def loss(self, y, raw):
        return float(0.5 * np.mean((raw[:, 0] - y) ** 2))

    def gradients(self, y, raw):
        return (raw[:, 0] - y)[:, None], np.ones((len(y), 1))


class Logistic:
    """Binary cross-entropy on a log-odds score; y is 0 or 1."""
    n_outputs, constant_hessian = 1, False

    def init(self, y):
        p = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        return np.array([np.log(p / (1 - p))])

    def loss(self, y, raw):
        z = raw[:, 0]
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    def gradients(self, y, raw):
        p = sigmoid(raw[:, 0])
        return (p - y)[:, None], (p * (1 - p))[:, None]


class Softmax:
    """Multiclass cross-entropy; one score, and one tree per round, for each class."""
    constant_hessian = False

    def __init__(self, n_classes: int):
        self.n_outputs = n_classes

    def init(self, y):
        prior = np.clip(np.bincount(y.astype(int), minlength=self.n_outputs) / len(y), 1e-6, None)
        return np.log(prior)

    def loss(self, y, raw):
        z = raw - raw.max(axis=1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-np.mean(log_p[np.arange(len(y)), y.astype(int)]))

    def gradients(self, y, raw):
        p = softmax(raw)
        grad = p.copy()
        grad[np.arange(len(y)), y.astype(int)] -= 1.0
        return grad, p * (1 - p)
