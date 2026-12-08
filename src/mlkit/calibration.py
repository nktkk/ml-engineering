import numpy as np
from scipy.special import expit, logit


def reliability_bins(y_true, y_pred, n_bins=10):
    edges = np.linspace(0, 1, n_bins+1)

    ids = np.searchsorted(edges[1:-1], y_pred, side='right')

    confidences = []
    frequencies = []
    counts = []

    for j in range(n_bins):
        mask = ids == j

        if mask.any():
            confidences.append(y_pred[mask].mean())
            frequencies.append(y_true[mask].mean())
            counts.append(mask.sum())

    return (
        np.asarray(confidences),
        np.asarray(frequencies),
        np.asarray(counts)
    )


def ece_score(y_true, y_pred, n_bins=10):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError('Inputs must be 1D arrays')
    
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError('Inputs must have equal non-zero length')

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError('Labels must be 0 or 1')

    if not np.isfinite(y_pred).all():
        raise ValueError('Probabilities must be finite')

    if np.any((y_pred < 0) | (y_pred > 1)):
        raise ValueError('Probabilities must be in [0, 1]')

    if not isinstance(n_bins, (int, np.integer)) or n_bins <= 0:
        raise ValueError('n_bins must be a positive integer')

    conf, freq, counts = reliability_bins(y_true, y_pred, n_bins)
    
    dm = abs(freq - conf)
    ece = (counts * dm / y_true.shape[0]).sum()

    return ece, counts


class PlattScaling:
    def __init__(self, lr=0.1, max_iter=10_000, tol=1e-8, smoothing=True, standardize=True, solver='gd', hessian_eps=1e-10):
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.smoothing = smoothing
        self.standardize = standardize
        self.solver = solver
        self.hessian_eps = hessian_eps

        self.A_ = None
        self.B_ = None
        self.n_iter_ = None

    @staticmethod
    def _loss(z, t):
        return (
            t * np.logaddexp(0, -z) +
            (1 - t) * np.logaddexp(0, z)
        ).mean()

    def fit(self, q, y):
        q = np.asarray(q, dtype=np.float64)
        y = np.asarray(y)

        if q.ndim != 1 or y.ndim != 1:
            raise ValueError('q and y must be 1D arrays')
                
        if len(q) != len(y) or len(q) == 0:
            raise ValueError('q and y must have equal non-zero length')
        
        if not np.all(np.isin(y, [0, 1])):
            raise ValueError('Labels must be 0 or 1')

        if not np.isfinite(q).all():
            raise ValueError('q must be finite')

        if not np.isfinite(self.lr) or self.lr <= 0:
            raise ValueError('Learning rate must be finite and positive')

        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError('Tolerance must be finite and positive')

        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter <= 0:
            raise ValueError('max_iter must be a positive integer')

        if np.unique(y).size != 2:
            raise ValueError('Both classes must be present')

        if self.solver not in ('gd', 'newton'):
            raise ValueError('Only Gradient Descent and Newton optimization methods are supported')

        if not np.isfinite(self.hessian_eps) or self.hessian_eps < 0:
            raise ValueError('hessian_eps must be finite and non-negative')

        self.loss_history_ = []
        self.grad_history_ = []
        self.step_history_ = []
        self.converged_ = False

        if self.smoothing:
            n_pos = np.count_nonzero(y)
            n_neg = len(y) - n_pos

            t_neg = 1 / (n_neg + 2)
            t_pos = (n_pos + 1) / (n_pos + 2)

            t = np.where(y == 1, t_pos, t_neg)

        else:
            t = np.asarray(y, dtype=np.float64)

        A = 0.
        B = logit(t.mean())

        if self.standardize:
            q_mean = q.mean()
            q_std = q.std()

            if q_std == 0:
                q_std = 1.

            q = (q - q_mean) / q_std

        z = A * q + B
        p = expit(z)

        for iter in range(self.max_iter):
            self.loss_history_.append(self._loss(z, t))

            dA = ((p - t) * q).mean()
            dB = ((p - t)).mean()

            grad = np.array([dA, dB])
            grad_norm = np.hypot(dA, dB)

            self.grad_history_.append(grad_norm)
            
            if grad_norm < self.tol:
                self.converged_ = True
                break

            if self.solver == 'gd':
                A = A - self.lr * dA
                B = B - self.lr * dB
                self.step_history_.append(self.lr)
            elif self.solver == 'newton':
                w = p * expit(-z)

                hAA = (w * q ** 2).mean()
                hAB = (w * q).mean()
                hBB = w.mean()

                H = np.array([
                    [hAA, hAB],
                    [hAB, hBB]
                ])

                H += self.hessian_eps * np.eye(2)

                delta = np.linalg.solve(H, grad)

                alpha = 1.0
                loss = self.loss_history_[-1]

                directional = grad @ delta

                if not np.isfinite(directional) or directional <= 0:
                    raise RuntimeError('Invalid Newton direction')

                for _ in range(60):
                    A_new = A - alpha * delta[0]
                    B_new = B - alpha * delta[1]

                    z_new = A_new * q + B_new

                    loss_new = self._loss(z_new, t)

                    if np.isfinite(loss_new) and (
                        loss_new <= loss - 1e-4 * alpha * directional
                    ):
                        A = A_new
                        B = B_new
                        break

                    alpha *= 0.5
                else:
                    raise RuntimeError('Line search failed')
                
                self.step_history_.append(alpha)

            z = A * q + B
            p = expit(z)

        self.n_iter_ = iter + 1

        if self.standardize:
            self.A_ = A / q_std
            self.B_ = B - A * q_mean / q_std
        else:
            self.A_ = A
            self.B_ = B

        return self

    def transform(self, q):
        if self.A_ is None or self.B_ is None:
            raise RuntimeError('Calibrator is not fitted')

        q = np.asarray(q, dtype=np.float64)
        return expit(self.A_ * q + self.B_)
