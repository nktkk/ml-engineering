import numpy as np
from scipy.special import logsumexp
from sklearn.utils import check_random_state


def _kmeans_plusplus(X, n_clusters, rng, n_local_trials=None):
    n_samples, n_features = X.shape
    centers = np.empty((n_clusters, n_features), dtype=X.dtype)

    if n_local_trials is None:
        n_local_trials = 2 + int(np.log(n_clusters))

    center_id = rng.randint(n_samples)
    centers[0] = X[center_id]

    closest_dist_sq = ((X - centers[0]) ** 2).sum(axis=1)
    current_pot = closest_dist_sq.sum()

    for c in range(1, n_clusters):
        rand_vals = rng.uniform(size=n_local_trials) * current_pot
        cum_sq = np.cumsum(closest_dist_sq)
        candidate_ids = np.searchsorted(cum_sq, rand_vals)
        candidate_ids = np.clip(candidate_ids, 0, n_samples - 1)

        distance_to_candidates = (
            (X[None, :, :] - X[candidate_ids, None, :]) ** 2
        ).sum(axis=2)
        np.minimum(distance_to_candidates, closest_dist_sq[None, :],
                   out=distance_to_candidates)
        candidates_pot = distance_to_candidates.sum(axis=1)

        best_candidate = np.argmin(candidates_pot)
        current_pot = candidates_pot[best_candidate]
        closest_dist_sq = distance_to_candidates[best_candidate].copy()
        centers[c] = X[candidate_ids[best_candidate]]

    return centers


class KMeansScratch:
    def __init__(self, n_clusters, max_iters=300, random_state=None,
                 tol=1e-4, n_init=1):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state

        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None

    def _single_run(self, X, rng):
        n_samples = X.shape[0]
        centers = _kmeans_plusplus(X, self.n_clusters, rng)
        labels = None

        for _ in range(self.max_iters):
            d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = np.argmin(d2, axis=1)

            counts = np.bincount(labels, minlength=self.n_clusters)
            empty = np.where(counts == 0)[0]
            if len(empty) > 0:
                min_dists = d2[np.arange(n_samples), labels]
                sorted_idx = np.argsort(-min_dists)
                for i, ec in enumerate(empty):
                    labels[sorted_idx[i]] = ec

            new_centers = np.zeros_like(centers)
            for k in range(self.n_clusters):
                mask = labels == k
                if np.any(mask):
                    new_centers[k] = X[mask].mean(axis=0)
                else:
                    new_centers[k] = centers[k]

            center_shift_tot = ((new_centers - centers) ** 2).sum()
            centers = new_centers
            if center_shift_tot <= self.tol:
                break

        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(d2, axis=1)
        inertia = d2[np.arange(n_samples), labels].sum()
        return centers, labels, inertia

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        rng = check_random_state(self.random_state)

        best = None
        for _ in range(self.n_init):
            res = self._single_run(X, rng)
            if best is None or res[2] < best[2]:
                best = res

        self.cluster_centers_, self.labels_, self.inertia_ = best
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        d2 = ((X[:, None, :] - self.cluster_centers_[None, :, :]) ** 2).sum(axis=2)
        return np.argmin(d2, axis=1)


class GaussianMixtureDiag:
    def __init__(self, n_components, max_iter=100, tol=1e-6, reg_covar=1e-6,
                 random_state=None, verbose=False):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.verbose = verbose

        self.weights_ = None
        self.means_ = None
        self.covariances_ = None
        self.n_iter_ = 0
        self.lower_bound_ = None

    def _init_params(self, X):
        N, D = X.shape

        km = KMeansScratch(
            n_clusters=self.n_components,
            random_state=self.random_state,
            max_iters=100,
            tol=1e-4,
        ).fit(X)

        # жёсткие метки → M-шаг
        resp = np.zeros((N, self.n_components))
        resp[np.arange(N), km.labels_] = 1.0

        Nk = resp.sum(axis=0) + 1e-300
        self.weights_ = Nk / N
        self.means_ = (resp.T @ X) / Nk[:, None]

        diff = X[:, None, :] - self.means_[None, :, :]
        covs = (resp[:, :, None] * diff ** 2).sum(axis=0) / Nk[:, None]
        self.covariances_ = np.maximum(covs, self.reg_covar)

    def _log_gaussian_diag(self, X):
        diff = X[:, None, :] - self.means_[None, :, :]
        exp = np.sum(diff ** 2 / self.covariances_[None, :, :], axis=2)
        log_det = np.sum(np.log(2 * np.pi * self.covariances_), axis=1)
        return -0.5 * (log_det[None, :] + exp)

    def _e_step(self, X):
        log_prob = self._log_gaussian_diag(X)
        log_prob += np.log(self.weights_ + 1e-300)[None, :]
        log_prob_norm = logsumexp(log_prob, axis=1)
        log_resp = log_prob - log_prob_norm[:, None]
        return log_resp, np.mean(log_prob_norm)

    def _m_step(self, X, log_resp):
        resp = np.exp(log_resp)
        Nk = np.sum(resp, axis=0) + 1e-300

        self.weights_ = Nk / X.shape[0]
        self.means_ = (resp.T @ X) / Nk[:, None]

        diff = X[:, None, :] - self.means_[None, :, :]
        covs_new = np.sum(resp[:, :, None] * diff ** 2, axis=0) / Nk[:, None]
        self.covariances_ = np.maximum(covs_new, self.reg_covar)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        self._init_params(X)

        prev_ll = -np.inf
        ll = -np.inf
        for it in range(self.max_iter):
            log_resp, ll = self._e_step(X)
            self._m_step(X, log_resp)

            if self.verbose:
                print(f'Iter {it}: log-likelihood = {ll:.4f}')

            if abs(ll - prev_ll) < self.tol:
                self.n_iter_ = it + 1
                break
            prev_ll = ll
        else:
            self.n_iter_ = self.max_iter

        self.lower_bound_ = ll
        return self

    def score(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        _, ll = self._e_step(X)
        return ll

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        log_resp, _ = self._e_step(X)
        return np.exp(log_resp)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)