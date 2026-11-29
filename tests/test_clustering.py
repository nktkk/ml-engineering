import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs
from sklearn.utils import check_random_state
import warnings

from mlkit.clustering import KMeansScratch, GaussianMixtureDiag


# KMeans

def _make_blobs(n_samples=500, n_features=2, n_clusters=4, random_state=42, std=0.8):
    X, _ = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        cluster_std=std,
        random_state=random_state,
    )
    return X


@pytest.mark.parametrize("n_clusters", [2, 3, 4, 5])
@pytest.mark.parametrize("n_features", [2, 5, 10])
def test_kmeans_inertia_within_1_percent(n_clusters, n_features):
    X = _make_blobs(n_samples=600, n_features=n_features, n_clusters=n_clusters, random_state=42)

    ours = KMeansScratch(n_clusters=n_clusters, max_iters=300, random_state=42).fit(X)
    ref = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=1,
        max_iter=300,
        random_state=42,
        tol=1e-4,
    ).fit(X)

    inertia_ours = ours.inertia_
    inertia_ref = ref.inertia_

    rel_diff = abs(inertia_ours - inertia_ref) / (abs(inertia_ref) + 1e-12)
    assert rel_diff < 0.01, (
        f"Инерция отличается больше чем на 1%: "
        f"ours={inertia_ours:.6f}, sklearn={inertia_ref:.6f}, rel_diff={rel_diff:.4%}"
    )


def test_kmeans_inertia_positive_and_finite():
    X = _make_blobs(n_samples=300, n_clusters=3, random_state=0)
    km = KMeansScratch(n_clusters=3, random_state=0).fit(X)
    assert np.isfinite(km.inertia_)
    assert km.inertia_ > 0


def test_kmeans_labels_and_centers_shape():
    X = _make_blobs(n_samples=200, n_features=3, n_clusters=4, random_state=1)
    km = KMeansScratch(n_clusters=4, random_state=1).fit(X)
    assert km.cluster_centers_.shape == (4, 3)
    assert km.labels_.shape == (200,)
    assert len(np.unique(km.labels_)) == 4


def test_kmeans_predict_consistent():
    X = _make_blobs(n_samples=250, n_clusters=3, random_state=7)
    km = KMeansScratch(n_clusters=3, random_state=7).fit(X)
    np.testing.assert_array_equal(km.predict(X), km.labels_)


def test_kmeans_reproducibility():
    X = _make_blobs(n_samples=180, n_clusters=3, random_state=3)
    a = KMeansScratch(n_clusters=3, random_state=99).fit(X)
    b = KMeansScratch(n_clusters=3, random_state=99).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_allclose(a.cluster_centers_, b.cluster_centers_)
    assert a.inertia_ == b.inertia_


def test_kmeans_one_cluster():
    rng = check_random_state(0)
    X = rng.normal(size=(100, 2))
    km = KMeansScratch(n_clusters=1, random_state=0).fit(X)
    assert km.cluster_centers_.shape == (1, 2)
    np.testing.assert_allclose(km.cluster_centers_[0], X.mean(axis=0), atol=1e-6)
    assert np.all(km.labels_ == 0)
    
    expected_inertia = np.sum((X - X.mean(axis=0)) ** 2)
    np.testing.assert_allclose(km.inertia_, expected_inertia, rtol=1e-6)


# GaussianMixtureDiag

@pytest.mark.parametrize("n_components", [2, 3, 4])
@pytest.mark.parametrize("n_features", [1, 2, 5])
def test_gmm_loglikelihood_within_1_percent(n_components, n_features):
    X = _make_blobs(
        n_samples=700,
        n_features=n_features,
        n_clusters=n_components,
        random_state=42,
        std=1.1,
    )

    ours = GaussianMixtureDiag(
        n_components=n_components,
        max_iter=300,
        tol=1e-6,
        reg_covar=1e-6,
        random_state=42,
    ).fit(X)

    ref = GaussianMixture(
        n_components=n_components,
        covariance_type="diag",
        max_iter=300,
        tol=1e-6,
        reg_covar=1e-6,
        random_state=42,
        init_params="k-means++",
        n_init=1,
    ).fit(X)

    ll_ours = ours.score(X)
    ll_ref = ref.score(X)

    rel_diff = abs(ll_ours - ll_ref) / (abs(ll_ref) + 1e-12)
    assert rel_diff < 0.01, (
        f"log-likelihood отличается больше чем на 1%: "
        f"ours={ll_ours:.6f}, sklearn={ll_ref:.6f}, rel_diff={rel_diff:.4%}"
    )


def test_gmm_score_increases():
    X = _make_blobs(n_samples=400, n_clusters=3, random_state=0)

    class TrackingGMM(GaussianMixtureDiag):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.ll_history = []

        def _e_step(self, X):
            log_resp, ll = super()._e_step(X)
            self.ll_history.append(ll)
            return log_resp, ll

    gmm = TrackingGMM(n_components=3, max_iter=40, tol=1e-8, random_state=0)
    gmm.fit(X)

    history = np.array(gmm.ll_history)
    assert np.all(history[1:] >= history[:-1] - 1e-8)


def test_gmm_predict_proba_and_predict():
    X = _make_blobs(n_samples=300, n_clusters=3, random_state=5)
    gmm = GaussianMixtureDiag(n_components=3, random_state=5).fit(X)

    proba = gmm.predict_proba(X)
    assert proba.shape == (300, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-7)

    pred = gmm.predict(X)
    np.testing.assert_array_equal(pred, proba.argmax(axis=1))


def test_gmm_parameters_shapes_and_constraints():
    X = _make_blobs(n_samples=250, n_features=4, n_clusters=3, random_state=9)
    gmm = GaussianMixtureDiag(n_components=3, reg_covar=1e-6, random_state=9).fit(X)

    assert gmm.weights_.shape == (3,)
    assert gmm.means_.shape == (3, 4)
    assert gmm.covariances_.shape == (3, 4)
    assert np.isclose(gmm.weights_.sum(), 1.0)
    assert np.all(gmm.weights_ > 0)
    assert np.all(gmm.covariances_ >= gmm.reg_covar - 1e-12)


def test_gmm_1d_data():
    rng = check_random_state(0)
    X = np.concatenate([
        rng.normal(0, 1.0, size=200),
        rng.normal(5, 1.2, size=200),
    ]).reshape(-1, 1)

    gmm = GaussianMixtureDiag(n_components=2, random_state=0, max_iter=150).fit(X)
    assert gmm.means_.shape == (2, 1)
    assert gmm.covariances_.shape == (2, 1)
    assert np.isfinite(gmm.score(X))


def test_gmm_reg_covar_effect():
    rng = np.random.RandomState(42)
    X = rng.normal(0, 0.01, size=(300, 2))

    gmm_small = GaussianMixtureDiag(n_components=2, reg_covar=1e-8, random_state=42, max_iter=80)
    gmm_large = GaussianMixtureDiag(n_components=2, reg_covar=1e-2, random_state=42, max_iter=80)

    gmm_small.fit(X)
    gmm_large.fit(X)

    assert gmm_large.covariances_.min() >= 1e-2 - 1e-8
    assert gmm_small.covariances_.min() < gmm_large.covariances_.min()