"""Tests for src/mlkit/calibration.py."""
import numpy as np
import pytest
from scipy.special import expit, logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from mlkit.calibration import PlattScaling, ece_score, reliability_bins


def test_reliability_bins_uniform_boundaries():
    y = np.array([0, 1, 0, 1, 1])
    p = np.array([0., .2, .5, .8, 1.])
    conf, freq, counts = reliability_bins(y, p, n_bins=2)
    np.testing.assert_array_equal(counts, [2, 3])
    np.testing.assert_allclose(conf, [.1, 2.3 / 3])
    np.testing.assert_allclose(freq, [.5, 2 / 3])


def test_reliability_bins_skips_empty():
    conf, freq, counts = reliability_bins(
        np.array([0, 1]), np.array([0., 1.]), n_bins=10
    )
    np.testing.assert_array_equal(counts, [1, 1])
    np.testing.assert_allclose(conf, [0, 1])
    np.testing.assert_allclose(freq, [0, 1])


@pytest.mark.parametrize("p, expected", [
    ([.5, .5, .5, .5], 0.),
    ([0., 0., 1., 1.], 0.),
    ([1., 1., 0., 0.], 1.),
    ([.1, .2, .6, .9], .2),
])
def test_ece_known_values(p, expected):
    value, counts = ece_score([0, 0, 1, 1], p, n_bins=2)
    assert value == pytest.approx(expected)
    assert counts.sum() == 4


def test_ece_weighted_bins():
    value, counts = ece_score([0, 1, 0, 1, 1],
                              [0., .2, .5, .8, 1.], n_bins=2)
    np.testing.assert_array_equal(counts, [2, 3])
    assert value == pytest.approx(.22)


@pytest.mark.parametrize("solver", ["gd", "newton"])
@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("q, y, expected_a, expected_b", [
    ([-1, -1, 1, 1], [0, 0, 1, 1], np.log(3), 0.),
    ([-1]*2 + [1]*6, [0]*2 + [1]*6, np.log(21)/2, np.log(7/3)/2),
])
def test_platt_smoothed_analytic(q, y, expected_a, expected_b, solver, standardize):
    model = PlattScaling(solver=solver, standardize=standardize).fit(q, y)
    assert model.converged_
    assert model.A_ == pytest.approx(expected_a, abs=1e-6)
    assert model.B_ == pytest.approx(expected_b, abs=1e-6)
    np.testing.assert_allclose(model.transform(q),
                               expit(expected_a*np.asarray(q)+expected_b),
                               atol=1e-7)
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert model.n_iter_ == len(model.loss_history_)


@pytest.mark.parametrize("solver", ["gd", "newton"])
@pytest.mark.parametrize("standardize", [False, True])
def test_platt_without_smoothing_finite_optimum(solver, standardize):
    q = [-1]*4 + [1]*4
    y = [0, 0, 0, 1, 0, 1, 1, 1]
    model = PlattScaling(smoothing=False, solver=solver, standardize=standardize).fit(q, y)
    assert model.converged_
    assert model.A_ == pytest.approx(np.log(3), abs=1e-6)
    assert model.B_ == pytest.approx(0., abs=1e-6)


def test_transform_before_fit():
    with pytest.raises(RuntimeError):
        PlattScaling().transform([0.])


@pytest.mark.parametrize("q, y", [
    ([], []), ([0., 1.], [1]), ([[0.]], [1]),
    ([0.], [[1]]), ([0.], [2]), ([np.nan], [0]),
    ([np.inf], [1]), ([-1, 1], [0, 0]), ([-1, 1], [1, 1]),
])
def test_invalid_fit_input(q, y):
    with pytest.raises(ValueError):
        PlattScaling().fit(q, y)


@pytest.mark.parametrize("params", [
    {"lr": 0}, {"max_iter": 0}, {"tol": 0},
    {"lr": np.nan}, {"lr": np.inf}, {"lr": -1},
    {"tol": np.nan}, {"tol": np.inf}, {"tol": -1},
    {"max_iter": 1.5}, {"max_iter": -1},
    {"solver": "invalid"}, {"hessian_eps": -1},
    {"hessian_eps": np.nan}, {"hessian_eps": np.inf},
])
def test_invalid_hyperparameters(params):
    with pytest.raises(ValueError):
        PlattScaling(**params).fit([-1, 1], [0, 1])


@pytest.mark.parametrize("solver", ["gd", "newton"])
def test_transform_extreme_logits(solver):
    model = PlattScaling(solver=solver).fit([-1, -1, 1, 1], [0, 0, 1, 1])
    p = model.transform([-1e6, 0, 1e6])
    np.testing.assert_allclose(p, [0., .5, 1.], atol=1e-8)
    assert np.isfinite(p).all()


@pytest.mark.parametrize("solver", ["gd", "newton"])
@pytest.mark.parametrize("standardize", [False, True])
def test_against_calibrated_classifier_cv(solver, standardize):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(1200, 2))
    y = rng.binomial(1, expit(X[:, 0] - .5*X[:, 1] - .3))
    base = LogisticRegression().fit(X[:500], y[:500])
    X_cal, y_cal = X[500:900], y[500:900]
    X_eval = X[900:]

    own = PlattScaling(solver=solver, standardize=standardize).fit(
        base.decision_function(X_cal), y_cal
    )
    assert own.converged_

    try:
        from sklearn.frozen import FrozenEstimator
    except ImportError:
        ref = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
    else:
        ref = CalibratedClassifierCV(
            FrozenEstimator(base), method="sigmoid", ensemble=False
        )
    ref.fit(X_cal, y_cal)

    np.testing.assert_allclose(
        own.transform(base.decision_function(X_eval)),
        ref.predict_proba(X_eval)[:, 1],
        atol=2e-5, rtol=0,
    )

@pytest.mark.parametrize("solver", ["gd", "newton"])
def test_histories_and_convergence(solver):
    q = np.array([-1., -1., 1., 1.])
    y = np.array([0, 0, 1, 1])
    model = PlattScaling(solver=solver).fit(q, y)
    assert model.converged_
    assert model.n_iter_ == len(model.loss_history_) == len(model.grad_history_)
    assert np.isfinite(model.loss_history_).all()
    assert np.isfinite(model.grad_history_).all()
    assert model.grad_history_[-1] < model.tol
    t = np.where(y == 1, .75, .25)
    p = model.transform(q)
    loss = -(t*np.log(p) + (1-t)*np.log1p(-p)).mean()
    grad = np.hypot(((p-t)*q).mean(), (p-t).mean())
    assert model.loss_history_[-1] == pytest.approx(loss, abs=1e-12)
    assert model.grad_history_[-1] == pytest.approx(grad, abs=1e-12)


@pytest.mark.parametrize("standardize", [False, True])
def test_newton_monotonic_loss(standardize):
    model = PlattScaling(solver="newton", standardize=standardize,
                         max_iter=100).fit([-1]*2+[1]*6, [0]*2+[1]*6)
    assert model.converged_
    assert np.all(np.diff(model.loss_history_) <= 1e-14)
    assert len(model.step_history_) == model.n_iter_ - 1
    steps = np.asarray(model.step_history_)
    assert np.all((steps > 0) & (steps <= 1))


def test_newton_backtracking_rare_events():
    n_neg, n_pos = 4000, 5
    q = np.r_[np.full(n_neg, -2.), np.full(n_pos, 2.)]
    y = np.r_[np.zeros(n_neg), np.ones(n_pos)]
    model = PlattScaling(solver="newton", standardize=True,
                         max_iter=100, tol=1e-8).fit(q, y)
    assert model.converged_
    assert model.grad_history_[-1] < model.tol
    assert model.n_iter_ <= 100
    assert np.isfinite([model.A_, model.B_]).all()
    assert np.all(np.diff(model.loss_history_) <= 1e-14)
    assert any(alpha < 1 for alpha in model.step_history_)
    assert all(0 < alpha <= 1 for alpha in model.step_history_)
    np.testing.assert_allclose(
        model.transform([-2., 2.]),
        [1/(n_neg+2), (n_pos+1)/(n_pos+2)],
        atol=1e-6, rtol=0,
    )


def test_standardization_preserves_predictions():
    q = np.array([-20., -20., -10., -10., -10., -10.])
    y = np.array([0, 0, 1, 1, 1, 1])
    eval_q = np.linspace(-30, 0, 51)
    raw = PlattScaling(solver="newton", standardize=False,
                       max_iter=100, tol=1e-10).fit(q, y)
    scaled = PlattScaling(solver="newton", standardize=True,
                          max_iter=100, tol=1e-10).fit(q, y)
    assert raw.converged_ and scaled.converged_
    np.testing.assert_allclose(raw.transform(eval_q), scaled.transform(eval_q),
                               atol=1e-7, rtol=0)
    assert raw.A_ == pytest.approx(scaled.A_, abs=1e-7)
    assert raw.B_ == pytest.approx(scaled.B_, abs=1e-7)


@pytest.mark.parametrize("solver", ["gd", "newton"])
@pytest.mark.parametrize("standardize", [False, True])
def test_constant_logits(solver, standardize):
    q = np.full(10, 7.)
    y = np.r_[np.zeros(8), np.ones(2)]
    model = PlattScaling(solver=solver, standardize=standardize).fit(q, y)
    expected = (8/10 * (1/10)) + (2/10 * (3/4))
    assert model.converged_
    np.testing.assert_allclose(model.transform(q), expected, atol=1e-8)
    assert np.isfinite([model.A_, model.B_]).all()


@pytest.mark.parametrize("solver", ["gd", "newton"])
def test_refit_resets_histories(solver):
    model = PlattScaling(solver=solver)
    model.fit([-1, -1, 1, 1], [0, 0, 1, 1])
    assert len(model.loss_history_) > 1

    model.fit([2, 2, 2, 2], [0, 0, 0, 1])
    assert model.converged_
    assert model.n_iter_ == 1
    assert len(model.loss_history_) == len(model.grad_history_) == 1
    assert len(model.step_history_) == 0


@pytest.mark.parametrize("solver", ["gd", "newton"])
def test_iteration_limit(solver):
    model = PlattScaling(solver=solver, max_iter=1, tol=1e-12)
    model.fit([-1, -1, 1, 1], [0, 0, 1, 1])
    assert not model.converged_
    assert model.n_iter_ == 1
    assert np.isfinite(model.transform([-1, 1])).all()


def test_loss_extreme_logits():
    z = np.array([-1000., 1000.])
    assert PlattScaling()._loss(z, np.array([0., 1.])) == pytest.approx(0.)
    assert PlattScaling()._loss(z, np.array([1., 0.])) == pytest.approx(1000.)
    assert PlattScaling()._loss(z, np.array([.1, .9])) == pytest.approx(100.)
    assert PlattScaling()._loss(np.array([40.]), np.array([1.])) > 0
