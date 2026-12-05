import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso as SklearnLasso
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.linear_model import Ridge as SklearnRidge

from ml_from_scratch.linear_models import Lasso, LinearRegression, Ridge


def test_linear_regression_normal_parity():

    X, y = make_regression(n_samples=100, n_features=5, noise=10.0, random_state=42)

    my_model = LinearRegression()
    my_model.fit(X, y)
    my_predictions = my_model.predict(X)
    my_score = my_model.score(X, y)

    sklearn_model = SklearnLinearRegression()
    sklearn_model.fit(X, y)
    sklearn_predictions = sklearn_model.predict(X)
    sklearn_score = sklearn_model.score(X, y)

    assert np.allclose(
        my_model.coef_, sklearn_model.coef_, atol=1e-3
    ), "Coefficients do not match"

    assert np.isclose(
        my_model.intercept_, sklearn_model.intercept_, atol=1e-3
    ), "Intercepts do not match"

    assert np.allclose(
        my_predictions, sklearn_predictions, atol=1e-3
    ), "Predictions do not match"

    assert np.isclose(
        my_score, sklearn_score, atol=1e-3
    ), "R^2 scores do not match"

def test_ridge_parity():

    X, y = make_regression(n_samples=100, n_features=5, noise=10.0, random_state=42)

    my_model = Ridge(alpha=1.0)
    my_model.fit(X, y)
    my_predictions = my_model.predict(X)
    my_score = my_model.score(X, y)

    sklearn_model = SklearnRidge(alpha=1.0)
    sklearn_model.fit(X, y)
    sklearn_predictions = sklearn_model.predict(X)
    sklearn_score = sklearn_model.score(X, y)

    assert np.allclose(
        my_model.coef_, sklearn_model.coef_, atol=1e-3
    ), "Coefficients do not match"

    assert np.isclose(
        my_model.intercept_, sklearn_model.intercept_, atol=1e-3
    ), "Intercepts do not match"

    assert np.allclose(
        my_predictions, sklearn_predictions, atol=1e-3
    ), "Predictions do not match"

    assert np.isclose(
        my_score, sklearn_score, atol=1e-3
    ), "R^2 scores do not match"

def test_linear_regression_gd_parity():
    X, y = make_regression(n_samples=100, n_features=5, noise=10.0, random_state=42)

    my_model = LinearRegression(solver="gd", lr=0.1, n_iter=1000)
    my_model.fit(X, y)
    my_predictions = my_model.predict(X)
    my_score = my_model.score(X, y)

    sklearn_model = SklearnLinearRegression()
    sklearn_model.fit(X, y)
    sklearn_predictions = sklearn_model.predict(X)
    sklearn_score = sklearn_model.score(X, y)

    h = my_model.loss_history_

    assert np.allclose(
        my_model.coef_, sklearn_model.coef_, atol=1e-3
    ), "Coefficients do not match"

    assert np.isclose(
        my_model.intercept_, sklearn_model.intercept_, atol=1e-3
    ), "Intercepts do not match"

    assert np.allclose(
        my_predictions, sklearn_predictions, atol=1e-3
    ), "Predictions do not match"

    assert np.isclose(
        my_score, sklearn_score, atol=1e-3
    ), "R^2 scores do not match"

    assert np.all(
        np.diff(h) <= 1e-12
    ), "Loss history is not decreasing"

def test_linear_regression_minibatch_gd_parity():
    X, y = make_regression(n_samples=100, n_features=5, noise=0.0, random_state=42)

    my_model = LinearRegression(solver="gd", lr=0.1, n_iter=1000, batch_size=32)
    my_model.fit(X, y)
    my_predictions = my_model.predict(X)
    my_score = my_model.score(X, y)

    sklearn_model = SklearnLinearRegression()
    sklearn_model.fit(X, y)
    sklearn_predictions = sklearn_model.predict(X)
    sklearn_score = sklearn_model.score(X, y)

    h = my_model.loss_history_

    assert np.allclose(
        my_model.coef_, sklearn_model.coef_, atol=1e-3
    ), "Coefficients do not match"

    assert np.isclose(
        my_model.intercept_, sklearn_model.intercept_, atol=1e-3
    ), "Intercepts do not match"

    assert np.allclose(
        my_predictions, sklearn_predictions, atol=1e-3
    ), "Predictions do not match"

    assert np.isclose(
        my_score, sklearn_score, atol=1e-3
    ), "R^2 scores do not match"

    assert np.all(
        h[-1] < h[0]
    ), "Loss history is not decreasing"

def test_lasso_parity():
    X, y = make_regression(
        n_samples=100, n_features=10, noise=5.0, random_state=42, n_informative=3
    )

    alpha = [0.1, 1.0, 10.0]

    for a in alpha:
        my_model = Lasso(alpha=a, tol = 1e-6)
        my_model.fit(X, y)
        my_predictions = my_model.predict(X)
        my_score = my_model.score(X, y)

        sklearn_model = SklearnLasso(alpha=a, tol = 1e-6)
        sklearn_model.fit(X, y)
        sklearn_predictions = sklearn_model.predict(X)
        sklearn_score = sklearn_model.score(X, y)

        assert np.allclose(
            my_model.coef_, sklearn_model.coef_, atol=1e-3
        ), "Coefficients do not match"

        assert np.isclose(
            my_model.intercept_, sklearn_model.intercept_, atol=1e-3
        ), "Intercepts do not match"

        assert np.allclose(
            my_predictions, sklearn_predictions, atol=1e-3
        ), "Predictions do not match"

        assert np.isclose(
            my_score, sklearn_score, atol=1e-3
        ), "R^2 scores do not match"

        assert np.any(
            my_model.coef_ == 0.0
        ), "Expected Lasso to zero out weak weights"