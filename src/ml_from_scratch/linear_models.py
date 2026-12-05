import numpy as np

from .base import BaseEstimator, mse, r2_score


class LinearRegression(BaseEstimator):
    def __init__(self, 
                 solver: str = "normal", lr: float = 0.01, 
                 n_iter: int = 1000, batch_size: int | None = None, 
                 random_state: int | None = None
        ):
        self.coef_ = None
        self.intercept_: float = None
        self.solver = solver
        self.lr = lr
        self.n_iter = n_iter
        self.loss_history_: list[float] = []
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = self._validate_X(X)
        y = self._validate_y(y)

        if self.solver == "normal":
            return self._fit_normal_equation(X, y)
        elif self.solver == "gd":
            return self._fit_gd(X, y)
        else:
            raise ValueError(f"Unknown solver: {self.solver}. Use 'normal' or 'gd'.")
        
    def _fit_normal_equation(self, X: np.ndarray, y: np.ndarray):
        X_mean = np.mean(X, axis=0)
        y_mean = np.mean(y)
        X_c = X - X_mean
        y_c = y - y_mean
        A = np.dot(X_c.T, X_c)
        c = np.dot(X_c.T, y_c)
        self.coef_ = np.linalg.solve(A, c)
        self.intercept_ = float(y_mean - np.dot(X_mean, self.coef_))
        return self

    def _fit_gd(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        batch_size = self.batch_size or n_samples
        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0
        self.loss_history_ = []

        for _ in range(self.n_iter):
            indices = rng.permutation(n_samples)

            for start in range(0, n_samples, batch_size):
                batch_idx = indices[start:start + batch_size]
                X_batch = X[batch_idx]
                y_batch = y[batch_idx]
                y_pred = np.dot(X_batch, self.coef_) + self.intercept_
                error = y_pred - y_batch
                grad_w = (1 / len(y_batch)) * np.dot(X_batch.T, error)
                grad_b = (1 / len(y_batch)) * np.sum(error)
                self.coef_ -= self.lr * grad_w
                self.intercept_ -= self.lr * grad_b
            full_pred = np.dot(X, self.coef_) + self.intercept_
            self.loss_history_.append(mse(y, full_pred))
        self.intercept_ = float(self.intercept_)
        return self

    def predict(self, X: np.ndarray):
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("The model has not been fitted yet.")
        X = self._validate_X(X)
        y_pred = np.dot(X, self.coef_) + self.intercept_
        return y_pred

    def score(self, X: np.ndarray, y: np.ndarray):
        y = self._validate_y(y)
        y_pred = self.predict(X)
        return r2_score(y, y_pred)

class Ridge(BaseEstimator):
    def __init__(self, alpha: float = 1.0):
        self.coef_ = None
        self.intercept_ = None
        if alpha < 0:
            raise ValueError("Alpha must be non-negative.")
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = self._validate_X(X)
        y = self._validate_y(y)
        X_mean = np.mean(X, axis=0)
        y_mean = np.mean(y)
        X_c = X - X_mean
        y_c = y - y_mean
        A = np.dot(X_c.T, X_c)
        A += self.alpha * np.eye(A.shape[0])
        c = np.dot(X_c.T, y_c)
        self.coef_ = np.linalg.solve(A, c)
        self.intercept_ = float(y_mean - np.dot(X_mean, self.coef_))
        return self

    def predict(self, X: np.ndarray):
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("The model has not been fitted yet.")
        X = self._validate_X(X)
        y_pred = np.dot(X, self.coef_) + self.intercept_
        return y_pred

    def score(self, X: np.ndarray, y: np.ndarray):
        y = self._validate_y(y)
        y_pred = self.predict(X)
        return r2_score(y, y_pred)

class Lasso(BaseEstimator):
    def __init__(self, alpha: float = 1.0, n_iter: int = 1000, tol: float = 1e-4):
        self.coef_ = None
        self.intercept_ = None
        if alpha < 0:
            raise ValueError("Alpha must be non-negative.")
        self.alpha = alpha
        self.n_iter = n_iter
        self.tol = tol

    def _soft_threshold(self, rho : float, alpha : float):
        return np.sign(rho) * max(abs(rho) - alpha, 0.0)

    def fit(self, X : np.ndarray, y : np.ndarray):
        X = self._validate_X(X)
        y = self._validate_y(y)
        X_mean = np.mean(X, axis=0)
        y_mean = np.mean(y)
        X_c = X - X_mean
        y_c = y - y_mean
        z = np.mean(X_c ** 2, axis=0)
        residual = y_c.copy()
        n_samples, n_features = X_c.shape
        w = np.zeros(n_features)

        for _ in range(self.n_iter):
            w_old = w.copy()
            for j in range(n_features):
                if z[j] == 0:
                    w[j] = 0.0
                    continue
                r_j = residual + X_c[:, j] * w[j]
                rho_j = np.dot(X_c[:, j], r_j)/n_samples
                w[j] = self._soft_threshold(rho_j, self.alpha) / z[j]
                residual = r_j - X_c[:, j] * w[j]
            if np.max(np.abs(w - w_old)) < self.tol:
                break
        self.coef_ = w
        self.intercept_ = float(y_mean - np.dot(X_mean, self.coef_))
        return self

    def predict(self, X: np.ndarray):
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("The model has not been fitted yet.")
        X = self._validate_X(X)
        y_pred = np.dot(X, self.coef_) + self.intercept_
        return y_pred

    def score(self, X: np.ndarray, y: np.ndarray):
        y = self._validate_y(y)
        y_pred = self.predict(X)
        return r2_score(y, y_pred)
