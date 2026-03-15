from typing import List, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class LogisticRegression(BaseEstimator, ClassifierMixin):
    weights: Optional[np.ndarray]
    bias: float
    cost_history: List[float]
    last_iter: int
    train_acc_history: List[float]
    val_acc_history: List[float]
    eval_iters: List[int]
    is_fitted_: bool

    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        fit_intercept: bool = True,
        penalty: Optional[str] = None,  # None or "l2"
        C: float = 1.0,
        class_weight: Optional[str] = None,  # None or "balanced"
        tol: float = 1e-4,
        verbose: bool = False,
        random_state: Optional[int] = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.fit_intercept = fit_intercept
        self.penalty = penalty
        self.C = C
        self.class_weight = class_weight
        self.tol = tol
        self.verbose = verbose
        self.random_state = random_state

        self.weights = None
        self.bias = 0.0
        self.cost_history = []
        self.last_iter = 0

        self.train_acc_history = []
        self.val_acc_history = []
        self.eval_iters = []

    def sigmoid(self, z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-z))

    def _compute_class_weights(self, y: np.ndarray) -> np.ndarray:
        if self.class_weight != "balanced":
            return np.ones_like(y, dtype=float)

        classes, counts = np.unique(y, return_counts=True)
        total = len(y)
        weights = {cls: total / (2 * cnt) for cls, cnt in zip(classes, counts)}
        return np.vectorize(weights.get)(y).astype(float)

    def _compute_cost(
        self, h: np.ndarray, y: np.ndarray, sample_weight: np.ndarray
    ) -> float:
        m = len(y)
        eps = 1e-15
        loss = (
            -np.sum(
                sample_weight * (y * np.log(h + eps) + (1 - y) * np.log(1 - h + eps))
            )
            / m
        )

        if self.penalty == "l2" and self.weights is not None:
            loss += (1 / (2 * self.C * m)) * np.sum(self.weights**2)

        return float(loss)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        eval_every: int = 50,
    ) -> "LogisticRegression":

        m, n = X.shape
        self.bias = 0.0

        if self.random_state is not None:
            rng = np.random.default_rng(self.random_state)
        else:
            rng = np.random.default_rng()

        self.weights = rng.normal(0, 0.01, size=n)

        sample_weight = self._compute_class_weights(y)

        prev_cost: Optional[float] = None

        assert self.weights is not None, "Weights have not been initialized"

        for i in range(self.max_iter):
            linear = np.dot(X, self.weights)
            if self.fit_intercept:
                linear += self.bias

            h = self.sigmoid(linear)

            error = h - y
            error *= sample_weight

            dw = (1 / m) * np.dot(X.T, error)
            db = (1 / m) * np.sum(error) if self.fit_intercept else 0.0

            if self.penalty == "l2":
                dw += (1 / (self.C * m)) * self.weights

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            cost = self._compute_cost(h, y, sample_weight)
            self.cost_history.append(cost)

            if X_val is not None and y_val is not None and i % eval_every == 0:
                y_train_pred = self.predict(X)
                train_acc = np.mean(y_train_pred == y)

                y_val_pred = self.predict(X_val)
                val_acc = np.mean(y_val_pred == y_val)

                self.train_acc_history.append(train_acc)
                self.val_acc_history.append(val_acc)
                self.eval_iters.append(i)

            if prev_cost is not None and abs(prev_cost - cost) < self.tol:
                self.last_iter = i
                if self.verbose:
                    print(f"Converged at iteration {i}, cost={cost:.6f}")
                break

            if self.verbose and i == self.max_iter - 1:
                self.last_iter = i
                print(f"Training finished. Final iteration={i}, final cost={cost:.6f}")
                break

            if self.verbose and i % 100 == 0:
                print(f"Iteration {i}, loss={cost:.4f}")

            prev_cost = cost

        self.is_fitted_ = True

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.weights is not None, "Weights have not been initialized"

        linear = np.dot(X, self.weights)
        if self.fit_intercept:
            linear += self.bias

        probs = self.sigmoid(linear)
        return np.column_stack([1 - probs, probs])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
