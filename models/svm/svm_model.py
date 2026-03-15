import random
from typing import Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .svm_kernels import KernelFunctions


class SVM(BaseEstimator, ClassifierMixin):
    X_train: Optional[np.ndarray]
    Y_train: Optional[np.ndarray]
    alphas: Optional[np.ndarray]
    bias: Optional[float]
    K: Optional[np.ndarray]
    support_vector_indices: Optional[np.ndarray]
    error_cache: Optional[np.ndarray]

    def __init__(
        self,
        C: float = 1.0,
        kernel_type: str = "linear",
        max_iter: int = 1000,
        toleration: float = 1e-3,
        gamma: Optional[float] = None,
        degree: int = 3,
        coef0: float = 0.0,
    ) -> None:
        self.C = C
        self.kernel_type = kernel_type
        self.max_iter = max_iter
        self.toleration = toleration

        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0

        self.alphas = None
        self.bias = None
        self.X_train = None
        self.Y_train = None
        self.K = None
        self.support_vector_indices = None
        self.error_cache = None

    def _get_kernel_params(self) -> dict:
        params = {}

        if self.kernel_type == "rbf":
            if self.gamma is not None:
                params["gamma"] = self.gamma
        elif self.kernel_type == "polynomial":
            if self.degree is not None:
                params["degree"] = self.degree
            if self.coef0 is not None:
                params["coef0"] = self.coef0
        elif self.kernel_type == "sigmoid":
            if self.gamma is not None:
                params["gamma"] = self.gamma
            if self.coef0 is not None:
                params["coef0"] = self.coef0

        return params

    def _initialize_parameters(self, n_samples: int) -> None:
        self.alphas = np.zeros(n_samples, dtype=float)

        self.bias = 0.0

    def _compute_decision_function(self, idx: int) -> float:
        assert self.alphas is not None
        assert self.Y_train is not None
        assert self.K is not None

        mx_kernel_row = self.K[idx]

        f_value = np.dot(self.alphas * self.Y_train, mx_kernel_row) + self.bias

        return float(f_value)

    def _calculate_error(self, idx: int) -> float:
        assert self.Y_train is not None
        return self._compute_decision_function(idx) - self.Y_train[idx]

    def _select_alpha_pair(self) -> Optional[Tuple[int, int]]:
        assert self.alphas is not None
        assert self.Y_train is not None

        n_samples = len(self.alphas)

        i = -1

        elem = list(range(n_samples))
        random.shuffle(elem)

        for idx in elem:
            error_i = self._calculate_error(idx)

            if (
                self.Y_train[idx] * error_i < -self.toleration
                and self.alphas[idx] < self.C
            ) or (
                self.Y_train[idx] * error_i > self.toleration and self.alphas[idx] > 0
            ):
                i = idx
                break

        if i == -1:
            return None

        error_i = self._calculate_error(i)
        best_j = -1
        max_delta_e = -1.0

        for j_idx in range(n_samples):
            if i == j_idx:
                continue

            error_j = self._calculate_error(j_idx)
            delta_e = abs(error_i - error_j)

            if delta_e > max_delta_e:
                max_delta_e = delta_e
                best_j = j_idx

        return i, best_j

    def _compute_bounds(
        self, alpha_i: float, alpha_j: float, y_i: int, y_j: int
    ) -> Tuple[float, float]:

        if y_i != y_j:
            L = max(0, alpha_j - alpha_i)
            H = min(self.C, self.C + alpha_j - alpha_i)
        else:
            L = max(0, alpha_i + alpha_j - self.C)
            H = min(self.C, alpha_i + alpha_j)

        return L, H

    def _compute_eta(self, i: int, j: int) -> float:
        assert (
            self.K is not None
        ), "Kernel matrix K must be initialized (call fit first)"
        eta = self.K[i, i] + self.K[j, j] - 2 * self.K[i, j]
        return eta

    def _update_alpha_j(
        self,
        alpha_j_old: float,
        y_j: int,
        E_i: float,
        E_j: float,
        eta: float,
        L: float,
        H: float,
    ) -> float:

        if eta <= 0:
            return alpha_j_old
        alpha_j_new = alpha_j_old + y_j * (E_i - E_j) / eta
        if alpha_j_new > H:
            alpha_j_new = H
        elif alpha_j_new < L:
            alpha_j_new = L

        return alpha_j_new

    def _update_alpha_i(
        self,
        alpha_i_old: float,
        alpha_j_old: float,
        alpha_j_new: float,
        y_i: int,
        y_j: int,
    ) -> float:
        # jest wzor a_i_new = a_i_old + y_i * y_j * (a_j_old - a_j_new)
        return alpha_i_old + y_i * y_j * (alpha_j_old - alpha_j_new)

    def _get_second_alpha_index(self, i: int, n_samples: int) -> int:

        j = i
        while j == i:
            j = random.randint(0, n_samples - 1)
        return j

    def _update_bias(
        self,
        i: int,
        j: int,
        alpha_i_old: float,
        alpha_i_new: float,
        alpha_j_old: float,
        alpha_j_new: float,
        E_i: float,
        E_j: float,
    ) -> float:

        assert self.Y_train is not None, "Y_train must be initialized (call fit first)"
        assert (
            self.K is not None
        ), "Kernel matrix K must be initialized (call fit first)"
        assert self.bias is not None, "bias must be initialized (call fit first)"

        diff_a_i = alpha_i_new - alpha_i_old
        diff_a_j = alpha_j_new - alpha_j_old

        bias1 = (
            self.bias
            - E_i
            - self.Y_train[i] * diff_a_i * self.K[i, i]
            - self.Y_train[j] * diff_a_j * self.K[i, j]
        )
        bias2 = (
            self.bias
            - E_j
            - self.Y_train[i] * diff_a_i * self.K[i, j]
            - self.Y_train[j] * diff_a_j * self.K[j, j]
        )

        if alpha_i_new > 0 and alpha_i_new < self.C:
            return bias1
        elif alpha_j_new > 0 and alpha_j_new < self.C:
            return bias2
        else:
            return (bias1 + bias2) / 2.0

    def _check_kkt_conditions(self, idx: int) -> bool:
        assert self.Y_train is not None
        assert self.alphas is not None

        f_x = self._compute_decision_function(idx)
        y = self.Y_train[idx]
        alpha = self.alphas[idx]
        yf_x = y * f_x

        if yf_x < (1 - self.toleration) and alpha < self.C:
            return False

        if yf_x > (1 + self.toleration) and alpha > 0:
            return False

        return True

    def fit(self, X: np.ndarray, y: np.ndarray):

        self.X_train = X
        self.Y_train = np.where(y <= 0, -1, 1).astype(float)
        n_samples = X.shape[0]
        self.n_features_in_ = X.shape[1]

        self._initialize_parameters(n_samples)
        kernel_params = self._get_kernel_params()
        self.K = KernelFunctions.compute_kernel_matrix(
            X, self.kernel_type, **kernel_params
        )
        assert self.alphas is not None
        assert self.Y_train is not None
        assert self.X_train is not None

        passes = 0
        max_passes = 10
        iteration = 0
        while (iteration < self.max_iter) and (passes < max_passes):
            num_changed_alphas = 0

            for i in range(n_samples):

                E_i = self._calculate_error(i)

                if (
                    self.Y_train[i] * E_i < -self.toleration and self.alphas[i] < self.C
                ) or (self.Y_train[i] * E_i > self.toleration and self.alphas[i] > 0):

                    j = self._get_second_alpha_index(i, n_samples)
                    E_j = self._calculate_error(j)

                    alpha_i_old = self.alphas[i].copy()
                    alpha_j_old = self.alphas[j].copy()

                    L, H = self._compute_bounds(
                        alpha_i_old, alpha_j_old, self.Y_train[i], self.Y_train[j]
                    )
                    if L == H:
                        continue

                    eta = self._compute_eta(i, j)
                    if eta <= 0:
                        continue

                    self.alphas[j] = self._update_alpha_j(
                        alpha_j_old, self.Y_train[j], E_i, E_j, eta, L, H
                    )

                    if abs(self.alphas[j] - alpha_j_old) < 1e-5:
                        continue

                    self.alphas[i] = self._update_alpha_i(
                        alpha_i_old,
                        alpha_j_old,
                        self.alphas[j],
                        self.Y_train[i],
                        self.Y_train[j],
                    )

                    self.bias = self._update_bias(
                        i,
                        j,
                        alpha_i_old,
                        self.alphas[i],
                        alpha_j_old,
                        self.alphas[j],
                        E_i,
                        E_j,
                    )

                    num_changed_alphas += 1

            if num_changed_alphas == 0:
                passes += 1
            else:
                passes = 0

            iteration += 1

        print(f"Training finished after {iteration} iterations.")
        return self

    def get_support_vectors(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.alphas is None or self.X_train is None or self.Y_train is None:
            raise ValueError(
                "Model has not been trained yet. Cannot get support vectors."
            )
        sv_indexes = np.where(self.alphas > 1e-9)[0]
        sv_X = self.X_train[sv_indexes]
        sv_Y = self.Y_train[sv_indexes]
        sv_alpha = self.alphas[sv_indexes]
        return sv_X, sv_Y, sv_alpha

    def predict(self, X_test: np.ndarray) -> np.ndarray:

        check_is_fitted(self, ["alphas", "bias", "X_train", "Y_train"])

        sv_X, sv_Y, sv_alpha = self.get_support_vectors()

        ay_sv = sv_alpha * sv_Y

        n_test = X_test.shape[0]
        predictions = np.zeros(n_test)
        kernel_params = self._get_kernel_params()
        for i in range(n_test):
            kernel_row = KernelFunctions.compute_kernel_row(
                sv_X, X_test[i], self.kernel_type, **kernel_params
            )

            score = np.dot(ay_sv, kernel_row) + self.bias
            predictions[i] = 1 if score >= 0 else 0
        return predictions
