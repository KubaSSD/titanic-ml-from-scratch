from typing import Any, Protocol

import numpy as np


class KernelFunction(Protocol):
    def __call__(self, x_i: np.ndarray, x_j: np.ndarray, **kwargs: float) -> float: ...


class KernelFunctions:

    @staticmethod
    def linear_kernel(x_i: np.ndarray, x_j: np.ndarray, **kwargs) -> float:

        return float(x_i @ x_j)

    @staticmethod
    def rbf_kernel(
        x_i: np.ndarray, x_j: np.ndarray, gamma: float = 1.0, **kwargs
    ) -> float:
        gamma = float(kwargs.get("gamma", 1.0))
        return float(np.exp(-gamma * np.sum((x_i - x_j) ** 2)))

    @staticmethod
    def polynomial_kernel(x_i: np.ndarray, x_j: np.ndarray, **kwargs) -> float:
        degree = int(kwargs.get("degree", 3))
        coef0 = float(kwargs.get("coef0", 0.0))
        return float((np.dot(x_i, x_j) + coef0) ** degree)

    @staticmethod
    def compute_kernel_matrix(
        X: np.ndarray, kernel_type: str, **kernel_params
    ) -> np.ndarray:
        samples_size = X.shape[0]
        K = np.zeros((samples_size, samples_size))

        kernel_functions = {
            "linear": KernelFunctions.linear_kernel,
            "rbf": KernelFunctions.rbf_kernel,
            "polynomial": KernelFunctions.polynomial_kernel,
        }

        chosen_kernel: Any | KernelFunction = kernel_functions[kernel_type]

        for i in range(samples_size):
            for j in range(i, samples_size):
                value = chosen_kernel(X[i], X[j], **kernel_params)

                K[i, j] = value
                K[j, i] = value
        return K

    @staticmethod
    def compute_kernel_row(
        X_train: np.ndarray, new_sample: np.ndarray, kernel_type: str, **kernel_params
    ) -> np.ndarray:

        samples_size = X_train.shape[0]

        vector = np.zeros(samples_size)

        kernel_functions = {
            "linear": KernelFunctions.linear_kernel,
            "rbf": KernelFunctions.rbf_kernel,
            "polynomial": KernelFunctions.polynomial_kernel,
        }
        chosen_kernel: Any | KernelFunction = kernel_functions[kernel_type]

        for i in range(samples_size):
            vector[i] = chosen_kernel(new_sample, X_train[i], **kernel_params)

        return vector

    @staticmethod
    def validate_kernel_params(kernel_type: str, params: dict) -> tuple[bool, str]:
        possible_kernels = ["linear", "rbf", "polynomial"]

        match kernel_type:
            case "linear":
                pass

            case "rbf":
                if "gamma" not in params:
                    return False, "Kernel rbf wymaga parametru 'gamma' (int, float)"
                gamma = params["gamma"]
                if not isinstance(gamma, (int, float)):
                    return False, "Parametr 'gamma' nie jest liczbą"
                if gamma <= 0:
                    return False, "Parametr 'gamma' musi być większy od zera"

            case "polynomial":
                if "degree" not in params:
                    return False, "Kernel polynomial wymaga parametru 'degree' (int)"
                if "coef0" not in params:
                    return (
                        False,
                        "Kernel polynomial wymaga parametru 'coef0' (int, float)",
                    )
                degree = params["degree"]
                if not isinstance(degree, int):
                    return False, "Parametr 'degree' nie jest liczbą całkowitą"
                if degree < 1:
                    return False, "Parametr 'degree' musi być większy lub równy 1"

                coef0 = params["coef0"]
                if not isinstance(coef0, (int, float)):
                    return False, "Parametr 'coef0' nie jest liczbą"

            case _:
                return (
                    False,
                    f"Nieznany typ kernela: {kernel_type}. Dostępne: {possible_kernels}",
                )

        return True, "Poprawne parametry"


KERNEL_FUNCTIONS: dict[str, KernelFunction] = {
    "linear": KernelFunctions.linear_kernel,
    "rbf": KernelFunctions.rbf_kernel,
    "polynomial": KernelFunctions.polynomial_kernel,
}
