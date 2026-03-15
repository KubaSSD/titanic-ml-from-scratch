import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from models.logistic_regression.log_regression_model import LogisticRegression


def plot_svm_tuning(
    results_data,
    param_values,
    title="Wpływ parametru na dokładność",
    xlabel="Wartość parametru C",
):
    """
    Generates an error plot for hyperparameter tuning results
    """

    df = pd.DataFrame(results_data)

    means = df.mean()
    stds = df.std()

    plt.figure(figsize=(10, 6))

    plt.errorbar(
        param_values,
        means,
        yerr=stds,
        fmt="-o",
        capsize=5,
        label="Mean Accuracy ± Std",
        color="#1f77b4",
        linewidth=2,
    )

    plt.xscale("log")

    plt.title(title, fontsize=14, pad=15)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Cross-Validated Accuracy", fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.6)
    plt.legend(loc="lower right")

    plt.tight_layout()
    plt.show()


def plot_all_kernels_iteration_impact(
    results_dict, iter_values, title="Comparison of SVM kernel convergence"
):
    """
    Rysuje wpływ liczby iteracji na dokładność dla wielu kerneli jednocześnie.
    """

    plt.figure(figsize=(12, 7))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for (kernel_name, data), color in zip(results_dict.items(), colors):
        df = pd.DataFrame(data)
        means = df.mean()
        stds = df.std()

        plt.plot(
            iter_values,
            means,
            "-o",
            label=f"Kernel: {kernel_name}",
            color=color,
            linewidth=2,
        )

        plt.fill_between(
            iter_values, means - stds, means + stds, alpha=0.1, color=color
        )

    if max(iter_values) / min(iter_values) >= 10:
        plt.xscale("log")

    plt.title(title, fontsize=15, fontweight="bold", pad=20)
    plt.xlabel("Maximum number of iterations (max_iter)", fontsize=12)
    plt.ylabel("Cross-validated accuracy", fontsize=12)

    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(title="Kernel type", loc="best")

    plt.tight_layout()
    plt.show()


def plot_svm_analysis(
    results,
    x_values,
    title="SVM parameter analysis",
    xlabel="param value",
    log_scale=True,
    color="#2ca02c",
):
    """
    Universal function for plotting tuning results for any kernel (Linear, RBF, Poly).
    """

    df = pd.DataFrame(results)

    means = df.mean()
    stds = df.std()

    plt.figure(figsize=(10, 6))

    plt.plot(x_values, means, "-o", color=color, linewidth=2, label="Mean Accuracy")
    plt.fill_between(
        x_values,
        means - stds,
        means + stds,
        alpha=0.15,
        color=color,
        label=r"$\pm$ Std Dev",
    )

    if log_scale:
        plt.xscale("log")

    plt.title(title, fontsize=14, fontweight="bold", pad=15)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Cross-Validated Accuracy", fontsize=12)

    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(loc="best", frameon=True)

    best_idx = means.argmax()
    plt.annotate(
        f"Best: {means.iloc[best_idx]:.4f}",
        xy=(x_values[best_idx], means.iloc[best_idx]),
        xytext=(10, 10),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="black"),
    )

    plt.tight_layout()
    plt.show()


def plot_logit_linearity(X, y, feature, ax, bins=None):
    eps = 1e-6

    if pd.api.types.is_numeric_dtype(X[feature]):
        if bins is not None:
            binned = pd.qcut(X[feature], q=bins, duplicates="drop")
            grouped = y.groupby(binned, observed=False).mean()
            x_vals = X[feature].groupby(binned, observed=False).mean()

        else:
            grouped = y.groupby(X[feature], observed=False).mean()

            x_vals = X[feature]
    else:
        grouped = y.groupby(X[feature], observed=False).mean()
        x_vals = np.arange(len(grouped))

    logit = np.log((grouped + eps) / (1 - grouped + eps))

    ax.scatter(x_vals, logit)
    ax.plot(x_vals, logit, color="orange", lw=2)
    ax.set_xlabel(feature)
    ax.set_ylabel("logit(p)")
    ax.set_title(f"Linearity of {feature} vs logit")

    if not pd.api.types.is_numeric_dtype(X[feature]):
        ax.set_xticks(x_vals)
        ax.set_xticklabels(grouped.index)


def plot_cost_history(model):
    plt.figure(figsize=(8, 5))
    plt.plot(model.cost_history)
    plt.title("Cost Function Convergence")
    plt.xlabel("Iterations")
    plt.ylabel("Cost")
    plt.grid(True)
    plt.show()


def plot_accuracy_history(model, title="Accuracy vs iterations"):
    """
    Plot training and validation accuracy over iterations.

    Parameters
    ----------
    model : object
        Fitted model with attributes:
        - eval_iters
        - train_acc_history
        - val_acc_history
    """
    if not hasattr(model, "eval_iters"):
        raise AttributeError("Model does not contain training history.")

    plt.figure()
    plt.plot(
        model.eval_iters,
        model.train_acc_history,
        label="Train",
        marker="o",
    )
    plt.plot(
        model.eval_iters,
        model.val_acc_history,
        label="Validation",
        marker="o",
    )

    plt.xlabel("Iteration (epoch)")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(
    y_true, y_pred, class_names=None, cmap="YlGnBu", title="Confusion matrix"
):
    """
    Rysuje macierz konfuzji.

    Argumenty:
    - y_true: rzeczywiste wartości targetu
    - y_pred: przewidywane wartości targetu
    - class_names: lista nazw klas (kolejność odpowiada wartościom targetu)
    - cmap: kolorystyka heatmapy
    - title: tytuł wykresu
    """
    cm = confusion_matrix(y_true, y_pred)

    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    sns.heatmap(
        cm,
        annot=True,
        fmt="g",
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
    )

    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_classification_report(
    y_true, y_pred, class_names=None, title="Precision, Recall and F1-score by class"
):
    """
    Rysuje wykres słupkowy dla Precision, Recall i F1-score dla każdej klasy.

    Argumenty:
    - y_true: rzeczywiste wartości targetu
    - y_pred: przewidywane wartości targetu
    - class_names: lista nazw klas (kolejność odpowiada wartościom targetu)
    - title: tytuł wykresu
    """
    if class_names is None:
        class_names = [str(i) for i in sorted(set(y_true))]

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )

    df_report = pd.DataFrame(report)

    # wybieramy tylko wiersze z metrykami i transponujemy
    df_classes = df_report[class_names]
    metrics = df_classes.loc[["precision", "recall", "f1-score"]].T

    ax = metrics.plot(kind="bar", figsize=(8, 4))

    plt.title(title)
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend(title="Metric")

    # podpisy nad słupkami
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3)

    plt.tight_layout()
    plt.show()


def plot_roc_curve(model, proc_X_valid, proc_y_valid):
    """
    Rysuje krzywą ROC dla modelu klasyfikacyjnego wraz z oznaczeniem progu 0.5
    i najlepszego progu według Youden's J statistic.

    Argumenty:
    - model: wytrenowany model (powinien mieć predict_proba)
    - proc_X_valid: dane walidacyjne (DataFrame lub ndarray)
    - proc_y_valid: prawdziwe etykiety
    """

    # get predicted probabilities for class 1
    y_pred_proba = model.predict_proba(proc_X_valid)[:, 1]

    # evaluate ROC
    fpr, tpr, thresholds = roc_curve(proc_y_valid, y_pred_proba)
    auc_score = roc_auc_score(proc_y_valid, y_pred_proba)

    # best threshold using Youden's J
    j_scores = tpr - fpr
    idx_best = np.argmax(j_scores)
    best_threshold = thresholds[idx_best]
    fpr_best = fpr[idx_best]
    tpr_best = tpr[idx_best]

    # threshold 0.5
    idx_05 = (np.abs(thresholds - 0.5)).argmin()
    fpr_05 = fpr[idx_05]
    tpr_05 = tpr[idx_05]

    # plot
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC, AUC={auc_score:.3f}")

    # mark threshold 0.5
    plt.scatter(
        fpr_05,
        tpr_05,
        color="red",
        label=f"threshold=0.5 (FPR={fpr_05:.2f}, TPR={tpr_05:.2f})",
    )
    plt.axhline(y=tpr_05, color="red", linestyle="--", alpha=0.5)
    plt.axvline(x=fpr_05, color="red", linestyle="--", alpha=0.5)

    # mark best threshold
    plt.scatter(
        fpr_best,
        tpr_best,
        color="green",
        label=f"best threshold={best_threshold:.2f} (FPR={fpr_best:.2f}, TPR={tpr_best:.2f})",
    )
    plt.axhline(y=tpr_best, color="green", linestyle="--", alpha=0.5)
    plt.axvline(x=fpr_best, color="green", linestyle="--", alpha=0.5)

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve with threshold=0.5 and best threshold")
    plt.legend(loc=4)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_logistic_model(model, X, y, title_prefix=""):
    """
    Wizualizacja modelu regresji logistycznej za pomocą projekcji PCA 2D
    oraz krzywej ROC.

    Parametry:
    - model: wytrenowany model (predict_proba)
    - X: DataFrame lub ndarray z cechami
    - y: prawdziwe etykiety
    - title_prefix: prefix do tytułów wykresów
    """

    # --- PCA 2D ---
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    h = 0.02
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid = np.c_[xx.ravel(), yy.ravel()]

    # Rzutujemy grid z PCA do pełnej przestrzeni cech
    grid_orig = pca.inverse_transform(grid)
    probs = model.predict_proba(grid_orig)[:, 1].reshape(xx.shape)

    plt.figure(figsize=(7, 5))
    plt.contourf(
        xx, yy, probs, levels=[0, 0.5, 1], colors=["#AAAAFF", "#FFAAAA"], alpha=0.3
    )
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="coolwarm", edgecolors="k")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"{title_prefix} Decision boundary (PCA)")
    plt.grid(True)
    plt.show()


def plot_decision_boundary_and_roc(
    X, y, model=None, model_params=None, h=0.03, figsize=(16, 7)
):
    """
    Funkcja rysuje granicę decyzyjną dla modelu LogisticRegression (2 cechy)
    oraz ROC curve z AUC.

    Parametry:
    - X: ndarray z 2 cechami
    - y: etykiety
    - model: gotowy wytrenowany model (jeśli None, zostanie stworzony nowy)
    - model_params: słownik parametrów dla LogisticRegression
    - h: krok siatki dla granicy decyzyjnej
    - figsize: rozmiar wykresu
    """
    X = np.asarray(X)
    y = np.asarray(y)

    if model is None:
        model_params = model_params or {}
        model = LogisticRegression(**model_params)
        model.fit(X, y)

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    axes = axes.ravel()

    # --- Decision boundary ---
    ax = axes[0]
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = model.predict_proba(grid)[:, 1].reshape(xx.shape)

    ax.contourf(
        xx, yy, probs, levels=[0, 0.5, 1], colors=["#AAAAFF", "#FFAAAA"], alpha=0.3
    )
    ax.contour(xx, yy, probs, levels=[0.5], colors="k", linestyles="-")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=45)
    ax.set_title("Decision Boundary")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

    # --- ROC curve ---
    fpr, tpr, _ = roc_curve(y, model.predict_proba(X)[:, 1])
    # auc_score = auc(fpr, tpr)

    ax_roc = axes[1]
    # ax_roc.plot(fpr, tpr, lw=2=f"AUC={auc_score:.2f}")
    ax_roc.plot(fpr, tpr)
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(True)

    plt.tight_layout()
    plt.show()
