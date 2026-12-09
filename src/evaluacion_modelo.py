"""Módulo encargado de la evaluación de modelos, ajuste de umbral y generación de gráficas."""

from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.configuracion import CV_FOLDS, F_BETA, OUTPUTS_DIR, RANDOM_STATE


def calcular_metricas(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    beta: float = F_BETA,
) -> Dict[str, float]:
    """Calcula el conjunto de métricas de clasificación binaria.

    Args:
        y_true: Etiquetas reales.
        y_pred: Predicciones binarias (0 o 1).
        y_proba: Probabilidades predichas para la clase positiva (1).
        beta: Factor beta para F-beta score (0.5 prioriza Precision).

    Returns:
        Diccionario con las métricas redondeadas a 4 decimales.
    """
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        f"F{beta}": round(float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_true, y_proba)), 4),
    }


def optimizar_umbral_oof(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
    beta: float = F_BETA,
    ruta_grafica: Path = OUTPUTS_DIR / "umbral_f05.png",
) -> Tuple[float, float]:
    """Encuentra el umbral de decisión óptimo mediante probabilidades out-of-fold.

    Args:
        pipeline: Pipeline del modelo ganador.
        X_train: Variables de entrenamiento.
        y_train: Etiquetas de entrenamiento.
        cv_folds: Número de folds para validación cruzada.
        beta: Factor beta de la métrica F-beta a maximizar.
        ruta_grafica: Ruta donde guardar la gráfica de evolución del umbral.

    Returns:
        Tupla (umbral_optimo, mejor_fbeta_oof).
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    y_oof_proba = cross_val_predict(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    umbrales = np.linspace(0.10, 0.90, 161)
    lista_prec, lista_rec, lista_fbeta = [], [], []

    for u in umbrales:
        y_pred_u = (y_oof_proba >= u).astype(int)
        lista_prec.append(precision_score(y_train, y_pred_u, zero_division=0))
        lista_rec.append(recall_score(y_train, y_pred_u, zero_division=0))
        lista_fbeta.append(fbeta_score(y_train, y_pred_u, beta=beta, zero_division=0))

    idx_best = int(np.argmax(lista_fbeta))
    umbral_optimo = round(float(umbrales[idx_best]), 3)
    mejor_fbeta = round(float(lista_fbeta[idx_best]), 4)

    # Guardamos gráfica del barrido de umbral
    ruta_grafica.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(umbrales, lista_prec, label="Precision", linestyle="--")
    ax.plot(umbrales, lista_rec, label="Recall", linestyle=":")
    ax.plot(umbrales, lista_fbeta, label=f"F{beta}", linewidth=2.2)
    ax.axvline(
        umbral_optimo,
        color="red",
        linestyle="-.",
        label=f"Umbral óptimo = {umbral_optimo:.3f}",
    )
    ax.set_title(f"Optimización de umbral OOF (Mejor F{beta} = {mejor_fbeta:.4f})")
    ax.set_xlabel("Umbral de decisión")
    ax.set_ylabel("Puntuación")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(ruta_grafica, dpi=150)
    plt.close(fig)

    return umbral_optimo, mejor_fbeta


def evaluar_en_test(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    umbral: float = 0.5,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Evalúa el modelo final sobre el conjunto de test usando el umbral elegido.

    Returns:
        Tupla (diccionario_metricas, y_test_pred, y_test_proba).
    """
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= umbral).astype(int)
    metricas = calcular_metricas(y_test, y_pred, y_proba)
    return metricas, y_pred, y_proba


def guardar_matriz_confusion(
    y_test: pd.Series,
    y_pred: np.ndarray,
    nombre_modelo: str,
    umbral: float,
    ruta_salida: Path = OUTPUTS_DIR / "confusion_matrix.png",
) -> None:
    """Genera y guarda la matriz de confusión con etiquetas legibles."""
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Cancela (0)", "Cancela (1)"],
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Matriz de Confusión - {nombre_modelo} (umbral = {umbral:.3f})")
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)


def guardar_curva_roc_comparativa(
    modelos_entrenados: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    ruta_salida: Path = OUTPUTS_DIR / "roc_curve_comparativa.png",
) -> None:
    """Genera y guarda la curva ROC comparativa de todos los modelos en test."""
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    for nombre, pipe in modelos_entrenados.items():
        y_proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{nombre} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Azar (AUC = 0.5000)")
    ax.set_title("Curva ROC Comparativa en Test")
    ax.set_xlabel("Tasa de Falsos Positivos (FPR)")
    ax.set_ylabel("Tasa de Verdaderos Positivos (TPR)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)


def guardar_importancia_variables(
    pipeline: Pipeline,
    nombre_modelo: str,
    top_n: int = 15,
    ruta_salida: Path = OUTPUTS_DIR / "feature_importance.png",
) -> None:
    """Guarda el gráfico de importancia de las top_n variables si el modelo lo soporta."""
    modelo = pipeline.named_steps["model"]
    if not hasattr(modelo, "feature_importances_"):
        print(f"Aviso: {nombre_modelo} no expone feature_importances_. Se omite gráfica.")
        return

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    nombres_vars = pipeline.named_steps["prep"].get_feature_names_out()
    importancias = modelo.feature_importances_

    df_imp = (
        pd.DataFrame({"variable": nombres_vars, "importancia": importancias})
        .sort_values("importancia", ascending=False)
        .head(top_n)
        .sort_values("importancia", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(df_imp["variable"], df_imp["importancia"], color="#2b6cb0")
    ax.set_title(f"Top {top_n} Variables Más Importantes - {nombre_modelo}")
    ax.set_xlabel("Importancia")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)
