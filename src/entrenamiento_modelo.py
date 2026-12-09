"""Módulo encargado de la definición, entrenamiento, comparación y tuning de modelos."""

import os
import time
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Reduce mensajes informativos de TensorFlow en consola
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models

from src.cargar_datos import crear_preprocesador
from src.configuracion import (
    BEST_XGB_PARAMS,
    CV_FOLDS,
    F_BETA,
    RANDOM_STATE,
)

warnings.filterwarnings("ignore", message="X does not have valid feature names")


class KerasMLPClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper de una Red Neuronal Multicapa (Keras) compatible con scikit-learn."""

    def __init__(
        self,
        epochs: int = 30,
        batch_size: int = 256,
        patience: int = 5,
        random_state: int = RANDOM_STATE,
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state

    def _construir_red(self, n_features: int) -> models.Sequential:
        """Construye y compila la arquitectura secuencial del MLP."""
        model = models.Sequential([
            layers.Input(shape=(n_features,)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(1, activation="sigmoid"),
        ])
        model.compile(optimizer="adam", loss="binary_crossentropy")
        return model

    def fit(self, X, y):
        """Entrena la red neuronal con parada temprana (EarlyStopping)."""
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.random_state)

        X_arr = np.asarray(X, dtype="float32")
        y_arr = np.asarray(y, dtype="float32")
        self.classes_ = np.array([0, 1])

        self.model_ = self._construir_red(X_arr.shape[1])
        early_stop = callbacks.EarlyStopping(
            monitor="val_loss",
            patience=self.patience,
            restore_best_weights=True,
        )

        self.model_.fit(
            X_arr,
            y_arr,
            validation_split=0.15,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[early_stop],
            verbose=0,
        )
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Devuelve probabilidades [P(y=0), P(y=1)]."""
        X_arr = np.asarray(X, dtype="float32")
        proba_1 = self.model_.predict(X_arr, verbose=0).ravel()
        return np.column_stack([1.0 - proba_1, proba_1])

    def predict(self, X) -> np.ndarray:
        """Predice la clase binaria usando umbral 0.5."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def obtener_modelos(incluir_dummy: bool = True) -> Dict[str, BaseEstimator]:
    """Devuelve el diccionario de modelos candidatos exigidos por el sistema.

    Args:
        incluir_dummy: Si es True, añade un DummyClassifier como línea base.

    Returns:
        Diccionario {nombre_modelo: estimador}.
    """
    modelos: Dict[str, BaseEstimator] = {}

    if incluir_dummy:
        modelos["Dummy (Most Frequent)"] = DummyClassifier(strategy="most_frequent")

    modelos.update({
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Logistic Regression (Balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(**BEST_XGB_PARAMS),
        "LightGBM": LGBMClassifier(
            random_state=RANDOM_STATE, verbose=-1, n_jobs=-1
        ),
        "MLP (Keras)": KerasMLPClassifier(
            epochs=30, batch_size=256, patience=5, random_state=RANDOM_STATE
        ),
    })

    return modelos


def entrenar_y_comparar_modelos(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    modelos: Optional[Dict[str, BaseEstimator]] = None,
    cv_folds: int = CV_FOLDS,
    metrica_seleccion: str = "ROC-AUC (Val)",
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], str, Pipeline]:
    """Evalúa los modelos mediante validación cruzada y selecciona el mejor automáticamente.

    Args:
        X_train: Variables de entrenamiento limpias.
        y_train: Variable objetivo de entrenamiento.
        modelos: Diccionario de modelos a evaluar. Si es None, usa obtener_modelos().
        cv_folds: Número de folds para StratifiedKFold.
        metrica_seleccion: Columna usada para ordenar y elegir el ganador.

    Returns:
        Tupla (df_resultados, modelos_entrenados, nombre_mejor, mejor_pipeline).
    """
    if modelos is None:
        modelos = obtener_modelos()

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    resultados = []
    modelos_entrenados: Dict[str, Pipeline] = {}

    for nombre, modelo in modelos.items():
        inicio = time.perf_counter()
        print(f"Entrenando y validando: {nombre}...")

        val_prec, val_rec, val_f1, val_f05, val_auc, train_auc = [], [], [], [], [], []

        for train_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            pipe = Pipeline([
                ("prep", crear_preprocesador(X_train.columns)),
                ("model", clone(modelo)),
            ])
            pipe.fit(X_tr, y_tr)

            # Métricas en validación
            y_val_pred = pipe.predict(X_val)
            y_val_proba = pipe.predict_proba(X_val)[:, 1]
            val_prec.append(precision_score(y_val, y_val_pred, zero_division=0))
            val_rec.append(recall_score(y_val, y_val_pred, zero_division=0))
            val_f1.append(f1_score(y_val, y_val_pred, zero_division=0))
            val_f05.append(fbeta_score(y_val, y_val_pred, beta=F_BETA, zero_division=0))
            val_auc.append(roc_auc_score(y_val, y_val_proba))

            # ROC-AUC en train para vigilar sobreajuste
            y_tr_proba = pipe.predict_proba(X_tr)[:, 1]
            train_auc.append(roc_auc_score(y_tr, y_tr_proba))

        # Entrenamos el pipeline final con el 100% de X_train
        pipe_final = Pipeline([
            ("prep", crear_preprocesador(X_train.columns)),
            ("model", clone(modelo)),
        ])
        pipe_final.fit(X_train, y_train)
        modelos_entrenados[nombre] = pipe_final

        tiempo = round(time.perf_counter() - inicio, 1)
        resultados.append({
            "Modelo": nombre,
            "ROC-AUC (Val)": round(float(np.mean(val_auc)), 4),
            "ROC-AUC (Std)": round(float(np.std(val_auc)), 4),
            "ROC-AUC (Train)": round(float(np.mean(train_auc)), 4),
            "F0.5 (Val)": round(float(np.mean(val_f05)), 4),
            "F1 (Val)": round(float(np.mean(val_f1)), 4),
            "Precision (Val)": round(float(np.mean(val_prec)), 4),
            "Recall (Val)": round(float(np.mean(val_rec)), 4),
            "Tiempo (s)": tiempo,
        })

    df_resultados = (
        pd.DataFrame(resultados)
        .sort_values(metrica_seleccion, ascending=False)
        .reset_index(drop=True)
    )

    nombre_mejor = str(df_resultados.iloc[0]["Modelo"])
    mejor_pipeline = modelos_entrenados[nombre_mejor]

    return df_resultados, modelos_entrenados, nombre_mejor, mejor_pipeline


def optimizar_hiperparametros(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    nombre_modelo: str = "XGBoost",
    n_iter: int = 20,
    cv_folds: int = CV_FOLDS,
) -> Tuple[Pipeline, Dict]:
    """Ejecuta RandomizedSearchCV para optimizar los hiperparámetros del modelo elegido.

    Args:
        X_train: Variables de entrenamiento limpias.
        y_train: Variable objetivo de entrenamiento.
        nombre_modelo: Modelo a optimizar ('XGBoost', 'LightGBM' o 'Random Forest').
        n_iter: Número de combinaciones aleatorias a probar.
        cv_folds: Número de folds de validación cruzada.

    Returns:
        Tupla (mejor_pipeline_entrenado, mejores_hiperparametros).
    """
    configs_tuning = {
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [200, 300, 500],
                "model__learning_rate": [0.03, 0.05, 0.1, 0.15],
                "model__max_depth": [4, 6, 8, 10],
                "model__min_child_weight": [1, 3, 5, 10],
                "model__subsample": [0.7, 0.8, 0.9, 1.0],
            },
        ),
        "LightGBM": (
            LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=1),
            {
                "model__n_estimators": [200, 300, 500],
                "model__learning_rate": [0.03, 0.05, 0.1, 0.15],
                "model__num_leaves": [31, 50, 70, 100],
                "model__max_depth": [-1, 6, 10, 15],
                "model__min_child_samples": [20, 40, 60, 100],
                "model__subsample": [0.7, 0.8, 0.9, 1.0],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [200, 300, 400],
                "model__max_depth": [12, 18, 25, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4, 8],
                "model__max_features": ["sqrt", "log2", 0.5],
            },
        ),
    }

    if nombre_modelo not in configs_tuning:
        raise ValueError(
            f"Modelo '{nombre_modelo}' no soportado para tuning. "
            f"Opciones: {list(configs_tuning.keys())}"
        )

    modelo_base, param_dist = configs_tuning[nombre_modelo]
    pipe = Pipeline([
        ("prep", crear_preprocesador(X_train.columns)),
        ("model", modelo_base),
    ])

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)

    mejores_params = {
        k.replace("model__", ""): v for k, v in search.best_params_.items()
    }
    return search.best_estimator_, mejores_params