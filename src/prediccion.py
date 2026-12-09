"""Módulo encargado de guardar/cargar el modelo entrenado y realizar predicciones."""

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.configuracion import BEST_MODEL_PATH, LEAKAGE_COLS


def guardar_modelo(
    pipeline: Pipeline,
    umbral: float,
    nombre_modelo: str,
    metricas_test: Optional[Dict[str, float]] = None,
    ruta: Path = BEST_MODEL_PATH,
) -> Path:
    """Guarda en disco el pipeline entrenado junto con su umbral y metadatos.

    Args:
        pipeline: Pipeline ganador ya entrenado.
        umbral: Umbral de decisión óptimo calculado sobre OOF.
        nombre_modelo: Nombre del algoritmo seleccionado.
        metricas_test: Diccionario opcional con las métricas en test.
        ruta: Ruta destino del archivo .joblib.

    Returns:
        Ruta donde se ha guardado el artefacto.
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)

    artefacto = {
        "nombre_modelo": nombre_modelo,
        "pipeline": pipeline,
        "umbral": float(umbral),
        "metricas_test": metricas_test or {},
    }
    joblib.dump(artefacto, ruta)
    return ruta


def cargar_modelo(ruta: Path = BEST_MODEL_PATH) -> Dict[str, Any]:
    """Carga el artefacto del modelo desde disco.

    Soporta tanto el formato diccionario (pipeline + umbral) como un Pipeline suelto.

    Args:
        ruta: Ruta al archivo .joblib guardado.

    Returns:
        Diccionario normalizado con al menos las claves 'pipeline' y 'umbral'.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {ruta}. Ejecuta primero main.py para entrenarlo."
        )

    objeto = joblib.load(ruta)

    if isinstance(objeto, dict):
        pipeline = objeto.get("pipeline") or objeto.get("modelo")
        umbral = float(objeto.get("umbral", objeto.get("umbral_optimo", 0.5)))
        return {
            "nombre_modelo": objeto.get("nombre_modelo", "Modelo cargado"),
            "pipeline": pipeline,
            "umbral": umbral,
            "metricas_test": objeto.get("metricas_test", {}),
        }

    return {
        "nombre_modelo": type(objeto).__name__,
        "pipeline": objeto,
        "umbral": 0.5,
        "metricas_test": {},
    }


def predecir_reservas(
    df_nuevas: pd.DataFrame,
    ruta_modelo: Path = BEST_MODEL_PATH,
    umbral_personalizado: Optional[float] = None,
) -> pd.DataFrame:
    """Realiza predicciones de cancelación sobre nuevas reservas.

    Args:
        df_nuevas: DataFrame con las variables de entrada de las reservas.
        ruta_modelo: Ruta al archivo .joblib del modelo entrenado.
        umbral_personalizado: Si se indica, sobrescribe el umbral guardado.

    Returns:
        DataFrame con la probabilidad de cancelación, predicción binaria y etiqueta legible.
    """
    artefacto = cargar_modelo(ruta_modelo)
    pipeline = artefacto["pipeline"]
    umbral = umbral_personalizado if umbral_personalizado is not None else artefacto["umbral"]

    # Limpiamos columnas de leakage si vinieran presentes en los datos nuevos
    X_entrada = df_nuevas.drop(columns=LEAKAGE_COLS, errors="ignore")

    probabilidades = pipeline.predict_proba(X_entrada)[:, 1]
    predicciones = (probabilidades >= umbral).astype(int)

    resultado = pd.DataFrame({
        "probabilidad_cancelacion": probabilidades.round(4),
        "prediccion": predicciones,
        "etiqueta": ["CANCELA" if p == 1 else "NO CANCELA" for p in predicciones],
        "umbral_aplicado": umbral,
    }, index=df_nuevas.index)

    return resultado