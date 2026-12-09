"""Script principal que orquesta el flujo completo de Machine Learning (AutoML)."""

import argparse
import time

from src.cargar_datos import cargar_dataset, preparar_datos
from src.configuracion import BEST_MODEL_PATH, CV_FOLDS, OUTPUTS_DIR
from src.entrenamiento_modelo import (
    entrenar_y_comparar_modelos,
    obtener_modelos,
    optimizar_hiperparametros,
)
from src.evaluacion_modelo import (
    evaluar_en_test,
    guardar_curva_roc_comparativa,
    guardar_importancia_variables,
    guardar_matriz_confusion,
    optimizar_umbral_oof,
)
from src.prediccion import guardar_modelo, predecir_reservas


def ejecutar_pipeline(activar_tuning: bool = False, cv_folds: int = CV_FOLDS) -> None:
    """Ejecuta el flujo end-to-end: datos -> entrenamiento -> evaluación -> guardado -> inferencia.

    Args:
        activar_tuning: Si es True, lanza RandomizedSearchCV sobre el modelo ganador.
        cv_folds: Número de folds para validación cruzada.
    """
    inicio_total = time.perf_counter()

    # 1. Carga y preparación de datos
    print("=" * 70)
    print("1. CARGA Y PREPARACIÓN DE DATOS")
    print("=" * 70)
    df = cargar_dataset()
    X_train, X_test, y_train, y_test = preparar_datos(df)
    print(f"Dataset cargado: {df.shape}")
    print(f"Train limpio: {X_train.shape} | Test limpio: {X_test.shape}\n")

    # 2. Entrenamiento y comparación de modelos
    print("=" * 70)
    print(f"2. ENTRENAMIENTO Y COMPARACIÓN DE MODELOS ({cv_folds}-Fold CV)")
    print("=" * 70)
    modelos = obtener_modelos(incluir_dummy=True)
    df_resultados, modelos_entrenados, nombre_mejor, mejor_pipeline = (
        entrenar_y_comparar_modelos(X_train, y_train, modelos=modelos, cv_folds=cv_folds)
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ruta_tabla = OUTPUTS_DIR / "comparativa_modelos.csv"
    df_resultados.to_csv(ruta_tabla, index=False)

    print("\nTabla comparativa de modelos (validación cruzada):")
    print(df_resultados.to_string(index=False))
    print(f"\n>>> Modelo ganador seleccionado automáticamente: {nombre_mejor}\n")

    # 3. Optimización opcional de hiperparámetros (bonus técnico)
    if activar_tuning and nombre_mejor in {"XGBoost", "LightGBM", "Random Forest"}:
        print("=" * 70)
        print(f"3. OPTIMIZACIÓN DE HIPERPARÁMETROS ({nombre_mejor})")
        print("=" * 70)
        mejor_pipeline, mejores_params = optimizar_hiperparametros(
            X_train, y_train, nombre_modelo=nombre_mejor, cv_folds=cv_folds
        )
        modelos_entrenados[nombre_mejor] = mejor_pipeline
        print(f"Mejores hiperparámetros encontrados: {mejores_params}\n")

    # 4. Optimización del umbral out-of-fold maximizando F0.5
    print("=" * 70)
    print("4. OPTIMIZACIÓN DE UMBRAL (OOF - MÉTRICA F0.5)")
    print("=" * 70)
    umbral_optimo, mejor_f05_oof = optimizar_umbral_oof(
        mejor_pipeline, X_train, y_train, cv_folds=cv_folds
    )
    print(f"Umbral óptimo encontrado: {umbral_optimo:.3f} (F0.5 OOF = {mejor_f05_oof:.4f})\n")

    # 5. Evaluación final en test y generación de gráficas
    print("=" * 70)
    print("5. EVALUACIÓN FINAL EN TEST Y VISUALIZACIONES")
    print("=" * 70)
    metricas_test, y_pred_test, _ = evaluar_en_test(
        mejor_pipeline, X_test, y_test, umbral=umbral_optimo
    )
    for metrica, valor in metricas_test.items():
        print(f"  - {metrica:10s}: {valor:.4f}")

    guardar_matriz_confusion(y_test, y_pred_test, nombre_mejor, umbral_optimo)
    guardar_curva_roc_comparativa(modelos_entrenados, X_test, y_test)
    guardar_importancia_variables(mejor_pipeline, nombre_mejor)
    print(f"\nGráficas y tabla guardadas en: {OUTPUTS_DIR}\n")

    # 6. Guardado del modelo final y prueba de inferencia
    print("=" * 70)
    print("6. GUARDADO DEL MODELO Y PRUEBA DE INFERENCIA")
    print("=" * 70)
    ruta_guardado = guardar_modelo(
        pipeline=mejor_pipeline,
        umbral=umbral_optimo,
        nombre_modelo=nombre_mejor,
        metricas_test=metricas_test,
        ruta=BEST_MODEL_PATH,
    )
    print(f"Modelo guardado en: {ruta_guardado}")

    muestra = X_test.head(3)
    preds = predecir_reservas(muestra, ruta_modelo=ruta_guardado)
    print("\nEjemplo de inferencia sobre 3 reservas de test:")
    for i, (_, fila) in enumerate(preds.iterrows(), start=1):
        print(
            f"  Reserva {i}: prob = {fila['probabilidad_cancelacion']:.3f} -> "
            f"{fila['etiqueta']} (umbral {fila['umbral_aplicado']:.3f})"
        )

    duracion = time.perf_counter() - inicio_total
    print("\n" + "=" * 70)
    print(f"FLUJO COMPLETADO CORRECTAMENTE EN {duracion:.1f} SEGUNDOS")
    print("=" * 70)


def parse_args() -> argparse.Namespace:
    """Lee los argumentos opcionales de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Sistema automático de entrenamiento y evaluación de cancelaciones hoteleras."
    )
    parser.add_argument(
        "--tuning",
        action="store_true",
        help="Activa RandomizedSearchCV sobre el modelo ganador.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=CV_FOLDS,
        help=f"Número de folds para validación cruzada (por defecto: {CV_FOLDS}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ejecutar_pipeline(activar_tuning=args.tuning, cv_folds=args.cv_folds)