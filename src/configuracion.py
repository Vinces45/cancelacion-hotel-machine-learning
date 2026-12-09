"""Configuración centralizada del proyecto de predicción de cancelaciones hoteleras."""

from pathlib import Path

# Rutas base del proyecto (funciona en cualquier ordenador)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "hotel_raw_data.csv"
CLEAN_DATA_PATH = DATA_DIR / "hotel_bookings_clean.csv"

MODELS_DIR = BASE_DIR / "modelo"
BEST_MODEL_PATH = MODELS_DIR / "modelo_cancelaciones_xgb.joblib"

OUTPUTS_DIR = BASE_DIR / "outputs"

# Parámetros generales de modelado
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TARGET_COL = "is_canceled"  # Verifica que tu columna objetivo se llame así

# Métrica principal de negocio (F0.5 -> Precision pesa el doble que Recall)
F_BETA = 0.5

# Columnas eliminadas tras el estudio de ablación por data leakage temporal
LEAKAGE_COLS = ["room_changed", "booking_changes"]

# Mejores hiperparámetros de XGBoost encontrados en RandomizedSearchCV
BEST_XGB_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 10,
    "min_child_weight": 1,
    "subsample": 0.7,
    "random_state": RANDOM_STATE,
    "eval_metric": "logloss",
    "n_jobs": -1,
}