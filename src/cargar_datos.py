"""Módulo encargado de la carga, limpieza, división y preprocesado de los datos."""

from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.configuracion import (
    CLEAN_DATA_PATH,
    LEAKAGE_COLS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
    TEST_SIZE,
)


def limpiar_datos(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Aplica la limpieza completa sobre el dataset original en bruto.

    Pasos aplicados:
        1. Eliminación de duplicados exactos.
        2. Eliminación de columnas con data leakage directo.
        3. Imputación de nulos y formateo de IDs (children, country, agent).
        4. Filtrado de errores de registro, outliers extremos y valores Undefined.
        5. Creación de variables derivadas (has_company, room_changed).
        6. Eliminación de columnas redundantes o no generalizables.
        7. Eliminación de reservas de 0 noches.

    Args:
        df_raw: DataFrame original cargado desde hotel_raw_data.csv.

    Returns:
        DataFrame limpio listo para la fase de modelado.
    """
    df = df_raw.copy()

    # 1. Eliminación de duplicados exactos
    df = df.drop_duplicates()

    # 2. Eliminación de data leakage directo
    df = df.drop(
        columns=["reservation_status", "reservation_status_date"],
        errors="ignore",
    )

    # 3. Imputación de valores nulos y tipado de IDs
    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("UNKNOWN")
    df["agent"] = df["agent"].apply(
        lambda x: "NO_AGENT" if pd.isna(x) else str(int(x))
    )

    # 4. Eliminación de errores de registro y ruido
    filtro_valido = (
        ((df["adults"] + df["children"] + df["babies"]) > 0)
        & (df["adr"] >= 0)
        & (df["adr"] <= 1000)
        & (df["children"] <= 5)
        & (df["babies"] <= 5)
        & (df["market_segment"] != "Undefined")
        & (df["distribution_channel"] != "Undefined")
    )
    df = df[filtro_valido].copy()

    # 5. Modificación de variables (fila a fila)
    df["has_company"] = df["company"].notna().astype(int)
    df["room_changed"] = (
        df["reserved_room_type"] != df["assigned_room_type"]
    ).astype(int)

    # 6. Eliminación de columnas sustituidas, redundantes o no generalizables
    cols_eliminar = [
        "company",
        "arrival_date_year",
        "distribution_channel",
        "assigned_room_type",
    ]
    df = df.drop(columns=cols_eliminar, errors="ignore")

    # 7. Eliminar reservas de 0 noches (sin pernoctación)
    df = df[
        (df["stays_in_weekend_nights"] + df["stays_in_week_nights"]) > 0
    ].copy()

    return df.reset_index(drop=True)


def cargar_dataset(
    ruta_raw: Path = RAW_DATA_PATH,
    ruta_clean: Path = CLEAN_DATA_PATH,
    guardar_limpio: bool = True,
) -> pd.DataFrame:
    """Carga el dataset en bruto, ejecuta la limpieza y guarda el CSV procesado.

    Args:
        ruta_raw: Ruta al archivo CSV original en bruto.
        ruta_clean: Ruta donde guardar el CSV limpio.
        guardar_limpio: Si es True, exporta el DataFrame limpio a disco.

    Returns:
        DataFrame limpio listo para preparar train/test.

    Raises:
        FileNotFoundError: Si no existe el archivo original en ruta_raw.
    """
    ruta_raw = Path(ruta_raw)
    if not ruta_raw.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset original en: {ruta_raw}"
        )

    df_raw = pd.read_csv(ruta_raw)
    df_clean = limpiar_datos(df_raw)

    if guardar_limpio:
        ruta_clean = Path(ruta_clean)
        ruta_clean.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(ruta_clean, index=False)

    return df_clean


def preparar_datos(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    leakage_cols: Optional[List[str]] = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Separa variables y objetivo, elimina columnas con data leakage y divide en train/test.

    Args:
        df: DataFrame completo con los datos limpios.
        target_col: Nombre de la columna objetivo.
        leakage_cols: Columnas a eliminar por fuga de información temporal.
        test_size: Proporción del conjunto de test.
        random_state: Semilla para reproducibilidad.

    Returns:
        Tupla (X_train, X_test, y_train, y_test) ya limpia y estratificada.
    """
    if leakage_cols is None:
        leakage_cols = LEAKAGE_COLS

    X = df.drop(columns=[target_col], errors="raise")
    y = df[target_col]

    # Eliminamos directamente las columnas detectadas en el estudio de ablación
    X = X.drop(columns=leakage_cols, errors="ignore")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def crear_preprocesador(columnas: Iterable[str]) -> ColumnTransformer:
    """Construye el ColumnTransformer adaptándose dinámicamente a las columnas presentes.

    Args:
        columnas: Nombres de las columnas de entrada (por ejemplo, X_train.columns).

    Returns:
        ColumnTransformer configurado con escalado para numéricas y OneHotEncoder
        para categóricas (agrupando categorías poco frecuentes en country y agent).
    """
    columnas = list(columnas)

    # Listas base de columnas por tipo
    base_binarias = ["is_repeated_guest", "has_company", "room_changed"]
    base_cat_baja = [
        "hotel",
        "arrival_date_month",
        "meal",
        "market_segment",
        "reserved_room_type",
        "deposit_type",
        "customer_type",
    ]
    base_country = ["country"]
    base_agent = ["agent"]

    # Filtramos para quedarnos solo con las que existan en el DataFrame recibido
    cols_binarias = [c for c in base_binarias if c in columnas]
    cols_cat_baja = [c for c in base_cat_baja if c in columnas]
    cols_country = [c for c in base_country if c in columnas]
    cols_agent = [c for c in base_agent if c in columnas]

    # El resto son las numéricas
    usadas = set(cols_binarias + cols_cat_baja + cols_country + cols_agent)
    cols_numericas = [c for c in columnas if c not in usadas]

    # Añadimos cada transformador solo si tiene al menos una columna presente
    transformers = []
    if cols_numericas:
        transformers.append(("num", StandardScaler(), cols_numericas))
    if cols_binarias:
        transformers.append(("bin", "passthrough", cols_binarias))
    if cols_cat_baja:
        transformers.append((
            "cat_baja",
            OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
            cols_cat_baja,
        ))
    if cols_country:
        transformers.append((
            "country",
            OneHotEncoder(max_categories=11, handle_unknown="infrequent_if_exist", sparse_output=False),
            cols_country,
        ))
    if cols_agent:
        transformers.append((
            "agent",
            OneHotEncoder(max_categories=7, handle_unknown="infrequent_if_exist", sparse_output=False),
            cols_agent,
        ))

    return ColumnTransformer(transformers=transformers)


if __name__ == "__main__":
    # Prueba rápida ejecutando desde la raíz: python -m src.cargar_datos
    datos = cargar_dataset()
    X_tr, X_te, y_tr, y_te = preparar_datos(datos)
    prep = crear_preprocesador(X_tr.columns)
    print(f"Dataset limpio generado desde raw: {datos.shape}")
    print(f"Nulos restantes: {datos.isnull().sum().sum()}")
    print(f"X_train_clean: {X_tr.shape} | X_test_clean: {X_te.shape}")
    print(f"Transformadores activos: {[nombre for nombre, _, _ in prep.transformers]}")