# cancelacion-hotel-machine-learning

Proyecto final de **Machine Learning** centrado en predecir si una reserva de hotel acabará cancelándose o no, desde los datos en bruto hasta un pipeline automatizado listo para ejecutarse en un solo comando.

---

## Autor

* **José Ignacio Vinces Velastegui** — Desarrollo completo del proyecto 
* **Asignatura:** Machine Learning.
* **Versión Python:** Python 3.12.3

---

## ¿De qué va el problema y qué datos usamos?

En el sector hotelero, las cancelaciones de última hora y los *no-shows* generan habitaciones vacías e ingresos perdidos. La idea de este proyecto es anticiparse a ese riesgo desde el momento en que entra la reserva para que el hotel pueda reaccionar a tiempo (pedir confirmación, ajustar tarifas o gestionar mejor su disponibilidad).

El enfoque tiene un detalle importante de negocio: **no todos los errores duelen igual**.
* Si el modelo predice que alguien va a cancelar y al final **sí aparece** (Falso Positivo), el hotel puede sufrir *overbooking* y tener que reubicar al cliente.
* Si predice que viene y acaba cancelando (Falso Negativo), se pierde una oportunidad de reventa, pero el impacto es menor.

Por eso usamos dos métricas complementarias:
* **`ROC-AUC`** para comparar modelos de forma justa sin depender de un umbral fijo.
* **`F0.5`** como métrica principal de negocio, ya que le da el doble de peso a la **Precision** que al **Recall** para mantener controlados los falsos positivos.

### Los datos
Partimos de `data/hotel_raw_data.csv` con **119.390 reservas y 32 columnas** (dos hoteles en Portugal, *City Hotel* y *Resort Hotel*, entre 2015 y 2017). Antes de entrenar nada, hicimos una buena limpieza:
* Quitamos **31.994 duplicados exactos** para evitar que filas repetidas se colaran entre entrenamiento y test.
* Eliminamos registros erróneos (0 huéspedes, precios negativos o absurdos, y 591 reservas de 0 noches).
* Limpiamos cualquier fuga de datos (*data leakage*): tanto las columnas obvias a posteriori (`reservation_status` y `reservation_status_date`) como variables con fuga temporal detectadas en el estudio de ablación (`room_changed` y `booking_changes`).
* Resultado final: **86.629 reservas limpias** sin valores nulos y con una tasa de cancelación del **27,68%**, divididas en un 80% para entrenamiento (69.303) y un 20% virgen para test (17.326).

---

## Estructura del proyecto

```text
cancelacion-hotel-machine-learning/
├── data/               # Dataset original y versión limpia generada automáticamente
├── docs/               # Informe final en PDF
├── modelo/             # Pipeline ganador + umbral óptimo guardados (.joblib)
├── notebooks/          # Notebooks de exploración, limpieza y pruebas de modelos
├── outputs/            # Gráficas y tabla comparativa de modelos
├── src/                # Código modular (carga, entrenamiento, evaluación y predicción)
├── main.py             # Script principal que lanza todo el flujo end-to-end
└── requirements.txt    # Dependencias exactas del entorno

---
```
## Cómo ejecutar el proyecto

### 1. Clonar el repositorio
```bash
git clone https://github.com/Vinces45/cancelacion-hotel-machine-learning.git
cd cancelacion-hotel-machine-learning
```

### 2. Preparar el entorno e instalar dependencias
Puedes usar `uv` (como se hizo durante el desarrollo) o `pip`:

**Con `uv`:**
```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

**Con `pip`:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Lanzar el pipeline completo
```bash
python main.py
```
*(Si quieres ejecutar también la búsqueda aleatoria de hiperparámetros, añade `--tuning`: `python main.py --tuning`).*

Al ejecutarlo, el script limpia los datos desde cero, evalúa los 8 modelos con validación cruzada (5-Fold CV), elige automáticamente el ganador, calcula el umbral óptimo *Out-of-Fold*, guarda el modelo en `modelo/` y genera las gráficas y métricas en `outputs/`.

---

## Resultados

Se probaron **8 modelos distintos** en validación cruzada (5-Fold CV) sobre el conjunto de entrenamiento:

| Modelo | ROC-AUC (Val) | F0.5 (Val) | Precision (Val) | Recall (Val) | Tiempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.9057** | 0.7188 | 0.7376 | 0.6527 | 12.9 |
| LightGBM | 0.9007 | 0.7118 | 0.7348 | 0.6332 | 14.7 |
| Random Forest | 0.8998 | 0.7194 | 0.7432 | 0.6380 | 6.3 |
| MLP (Keras) | 0.8959 | 0.7058 | 0.7273 | 0.6323 | 78.2 |
| Logistic Regression (Balanced) | 0.8490 | 0.5803 | 0.5427 | 0.8032 | 4.5 |
| Logistic Regression | 0.8487 | 0.6287 | 0.6746 | 0.4947 | 3.9 |
| Decision Tree | 0.7359 | 0.6122 | 0.6105 | 0.6193 | 4.1 |
| Dummy (Most Frequent) | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 1.5 |

### Elección final: XGBoost (umbral óptimo `0.570`)
Nos quedamos con **XGBoost** porque lidera en `ROC-AUC`, es rápido de entrenar, generaliza mejor que Random Forest y evita el alto coste de tiempo de la red neuronal (MLP). Al ajustar el umbral *Out-of-Fold* para maximizar `F0.5`, el corte sube de `0.500` a **`0.570`**.

Evaluado una única vez sobre el conjunto virgen de **Test (17.326 reservas)**:
* **ROC-AUC:** `0.9097`
* **F0.5-Score:** `0.7275`
* **Precision:** `0.7750` (casi 8 de cada 10 alertas de cancelación son reales)
* **Recall:** `0.5840`
* **Accuracy:** `0.8379`

---

## Conclusiones

* **Qué pesa más en una cancelación:** pedir plaza de aparcamiento y hacer peticiones especiales reduce muchísimo la probabilidad de cancelar; en cambio, el origen geográfico (`PRT`), el tipo de depósito, el canal de agencias online (`Online TA`), el historial previo de cancelaciones y la antelación (`lead_time`) son los factores que más influyen en el riesgo.
* **Cuidado con la fuga de datos:** quitar variables que solo se conocen después de reservar (`room_changed`, `booking_changes`) fue clave para tener métricas honestas y un modelo realmente útil desde el día 0.
* **Próximos pasos:** el modelo está listo para integrarse en una pequeña interfaz interna (por ejemplo con Streamlit) para que recepción suba las reservas del día, aunque antes de llevarlo a un hotel real habría que reentrenarlo con datos actuales (los del dataset son de 2015–2017).

---

*El detalle completo del análisis, decisiones de diseño y gráficas se encuentra en `docs/informe_final.pdf`.*