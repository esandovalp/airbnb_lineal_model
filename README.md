# Airbnb Price Prediction Model - Mexico City

Este proyecto implementa un modelo de regresión lineal para predecir precios de propiedades de Airbnb en la Ciudad de México basado en características de la propiedad, ubicación y reseñas.

## 📋 Requisitos

- Python 3.7 o superior
- Datos: `DoorstepAnalytics_Airbnb_Mexico City_Mexico_Overview.csv`

## 🚀 Instalación

### Opción 1: Usando pip (recomendado)

1. Crear un entorno virtual (recomendado):
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

2. Instalar dependencias:
```bash
pip install -r requirements.txt
```

### Opción 2: Usando conda

1. Crear el entorno conda:
```bash
conda env create -f environment.yml
```

2. Activar el entorno:
```bash
conda activate airbnb-price-model
```

## 📊 Uso

### Ejecutar el modelo completo

```bash
python airbnb_price_model.py
```

El script ejecutará:
1. Carga y preparación de datos
2. Detección de outliers
3. Ajuste de modelos básicos (aditivo e interacción)
4. Ajuste del modelo mejorado con variables adicionales
5. Diagnósticos del modelo (heterocedasticidad, normalidad, autocorrelación)
6. Validación cruzada (5-fold)
7. Generación de gráficos de diagnóstico

### Usar el modelo como módulo

```python
from airbnb_price_model import (
    load_and_prepare_data,
    fit_basic_models,
    fit_improved_model,
    model_diagnostics,
    cross_validate_model
)

# Cargar datos
df_model, df_full_model, neigh_to_alcaldia, top_alcaldias = load_and_prepare_data()

# Ajustar modelos
model_aditivo, model_interaccion = fit_basic_models(df_model)
model_mejorado = fit_improved_model(df_full_model)

# Realizar diagnósticos
model_diagnostics(model_mejorado, df_full_model, "Mi Modelo")
```

## 📦 Dependencias Principales

- **pandas**: Manipulación de datos
- **numpy**: Operaciones numéricas
- **statsmodels**: Modelado estadístico (OLS, diagnósticos)
- **scikit-learn**: Validación cruzada
- **matplotlib/seaborn**: Visualización
- **scipy**: Funciones estadísticas

## 📁 Estructura del Proyecto

```
.
├── airbnb_price_model.py      # Script principal del modelo
├── requirements.txt            # Dependencias para pip
├── environment.yml            # Entorno conda
├── README.md                  # Este archivo
├── model.ipynb                # Notebook original (opcional)
└── DoorstepAnalytics_Airbnb_Mexico City_Mexico_Overview.csv  # Datos
```

## 🔍 Características del Modelo

### Variables Incluidas

**Modelo Básico:**
- `Bedrooms`: Número de habitaciones
- `ReviewCount`: Número de reseñas
- `ReviewScore`: Puntuación promedio
- `Host_isSuperhost`: Si el anfitrión es superhost
- `Alcaldia`: Alcaldía (con interacción con Bedrooms)

**Modelo Mejorado (adicionales):**
- `Bathrooms`: Número de baños
- `MaxGuests`: Capacidad máxima de huéspedes
- `PictureCount`: Número de fotos
- `log_ReviewCount`: Log transformado de ReviewCount
- Ratios: `Bathrooms_per_Bedroom`, `Guests_per_Bedroom`

### Transformaciones

- **Variable respuesta**: Transformación logarítmica (`log_price = log(BasicNightPrice_USD)`)
- **ReviewCount**: Transformación log1p para manejar ceros

### Diagnósticos Incluidos

1. **Test de Heterocedasticidad**: Breusch-Pagan
2. **Test de Normalidad**: Jarque-Bera
3. **Test de Autocorrelación**: Durbin-Watson
4. **Multicolinealidad**: VIF (Variance Inflation Factor)
5. **Influencia**: Cook's Distance y Leverage
6. **Validación Cruzada**: 5-fold CV con R² y RMSE

## 📈 Resultados

El modelo genera:
- Resumen estadístico de los modelos ajustados
- Comparación de modelos (R², R² ajustado, AIC, BIC)
- Resultados de diagnósticos estadísticos
- Gráficos de diagnóstico (residuales, Q-Q plot, Cook's distance, leverage)
- Métricas de validación cruzada

## 🛠️ Solución de Problemas

### Error de importación

Si encuentras errores de importación, asegúrate de que todas las dependencias estén instaladas:

```bash
pip install --upgrade -r requirements.txt
```

### Problemas con datos faltantes

El script maneja automáticamente valores faltantes eliminando filas con datos incompletos en variables clave.

### Visualizaciones no se muestran

Si estás ejecutando en un servidor sin display, las gráficas se guardarán automáticamente como archivos PNG.

## 📝 Notas

- El modelo usa las 4 alcaldías con más observaciones
- Los precios se transforman logarítmicamente para mejorar la normalidad
- Se filtran propiedades con precio < $10 USD o sin habitaciones

## 👤 Autor

Proyecto de Métodos Lineales - ITAM

## 📄 Licencia

Este proyecto es para fines educativos.

