"""
Airbnb Price Prediction Model for Mexico City
==============================================
This script implements a linear regression model to predict Airbnb prices
based on property characteristics, location, and reviews.
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson, jarque_bera
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ==============================================================================
# 1. CARGA DE DATOS Y FEATURE ENGINEERING (Creación de Alcaldía)
# ==============================================================================

def load_and_prepare_data(file_path="DoorstepAnalytics_Airbnb_Mexico City_Mexico_Overview.csv"):
    """
    Load and prepare the Airbnb dataset.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file
        
    Returns:
    --------
    df_model : DataFrame
        Cleaned dataset with basic features
    df_full_model : DataFrame
        Dataset with additional features
    neigh_to_alcaldia : dict
        Mapping from neighborhood to alcaldía
    top_alcaldias : list
        List of top 4 alcaldías
    """
    # Cargar el archivo CSV
    df = pd.read_csv(file_path)
    
    # --- 1.1 Limpieza y Preparación ---
    # Seleccionar y renombrar variables clave para facilidad
    df_model = df[[
        'BasicNightPrice_USD', 'Bedrooms', 'ReviewCount', 'ReviewScore', 
        'Host_isSuperhost', 'LocalizedNeighbourhood'
    ]].copy()
    
    # Eliminar filas con valores faltantes en variables clave
    df_model = df_model.dropna(subset=['BasicNightPrice_USD', 'Bedrooms', 'ReviewCount', 'ReviewScore'])
    
    # Eliminar listados con precio cero o cero cuartos, ya que no son realistas para el modelo.
    df_model = df_model[(df_model['BasicNightPrice_USD'] > 10) & (df_model['Bedrooms'] >= 1)]
    
    # --- 1.2 Creación Real de la Columna Alcaldía usando Geolocalización ---
    
    # Centroides aproximados de cada alcaldía (válidos para CDMX)
    alcaldia_centroids = {
        "Álvaro Obregón":        (19.358, -99.203),
        "Azcapotzalco":          (19.486, -99.185),
        "Benito Juárez":         (19.375, -99.162),
        "Coyoacán":              (19.326, -99.162),
        "Cuajimalpa":            (19.360, -99.299),
        "Cuauhtémoc":            (19.436, -99.147),
        "Gustavo A. Madero":     (19.495, -99.095),
        "Iztacalco":             (19.395, -99.097),
        "Iztapalapa":            (19.355, -99.043),
        "Magdalena Contreras":   (19.300, -99.243),
        "Miguel Hidalgo":        (19.432, -99.200),
        "Milpa Alta":            (19.191, -99.023),
        "Tláhuac":               (19.286, -99.002),
        "Tlalpan":               (19.273, -99.185),
        "Venustiano Carranza":   (19.428, -99.095),
        "Xochimilco":            (19.255, -99.104),
    }
    
    # Función para asignar la alcaldía más cercana según lat/lng
    def nearest_alcaldia(lat, lng):
        best = None
        best_dist = 1e9
        for a, (la, lo) in alcaldia_centroids.items():
            d = (lat - la)**2 + (lng - lo)**2
            if d < best_dist:
                best_dist = d
                best = a
        return best
    
    # Construcción del mapeo colonia -> alcaldía usando la primera observación
    neigh_to_alcaldia = {}
    for neigh in df['LocalizedNeighbourhood'].dropna().unique():
        fila = df[df['LocalizedNeighbourhood'] == neigh].iloc[0]
        neigh_to_alcaldia[neigh] = nearest_alcaldia(fila['Lat'], fila['Lng'])
    
    # Aplicar mapeo a df_model
    df_model['Alcaldia'] = df_model['LocalizedNeighbourhood'].map(neigh_to_alcaldia)
    
    # FILTRO: Quedarse solo con las 4 alcaldías más grandes
    top_alcaldias = df_model['Alcaldia'].value_counts().nlargest(4).index.tolist()
    df_model = df_model[df_model['Alcaldia'].isin(top_alcaldias)]
    
    # Aplicar la transformación logarítmica a la variable respuesta
    df_model['log_price'] = np.log(df_model['BasicNightPrice_USD'])
    
    # Se selecciona 'Cuauhtémoc' como la categoría de referencia para Alcaldía
    df_model['Alcaldia'] = pd.Categorical(df_model['Alcaldia'], categories=top_alcaldias, ordered=False)
    
    # --- Preparar dataset completo con variables adicionales ---
    df_full = pd.read_csv(file_path)
    df_full_model = df_full[[
        'BasicNightPrice_USD', 'Bedrooms', 'Bathrooms', 'Beds', 'MaxGuests',
        'ReviewCount', 'ReviewScore', 'Host_isSuperhost', 
        'LocalizedNeighbourhood', 'RoomType', 'PictureCount', 'Lat', 'Lng'
    ]].copy()
    
    # Aplicar las mismas transformaciones
    df_full_model = df_full_model.dropna(subset=['BasicNightPrice_USD', 'Bedrooms', 'ReviewCount', 'ReviewScore'])
    df_full_model = df_full_model[(df_full_model['BasicNightPrice_USD'] > 10) & (df_full_model['Bedrooms'] >= 1)]
    
    # Aplicar mapeo de alcaldía
    df_full_model['Alcaldia'] = df_full_model['LocalizedNeighbourhood'].map(neigh_to_alcaldia)
    df_full_model = df_full_model[df_full_model['Alcaldia'].isin(top_alcaldias)]
    df_full_model['log_price'] = np.log(df_full_model['BasicNightPrice_USD'])
    df_full_model['Alcaldia'] = pd.Categorical(df_full_model['Alcaldia'], categories=top_alcaldias, ordered=False)
    
    # Feature engineering adicional
    df_full_model['Bathrooms_per_Bedroom'] = df_full_model['Bathrooms'] / df_full_model['Bedrooms']
    df_full_model['Bathrooms_per_Bedroom'] = df_full_model['Bathrooms_per_Bedroom'].replace([np.inf, -np.inf], np.nan)
    df_full_model['Bathrooms_per_Bedroom'] = df_full_model['Bathrooms_per_Bedroom'].fillna(df_full_model['Bathrooms_per_Bedroom'].median())
    
    df_full_model['Guests_per_Bedroom'] = df_full_model['MaxGuests'] / df_full_model['Bedrooms']
    df_full_model['Guests_per_Bedroom'] = df_full_model['Guests_per_Bedroom'].replace([np.inf, -np.inf], np.nan)
    df_full_model['Guests_per_Bedroom'] = df_full_model['Guests_per_Bedroom'].fillna(df_full_model['Guests_per_Bedroom'].median())
    
    df_full_model['log_ReviewCount'] = np.log1p(df_full_model['ReviewCount'])
    
    df_full_model['ReviewScore_Category'] = pd.cut(
        df_full_model['ReviewScore'], 
        bins=[0, 4.0, 4.5, 4.7, 5.0], 
        labels=['Bajo', 'Medio', 'Alto', 'Muy Alto']
    )
    
    return df_model, df_full_model, neigh_to_alcaldia, top_alcaldias


# ==============================================================================
# 2. FUNCIONES DE DETECCIÓN DE OUTLIERS
# ==============================================================================

def detect_outliers_iqr(df, column):
    """Detect outliers using IQR method."""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return outliers, lower_bound, upper_bound


# ==============================================================================
# 3. MODELOS DE REGRESIÓN
# ==============================================================================

def fit_basic_models(df_model):
    """
    Fit basic additive and interaction models.
    
    Returns:
    --------
    model_aditivo : OLS model
        Additive model without interactions
    model_interaccion : OLS model
        Model with Bedrooms:Alcaldia interaction
    """
    # Modelo Aditivo Restringido (M_A) - Sin Interacción
    formula_aditivo = "log_price ~ Bedrooms + ReviewCount + ReviewScore + C(Host_isSuperhost) + Alcaldia"
    model_aditivo = smf.ols(formula=formula_aditivo, data=df_model).fit()
    
    # Modelo Completo (M_I) - Con Interacción Bedrooms:Alcaldia
    formula_interaccion = "log_price ~ Bedrooms * Alcaldia + ReviewCount + ReviewScore + C(Host_isSuperhost)"
    model_interaccion = smf.ols(formula=formula_interaccion, data=df_model).fit()
    
    return model_aditivo, model_interaccion


def fit_improved_model(df_model_clean):
    """
    Fit improved model with additional features.
    
    Returns:
    --------
    model_mejorado : OLS model
        Improved model with additional features
    """
    formula_mejorado = """
    log_price ~ Bedrooms * Alcaldia + 
                Bathrooms + 
                MaxGuests + 
                log_ReviewCount + 
                ReviewScore + 
                C(Host_isSuperhost) + 
                PictureCount
    """
    
    model_mejorado = smf.ols(formula=formula_mejorado, data=df_model_clean).fit()
    return model_mejorado


# ==============================================================================
# 4. DIAGNÓSTICOS DEL MODELO
# ==============================================================================

def model_diagnostics(model, df_clean, model_name="Model"):
    """
    Perform comprehensive model diagnostics.
    
    Parameters:
    -----------
    model : OLS model
        Fitted model
    df_clean : DataFrame
        Clean dataset
    model_name : str
        Name of the model for printing
    """
    print(f"\n{'='*80}")
    print(f"DIAGNÓSTICOS PARA {model_name}")
    print(f"{'='*80}")
    
    # Test de Heterocedasticidad (Breusch-Pagan)
    bp_test = het_breuschpagan(model.resid, model.model.exog)
    print("\n--- TEST DE HETEROCEDASTICIDAD (Breusch-Pagan) ---")
    print(f"Estadístico LM: {bp_test[0]:.4f}")
    print(f"p-value: {bp_test[1]:.4f}")
    print(f"Interpretación: {'Heterocedasticidad presente' if bp_test[1] < 0.05 else 'No hay evidencia de heterocedasticidad'}")
    
    # Test de Normalidad (Jarque-Bera)
    jb_test = jarque_bera(model.resid)
    print("\n--- TEST DE NORMALIDAD (Jarque-Bera) ---")
    print(f"Estadístico JB: {jb_test[0]:.4f}")
    print(f"p-value: {jb_test[1]:.4f}")
    print(f"Interpretación: {'Residuales no normales' if jb_test[1] < 0.05 else 'Residuales normales'}")
    
    # Test de Autocorrelación (Durbin-Watson)
    dw_test = durbin_watson(model.resid)
    print("\n--- TEST DE AUTOCORRELACIÓN (Durbin-Watson) ---")
    print(f"Estadístico DW: {dw_test:.4f}")
    if dw_test < 1.5:
        interpretation = "Autocorrelación positiva"
    elif 1.5 < dw_test < 2.5:
        interpretation = "Sin autocorrelación"
    else:
        interpretation = "Autocorrelación negativa"
    print(f"Interpretación: {interpretation}")
    
    # Análisis de Influencia (Cook's Distance)
    influence = model.get_influence()
    cooks_d = influence.cooks_distance[0]
    leverage = influence.hat_matrix_diag
    
    threshold_cooks = 4 / len(df_clean)
    influential = np.where(cooks_d > threshold_cooks)[0]
    
    print(f"\n--- ANÁLISIS DE INFLUENCIA ---")
    print(f"Observaciones influyentes (Cook's D > {threshold_cooks:.4f}): {len(influential)}")
    if len(influential) > 0:
        print(f"Índices (primeros 10): {influential[:10]}")
    
    # VIF
    X_cols = model.model.exog
    vif_data = pd.DataFrame()
    vif_data["Variable"] = model.model.exog_names
    vif_data["VIF"] = [variance_inflation_factor(X_cols, i) for i in range(X_cols.shape[1])]
    
    print("\n--- FACTOR DE INFLACIÓN DE LA VARIANZA (VIF) ---")
    print(vif_data)


def plot_diagnostics(model, save_plots=False, prefix=""):
    """
    Create diagnostic plots.
    
    Parameters:
    -----------
    model : OLS model
        Fitted model
    save_plots : bool
        Whether to save plots to files
    prefix : str
        Prefix for saved plot files
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Residuales vs Ajustados
    axes[0, 0].scatter(model.fittedvalues, model.resid, alpha=0.5)
    axes[0, 0].axhline(y=0, color='r', linestyle='--')
    axes[0, 0].set_xlabel('Valores Ajustados')
    axes[0, 0].set_ylabel('Residuales')
    axes[0, 0].set_title('Residuales vs. Valores Ajustados')
    
    # 2. Scale-Location Plot
    sqrt_abs_resid = np.sqrt(np.abs(model.resid))
    axes[0, 1].scatter(model.fittedvalues, sqrt_abs_resid, alpha=0.5)
    axes[0, 1].set_xlabel('Valores Ajustados')
    axes[0, 1].set_ylabel('√|Residuales Estandarizados|')
    axes[0, 1].set_title('Scale-Location Plot')
    
    # 3. Cook's Distance
    influence = model.get_influence()
    cooks_d = influence.cooks_distance[0]
    threshold_cooks = 4 / len(model.resid)
    axes[1, 0].stem(range(len(cooks_d)), cooks_d, basefmt=" ")
    axes[1, 0].axhline(y=threshold_cooks, color='r', linestyle='--', label=f'Umbral ({threshold_cooks:.4f})')
    axes[1, 0].set_xlabel('Índice de Observación')
    axes[1, 0].set_ylabel("Cook's Distance")
    axes[1, 0].set_title("Cook's Distance")
    axes[1, 0].legend()
    
    # 4. Q-Q Plot
    stats.probplot(model.resid, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title('Q-Q Plot de Residuales')
    
    plt.tight_layout()
    
    if save_plots:
        plt.savefig(f'{prefix}diagnostics.png', dpi=300, bbox_inches='tight')
    
    plt.show()


# ==============================================================================
# 5. VALIDACIÓN CRUZADA
# ==============================================================================

def cross_validate_model(df_model_clean, X_vars, y_var='log_price', n_splits=5):
    """
    Perform k-fold cross-validation.
    
    Parameters:
    -----------
    df_model_clean : DataFrame
        Clean dataset
    X_vars : list
        List of feature column names
    y_var : str
        Target variable name
    n_splits : int
        Number of folds
        
    Returns:
    --------
    cv_results : dict
        Dictionary with CV results
    """
    # Preparar datos para sklearn
    X_sklearn = pd.get_dummies(df_model_clean[X_vars], 
                               columns=['Host_isSuperhost', 'Alcaldia'], 
                               drop_first=True)
    y_sklearn = df_model_clean[y_var]
    
    # K-Fold Cross Validation
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    model_sklearn = LinearRegression()
    
    # Calcular R² en cada fold
    cv_scores = cross_val_score(model_sklearn, X_sklearn, y_sklearn, cv=kf, scoring='r2')
    cv_rmse = -cross_val_score(model_sklearn, X_sklearn, y_sklearn, cv=kf, 
                               scoring='neg_root_mean_squared_error')
    
    return {
        'r2_mean': cv_scores.mean(),
        'r2_std': cv_scores.std(),
        'rmse_mean': cv_rmse.mean(),
        'rmse_std': cv_rmse.std(),
        'r2_scores': cv_scores
    }


# ==============================================================================
# 6. FUNCIÓN PRINCIPAL
# ==============================================================================

def main():
    """Main function to run the complete analysis."""
    
    print("="*80)
    print("MODELO DE PREDICCIÓN DE PRECIOS DE AIRBNB - CIUDAD DE MÉXICO")
    print("="*80)
    
    # 1. Cargar y preparar datos
    print("\n[1/6] Cargando y preparando datos...")
    df_model, df_full_model, neigh_to_alcaldia, top_alcaldias = load_and_prepare_data()
    print(f"  ✓ Datos cargados: {len(df_model)} observaciones")
    
    # 2. Detección de outliers
    print("\n[2/6] Detectando outliers...")
    outliers_price, lb_price, ub_price = detect_outliers_iqr(df_model, 'BasicNightPrice_USD')
    print(f"  ✓ Outliers (IQR): {len(outliers_price)} ({100*len(outliers_price)/len(df_model):.2f}%)")
    
    z_scores = np.abs(stats.zscore(df_model['log_price']))
    outliers_z = df_model[z_scores > 3]
    print(f"  ✓ Outliers (Z-score): {len(outliers_z)} ({100*len(outliers_z)/len(df_model):.2f}%)")
    
    # 3. Ajustar modelos básicos
    print("\n[3/6] Ajustando modelos básicos...")
    model_aditivo, model_interaccion = fit_basic_models(df_model)
    
    print("\n--- MODELO ADITIVO (RESTRINGIDO M_A) ---")
    print(model_aditivo.summary().tables[1])
    
    print("\n--- MODELO COMPLETO (INTERACCIÓN M_I) ---")
    print(model_interaccion.summary().tables[1])
    
    # Test F
    print("\n--- TEST F PARA INTERACCIÓN ---")
    f_test = anova_lm(model_aditivo, model_interaccion)
    print(f_test)
    
    # 4. Modelo mejorado
    print("\n[4/6] Ajustando modelo mejorado...")
    df_model_clean = df_full_model.dropna(subset=['Bathrooms', 'MaxGuests', 'PictureCount'])
    model_mejorado = fit_improved_model(df_model_clean)
    
    print("\n--- MODELO MEJORADO (CON VARIABLES ADICIONALES) ---")
    print(model_mejorado.summary().tables[1])
    
    # Comparación de modelos
    print("\n--- COMPARACIÓN DE MODELOS ---")
    print(f"Modelo Original (M_I):")
    print(f"  R² = {model_interaccion.rsquared:.4f}")
    print(f"  R² Ajustado = {model_interaccion.rsquared_adj:.4f}")
    print(f"  AIC = {model_interaccion.aic:.2f}")
    print(f"  BIC = {model_interaccion.bic:.2f}")
    
    print(f"\nModelo Mejorado:")
    print(f"  R² = {model_mejorado.rsquared:.4f}")
    print(f"  R² Ajustado = {model_mejorado.rsquared_adj:.4f}")
    print(f"  AIC = {model_mejorado.aic:.2f}")
    print(f"  BIC = {model_mejorado.bic:.2f}")
    
    # 5. Diagnósticos
    print("\n[5/6] Realizando diagnósticos...")
    model_diagnostics(model_mejorado, df_model_clean, "MODELO MEJORADO")
    
    # 6. Validación cruzada
    print("\n[6/6] Realizando validación cruzada...")
    X_vars = ['Bedrooms', 'Bathrooms', 'MaxGuests', 'log_ReviewCount', 'ReviewScore', 
              'PictureCount', 'Host_isSuperhost', 'Alcaldia']
    cv_results = cross_validate_model(df_model_clean, X_vars)
    
    print("\n--- VALIDACIÓN CRUZADA (5-Fold) ---")
    print(f"R² promedio: {cv_results['r2_mean']:.4f} (+/- {cv_results['r2_std'] * 2:.4f})")
    print(f"RMSE promedio: {cv_results['rmse_mean']:.4f} (+/- {cv_results['rmse_std'] * 2:.4f})")
    print(f"R² por fold: {cv_results['r2_scores']}")
    
    # Gráficos de diagnóstico
    print("\nGenerando gráficos de diagnóstico...")
    plot_diagnostics(model_mejorado, save_plots=True, prefix="model_")
    
    print("\n" + "="*80)
    print("ANÁLISIS COMPLETADO")
    print("="*80)
    
    return {
        'model_aditivo': model_aditivo,
        'model_interaccion': model_interaccion,
        'model_mejorado': model_mejorado,
        'df_model': df_model,
        'df_model_clean': df_model_clean,
        'cv_results': cv_results
    }


if __name__ == "__main__":
    results = main()

