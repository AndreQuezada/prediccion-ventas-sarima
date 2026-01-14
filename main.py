import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
import itertools
import numpy as np
import warnings

# Configuración inicial
warnings.filterwarnings("ignore")
plt.style.use('ggplot')

def main():
    # 1. Carga y Preprocesamiento
    print("Cargando datos...")
    df = pd.read_csv('datas.csv')
    df.columns = ['Date', 'Sales']
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date').asfreq('M')
    
    # Manejo de nulos
    df['Sales'] = df['Sales'].interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')

    # 2. Descomposición Estacional
    print("Generando descomposición estacional...")
    decomposition = seasonal_decompose(df['Sales'], model='additive')
    plt.figure(figsize=(10, 8))
    decomposition.plot()
    plt.tight_layout()
    plt.savefig('seasonal_decomposition.png')
    plt.close()

    # 3. División Train/Test (Último año para test)
    train = df.iloc[:-12]
    test = df.iloc[-12:]
    
    # 4. Configuración del modelo (Parámetros óptimos encontrados previamente)
    # Order: (p, d, q), Seasonal Order: (P, D, Q, s)
    # Nota: En un script real podrías incluir el loop de Grid Search aquí si quisieras,
    # pero para producción usamos los parámetros ya hallados.
    best_order = (0, 1, 1)
    best_seasonal_order = (0, 1, 1, 12)
    
    print(f"Entrenando SARIMA{best_order}x{best_seasonal_order}...")
    model = SARIMAX(train['Sales'], 
                    order=best_order, 
                    seasonal_order=best_seasonal_order,
                    enforce_stationarity=False, 
                    enforce_invertibility=False)
    results = model.fit(disp=False)

    # 5. Diagnóstico de Residuales
    lb_test = acorr_ljungbox(results.resid, lags=[10], return_df=True)
    print("\nPrueba Ljung-Box (p-value):", lb_test['lb_pvalue'].values[0])

    # 6. Predicción
    pred = results.get_prediction(start=test.index[0], end=test.index[-1])
    pred_mean = pred.predicted_mean
    
    # Cálculo de error (RMSE)
    rmse = np.sqrt(((test['Sales'] - pred_mean) ** 2).mean())
    print(f"RMSE del modelo: {rmse:.2f}")

    # 7. Visualización final
    plt.figure(figsize=(12, 6))
    plt.plot(train.index, train['Sales'], label='Entrenamiento')
    plt.plot(test.index, test['Sales'], label='Real (Test)')
    plt.plot(pred_mean.index, pred_mean, label='Predicción', color='red', linestyle='--')
    plt.legend()
    plt.title(f'Predicción de Ventas SARIMA (RMSE: {rmse:.2f})')
    plt.savefig('forecast_results.png')
    print("Análisis completado. Gráficos guardados.")

if __name__ == "__main__":
    main()