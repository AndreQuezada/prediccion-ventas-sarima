# Predicción de Ventas con Series Temporales (SARIMA)

Este proyecto realiza un análisis de series temporales sobre datos de ventas mensuales para predecir el comportamiento futuro del mercado.

## 📊 Resultados
El modelo final utilizado fue un **SARIMA(0, 1, 1)x(0, 1, 1, 12)**.
- **Estacionariedad:** Se logró tras una diferenciación simple (d=1).
- **Validación:** Los residuales mostraron comportamiento de ruido blanco (Prueba Ljung-Box p > 0.05).
- **Error:** RMSE de 8.18 en el conjunto de prueba.

## 🛠️ Tecnologías
- Python 3.x
- Pandas & NumPy
- Statsmodels (SARIMAX, Seasonal Decompose)
- Matplotlib

## 🚀 Cómo ejecutar
1. Clona el repositorio.
2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt