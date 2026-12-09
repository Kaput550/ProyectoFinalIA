# Referencia 02: Métricas de Aprendizaje Supervisado

- **Archivo fuente original:** `MaterialDeApoyo/Supervised_Learning_metrics.pdf`
- **Tema:** Formulario oficial de clase con definiciones y fórmulas de métricas de clasificación, curva ROC/AUC, métricas de regresión y funciones de pérdida/error.
- **Cuándo consultar este archivo:** Cuando se redacten secciones de marco teórico o evaluación, o cuando se implementen cálculos y reportes de métricas (matriz de confusión, Precision, Recall, F1, Accuracy, ROC/AUC, MAE, MSE, RMSE, MAPE, $R^2$, Log-Loss) siguiendo exactamente la terminología y notación vista en clase.

---

## 1. Matriz de Confusión

Muestra el desempeño de un algoritmo de clasificación comparando las predicciones con los valores reales.

| | **Predicción: Positivo (1)** | **Predicción: Negativo (0)** |
| :--- | :---: | :---: |
| **Real: Positivo (1)** | Verdadero Positivo (**TP**) | Falso Negativo (**FN**) |
| **Real: Negativo (0)** | Falso Positivo (**FP**) | Verdadero Negativo (**TN**) |

- **TP (Verdadero Positivo):** El modelo predice positivo y es correcto.
- **TN (Verdadero Negativo):** El modelo predice negativo y es correcto.
- **FP (Falso Positivo):** El modelo predice positivo pero en realidad es negativo (*Error Tipo I*).
- **FN (Falso Negativo):** El modelo predice negativo pero en realidad es positivo (*Error Tipo II*).

---

## 2. Métricas de Clasificación

Sea $N = \text{TP} + \text{TN} + \text{FP} + \text{FN}$ el total de observaciones.

### Exactitud (Accuracy)
Proporción de predicciones correctas sobre el total. Sensible a clases desbalanceadas.

$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$$

### Precisión (Precision)
De todas las predicciones positivas, ¿cuántas son realmente positivas?

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$

### Sensibilidad / Exhaustividad (Recall / True Positive Rate)
De todos los casos positivos reales, ¿cuántos logró encontrar el modelo?

$$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

### Especificidad (Specificity / True Negative Rate)
De todos los casos negativos reales, ¿cuántos se identificaron correctamente?

$$\text{Specificity} = \frac{\text{TN}}{\text{TN} + \text{FP}}$$

### Puntaje F1 (F1-Score)
Media armónica entre Precisión y Recall. Ideal para datos desbalanceados.

$$F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\text{TP}}{2\text{TP} + \text{FP} + \text{FN}}$$

---

## 3. Curva ROC y AUC

- **Curva ROC (*Receiver Operating Characteristic*):** Gráfico que muestra el rendimiento de un modelo de clasificación binaria en todos los umbrales de clasificación.
  - **Eje Y:** Tasa de Verdaderos Positivos ($\text{Recall}$ o $\text{TPR}$).
  - **Eje X:** Tasa de Falsos Positivos ($\text{FPR} = 1 - \text{Especificidad}$).
- **AUC (Área Bajo la Curva):** Mide el área bidimensional debajo de la curva ROC. Varía de `0.0` a `1.0` (un modelo perfecto tiene $\text{AUC} = 1.0$; una predicción aleatoria tiene $\text{AUC} = 0.5$).

---

## 4. Métricas de Regresión

Sea $y_i$ el valor real, $\hat{y}_i$ el valor predicho, $\bar{y}$ la media de los valores reales, y $n$ el número de observaciones.

### Error Absoluto Medio (MAE - *Mean Absolute Error*)
Promedio de las diferencias absolutas entre las predicciones y los valores reales.

$$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

### Error Cuadrático Medio (MSE - *Mean Squared Error*)
Promedio de los errores al cuadrado. Penaliza fuertemente los errores grandes (*outliers*).

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

### Raíz del Error Cuadrático Medio (RMSE)
Raíz cuadrada del MSE. Retorna la métrica a las unidades originales de la variable objetivo.

$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

### Error Porcentual Absoluto Medio (MAPE)
Mide el tamaño del error en términos porcentuales.

$$\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \left| \frac{y_i - \hat{y}_i}{y_i} \right|$$

### Coeficiente de Determinación ($R^2$)
Proporción de la varianza en la variable dependiente que es predecible a partir de las variables independientes.

$$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2} = 1 - \frac{\text{SSR}}{\text{SST}}$$

Donde:
- $y_i$: valor real u observado para la observación $i$.
- $\hat{y}_i$: valor predicho por el modelo para la observación $i$.
- $\bar{y}$: media de los valores observados.
- $n$: número total de observaciones.
- $\text{SSR}$: Suma de Cuadrados de los Residuos.
- $\text{SST}$: Suma de Cuadrados Totales.

---

## 5. Conceptos Adicionales

### Suma de Cuadrados de los Residuos (SSR u OLS)

$$\text{SSR} = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

### Log-Loss (Entropía Cruzada Binaria)
Mide el desempeño de un modelo de clasificación donde la predicción es un valor de probabilidad entre 0 y 1.

$$H_p(q) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$
