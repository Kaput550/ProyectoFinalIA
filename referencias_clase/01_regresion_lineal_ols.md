# Referencia 01: Regresión Lineal Simple (OLS) y Análisis de Residuos

- **Archivo fuente original:** `MaterialDeApoyo/03 RL_Notas.html`
- **Tema:** Regresión lineal simple mediante Mínimos Cuadrados Ordinarios (OLS), cálculo manual de parámetros, error relativo, métricas de regresión ($R^2$, MSE, RMSE) y análisis gráfico de residuos.
- **Librerías utilizadas:** `numpy`, `pandas`, `matplotlib.pyplot`, `seaborn` (importado).
- **Cuándo consultar este archivo:** Cuando se necesite generar scripts sencillos de análisis numérico, regresión, cálculo explícito de métricas ($R^2$, MSE, RMSE), cálculo de error relativo o gráficas limpias en `matplotlib` (dispersión, líneas de ajuste, residuales e histogramas).

---

## Patrones y Estilo del Profesor

- **Reproducibilidad explícita:** Fijar semilla al inicio (`np.random.seed(42)`).
- **Código directo y legible:** Operaciones vectorizadas con `numpy` y estructuras simples con `pandas.DataFrame`, sin clases ni abstracciones innecesarias.
- **Impresión clara en consola:** Encabezados con `=== TITULO ===` y valores formateados con f-strings a 2 o 4 decimales (`:.4f`, `:.2f`).
- **Gráficas limpias con `matplotlib`:** `figsize=(8, 6)`, etiquetas (`xlabel`, `ylabel`), título (`title`), leyenda (`legend()`), uso explícito de `grid(False)` o `grid(True)` según convenga, y `plt.show()`.

---

## 1. Planteamiento del Problema y Modelo Matemático

Se estudia la relación entre las horas de estudio por semana ($H$ o $X$, variable independiente) y la calificación obtenida ($N$ o $Y$, variable dependiente) en un aula de 20 alumnos (valores de 0 a 10 horas).

Relación empírica con término de ruido ($r$ o $\epsilon$):

$$N = 40 + 5.5 \cdot H + r$$

Forma general del modelo lineal:

$$y = \beta_0 + \beta_1 X + \epsilon$$

Donde:
- $Y$: calificación del alumno.
- $X$: horas de estudio por semana.
- $\beta_0 = 40$: intercepto o término independiente (calificación esperada sin estudiar, antes de ruido).
- $\beta_1 = 5.5$: pendiente (incremento promedio por cada hora adicional de estudio).
- $\epsilon$: ruido o variabilidad no explicada por las horas de estudio.

---

## 2. Mínimos Cuadrados Ordinarios (OLS)

A partir de $n$ observaciones $(x_0, y_0), \dots, (x_{n-1}, y_{n-1})$, el modelo estimado es:

$$\hat{y} = \hat{\beta}_0 + \hat{\beta}_1 X$$

El residuo para cada observación $i$ se define como:

$$e_i = y_i - \hat{y}_i$$

OLS busca los parámetros $\hat{\beta}_0$ y $\hat{\beta}_1$ que minimizan la suma de cuadrados de los residuos:

$$\min_{\beta_0, \beta_1} \sum_{i=1}^{n} (y_i - \beta_0 - \beta_1 x_i)^2$$

### Fórmulas cerradas de OLS

- **Pendiente ($\hat{\beta}_1$):**

$$\hat{\beta}_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2}$$

- **Intercepto ($\hat{\beta}_0$):**

$$\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}$$

Esto garantiza que la recta estimada pase por el punto $(\bar{x}, \bar{y})$.

### Error Relativo

Mide qué tan diferente es el valor estimado respecto al valor real:

$$\text{Error relativo} = \frac{|\text{valor estimado} - \text{valor real}|}{|\text{valor real}|}$$

---

## 3. Código de Referencia Completo

### 3.1. Generación de datos simulados y DataFrame

```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Generar datos simulados
np.random.seed(42)  # Para reproducibilidad
n = 20  # Número de estudiantes
horas_estudio = np.random.uniform(0, 10, n)  # Entre 0 y 10 horas / semana

# El ruido añade variabilidad
ruido = np.random.uniform(-5, 5, n)

# Relación lineal: Nota = 40 + 5.5 * horas + ruido
nota = 40 + 5.5 * horas_estudio + ruido

# Crear el conjunto de datos (DATAFRAME) X -> Y
data = pd.DataFrame({'Horas': horas_estudio, 'Nota': nota})

# Definir variables
x = data['Horas'].values
y = data['Nota'].values
```

### 3.2. Gráfica inicial de dispersión

```python
plt.figure(figsize=(8, 6))
plt.scatter(x, y)

plt.xlabel('Horas de estudio')
plt.ylabel('Nota')
plt.title('Horas de estudio vs. Nota')

plt.show()
```

### 3.3. Estimación de parámetros OLS ($\beta_0$ y $\beta_1$)

```python
# Media aritmética de los datos de entrada y salida
x_mean = np.mean(x)
y_mean = np.mean(y)

print("Media de X:", x_mean)
print("Media de Y:", y_mean)

# Cálculo de parámetros
# Pendiente (beta_1)
beta_1 = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean)**2)
# Intercepto (beta_0)
beta_0 = y_mean - beta_1 * x_mean

print("=== MODELO DE REGRESIÓN LINEAL (OLR) ===")
print(f"β0 (Intercepto): {beta_0:.4f}")
print(f"β1 (Pendiente): {beta_1:.4f}")
```

**Salida de referencia:**
```text
Media de X: 4.577022883977856
Media de Y: 64.72191550458685
=== MODELO DE REGRESIÓN LINEAL (OLR) ===
β0 (Intercepto): 42.1027
β1 (Pendiente): 4.9419
```

### 3.4. Cálculo de error relativo de parámetros

```python
# Parámetros reales
beta_0_real = 40
beta_1_real = 5.5

# Error relativo
error_beta_0 = abs(beta_0 - beta_0_real) / abs(beta_0_real)
error_beta_1 = abs(beta_1 - beta_1_real) / abs(beta_1_real)

# Error relativo en porcentaje
error_beta_0_pct = error_beta_0 * 100
error_beta_1_pct = error_beta_1 * 100

print("=== ERROR RELATIVO DE LOS PARÁMETROS ===")
print(f"β0 real: {beta_0_real:.4f}")
print(f"β0 estimado: {beta_0:.4f}")
print(f"Error relativo β0: {error_beta_0_pct:.2f}%")
print()
print(f"β1 real: {beta_1_real:.4f}")
print(f"β1 estimado: {beta_1:.4f}")
print(f"Error relativo β1: {error_beta_1_pct:.2f}%")
```

**Salida de referencia:**
```text
=== ERROR RELATIVO DE LOS PARÁMETROS ===
β0 real: 40.0000
β0 estimado: 42.1027
Error relativo β0: 5.26%

β1 real: 5.5000
β1 estimado: 4.9419
Error relativo β1: 10.15%
```

### 3.5. Gráfica de datos, residuos y recta ajustada

```python
# Predicciones
y_pred = beta_0 + beta_1 * x

# Graficar datos y recta ajustada
plt.figure(figsize=(8, 6))
# Dibujar datos reales
plt.scatter(x=x, y=y, color='blue', label='Datos reales')
# Dibujar segmentos verticales que van de la recta al dato real
for xi, yi, yhi in zip(x, y, y_pred):
    plt.vlines(xi, min(yi, yhi), max(yi, yhi), color="gray", linewidth=0.8)
# Dibujar recta ajustada
plt.plot(np.sort(x), beta_0 + beta_1 * np.sort(x), color='red', linewidth=2, label='Recta ajustada')
plt.title('Horas de Estudio vs Nota (OLS)')
plt.xlabel('Horas de Estudio')
plt.ylabel('Nota')
plt.legend()
plt.grid(False)
plt.show()
```

### 3.6. Análisis numérico de residuos y métricas ($R^2$, MSE, RMSE)

```python
# Análisis numérico de residuos
epsilon = y - y_pred
print("\nMedia de residuos:", np.mean(epsilon))

# Métricas del modelo: R², MSE y RMSE
ss_res = np.sum((epsilon)**2)
ss_tot = np.sum((y - y_mean)**2)
r2 = 1 - ss_res / ss_tot
mse = np.mean((epsilon)**2)
rmse = np.sqrt(np.mean((epsilon)**2))

print(f"R²: {r2:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
```

**Salida de referencia:**
```text
Media de residuos: -6.7501559897209515e-15
R²: 0.9766
MSE: 5.2533
RMSE: 2.2920
```

### 3.7. Diagnóstico gráfico: homocedasticidad y distribución de residuos

> Nota del profesor: *Se busca que la homocedasticidad sea constante.*

```python
# Chequeo de homocedasticidad
plt.figure(figsize=(8, 6))
plt.scatter(y_pred, epsilon, color='blue', label='$\\epsilon_{i}$')
plt.axhline(0, color='black', linestyle='--', label='$\\epsilon=0$')
plt.title('Chequeo de homocedasticidad')
plt.xlabel('Predicción $\\hat{y}$')
plt.ylabel('Residuo $\\epsilon$')
plt.grid(True)
plt.legend()
plt.show()

# Histograma de residuos
plt.figure(figsize=(8, 6))
plt.hist(epsilon, bins=15, color='skyblue', edgecolor='white')
plt.axvline(np.mean(epsilon), color='red', linestyle='--', label='Media de residuos')
plt.title('Distribución de residuos')
plt.xlabel('$\\epsilon$')
plt.ylabel('Frecuencia')
plt.grid(False)
plt.legend()
plt.show()
```
