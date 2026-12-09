# Índice de Material de Apoyo y Referencias de Clase para Agentes

> **Propósito:** Este índice resume y organiza los ejemplos y notas oficiales del profesor (originalmente en `MaterialDeApoyo/`) convertidos a Markdown. **Todo agente de código que trabaje en este proyecto bajo *Spec-Driven Development* debe consultar este índice antes de generar scripts de IA, entrenamiento, evaluación o visualización**, con el fin de respetar el estilo limpio, sencillo y reproducible de la clase y evitar sobre-ingeniería innecesaria.

---

## 1. Reglas de Estilo de Código (Derivadas de los Ejemplos del Profesor)

Al generar código Python para el proyecto (entrenamiento, evaluación, gráficas, métricas o inferencia), seguir estas convenciones:

1. **Simplicidad ante todo (cero sobre-ingeniería):** Preferir scripts directos, funciones claras y estructuras simples (`nn.Sequential`, funciones independientes, diccionarios/listas) en lugar de jerarquías complejas de clases, fábricas abstractas o frameworks innecesarios.
2. **Reproducibilidad obligatoria al inicio:** Fijar semilla (`SEED = 42`) en `torch`, `numpy`, `random` y `cuda` (`cudnn.deterministic = True`, `cudnn.benchmark = False`) cuando aplique.
3. **Detección automática de dispositivo:** Usar siempre `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` e imprimir el dispositivo en uso.
4. **Checkpoints claros y consistentes:** Guardar pesos en carpetas dedicadas (`os.makedirs(..., exist_ok=True)`) con nombres estándar `best.pt` (mejor pérdida/métrica de validación) y `last.pt` (última época).
5. **Paro anticipado (*Early Stopping*) transparente:** Controlar paciencia explícitamente (p. ej. `patience = 15`) monitoreando pérdida de validación (`val_loss`) y registrando cuándo se detiene.
6. **Comentarios, logs y gráficas en español:** Mantener comentarios breves y descriptivos en español, impresiones limpias en consola con `f-strings` (`:.4f`), y gráficas legibles con `matplotlib` / `seaborn` (`figsize`, `title`, `xlabel`, `ylabel`, `legend()`, `tight_layout()`).
7. **Terminología y fórmulas oficiales:** Usar exactamente los nombres y definiciones de métricas vistos en clase (Accuracy, Precision, Recall, Specificity, F1-Score, Matriz de Confusión, ROC/AUC, MAE, MSE, RMSE, MAPE, $R^2$, Log-Loss).

---

## 2. Mapa de Archivos de Referencia

| Archivo Markdown | Archivo Original | Tema Principal | Librerías | Cuándo consultarlo |
| :--- | :--- | :--- | :--- | :--- |
| [01_regresion_lineal_ols.md](./01_regresion_lineal_ols.md) | `MaterialDeApoyo/03 RL_Notas.html` | Regresión lineal simple (OLS), error relativo y análisis de residuos | `numpy`, `pandas`, `matplotlib`, `seaborn` | Cálculos numéricos manuales ($R^2$, MSE, RMSE, error relativo), gráficas de dispersión, ajuste y diagnóstico de residuos. |
| [02_metricas_aprendizaje_supervisado.md](./02_metricas_aprendizaje_supervisado.md) | `MaterialDeApoyo/Supervised_Learning_metrics.pdf` | Formulario oficial de métricas de clasificación y regresión | *(Teoría / Fórmulas)* | Redacción del reporte técnico, cálculo e interpretación de matriz de confusión, Precision, Recall, F1, ROC/AUC, MAE/MSE/RMSE/$R^2$ y Log-Loss. |
| [03_perceptron_and_pytorch.md](./03_perceptron_and_pytorch.md) | `MaterialDeApoyo/Perceptron_AND_Gate.py` | Perceptrón binario en PyTorch (Compuerta AND) | `torch`, `matplotlib`, `os` | Plantilla mínima de PyTorch: reproducibilidad, `device`, `nn.Sequential`, *Early Stopping* con `min_delta`, bitácora `training_log.txt`, `best.pth`/`last.pth`. |
| [04_mlp_regresion_senoidal_pytorch.md](./04_mlp_regresion_senoidal_pytorch.md) | `MaterialDeApoyo/sin_NN.py` | MLP de 2 capas ocultas para regresión no lineal ($y = 3\sin\theta$) | `torch`, `numpy`, `matplotlib` | Estructura minimalista de red neuronal de regresión, `.view(-1, 1)`, `.detach().cpu().numpy()` y evaluación puntual. |
| [05_red_neuronal_tabular_churn_pytorch.md](./05_red_neuronal_tabular_churn_pytorch.md) | `MaterialDeApoyo/TNN_abandono.py` | Pipeline completo de clasificación binaria en PyTorch (CSV Abandono) | `torch`, `sklearn`, `pandas`, `numpy`, `matplotlib`, `seaborn` | **Referencia principal de pipeline completo:** train/val split, `DataLoader`, bucle `train()`/`eval()` con `torch.no_grad()`, *Early Stopping* en validación, curvas Train vs Val y matriz de confusión con `sns.heatmap`. |

---

## 3. Descripción Detallada de cada Referencia

### [01_regresion_lineal_ols.md](./01_regresion_lineal_ols.md)
- **Qué contiene:** Planteamiento matemático de regresión lineal simple ($y = \beta_0 + \beta_1 X + \epsilon$), solución cerrada por Mínimos Cuadrados Ordinarios (OLS), simulación de datos con ruido en `numpy`/`pandas`, cálculo de error relativo porcentual, métricas ($R^2$, MSE, RMSE) y gráficas de dispersión, recta ajustada con segmentos de residuo, homocedasticidad e histograma de residuos.
- **Útil para agentes cuando:** Necesiten escribir scripts de análisis exploratorio, verificación numérica o gráficas estadísticas limpias en `matplotlib`.

### [02_metricas_aprendizaje_supervisado.md](./02_metricas_aprendizaje_supervisado.md)
- **Qué contiene:** Definiciones y fórmulas en LaTeX de:
  1. Matriz de Confusión (TP, TN, FP / Error Tipo I, FN / Error Tipo II).
  2. Métricas de clasificación: Accuracy, Precision, Recall, Specificity y F1-Score.
  3. Curva ROC (TPR vs FPR) y AUC.
  4. Métricas de regresión: MAE, MSE, RMSE, MAPE y $R^2$ (SSR / SST).
  5. Conceptos adicionales: SSR (OLS) y Log-Loss (Entropía Cruzada Binaria).
- **Útil para agentes cuando:** Deban implementar scripts de evaluación, tablas comparativas de experimentos o redactar marco teórico y análisis de resultados con notación exacta de clase.

### [03_perceptron_and_pytorch.md](./03_perceptron_and_pytorch.md)
- **Qué contiene:** Script completo y autocontenido de un perceptrón en PyTorch (`Linear(2,1) -> Sigmoid`, `BCELoss`, `SGD`). Incluye el bloque estándar de semilla y dispositivo (`cuda`/`cpu`), función manual `compute_accuracy`, *Early Stopping* con `min_delta` y `early_stop_patience`, guardado de `best.pth` y `last.pth`, escritura de `training_log.txt` y gráfica de 2 paneles (Loss y Accuracy).
- **Útil para agentes cuando:** Requieran una estructura limpia de entrenamiento, logging a texto plano y guardado de checkpoints sin librerías pesadas.

### [04_mlp_regresion_senoidal_pytorch.md](./04_mlp_regresion_senoidal_pytorch.md)
- **Qué contiene:** Ejemplo conciso de MLP (`1 -> 64 -> 64 -> 1` con `Tanh`, `MSELoss`, `Adam`) aproximando $3\sin(\theta)$. Muestra cómo preparar tensores con `.view(-1, 1)`, pasar tensores de GPU a NumPy con `.detach().cpu().numpy()`, graficar predicción vs. valor real y probar un punto específico.
- **Útil para agentes cuando:** Necesiten un ejemplo ultra-limpio de entrenamiento e inferencia puntual en PyTorch.

### [05_red_neuronal_tabular_churn_pytorch.md](./05_red_neuronal_tabular_churn_pytorch.md)
- **Qué contiene:** El ejemplo más completo de la clase. Cubre carga de CSV, limpieza defensiva de columnas, codificación (`LabelEncoder`), partición (`train_test_split`), estandarización (`StandardScaler`), `TensorDataset`/`DataLoader`, entrenamiento por *mini-batches*, validación por época (`model.eval()`, `torch.no_grad()`), *Early Stopping* basado en `val_avg_loss` guardando `best.pt` y `last.pt`, gráficas comparativas de `Train Loss` vs `Val Loss` y `Train Accuracy` vs `Val Accuracy`, y matriz de confusión con `seaborn.heatmap`.
- **Útil para agentes cuando:** Deban estructurar flujos completos de entrenamiento/validación, reportes visuales comparativos (p. ej., análisis de *overfitting*) y matrices de confusión con el estilo visual exacto del curso.

---

## 4. Relación con el Proyecto Final (`OBJETIVO_PROYECTO.md`)

Aunque el proyecto final utiliza **YOLOv8n (`ultralytics`) + OpenCV + WebSocket + Three.js** (ver [OBJETIVO_PROYECTO.md](../OBJETIVO_PROYECTO.md)), los agentes deben aplicar las referencias de esta carpeta en los siguientes puntos:

- **Reproducibilidad y configuración de dispositivo:** Aplicar el mismo estándar de semilla (`SEED = 42`) y detección de `cuda`/`cpu` en scripts de preparación de dataset, entrenamiento en Colab e inferencia local ([03](./03_perceptron_and_pytorch.md), [05](./05_red_neuronal_tabular_churn_pytorch.md)).
- **Experimentos Base vs. Regularizado y análisis de *overfitting*:** Usar el estilo de curvas Train vs. Val y guardado de `best.pt`/`last.pt` con *Early Stopping* ([05](./05_red_neuronal_tabular_churn_pytorch.md)).
- **Evaluación y matriz de confusión:** Usar las definiciones exactas de Precision, Recall, F1 y Matriz de Confusión de [02_metricas_aprendizaje_supervisado.md](./02_metricas_aprendizaje_supervisado.md) y el estilo de visualización `sns.heatmap(..., cmap='Blues', annot=True, fmt='d')` de [05_red_neuronal_tabular_churn_pytorch.md](./05_red_neuronal_tabular_churn_pytorch.md).
- **Arquitectura de scripts en Python:** Mantener cada script (captura de frames, entrenamiento, inferencia + WebSocket) modular, directo y fácil de leer, sin sobre-ingeniería.
