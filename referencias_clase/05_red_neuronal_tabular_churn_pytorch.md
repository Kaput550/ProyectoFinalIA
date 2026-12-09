# Referencia 05: Pipeline Completo de Clasificación en PyTorch (Datos Tabulares / Abandono)

- **Archivo fuente original:** `MaterialDeApoyo/TNN_abandono.py`
- **Tema:** Pipeline supervisado completo de clasificación binaria en PyTorch sobre un dataset CSV (`Tasa_abandono.csv`): limpieza de datos, codificación, partición train/val, estandarización, `TensorDataset` + `DataLoader`, entrenamiento por lotes (*mini-batches*), validación por época, *Early Stopping* sobre pérdida de validación, curvas de entrenamiento vs. validación y matriz de confusión con `seaborn`.
- **Librerías utilizadas:** `numpy`, `matplotlib.pyplot`, `seaborn`, `pandas`, `scikit-learn` (`StandardScaler`, `LabelEncoder`, `train_test_split`, `accuracy_score`, `confusion_matrix`, `classification_report`), `torch`, `torch.nn`, `torch.optim`, `TensorDataset`, `DataLoader`, `os`, `random`.
- **Cuándo consultar este archivo:** Es la referencia principal del profesor para un **pipeline completo de entrenamiento y evaluación**: cómo estructurar train/val, cómo registrar y graficar `Train Loss` vs `Val Loss` y `Train Accuracy` vs `Val Accuracy`, cómo implementar *Early Stopping* sobre validación guardando `best.pt` / `last.pt`, y cómo graficar la matriz de confusión con `sns.heatmap`.

---

## Patrones y Estilo del Profesor

1. **Reproducibilidad integral:** Fijar `SEED = 42` en `torch`, `numpy`, `random` y `cuda` (`cudnn.deterministic = True`, `cudnn.benchmark = False`).
2. **Carpeta dedicada para checkpoints:** `os.makedirs("churn_models", exist_ok=True)` y guardado en `best.pt` y `last.pt`.
3. **Limpieza defensiva de columnas:** Verifica qué columnas existen antes de llamar a `df.drop(...)`.
4. **Uso estándar de `TensorDataset` y `DataLoader`:** `shuffle=True` en entrenamiento y `shuffle=False` en validación.
5. **Separación clara de fases en cada época:**
   - Entrenamiento: `model.train()` + actualización de pesos por *batch*.
   - Validación: `model.eval()` + `with torch.no_grad():` sin calcular gradientes.
6. **Early Stopping basado en `val_avg_loss`:** Guarda `best.pt` únicamente cuando mejora la pérdida de validación y detiene el ciclo al alcanzar `patience`.
7. **Gráficas comparativas Train vs. Val:** Dos subgráficas lado a lado (`figsize=(12, 5)`): Pérdida (`Train Loss` vs `Val Loss`) y Exactitud (`Train Accuracy` vs `Val Accuracy`), con `plt.grid(False)`, `plt.legend()` y `plt.tight_layout()`.
8. **Matriz de confusión con `seaborn`:** `sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, xticklabels=..., yticklabels=...)`, `xlabel='Predicción'`, `ylabel='Actual'`.

> **Nota técnica para agentes:** En el código original del profesor se llama `StandardScaler().fit_transform(...)` por separado para `X_train` y `X_cal`. En proyectos reales/finales, conviene ajustar (`fit_transform`) solo en entrenamiento y aplicar `transform` en validación/prueba para evitar fuga de datos (*data leakage*), manteniendo el resto del estilo simple del profesor.

---

## Código de Referencia Completo

```python
# Importar librerías
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd  # Procesamiento de datos, CSV
from sklearn.preprocessing import StandardScaler, LabelEncoder  # Estandarización, Codificado
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import random

# Reproducibilidad
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Directorio
os.makedirs("churn_models", exist_ok=True)

# Cargar base de datos
df = pd.read_csv("Tasa_abandono.csv")

# Filtrar características
columnas_a_eliminar = ['Fila', 'IDCliente', 'Apellido']
columnas_existentes = [col for col in columnas_a_eliminar if col in df.columns]

if columnas_existentes:
    df.drop(columns=columnas_existentes, inplace=True)
    print(f"Características eliminadas: {columnas_existentes}")
else:
    print("Aviso: Ninguna de las columnas a eliminar existe en el DataFrame.")

# Codificado de variables categóricas
df['País'] = LabelEncoder().fit_transform(df.País)
df['Género'] = LabelEncoder().fit_transform(df.Género)

# Distinción de entradas - salidas
X = df.drop('Baja', axis=1)
y = df.Baja

# Conjunto de datos
X_train, X_cal, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Estandarización de los datos
X_train_scaled = StandardScaler().fit_transform(X_train)
X_val_scaled = StandardScaler().fit_transform(X_cal)

# Formato de datos: Tensores de tipo float32
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

# Dataset y DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# Modelo predictor
churn_model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 6),
    nn.ReLU(),
    nn.Linear(6, 1),
    nn.Sigmoid()
)

# Definir la función de pérdida (Binary Cross Entropy) y el optimizador (Adam)
criterion = nn.BCELoss()
optimizer = optim.Adam(churn_model.parameters(), lr=0.001)

# Hiperparámetros del paro anticipado
best_loss = float('inf')
patience = 15
counter = 0

# Variables de seguimiento
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

# Entrenamiento
epochs = 100

for epoch in range(epochs):
    churn_model.train()
    epoch_losses = []
    all_preds = []
    all_labels = []

    for batch_X, batch_y in train_loader:
        outputs = churn_model(batch_X)
        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_losses.append(loss.item())

        # Para accuracy
        preds = (outputs > 0.5).float()
        all_preds.extend(preds.detach().numpy())
        all_labels.extend(batch_y.detach().numpy())

    # Cálculo por época
    avg_loss = np.mean(epoch_losses)
    acc = accuracy_score(all_labels, all_preds)

    train_losses.append(avg_loss)
    train_accuracies.append(acc)

    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {acc:.4f}")

    # Evaluación en validación
    churn_model.eval()
    val_epoch_losses = []
    val_preds = []
    val_labels = []

    with torch.no_grad():
        for val_X, val_y in val_loader:
            val_outputs = churn_model(val_X)
            val_loss = criterion(val_outputs, val_y)
            val_epoch_losses.append(val_loss.item())

            val_pred = (val_outputs > 0.5).float()
            val_preds.extend(val_pred.numpy())
            val_labels.extend(val_y.numpy())

    val_avg_loss = np.mean(val_epoch_losses)
    val_acc = accuracy_score(val_labels, val_preds)

    val_losses.append(val_avg_loss)
    val_accuracies.append(val_acc)

    print(f"Val Loss: {val_avg_loss:.4f} - Val Accuracy: {val_acc:.4f}")

    # Early stopping basado en val_loss
    if val_avg_loss < best_loss:
        best_loss = val_avg_loss
        torch.save(churn_model.state_dict(), "churn_models/best.pt")
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            print(f"Early stopping en la época {epoch+1}")
            break

# Guardar último modelo
torch.save(churn_model.state_dict(), "churn_models/last.pt")

# Gráficas
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.title("Perdida")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(False)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label="Train Accuracy")
plt.plot(val_accuracies, label="Val Accuracy")

plt.title("Exactitud")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(False)
plt.legend()

plt.tight_layout()
plt.show()

# Modo evaluación
churn_model.eval()

with torch.no_grad():
    y_test_pred = churn_model(X_val_tensor)
    y_test_pred_class = (y_test_pred > 0.5).float()

# Convertir a NumPy
y_true = y_val_tensor.numpy()
y_pred = y_test_pred_class.numpy()

# Matriz de confusión
cm = confusion_matrix(y_true, y_pred)

# Visualización
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Continúa', 'Baja'],
            yticklabels=['Continúa', 'Baja'])
plt.xlabel('Predicción')
plt.ylabel('Actual')
plt.title('Matriz de confusión')
plt.tight_layout()
plt.show()
```
