# Referencia 03: Perceptrón en PyTorch (Compuerta AND) — Early Stopping, Logs y Checkpoints

- **Archivo fuente original:** `MaterialDeApoyo/Perceptron_AND_Gate.py`
- **Tema:** Implementación base de un perceptrón binario en PyTorch para la compuerta lógica AND, incluyendo reproducibilidad, detección de GPU/CPU, paro anticipado (*Early Stopping*), guardado de pesos (`best.pth` y `last.pth`), bitácora de entrenamiento (`training_log.txt`) y gráficas de evolución.
- **Librerías utilizadas:** `torch`, `torch.nn`, `torch.optim`, `matplotlib.pyplot`, `os`.
- **Cuándo consultar este archivo:** Cuando se necesite la plantilla base de estilo del profesor para PyTorch: bloque de reproducibilidad, selección automática de dispositivo (`cuda`/`cpu`), estructura de bucle de entrenamiento, paro anticipado con `min_delta` y `patience`, registro en archivo de log, y guardado de mejor/último checkpoint.

---

## Patrones y Estilo del Profesor

1. **Bloque estándar de reproducibilidad:** Semilla `seed = 42` para `torch` y `cuda`, con `cudnn.deterministic = True` y `cudnn.benchmark = False`.
2. **Selección de dispositivo:** `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` e impresión del dispositivo activo.
3. **Arquitectura simple con `nn.Sequential`:** Evita crear clases `nn.Module` complejas cuando la red es una secuencia directa de capas.
4. **Early Stopping manual y transparente:** Variables explícitas (`early_stop_patience`, `min_delta`, `best_loss`, `epochs_no_improve`) con `break` al superar la paciencia.
5. **Checkpoints duales:** Guarda `best.pth` cada vez que mejora la pérdida y `last.pth` al finalizar el entrenamiento mediante `torch.save(model.state_dict(), ...)`.
6. **Logging sencillo:** Archivo de texto plano `training_log.txt` (se borra si ya existe al iniciar) e impresión en consola cada `100` épocas.
7. **Visualización en 2 paneles:** `plt.figure(figsize=(10, 4))` con `plt.subplot(1, 2, 1)` para pérdida y `plt.subplot(1, 2, 2)` para exactitud, cerrando con `plt.tight_layout()` y `plt.show()`.

---

## Código de Referencia Completo

```python
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os

# Semilla de reproducibilidad
seed = 42
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Configurar dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {device}")

# Datos de entrada y salida
input_AND = torch.tensor([[0, 0],
                          [0, 1],
                          [1, 0],
                          [1, 1]], dtype=torch.float32).to(device)

output_AND = torch.tensor([[0],
                           [0],
                           [0],
                           [1]], dtype=torch.float32).to(device)

# Red neuronal
perceptron_2in1out = nn.Sequential(
    nn.Linear(2, 1),
    nn.Sigmoid()
)

# Cargar modelo en el dispositivo
net_AND = perceptron_2in1out.to(device)

# Pérdida y optimizador
criterion = nn.BCELoss()
optimizer = optim.SGD(net_AND.parameters(), lr=0.1)

# Hiperparámetros del paro anticipado
early_stop_patience = 15
min_delta = 1e-6  # Mejora mínima
best_loss = float('inf')
epochs_no_improve = 0
max_epochs = 5000

# Historial para gráficas
loss_history = []
acc_history = []

# Preparar archivo log
log_file = "training_log.txt"
if os.path.exists(log_file):
    os.remove(log_file)

def compute_accuracy(outputs, targets):
    preds = torch.zeros_like(outputs)
    preds[outputs > 0.5] = 1.0

    comparison = preds == targets
    correct_predictions = comparison.sum().item()

    total_predictions = targets.numel()
    accuracy = correct_predictions / total_predictions

    return accuracy

# Entrenamiento
for epoch in range(max_epochs):
    net_AND.train()

    outputs = net_AND(input_AND)
    loss = criterion(outputs, output_AND)  # Predicciones vs Reales
    acc = compute_accuracy(outputs, output_AND)  # Predicciones vs Reales

    optimizer.zero_grad()  # Limpiar los gradientes
    loss.backward()  # Cálculo del gradiente
    optimizer.step()  # Actualización de los pesos por SGD

    # Registro del desempeño
    loss_history.append(loss.item())
    acc_history.append(acc)

    # Archivo log
    with open(log_file, "a") as f:
        f.write(f"Epoch {epoch}, Loss: {loss.item():.6f}, Accuracy: {acc:.4f}\n")

    # Guardar mejor modelo
    if loss.item() < best_loss - min_delta:
        best_loss = loss.item()
        epochs_no_improve = 0
        torch.save(net_AND.state_dict(), "best.pth")
    else:
        epochs_no_improve += 1

    # Imprimir cada 100 épocas
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}, Acc: {acc:.4f}")

    # Paro anticipado
    if epochs_no_improve >= early_stop_patience:
        print(f"\nParo anticipado en época {epoch}. Mejor pérdida: {best_loss:.6f}")
        break

# Guardar últimos pesos
torch.save(net_AND.state_dict(), "last.pth")

# Graficar evolución de pérdida y accuracy
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(loss_history, label="Loss")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.title("Evolución de la perdida")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(acc_history, label="Accuracy")
plt.xlabel("Épocas")
plt.ylabel("Accuracy")
plt.title("Evolución de la exactitud")
plt.legend()
plt.tight_layout()
plt.show()

predictions = net_AND(input_AND)
binary_predictions = (predictions > 0.5).int()

print(f'Entradas:\n {input_AND}')
print(f'Salidas:\n {binary_predictions}')
```
