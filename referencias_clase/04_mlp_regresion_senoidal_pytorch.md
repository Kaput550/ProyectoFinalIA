# Referencia 04: MLP en PyTorch para Regresión No Lineal (Función Senoidal)

- **Archivo fuente original:** `MaterialDeApoyo/sin_NN.py`
- **Tema:** Aproximación de la función no lineal $y = 3 \sin(\theta)$ mediante un Perceptrón Multicapa (MLP) de 2 capas ocultas con activación `Tanh`, pérdida `MSELoss` y optimizador `Adam`.
- **Librerías utilizadas:** `torch`, `torch.nn`, `torch.optim`, `numpy`, `matplotlib.pyplot`.
- **Cuándo consultar este archivo:** Cuando se necesite un ejemplo minimalista de red neuronal para regresión en PyTorch, uso de `.view(-1, 1)` para dar forma a tensores 1D, conversión de salidas de GPU a NumPy (`.detach().cpu().numpy()`) y comparación visual de curva real vs. aproximada.

---

## Patrones y Estilo del Profesor

1. **Mismo bloque de reproducibilidad y dispositivo:** `seed = 42` y `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
2. **Preparación de tensores 1D a 2D:** Uso de `.view(-1, 1).to(device)` con `dtype=torch.float32`.
3. **Modelo compacto con `nn.Sequential`:** Dos capas ocultas de 64 neuronas con `nn.Tanh()` y capa lineal de salida sin activación (propio de regresión).
4. **Impresión de arquitectura:** `print(model)` tras moverlo al dispositivo.
5. **Extracción segura para graficar:** `model(X).detach().cpu().numpy()` para llevar predicciones de tensor (posiblemente en CUDA) a NumPy.
6. **Evaluación puntual simple:** Inferencia de un dato de prueba (`x_test`) y comparación directa con el valor analítico real.

> **Nota técnica para agentes:** En el código original del profesor, `x_test` al final no incluye `.to(device)`. Si el script se ejecuta en GPU (`cuda`), asegurarse de usar `.to(device)` en `x_test` y envolver la inferencia en `with torch.no_grad():` para evitar errores de dispositivo.

---

## Código de Referencia Completo

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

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

# Datos
A = 3
f = 1
theta = np.arange(-180, 180.1, 0.1)
y = A * np.sin(np.radians(f * theta))

X = torch.tensor(theta, dtype=torch.float32).view(-1, 1).to(device)
Y = torch.tensor(y, dtype=torch.float32).view(-1, 1).to(device)

# Modelo: MLP con 2 capas ocultas
# Red neuronal
MLP = nn.Sequential(
    nn.Linear(1, 64),
    nn.Tanh(),
    nn.Linear(64, 64),
    nn.Tanh(),
    nn.Linear(64, 1)
)

# Cargar modelo en el dispositivo
model = MLP.to(device)
print(model)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Entrenamiento
epochs = 1500
losses = []
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, Y)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

# Gráficas
plt.figure()
plt.plot(theta, y, '--k', label="y Real")
plt.plot(theta, model(X).detach().cpu().numpy(), 'r', label="y Aproximada")

plt.title("Función Senoidal")
plt.legend()
plt.show()

plt.figure()
plt.plot(losses)
plt.title("Loss durante el entrenamiento")
plt.show()

# Evaluación del modelo
x_test = torch.tensor([[45.0]], dtype=torch.float32)  # grados
y_pred = model(x_test).item()

# Valor real
A = 3
f = 1
y_real = A * np.sin(np.radians(f * x_test.item()))

print(f"Entrada (θ): {x_test.item()} grados")
print(f"Predicción (y): {y_pred:.4f}")
print(f"Valor real y = 3*sin(θ): {y_real:.4f}")
```
