<img width="285" height="161" alt="image" src="https://github.com/user-attachments/assets/b7692f7b-cbf3-49ee-8ee3-8546471b6331" />



# Tarea 2: Aprendizaje Distribuido para Computer Vision

**LEAD University**


**Profesor:** Johansell Villalobos Cubillo


**Estudiante:** Luis Gabriel Corrales Mora


**Fecha:** Junio, 2026

---

## Descripción

Clasificación de imágenes del dataset *Wonders of the World* (12 clases, 3 846 imágenes) usando una CNN implementada con **JAX** y **Flax NNX**, entrenada sobre GPU Tesla T4 en Google Colab. El proyecto incluye experimentos de batch size, learning rate, tamaño de red, grid search de hiperparámetros y análisis de precisión numérica (float32 / bfloat16 / float16).

---

## Estructura del repositorio

```
.
├── Tarea2_Aprendizaje_Distribuido.ipynb   # Notebook principal (Google Colab)
├── README.md                              # Este archivo
└── Tarea2_Informe_Final.docx              # Informe en Word con resultados completos
```

---

## Requisitos

| Componente | Versión usada |
|---|---|
| Python | 3.10+ |
| JAX | 0.7.2 (CUDA 12) |
| Flax NNX | instalado con `flax` |
| Optax | última versión estable |
| NumPy | cualquier versión compatible |
| Pillow | cualquier versión compatible |
| scikit-learn | cualquier versión compatible |
| matplotlib / seaborn | cualquier versión compatible |
| kagglehub | última versión estable |
| Acelerador | GPU (Tesla T4 o superior) o TPU |

---

## Instrucciones de ejecución

### 1. Abrir en Google Colab

1. Subir `Tarea2_Aprendizaje_Distribuido.ipynb` a Google Colab.
2. Activar la GPU: **Runtime → Change Runtime Type → GPU** (T4 recomendado).
3. Ejecutar todas las celdas en orden con **Runtime → Run all**.

### 2. Configurar acceso a Kaggle

El dataset se descarga automáticamente con `kagglehub`. Si Colab lo requiere, autentícate primero:

```python
from google.colab import files
files.upload()  # Sube tu kaggle.json con las credenciales
```

O bien configura las variables de entorno antes de ejecutar la celda de descarga:

```python
import os
os.environ["KAGGLE_USERNAME"] = "tu_usuario"
os.environ["KAGGLE_KEY"]      = "tu_api_key"
```

### 3. Verificar el acelerador

La celda 2 del notebook verifica automáticamente el dispositivo:

```python
import jax
print(jax.devices())        # [CudaDevice(id=0)]
print(jax.default_backend()) # gpu
```

### 4. Ejecución local (opcional)

Si se desea ejecutar fuera de Colab, instalar las dependencias:

```bash
pip install "jax[cuda12]" flax optax kagglehub matplotlib seaborn scikit-learn Pillow tqdm
```

> **Nota:** `jax[cuda12]` requiere CUDA 12 instalado en el sistema. Para CPU usar `pip install jax` (más lento).

---

## Configuración del experimento

| Parámetro | Valor por defecto |
|---|---|
| Resolución de imagen | 64 × 64 × 3 |
| Normalización | Z-score por canal |
| División del dataset | 70 % train / 15 % val / 15 % test |
| Semilla aleatoria | 42 |
| Épocas (base) | 25 |
| Épocas (experimentos) | 20 |
| Épocas (modelo final) | 30 |

---

## Resultados principales

### Mejor configuración (Grid Search)

| Hiperparámetro | Valor |
|---|---|
| Learning Rate | 1 × 10⁻³ |
| Batch Size | 64 |
| Num Filters | 32 |
| Dense Size | 256 |
| **Exactitud de prueba** | **78.82 %** |
| Throughput | 3 232 img/s |

### Comparativa de experimentos

| Experimento | Mejor resultado | Valor |
|---|---|---|
| Batch size | BS = 32 | Acc = 74.13 % |
| Learning rate | LR = 1e-4 | Acc = 83.51 % |
| Tamaño de red | Medium (64f / 256d) | Acc = 73.44 % |
| Precisión numérica | float32 | Acc = 80.21 % |
| **Modelo final** | LR=1e-3, BS=64, 32f/256d | **Acc = 80.00 %** |

---

## Arquitectura del modelo

```
Input (64×64×3)
  └─ Conv(F) → BatchNorm → ReLU → MaxPool(2×2)
  └─ Conv(2F) → BatchNorm → ReLU → MaxPool(2×2)
  └─ Conv(4F) → BatchNorm → ReLU → MaxPool(2×2)
  └─ Flatten
  └─ Linear(dense_size) → ReLU → Dropout(0.3)
  └─ Linear(12)   ← salida (logits por clase)
```

F = `num_filters` (32 en la configuración óptima)

---

## Notas importantes

- La primera época es más lenta por el overhead de compilación JIT de XLA; las siguientes son significativamente más rápidas.
- `float16` fue estable en esta escala de modelo, pero en redes más grandes requeriría `GradScaler` para evitar underflow.
- Google Colab desconecta la sesión tras ~12 horas con GPU; se recomienda guardar checkpoints si se amplía el número de épocas.
- El throughput reportado en `best_config` (3 232 img/s) corresponde al Grid Search (10 épocas); el throughput del entrenamiento final (3 878 img/s) es mayor porque se midió en la fase de evaluación.
