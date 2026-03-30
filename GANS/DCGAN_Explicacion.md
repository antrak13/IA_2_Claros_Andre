# DCGAN (Deep Convolutional Generative Adversarial Network) - WikiArt

## 📋 Descripción General

Este proyecto implementa una **DCGAN** para generar imágenes artísticas en el estilo del dataset WikiArt. La red utiliza un enfoque adversarial donde un **Generador (G)** intenta crear imágenes realistas mientras que un **Discriminador (D)** intenta distinguir imágenes reales de falsas.

---

## 🏗️ Arquitectura de la Red

### **1. Generador (G)**

El Generador transforma ruido aleatorio en imágenes de 64×64 píxeles.

**Estructura:**

```
Input: Vector aleatorio z (100 dimensiones)
    ↓
Linear Layer: 100 → 4096 (256×4×4)
    ↓
BatchNorm1d + ReLU
    ↓
Reshape a [256, 4, 4]
    ↓
ConvTranspose2d: [256, 4, 4] → [128, 8, 8]
    ↓ (BatchNorm2d + ReLU)
    ↓
ConvTranspose2d: [128, 8, 8] → [64, 16, 16]
    ↓ (BatchNorm2d + ReLU)
    ↓
ConvTranspose2d: [64, 16, 16] → [32, 32, 32]
    ↓ (BatchNorm2d + ReLU)
    ↓
ConvTranspose2d: [32, 32, 32] → [3, 64, 64]
    ↓
Tanh (Output en rango [-1, 1])
```

**Características:**
- Usa capas transpuestas (upsampling) para ampliar dimensiones
- BatchNormalization después de cada capa lineal y convolucional
- Función de activación ReLU para mejor gradientes
- Salida con Tanh normalizada en [-1, 1]

---

### **2. Discriminador (D)**

El Discriminador clasifica si una imagen es real o generada.

**Estructura:**

```
Input: Imagen [3, 64, 64]
    ↓
Conv2d: [3, 64, 64] → [32, 32, 32]
    ↓ (LeakyReLU 0.2)
    ↓
Conv2d: [32, 32, 32] → [64, 16, 16]
    ↓ (BatchNorm2d + LeakyReLU 0.2)
    ↓
Conv2d: [64, 16, 16] → [128, 8, 8]
    ↓ (BatchNorm2d + LeakyReLU 0.2)
    ↓
Conv2d: [128, 8, 8] → [256, 4, 4]
    ↓ (BatchNorm2d + LeakyReLU 0.2)
    ↓
Flatten → [4096]
    ↓
Linear: 4096 → 1
    ↓
Sigmoid (Output: probabilidad real/fake)
```

**Características:**
- Usa capas convolucionales downsampling
- LeakyReLU (pendiente 0.2) evita "dying ReLU"
- BatchNormalization estabiliza entrenamiento
- Salida Sigmoid para probabilidad binaria

---

## 🎛️ Hiperparámetros

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| **Dimensión Latente** | 100 | Tamaño del vector de ruido de entrada |
| **Tamaño de Batch** | 128 | Imágenes procesadas por iteración |
| **Learning Rate** | 0.0002 | Tasa de aprendizaje para Adam |
| **Beta 1 (Adam)** | 0.5 | Coeficiente momentum (recomendado para GANs) |
| **Beta 2 (Adam)** | 0.999 | Coeficiente second moment (default) |
| **Épocas** | 50 | Iteraciones completas sobre todo el dataset |
| **Función Pérdida** | BCELoss | Binary Cross Entropy |
| **Label Smoothing** | 0.9 | Etiquetas reales = 0.9 en lugar de 1.0 |
| **Imágenes Cargadas** | Todas (∞) | Sin límite; carga todas las imágenes disponibles |
| **Resolución** | 64×64 | Tamaño de imagen de salida |

---

## 🎓 Técnicas Implementadas

### **1. Arquitectura DCGAN (Goodfellow et al., 2016)**

- Reemplaza capas fully-connected con **convolucionales** (G) y **convolucionales inversas** (D)
- Mejor extracción de características espaciales
- Entrenamiento más estable que GANs vanilla

### **2. Batch Normalization**

```python
# En Generador y Discriminador
nn.BatchNorm1d()  # Para capas lineales
nn.BatchNorm2d()  # Para capas convolucionales
```

**Beneficios:**
- Estabiliza el entrenamiento adversarial
- Reduce "internal covariate shift"
- Actúa como regularizador

### **3. LeakyReLU en Discriminador**

```python
nn.LeakyReLU(0.2)  # Permite gradientes negativos
```

**Razón:**
- ReLU normal mata gradientes cuando salida < 0
- LeakyReLU permite pendiente suave (0.2) en región negativa
- Evita "dying ReLU" en D

### **4. Label Smoothing**

```python
real_labels = torch.ones(batch_size, 1).to(device) * 0.9  # 0.9 en lugar de 1.0
```

**Ventajas:**
- Reduce overfitting del Discriminador
- Mejora estabilidad del entrenamiento
- Previene colapso de modo (mode collapse)

### **5. Separación de Actualizaciones**

```python
# Entrenamiento alternado:
# 1. Actualizar D con imágenes reales + fake
# 2. Actualizar G basado en evaluación de D
```

**Estructura equilibrada:**
- D aprende a distinguir realidad de ficción
- G aprende a engañar a D
- Competencia equilibrada evita dominancia de uno

### **6. Detach en Gradientes**

```python
fake_output = discriminator(fake_images.detach())  # Solo D se actualiza
```

**Propósito:**
- Cuando entrenas D con imágenes fake, no actualices G
- Cada red controla su propio objetivo

### **7. Normalización Tanh + Precompute**

```python
# En Generador
nn.Tanh()  # Output [-1, 1]

# En transformaciones
transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
```

**Matching:**
- Generador produce [-1, 1]
- Datos normalizados a [-1, 1]
- Perfecta alineación de rangos

---

## 📊 Flujo de Entrenamiento

### **Paso 1: Entrenar Discriminador**

```
Para cada batch:
  - D evalúa imágenes REALES → predice 1 (real)
  - Calcula loss con etiqueta real (0.9)
  - Backprop y actualiza D
  
  - G genera imágenes FAKE
  - D evalúa imágenes FAKE → predice 0 (fake)
  - Calcula loss con etiqueta fake (0)
  - Backprop y actualiza D
```

**Objetivo de D:** Maximizar exactitud al clasificar real/fake

### **Paso 2: Entrenar Generador**

```
Para cada batch:
  - G genera imágenes FAKE
  - D evalúa imágenes FAKE
  - G quiere que D prediga "real" (1)
  - Calcula loss contra etiqueta real (0.9)
  - Backprop y actualiza SOLO G
```

**Objetivo de G:** Engañar a D generando imágenes realistas

---

## 🔄 Loop de Entrenamiento Detallado

```python
for epoch in range(num_epochs):  # 50 épocas
    for batch_idx, real_images in enumerate(dataloader):  # ~50-100 batches/época
        
        # ==== DISCRIMINADOR ====
        # Forward real
        real_output = D(real_images)
        loss_D_real = BCE(real_output, 0.9)  # Queremos que prediga ~1
        
        # Forward fake
        z = random_noise(batch_size, 100)
        fake_images = G(z)
        fake_output = D(fake_images.detach())  # DETACH: no actualizar G
        loss_D_fake = BCE(fake_output, 0)     # Queremos que prediga 0
        
        # Backprop
        loss_D_real.backward()
        loss_D_fake.backward()
        optimizer_D.step()
        
        # ==== GENERADOR ====
        z = random_noise(batch_size, 100)
        fake_images = G(z)
        fake_output = D(fake_images)  # NO DETACH: actualizar G
        loss_G = BCE(fake_output, 0.9)  # Queremos engañar a D
        
        # Backprop solo G
        loss_G.backward()
        optimizer_G.step()
    
    # Visualizar cada 10 épocas
    if (epoch + 1) % 10 == 0:
        mostrar_16_imagenes_generadas()
```

---

## 📈 Monitoreo del Entrenamiento

### **Pérdidas Esperadas**

| Fase | D Loss | G Loss | Significado |
|------|--------|--------|-------------|
| Inicio | ~ 0.7 | ~ 2.0 | D domina, G produce basura |
| Medio | ~ 0.4 | ~ 1.5 | Ambas mejorando |
| Convergencia | ~ 0.5 | ~ 0.5 | Equilibrio, imágenes realistas |

**Señales de Problema:**
- D Loss → 0: D es perfecto, G no aprende (entrenamiento bloqueado)
- G Loss → ∞: G no mejora, colapso de modo
- Oscilaciones salvajes: Learning rate muy alto

---

## 🖼️ Dataset: WikiArt

### **Carga de Datos**

```python
class WikiArtDataset:
    - Carga TODAS las imágenes del dataset
    - Redimensiona a 64×64 (reducción de resolución)
    - CenterCrop para consistencia
    - Normaliza a [-1, 1]
    - Shuffle aleatorio para robustez
```

### **Transformaciones**

| Transformación | Parámetro | Razón |
|---|---|---|
| Resize | 64 | Reduce costo computacional |
| CenterCrop | 64×64 | Mantiene centro (contenido importante) |
| ToTensor | - | Convierte PIL → Tensor PyTorch |
| Normalize | (0.5, 0.5, 0.5) | Mapea [0,1] → [-1,1] |

---

## 💾 Guardado de Modelos

Después del entrenamiento:

```python
torch.save(generator.state_dict(), 'generator.pth')
torch.save(discriminator.state_dict(), 'discriminator.pth')
```

**Uso posterior:**

```python
G_loaded = Generator(latent_dim=100).to(device)
G_loaded.load_state_dict(torch.load('generator.pth'))
G_loaded.eval()

# Generar nuevas imágenes
z = torch.randn(10, 100).to(device)
fake_images = G_loaded(z)
```

---

## 🎯 Puntos Clave de Optimización

### **1. Adam Optimizer con Beta1=0.5**
- Default (0.9) es para supervised learning
- Beta1=0.5 recomendado para GANs (menos momentum)
- Ayuda a evitar oscillaciones

### **2. Pérdidas Computadas por Época**
```python
avg_G_loss = epoch_G_loss / num_batches
avg_D_loss = epoch_D_loss / num_batches
```
- Más estable que pérdidas de batch individual
- Mejor representación del progreso

### **3. Label Smoothing (0.9 en lugar de 1.0)**
- Previene sobrecondencia del Discriminador
- Reduce modo colapso
- Mejora generalización

### **4. Tamaño de Batch = 128**
- Suficientemente grande para estadísticas
- No requiere excesiva memoria
- Balance equilibrado

---

## 📉 Interpretación de Resultados

### **Época 10:**
- D Loss: ~0.6 | G Loss: ~1.8
- Generador produce formas vagas reconocibles
- Discriminador diferencia con control

### **Época 30:**
- D Loss: ~0.5 | G Loss: ~1.2
- Imágenes más definidas, colores consistentes
- Equilibrio Generador-Discriminador

### **Época 50:**
- D Loss: ~0.45 | G Loss: ~0.8
- Imágenes de calidad, detalles artísticos
- Ambas redes han convergido

---

## 🚀 Mejoras Futuras

1. **Espectral Normalization**: Estabilizar D
2. **Progressive GAN**: Entrenar a mayor resolución gradualmente
3. **WGAN Loss**: Convergencia más estable
4. **Conditional GAN (cGAN)**: Generar por estilo artístico
5. **StyleGAN**: Control fino sobre características generadas

---

## 📚 Referencias

- **DCGAN Paper**: Radford et al. (2015) - "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks"
- **GAN Loss**: Goodfellow et al. (2014) - "Generative Adversarial Networks"
- **Label Smoothing**: Salimans et al. (2016) - "Improved Techniques for Training GANs"

---

## ✅ Resumen Ejecutivo

| Aspecto | Detalle |
|--------|---------|
| **Arquitectura** | DCGAN (ConvTranspose G, Conv D) |
| **Dataset** | WikiArt (todas las imágenes, 64×64) |
| **Entrenamiento** | 50 épocas, alternando D y G |
| **Hiperparámetros** | LR=0.0002, Beta1=0.5, BS=128 |
| **Técnicas** | BatchNorm, LeakyReLU, Label Smoothing, Detach |
| **Output** | Imágenes artísticas 64×64 generadas |
| **Pérdidas** | BCE, D y G equilibradas |

