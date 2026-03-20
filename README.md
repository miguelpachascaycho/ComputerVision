<div align="center">
  <h1 align="center">☕ RAPCOS Computer Vision: Real-Time Coffee Bean Detection</h1>
  <p align="center">
    <strong>Sistema optimizado de visión artificial multihilo para la detección de granos de café desde streams en tiempo real (YouTube) usando YOLOv8.</strong>
  </p>
</div>

***

## 🚀 Características Principales

- **Baja Latencia (Multihilo):** Separa la extracción de frames (lectura de red) de la inferencia (procesamiento GPU) por medio de hilos y colas, eliminando cuellos de botella.
- **Detección Dinámica:** Clasificación de múltiples granos con recuadros semánticos y paleta de colores generada dinámicamente según la clase (Verde, Rojo, Magenta, etc.).
- **Tolerancia a Hardware (Adaptabilidad):** El reproductor de video nunca se detiene. Si la red neuronal es más lenta que el video, se descartan pre-entrenamientos intermedios ("frames dropping") orgánicamente sin perder sincronización con el tiempo real.
- **Compatibilidad con Nueva Generación (RTX serie 50+):** Incluye instrucciones precisas para sortear las incompatibilidades clásicas de las tarjetas `sm_120` (ej. RTX 5060) en PyTorch estable.

---

## 🛠 Entorno y Prerrequisitos

Para evitar problemas de seguridad en **Windows Application Control** (bloqueos sobre DLLs no firmadas) y lograr compatibilidad total con nuevas tarjetas de video (arquitectura Blackwell), sigue estas instrucciones cuidadosamente.

Se recomienda usar **Python 3.12**.

### 1. Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/computer-vision.git
cd computer-vision
```

### 2. Instalar Librerías Base
Te sugerimos anclar `numpy` a la versión estable **1.26.4**, ya que versiones experimentales >2.x pueden dar errores de firmas digitales en tu antivirus o las directivas de Windows.

```bash
pip install ultralytics yt-dlp opencv-python "numpy==1.26.4"
```

### 3. Instalar PyTorch (Paso Crítico para NVIDIA RTX serie 50 y posteriores)
Si cuentas con una placa gráfica MUY reciente (como la RTX 5060, arquitectura `sm_120`), la versión estable de PyTorch (`cu124`) a menudo crashea devolviendo el error: 
*> "CUDA error: no kernel image is available for execution on the device"*

Para arreglarlo, debes descargar la versión de **Desarrollo (Nightly)** compatible con CUDA 12.8:

```bash
pip install --pre --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```
> *(Nota: Este paquete pesa ~3GB. Si tu GPU es más vieja (RTX Serie 30/40), puedes omitir el parámetro `--pre` y usar la versión estable `cu124` o `cu121`).*

---

## 💻 Uso Paso a Paso

1. Asegúrate de tener los pesos de tu red neuronal custom en la carpeta principal. Por defecto, el archivo esperado es `final.pt`.
2. Ejecuta el archivo principal optimizado.

```bash
python computer_vision_optimized.py
# (En Windows con múltiples versiones puede ser necesario usar py -3.12 computer_vision_optimized.py)
```

### 🎮 Controles en pantalla
- Mantén la visualización enfocada y presiona `Q` para cerrar la ventana y apagar los hilos de manera segura.
- Presiona `S` para tomar y guardar una captura / screenshot en alta resolución (`deteccion_X.jpg`).

---

## 🔍 Detalles Estructurales del Código

El archivo `computer_vision_optimized.py` fue modificado para proteger el hilo principal (`main_thread`). 
La red YOLO (`predict()`) realiza sus tareas dentro de un bloque `try-except` en `procesar_frames(...)` para evitar que un potencial error de núcleos CUDA corte abruptamente todo el visor. 

**Manejo de la CPU**: Si decides probar el código en una computadora **SIN** tarjeta de vídeo compatible, puedes forzar temporalmente `device = "cpu"` en la línea de declaración de dispositivo antes del loop para que los cuadritos se rendericen mediante el procesador, afectando únicamente los FPS pero manteniendo la integridad visual del sistema.

***
*Generado con orgullo para ayudar al proyecto INDES-CES / SCIFORD (2026).*
