import cv2
import torch
from ultralytics import YOLO
import yt_dlp
import numpy as np
import time
import threading
import queue


def obtener_stream_url(url_youtube, calidad="worst"):
    """
    Obtiene URL directa del stream de YouTube de manera robusta.
    Prioriza streams de menor resolución para reducir latencia.
    """
    # Aseguramos de solicitar formatos mp4 que incluyan ambos canales para no romper OpenCV (vcodec y acodec).
    ydl_opts = {
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'quiet': True,
        'no_warnings': True,
        'extract_flat': False,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url_youtube, download=False)
            
            url = info.get('url')
            if not url:
                # Si yt-dlp no provee la URL general por defecto en esta versión, la buscamos activamente
                # Descartamos estricamente cualquier formato que NO tenga video (vcodec == 'none') 
                # porque hace que OpenCV (cap.read()) se cuelgue infinitamente al tener dimensiones 0x0.
                formatos_con_video = [f for f in info.get('formats', []) if f.get('vcodec') and f.get('vcodec') != 'none']
                if not formatos_con_video:
                    raise ValueError("No se encontraron formatos de vídeo con imagen")
                
                # Ordenar para mayor calidad: la resolución original más grande disponible (hasta 1080p o similar)
                formatos_con_video.sort(key=lambda x: x.get('height') or 0, reverse=True)
                url = formatos_con_video[0]['url']
                
            return url
    except Exception as e:
        print(f"Error obteniendo stream: {e}")
        return None


def procesar_frames(frame_queue, result_queue, modelo, device, stop_event):
    while not stop_event.is_set():
        try:
            # Obtener frame de la cola con timeout
            frame = frame_queue.get(timeout=0.1)

            # Inferencia de ALTA RESOLUCIÓN: imgsz=1024 evita que los granos pequeños del fondo se pierdan al reducir el video. 
            # - conf=0.15: Permite detecciones de menor confianza (más falsos positivos pero más granos).
            # - iou=0.6: Permite que las cajas de los granos se superpongan entre sí sin eliminarlas.
            # Desactivamos half=True (FP16) porque algunas versiones de PyTorch carecen de los kernels 
            # FP16 compilados para arquitecturas muy nuevas (como la RTX 5060), causando el error "no kernel image".
            results = modelo.predict(frame, imgsz=1024, conf=0.15, iou=0.6, verbose=False, half=False)

            # Poner resultados en cola
            result_queue.put((frame, results))

        except queue.Empty:
            continue
        except Exception as e:
            print(f"Error en procesamiento: {e}")
            break


def detectar_en_tiempo_real(url_youtube, modelo_path="yolov8n.pt"):

    print("🚀 Iniciando detección optimizada en tiempo real...")
    print(f"📺 URL: {url_youtube}")
    print(f"🤖 Modelo: {modelo_path}")

    # Obtener URL del stream
    stream_url = obtener_stream_url(url_youtube, calidad="worst")
    if not stream_url:
        print("❌ Error: No se pudo obtener el stream")
        return

    print(f"✅ Stream obtenido: {stream_url[:50]}...")

    # Configurar dispositivo
    # Forzado a CPU temporalmente porque la versión actual de PyTorch choca con la RTX 5060 (sm_120).
    # Cuando se actualice a CUDA 12.8, puedes volver a poner: device = "cuda" if torch.cuda.is_available() else "cpu"
    device = "cuda"
    if device == "cuda":
        torch.cuda.empty_cache()
        print(f"🎮 GPU detectada: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ Usando CPU - instala CUDA para mejor rendimiento")

    # Cargar modelo con configuración optimizada
    modelo = YOLO(modelo_path)
    modelo.to(device)

    # Configurar captura de video con buffer mínimo
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        print("❌ Error: No se pudo abrir el stream de video")
        return

    # Configurar propiedades para mínima latencia
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Obtener propiedades del video
    ancho_original = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto_original = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_original = cap.get(cv2.CAP_PROP_FPS)

    print(f"📹 Resolución: {ancho_original}x{alto_original} @ {fps_original:.1f} FPS")

    # Configurar procesamiento multi-hilo
    frame_queue = queue.Queue(maxsize=2)  # Buffer pequeño
    result_queue = queue.Queue(maxsize=2)
    stop_event = threading.Event()

    # Iniciar hilo de procesamiento
    processing_thread = threading.Thread(
        target=procesar_frames,
        args=(frame_queue, result_queue, modelo, device, stop_event)
    )
    processing_thread.start()

    # Variables de control
    frames_procesados = 0
    frames_inferidos = 0
    fps_contador = []
    fps_promedio = 0.0  # Inicializar fps_promedio para evitar errores
    ultima_vez = time.time()
    ultimos_resultados = None  # Almacenar las ultimas detecciones para evitar parpadeos

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Fin del stream o error de lectura")
                break

            frames_procesados += 1

            # Procesar el frame a la máxima velocidad que permita el hardware (caída adaptativa)
            # Si el hardware (ej. GPU) procesa más rápido, inferirá más frames.
            try:
                frame_queue.put_nowait(frame.copy())
            except queue.Full:
                pass  # Cola llena, saltar frame orgánicamente

            # Obtener resultados de inferencia si disponibles
            resultados_disponibles = False
            try:
                frame_original, results = result_queue.get_nowait()
                ultimos_resultados = results[0]
                resultados_disponibles = True
                frames_inferidos += 1
            except queue.Empty:
                pass

            frame_anotado = frame.copy()

            if ultimos_resultados is not None:
                # Dibujar las detecciones más recientes en el frame actual para evitar parpadeos
                for box in ultimos_resultados.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    nombre_clase = modelo.names[cls]
                    
                    # Paleta de colores atractiva dependiendo de la clase
                    colores = [
                        (0, 255, 0),     # Verde (B, G, R)
                        (0, 0, 255),     # Rojo
                        (255, 0, 0),     # Azul
                        (0, 255, 255),   # Amarillo
                        (255, 0, 255),   # Magenta
                        (255, 255, 0),   # Cyan
                        (128, 0, 128),   # Púrpura
                        (0, 165, 255),   # Naranja
                        (255, 255, 255), # Blanco
                    ]
                    color_clase = colores[cls % len(colores)]
                    
                    # Dibujar caja y cambiar su color
                    cv2.rectangle(frame_anotado, (x1, y1), (x2, y2), color_clase, 2)
                    
                    # Dibujar etiqueta redimensionada con el mismo color
                    cv2.putText(frame_anotado, f"{nombre_clase} {conf:.2f}", (x1, max(10, y1 - 10)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_clase, 2)

                # Mostrar conteo de detecciones cada 30 frames
                if resultados_disponibles and frames_inferidos % 30 == 0:
                    detections = len(ultimos_resultados.boxes)
                    print(f"🎯 Detecciones en frame {frames_inferidos}: {detections}")

            # Calcular FPS cada 10 frames
            if frames_procesados % 10 == 0:
                ahora = time.time()
                fps = 10.0 / (ahora - ultima_vez) if (ahora - ultima_vez) > 0 else 0
                fps_contador.append(fps)
                if len(fps_contador) > 10:
                    fps_contador.pop(0)
                fps_promedio = np.mean(fps_contador)
                ultima_vez = ahora

                # Mostrar métricas cada 30 frames
                if frames_procesados % 30 == 0:
                    print(f"📊 FPS promedio: {fps_promedio:.1f} | Frames: {frames_procesados} | Inferidos: {frames_inferidos}")

            # Mostrar información en pantalla
            cv2.putText(frame_anotado, f"FPS: {fps_promedio:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame_anotado, f"Frames: {frames_procesados}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame_anotado, f"GPU: {'ON' if device == 'cuda' else 'OFF'}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if device == 'cuda' else (0, 0, 255), 2)

            # Mostrar frame
            cv2.imshow("Detección YOLO Optimizada", frame_anotado)

            # Controles: Sincronizar visualización a la velocidad real del video (ej. 1x speed en lugar de 3x)
            delay_ms = int(1000 / fps_original) if fps_original > 0 else 30
            key = cv2.waitKey(delay_ms) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite(f"deteccion_{frames_procesados}.jpg", frame_anotado)
                print(f"💾 Frame guardado: deteccion_{frames_procesados}.jpg")

    except KeyboardInterrupt:
        print("\n🛑 Interrupción por usuario")
    except Exception as e:
        print(f"❌ Error durante la ejecución: {e}")
    finally:
        # Limpiar recursos
        stop_event.set()
        processing_thread.join(timeout=1.0)

        cap.release()
        cv2.destroyAllWindows()

        print("\n✅ Detección finalizada!")
        print(f"📊 Total frames procesados: {frames_procesados}")
        print(f"🧠 Frames con inferencia: {frames_inferidos}")
        print(f"📈 FPS promedio: {fps_promedio:.1f}")
        print(f"💻 Dispositivo usado: {device}")


if __name__ == "__main__":
    # Verificación del sistema
    print("=== VERIFICACIÓN DEL SISTEMA ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA disponible: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print("✅ GPU DISPONIBLE")
    else:
        print("⚠️ GPU NO DISPONIBLE - Usando CPU")
    print("=" * 50)

    # URL del video de YouTube
    url_video = "https://youtube.com/shorts/kQokCacPOS4?si=zS8_m9rToXY4kiX1"

    # Modelo entrenado a medida para detección de granos de café
    modelo = "final.pt"

    detectar_en_tiempo_real(url_video, modelo)