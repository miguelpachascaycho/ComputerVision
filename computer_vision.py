"""
Detección de objetos en tiempo real desde YouTube usando Ultralytics YOLO
Código optimizado para máxima velocidad y robustez
"""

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
    ydl_opts = {
        'format': f'best[height<={720}]/worst' if calidad == "worst" else f'best[height<={720}]/best',
        'quiet': True,
        'no_warnings': True,
        'extract_flat': False,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url_youtube, download=False)
            # Seleccionar el mejor formato disponible
            formats = info.get('formats', [])
            if not formats:
                raise ValueError("No se encontraron formatos de video")

            # Priorizar formatos con menor bitrate para latencia
            formats.sort(key=lambda x: x.get('tbr', 1000))
            selected_format = formats[0]

            return selected_format['url']
    except Exception as e:
        print(f"Error obteniendo stream: {e}")
        return None


def procesar_frames(frame_queue, result_queue, modelo, device, stop_event):
    """
    Hilo separado para procesamiento de inferencia.
    Reduce I/O bloqueante y mejora fluidez.
    """
    while not stop_event.is_set():
        try:
            # Obtener frame de la cola con timeout
            frame = frame_queue.get(timeout=0.1)

            # Inferencia con resolución fija para consistencia
            results = modelo.predict(frame, imgsz=640, conf=0.3, verbose=False)

            # Poner resultados en cola
            result_queue.put((frame, results))

        except queue.Empty:
            continue
        except Exception as e:
            print(f"Error en procesamiento: {e}")
            break


def detectar_en_tiempo_real(url_youtube, modelo_path="yolov8n.pt"):
    """
    Detección optimizada en tiempo real usando Ultralytics YOLO

    Optimizaciones implementadas:
    - Resolución fija imgsz=640 para inferencia consistente
    - Procesamiento cada 2 frames para reducir carga
    - Hilos separados para captura e inferencia
    - Menos I/O por frame (sin prints constantes)
    - Manejo robusto de errores
    """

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
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    ultima_vez = time.time()
    frame_skip = 0  # Procesar cada 2 frames

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Fin del stream o error de lectura")
                break

            frames_procesados += 1

            # Procesar cada 2 frames para reducir carga
            if frame_skip % 2 == 0:
                # Poner frame en cola para procesamiento (no bloqueante)
                try:
                    frame_queue.put_nowait(frame.copy())
                except queue.Full:
                    pass  # Cola llena, saltar frame

            frame_skip += 1

            # Obtener resultados de inferencia si disponibles
            resultados_disponibles = False
            try:
                frame_original, results = result_queue.get_nowait()
                resultados_disponibles = True
                frames_inferidos += 1
            except queue.Empty:
                # Usar frame actual sin anotaciones si no hay resultados
                frame_anotado = frame.copy()

            if resultados_disponibles:
                # Dibujar detecciones
                frame_anotado = results[0].plot()

                # Mostrar conteo de detecciones cada 30 frames
                if frames_inferidos % 30 == 0:
                    detections = len(results[0].boxes)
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

            # Controles
            key = cv2.waitKey(1) & 0xFF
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
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║        Detección YOLO Optimizada en Tiempo Real              ║
    ║        Código eficiente con procesamiento multi-hilo          ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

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

    # Modelo optimizado (nano = más rápido, suficiente para tiempo real)
    modelo = "yolov8n.pt"

    detectar_en_tiempo_real(url_video, modelo)
        dispositivo = "cpu"
        modelo.to(dispositivo)
        print("⚠️  No se detectó GPU - Usando CPU (instala CUDA para mejor rendimiento)")

    # Verificar que el modelo esté en el dispositivo correcto
    print(f"📱 Modelo cargado en: {next(modelo.model.parameters()).device}")

    # Obtener URL del stream
    stream_url = obtener_stream_url(url_youtube)

    # Abrir stream de video
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        print("❌ Error: No se pudo abrir el stream")
        return

    # Configurar buffer mínimo para velocidad
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Obtener resolución original
    ancho_original = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto_original = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_original = int(cap.get(cv2.CAP_PROP_FPS))

    print(f"📹 Resolución original: {ancho_original}x{alto_original} @ {fps_original} FPS")
    print("✅ Stream conectado - Iniciando detección...")
    print("Presiona 'q' para salir, 's' para guardar frame")

    fps_contador = []
    frames_procesados = 0
    ultima_vez = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # MANTENER RESOLUCIÓN ORIGINAL - Sin redimensionar
        # frame = cv2.resize(frame, (640, 360))  # REMOVIDO

        # Detectar objetos con YOLO (confianza más baja para detectar más objetos)
        resultados = modelo.predict(frame, conf=0.3, verbose=False, device=dispositivo)

        # Verificar si hay detecciones
        if len(resultados) > 0 and len(resultados[0].boxes) > 0:
            num_detecciones = len(resultados[0].boxes)
            print(f"🎯 Detecciones encontradas: {num_detecciones}")
            # Anotar frame con detecciones
            frame_anotado = resultados[0].plot()
        else:
            # Si no hay detecciones, mostrar frame original
            frame_anotado = frame.copy()
            cv2.putText(frame_anotado, "Sin detecciones", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Calcular y mostrar FPS
        ahora = time.time()
        fps = 1.0 / (ahora - ultima_vez) if (ahora - ultima_vez) > 0 else 0
        fps_contador.append(fps)
        if len(fps_contador) > 30:
            fps_contador.pop(0)
        fps_promedio = np.mean(fps_contador)

        # Mostrar información en pantalla
        cv2.putText(frame_anotado, f"FPS: {fps_promedio:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame_anotado, f"Frames: {frames_procesados}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame_anotado, f"Res: {ancho_original}x{alto_original}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Mostrar frame
        cv2.imshow("Detección YOLO - Tiempo Real", frame_anotado)

        ultima_vez = ahora
        frames_procesados += 1

        # Controles
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f"deteccion_{frames_procesados}.jpg", frame_anotado)
            print(f"💾 Frame guardado: deteccion_{frames_procesados}.jpg")

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n✅ Detección completada!")
    print(f"📊 Total frames procesados: {frames_procesados}")
    print(f"📈 FPS promedio: {fps_promedio:.2f}")


if __name__ == "__main__":
    print("""
    ╔════════════════════════════════════════════════════════╗
    ║     Detección YOLO en Tiempo Real desde YouTube       ║
    ║        Código eficiente usando Ultralytics Hub         ║
    ╚════════════════════════════════════════════════════════╝
    """)

    # Verificación CUDA antes de empezar
    print("=== VERIFICACIÓN CUDA ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA disponible: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print("✅ CUDA FUNCIONANDO - Usando GPU")
    else:
        print("❌ CUDA NO DISPONIBLE - Usando CPU")
    print("=" * 50)

    # URL del video de YouTube
    url_video = "https://youtube.com/shorts/kQokCacPOS4?si=zS8_m9rToXY4kiX1"

    # Modelo preentrenado de Ultralytics (mejor balance velocidad/precisión)
    modelo = "yolov8s.pt"  # small = mejor precisión que nano, aún rápido en GPU
    # modelo = "yolov8n.pt"  # nano = más rápido, menos preciso
    # modelo = "yolov8m.pt"  # medium = máxima precisión

    detectar_en_tiempo_real(url_video, modelo)
