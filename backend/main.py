"""
╔══════════════════════════════════════════════════════════════════╗
║  SEGAI — Sistema de Videovigilancia Inteligente con IA          ║
║  Main Entry Point                                                ║
║                                                                  ║
║  Stack: YOLOv8 + Dlib + ArcFace + FastAPI + WebSocket           ║
║  Author: SEGAI Engineering Team                                  ║
║  Version: 1.0.0                                                 ║
╚══════════════════════════════════════════════════════════════════╝

Uso:
    python main.py                    # Servidor completo (API + Pipeline)
    python main.py --demo             # Modo demo con webcam
    python main.py --api-only         # Solo API sin pipeline
    python main.py --register <name>  # Registrar rostro desde webcam
"""
import sys
import argparse
import signal
import cv2
import numpy as np
from pathlib import Path

# Añadir directorio al path
sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger
from config import settings, DEFAULT_CAMERAS, KNOWN_FACES_DIR


def setup_logging():
    """Configurar logging con Loguru."""
    logger.remove()
    logger.add(
        sys.stderr,
        format=(
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan> | "
            "<level>{message}</level>"
        ),
        level="INFO",
        colorize=True,
    )
    logger.add(
        "data/logs/segai_{time:YYYY-MM-DD}.log",
        rotation="10 MB",
        retention="30 days",
        level="DEBUG",
    )


def run_server():
    """Iniciar servidor FastAPI con Uvicorn."""
    import uvicorn
    from api.server import app

    logger.info(
        f"🌐 Servidor SEGAI iniciando en "
        f"http://{settings.API_HOST}:{settings.API_PORT}"
    )
    logger.info(f"📡 WebSocket: ws://localhost:{settings.API_PORT}/ws/stream")
    logger.info(f"📋 API Docs: http://localhost:{settings.API_PORT}/docs")

    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT,
        log_level="info",
        ws_max_size=16777216,  # 16MB max WS message
    )


def run_demo():
    """
    Modo demo: visualización local con webcam.
    No requiere servidor, muestra ventana OpenCV directamente.
    """
    from core.camera_manager import CameraManager
    from core.person_detector import PersonDetector
    from core.face_recognizer import FaceDetector, FaceRecognizer
    from core.alert_engine import AlertEngine
    from core.pipeline import ProcessingPipeline

    logger.info("🎬 Modo DEMO — Presiona 'q' para salir")

    # Inicializar componentes
    cam_manager = CameraManager()
    p_detector = PersonDetector()
    f_detector = FaceDetector()
    f_recognizer = FaceRecognizer()
    a_engine = AlertEngine()

    # Añadir webcam
    from config import CameraConfig
    cam_manager.add_camera(CameraConfig(
        cam_id="DEMO-01",
        name="Webcam Demo",
        source="0",
        location="Local",
        fps_target=15,
    ))

    # Crear pipeline
    pipe = ProcessingPipeline(
        camera_manager=cam_manager,
        person_detector=p_detector,
        face_detector=f_detector,
        face_recognizer=f_recognizer,
        alert_engine=a_engine,
    )

    # Callback de alertas
    a_engine.on_alert(
        lambda a: logger.info(
            f"🔔 [{a.priority.value.upper()}] {a.title} | {a.camera_id}"
        )
    )

    pipe.start()

    logger.success("✅ Pipeline demo activo. Ventana OpenCV abierta.")
    logger.info("   'q' = Salir | 'r' = Registrar rostro | 's' = Screenshot")

    try:
        while True:
            result = pipe.get_result("DEMO-01")
            if result and result.annotated_frame is not None:
                frame = result.annotated_frame

                # Overlay de info
                h, w = frame.shape[:2]
                info_lines = [
                    f"SEGAI Demo | {result.person_count} personas | {result.face_count} rostros",
                    f"Conocidos: {result.known_faces} | Desconocidos: {result.unknown_faces}",
                    f"Procesamiento: {result.processing_time_ms:.0f}ms",
                ]
                for i, line in enumerate(info_lines):
                    cv2.putText(
                        frame, line, (10, 25 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 212, 255), 1,
                    )

                cv2.imshow("SEGAI - Demo", frame)

            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                _register_face_interactive(cam_manager, f_recognizer)
            elif key == ord('s'):
                frame = cam_manager.get_frame("DEMO-01")
                if frame is not None:
                    path = f"data/screenshots/screenshot_{int(cv2.getTickCount())}.jpg"
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(path, frame)
                    logger.info(f"📸 Screenshot guardado: {path}")

    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        cam_manager.stop_all()
        cv2.destroyAllWindows()


def register_face_from_webcam(name: str):
    """Registrar un rostro capturando desde la webcam."""
    from core.face_recognizer import FaceDetector, FaceRecognizer

    logger.info(f"📷 Registrando rostro para: {name}")
    logger.info("   Presiona ESPACIO para capturar, 'q' para cancelar")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        logger.error("❌ No se pudo abrir la webcam")
        return

    detector = FaceDetector()
    detector.initialize()

    recognizer = FaceRecognizer()
    recognizer.set_face_detector(detector)
    recognizer.initialize()

    captures = 0
    target_captures = 5

    while captures < target_captures:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detector.detect_faces(frame)
        display = frame.copy()

        for face in faces:
            x1, y1, x2, y2 = face.bbox
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if face.landmarks is not None:
                for p in face.landmarks:
                    cv2.circle(display, (int(p[0]), int(p[1])), 1, (0, 255, 255), -1)

        cv2.putText(
            display,
            f"Registrando: {name} | Capturas: {captures}/{target_captures}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 212, 255), 2,
        )
        cv2.putText(
            display,
            "ESPACIO = Capturar | Q = Cancelar",
            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
        )

        cv2.imshow("SEGAI - Registro Facial", display)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' ') and faces:
            success = recognizer.register_face(name, frame)
            if success:
                captures += 1
                logger.success(f"✅ Captura {captures}/{target_captures}")

    cap.release()
    cv2.destroyAllWindows()

    if captures > 0:
        logger.success(
            f"✅ {name} registrado con {captures} capturas"
        )
    else:
        logger.warning("⚠️ No se capturó ningún rostro")


def _register_face_interactive(cam_manager, recognizer):
    """Registrar rostro durante el demo."""
    name = input("\n👤 Nombre de la persona: ").strip()
    if not name:
        return
    frame = cam_manager.get_frame("DEMO-01")
    if frame is not None:
        if recognizer.register_face(name, frame):
            logger.success(f"✅ Rostro registrado: {name}")
        else:
            logger.warning("⚠️ No se detectó rostro")


def main():
    """Entry point principal."""
    setup_logging()

    parser = argparse.ArgumentParser(
        description="SEGAI — Sistema de Videovigilancia Inteligente con IA"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Modo demo con ventana OpenCV (webcam)",
    )
    parser.add_argument(
        "--api-only", action="store_true",
        help="Solo API REST sin pipeline de procesamiento",
    )
    parser.add_argument(
        "--register", type=str, metavar="NOMBRE",
        help="Registrar rostro desde webcam",
    )
    parser.add_argument(
        "--port", type=int, default=settings.API_PORT,
        help=f"Puerto del servidor (default: {settings.API_PORT})",
    )

    args = parser.parse_args()

    if args.port:
        settings.API_PORT = args.port

    print(r"""
    ╔══════════════════════════════════════════════════════════╗
    ║   ____  _____ ____    _    ___                          ║
    ║  / ___|| ____/ ___|  / \  |_ _|                        ║
    ║  \___ \|  _|| |  _  / _ \  | |                         ║
    ║   ___) | |__| |_| |/ ___ \ | |                         ║
    ║  |____/|_____\____/_/   \_\___|                        ║
    ║                                                        ║
    ║  Sistema de Videovigilancia Inteligente con IA          ║
    ║  YOLOv8 + Dlib + ArcFace + FastAPI                     ║
    ╚══════════════════════════════════════════════════════════╝
    """)

    if args.register:
        register_face_from_webcam(args.register)
    elif args.demo:
        run_demo()
    else:
        run_server()


if __name__ == "__main__":
    main()
