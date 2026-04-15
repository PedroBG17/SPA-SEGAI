"""
SEGAI — System Configuration
Configuración centralizada del sistema de videovigilancia.
Auto-detecta hardware (CPU/GPU) y se adapta al rendimiento disponible.
"""
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List, Optional, Dict
import os


# ─── Paths ────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
KNOWN_FACES_DIR = DATA_DIR / "known_faces"
ALERTS_DIR = DATA_DIR / "alerts"
RECORDINGS_DIR = DATA_DIR / "recordings"
MODELS_DIR = DATA_DIR / "models"
SETTINGS_FILE = DATA_DIR / "settings.json"
DB_PATH = DATA_DIR / "segai.db"

# Create directories
for d in [DATA_DIR, KNOWN_FACES_DIR, ALERTS_DIR, RECORDINGS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ─── Auto-Detect Hardware ─────────────────────────
def _detect_device() -> str:
    """Auto-detectar GPU disponible. Escala automáticamente en servidor."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"🎮 GPU detectada: {gpu_name} → usando CUDA")
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("🍎 Apple Silicon detectado → usando MPS")
            return "mps"
    except ImportError:
        pass
    print("💻 Sin GPU dedicada → usando CPU (optimizado)")
    return "cpu"


DETECTED_DEVICE = _detect_device()


class CameraConfig:
    """Configuración de una cámara individual."""
    def __init__(
        self,
        cam_id: str,
        name: str,
        source: str,
        location: str = "",
        enabled: bool = True,
        detect_persons: bool = True,
        detect_faces: bool = True,
        record: bool = True,
        fps_target: int = 15,
        resolution: tuple = (1280, 720),
        intrusion_zones: list = None,
    ):
        self.cam_id = cam_id
        self.name = name
        self.source = source
        self.location = location
        self.enabled = enabled
        self.detect_persons = detect_persons
        self.detect_faces = detect_faces
        self.record = record
        self.fps_target = fps_target
        self.resolution = resolution
        self.intrusion_zones = intrusion_zones or []


class Settings(BaseSettings):
    """Configuración global del sistema SEGAI."""

    # ─── Server ───
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8900
    API_SECRET_KEY: str = "segai-secret-key-change-in-production-2026"
    CORS_ORIGINS: List[str] = ["*"]

    # ─── Person Detection (YOLO) ───
    YOLO_MODEL: str = "yolov8s.pt"
    YOLO_CONFIDENCE: float = 0.35
    YOLO_IOU_THRESHOLD: float = 0.45
    YOLO_PERSON_CLASS_ID: int = 0
    YOLO_DEVICE: str = DETECTED_DEVICE
    YOLO_MAX_DETECTIONS: int = 50
    YOLO_TRACK_ENABLED: bool = True
    YOLO_MULTI_CLASS: bool = True
    YOLO_CLASSES: List[int] = [0, 2, 5, 7, 15, 16]
    YOLO_MIN_BOX_AREA: int = 2000

    # ─── Face Detection (Dlib) ───
    DLIB_DETECTOR: str = "hog"
    DLIB_UPSAMPLE: int = 1
    FACE_MIN_SIZE: int = 40

    # ─── Face Recognition (ArcFace) ───
    FACE_RECOGNITION_ENGINE: str = "arcface"
    ARCFACE_MODEL: str = "buffalo_l"
    FACE_MATCH_THRESHOLD: float = 0.45
    FACE_EMBEDDING_DIM: int = 512

    # ─── Processing Pipeline ───
    PIPELINE_WORKERS: int = 4
    FRAME_BUFFER_SIZE: int = 30
    DETECTION_INTERVAL: int = 5
    MAX_SIMULTANEOUS_CAMERAS: int = 16

    # ─── Intrusion & Behavior ───
    INTRUSION_ZONE_ALERT: bool = True
    LOITERING_ENABLED: bool = True
    LOITERING_THRESHOLD_SECONDS: int = 30
    CROWD_DETECTION_ENABLED: bool = True
    CROWD_THRESHOLD: int = 5

    # ─── Alerts ───
    ALERT_COOLDOWN_SECONDS: int = 30
    ALERT_SNAPSHOT_QUALITY: int = 85
    UNKNOWN_FACE_ALERT: bool = True

    # ─── Recording ───
    RECORDING_ENABLED: bool = True
    RECORDING_SEGMENT_MINUTES: int = 15
    RECORDING_RETENTION_DAYS: int = 30
    RECORDING_CODEC: str = "XVID"

    # ─── Storage (OneDrive) ───
    STORAGE_BASE_PATH: str = ""
    STORAGE_SNAPSHOT_QUALITY: int = 90

    # ─── MQTT (Optional) ───
    MQTT_ENABLED: bool = False
    MQTT_BROKER: str = "localhost"
    MQTT_PORT: int = 1883
    MQTT_TOPIC_PREFIX: str = "segai"

    # ─── Frigate NVR ───
    FRIGATE_ENABLED: bool = True
    FRIGATE_HOST: str = "localhost"
    FRIGATE_PORT: int = 5000
    FRIGATE_MQTT_TOPIC: str = "frigate"
    FRIGATE_RTSP_PORT: int = 8554
    FRIGATE_AUTO_DISCOVER: bool = True

    # ─── Mobile API ───
    MOBILE_API_ENABLED: bool = True
    MOBILE_JWT_SECRET: str = "segai-mobile-jwt-2026"
    MOBILE_JWT_EXPIRE_HOURS: int = 720
    MOBILE_STREAM_QUALITY: int = 65
    MOBILE_STREAM_FPS: int = 15

    # ─── Database ───
    DATABASE_URL: str = f"sqlite+aiosqlite:///{DB_PATH}"

    # ─── Google Drive ───
    GOOGLE_DRIVE_FOLDER_ID: str = "1m_Rpc387q4b8Ub0N4cb1454wkxSZULeI"
    GOOGLE_DRIVE_AUTO_UPLOAD: bool = True

    class Config:
        env_file = ".env"
        env_prefix = "SEGAI_"


# ══════════════════════════════════════════════════════════════
# CONFIGURACIÓN DE CÁMARAS — CELULARES COMO CÁMARAS IP
# ══════════════════════════════════════════════════════════════
#
# INSTRUCCIONES PARA CONFIGURAR TUS CELULARES:
#
# 1. Instala "IP Webcam" (Android) desde Google Play Store
#    https://play.google.com/store/apps/details?id=com.pas.webcam
#
# 2. Abre la app → Baja hasta "Iniciar servidor"
#
# 3. La app mostrará una URL como: http://192.168.1.XX:8080
#    - Video MJPEG: http://192.168.1.XX:8080/video
#    - Snapshot:    http://192.168.1.XX:8080/shot.jpg
#
# 4. Reemplaza las IPs abajo con las de tus celulares.
#    Asegúrate que estén en la MISMA red WiFi que tu PC.
#
# Para iOS: Usa "IP Camera Lite" o "DroidCam" (también en iOS)
# ══════════════════════════════════════════════════════════════

DEFAULT_CAMERAS = [
    CameraConfig(
        cam_id="CAM-01",
        name="Cámara Sala",
        source="http://192.168.1.38:8080/video?1920x1080",
        location="Casa - Sala Principal",
        fps_target=30,
        resolution=(1920, 1080),
    ),
    CameraConfig(
        cam_id="CAM-02",
        name="Cámara Entrada",
        source="http://192.168.1.89:8080/video?1920x1080",
        location="Casa - Entrada",
        fps_target=30,
        resolution=(1920, 1080),
    ),
]

settings = Settings()
