"""
SEGAI — Multi-Camera Stream Manager
Gestión concurrente de múltiples flujos de video (RTSP, USB, archivos).
Thread-safe con buffer circular por cámara.
"""
import cv2
import time
import threading
import numpy as np
from typing import Dict, Optional, Callable, Tuple
from dataclasses import dataclass, field
from collections import deque
from loguru import logger

from config import CameraConfig, settings


@dataclass
class CameraState:
    """Estado en tiempo real de una cámara."""
    cam_id: str
    name: str
    location: str
    is_online: bool = False
    fps_actual: float = 0.0
    frame_count: int = 0
    last_frame_time: float = 0.0
    resolution: Tuple[int, int] = (0, 0)
    error_count: int = 0
    last_error: str = ""


class CameraStream:
    """Flujo de video individual con reconexión automática."""

    def __init__(self, config: CameraConfig, on_frame: Optional[Callable] = None):
        self.config = config
        self.on_frame = on_frame
        self._capture: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()
        self._frame_buffer: deque = deque(maxlen=settings.FRAME_BUFFER_SIZE)
        self.state = CameraState(
            cam_id=config.cam_id,
            name=config.name,
            location=config.location,
        )
        self._fps_counter = deque(maxlen=30)
        self._reconnect_delay = 2.0
        self._max_reconnect_delay = 30.0

    def start(self):
        """Iniciar captura de video en thread separado."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"cam-{self.config.cam_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info(f"📷 [{self.config.cam_id}] Stream iniciado: {self.config.name}")

    def stop(self):
        """Detener captura de video."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        self._release_capture()
        self.state.is_online = False
        logger.info(f"⏹️ [{self.config.cam_id}] Stream detenido")

    def get_frame(self) -> Optional[np.ndarray]:
        """Obtener el frame más reciente del buffer."""
        with self._lock:
            if self._frame_buffer:
                return self._frame_buffer[-1].copy()
        return None

    def get_frame_with_timestamp(self) -> Optional[Tuple[np.ndarray, float]]:
        """Obtener frame con timestamp."""
        with self._lock:
            if self._frame_buffer:
                frame = self._frame_buffer[-1].copy()
                return frame, self.state.last_frame_time
        return None

    def _open_capture(self) -> bool:
        """Abrir conexión a la fuente de video."""
        try:
            source = self.config.source
            # Detectar tipo de fuente
            if source.isdigit():
                source = int(source)  # USB webcam index
                self._capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            elif source.startswith("rtsp://"):
                self._capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            elif source.startswith("http"):
                # IP Webcam MJPEG — use FFMPEG for better decoding
                self._capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                self._capture = cv2.VideoCapture(source)  # File path

            if not self._capture.isOpened():
                raise ConnectionError(f"No se pudo abrir: {self.config.source}")

            # Configurar resolución
            w, h = self.config.resolution
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self._capture.set(cv2.CAP_PROP_FPS, self.config.fps_target)

            actual_w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.state.resolution = (actual_w, actual_h)
            self.state.is_online = True
            self.state.error_count = 0
            self._reconnect_delay = 2.0

            logger.success(
                f"✅ [{self.config.cam_id}] Conectado: {actual_w}x{actual_h} "
                f"@ {self.config.fps_target}fps"
            )
            return True

        except Exception as e:
            self.state.is_online = False
            self.state.last_error = str(e)
            self.state.error_count += 1
            logger.error(f"❌ [{self.config.cam_id}] Error conexión: {e}")
            return False

    def _release_capture(self):
        """Liberar recurso de captura."""
        if self._capture and self._capture.isOpened():
            self._capture.release()
        self._capture = None

    def _capture_loop(self):
        """Bucle principal de captura con reconexión automática."""
        while self._running:
            if not self._capture or not self._capture.isOpened():
                if not self._open_capture():
                    delay = min(self._reconnect_delay, self._max_reconnect_delay)
                    logger.warning(
                        f"🔄 [{self.config.cam_id}] Reintentando en {delay:.0f}s..."
                    )
                    time.sleep(delay)
                    self._reconnect_delay *= 1.5
                    continue

            ret, frame = self._capture.read()

            if not ret:
                self.state.is_online = False
                self._release_capture()
                continue

            now = time.time()
            self._fps_counter.append(now)

            # Calcular FPS real
            if len(self._fps_counter) > 1:
                elapsed = self._fps_counter[-1] - self._fps_counter[0]
                if elapsed > 0:
                    self.state.fps_actual = round(
                        (len(self._fps_counter) - 1) / elapsed, 1
                    )

            self.state.frame_count += 1
            self.state.last_frame_time = now
            self.state.is_online = True

            # Almacenar en buffer thread-safe
            with self._lock:
                self._frame_buffer.append(frame)

            # Callback para procesamiento
            if self.on_frame:
                try:
                    self.on_frame(self.config.cam_id, frame, now)
                except Exception as e:
                    logger.error(f"[{self.config.cam_id}] Error en callback: {e}")

            # Control de FPS
            target_interval = 1.0 / max(self.config.fps_target, 1)
            elapsed = time.time() - now
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)


class CameraManager:
    """Gestor centralizado de múltiples cámaras."""

    def __init__(self):
        self._cameras: Dict[str, CameraStream] = {}
        self._on_frame_callback: Optional[Callable] = None

    def set_frame_callback(self, callback: Callable):
        """Registrar callback global para cada frame capturado."""
        self._on_frame_callback = callback

    def add_camera(self, config: CameraConfig) -> str:
        """Añadir y arrancar una cámara."""
        if config.cam_id in self._cameras:
            logger.warning(f"Cámara {config.cam_id} ya existe, reemplazando...")
            self.remove_camera(config.cam_id)

        if len(self._cameras) >= settings.MAX_SIMULTANEOUS_CAMERAS:
            raise RuntimeError(
                f"Límite de cámaras alcanzado: {settings.MAX_SIMULTANEOUS_CAMERAS}"
            )

        stream = CameraStream(config, on_frame=self._on_frame_callback)
        self._cameras[config.cam_id] = stream

        if config.enabled:
            stream.start()

        return config.cam_id

    def remove_camera(self, cam_id: str):
        """Detener y eliminar una cámara."""
        if cam_id in self._cameras:
            self._cameras[cam_id].stop()
            del self._cameras[cam_id]
            logger.info(f"🗑️ Cámara {cam_id} eliminada")

    def get_frame(self, cam_id: str) -> Optional[np.ndarray]:
        """Obtener frame actual de una cámara específica."""
        if cam_id in self._cameras:
            return self._cameras[cam_id].get_frame()
        return None

    def get_all_frames(self) -> Dict[str, Optional[np.ndarray]]:
        """Obtener frames actuales de todas las cámaras."""
        return {
            cam_id: stream.get_frame()
            for cam_id, stream in self._cameras.items()
        }

    def get_all_states(self) -> Dict[str, CameraState]:
        """Obtener estado de todas las cámaras."""
        return {
            cam_id: stream.state for cam_id, stream in self._cameras.items()
        }

    def get_camera_ids(self) -> list:
        return list(self._cameras.keys())

    def start_all(self):
        """Iniciar todas las cámaras."""
        for stream in self._cameras.values():
            if stream.config.enabled and not stream._running:
                stream.start()

    def stop_all(self):
        """Detener todas las cámaras."""
        for stream in self._cameras.values():
            stream.stop()
        logger.info("⏹️ Todas las cámaras detenidas")

    @property
    def camera_count(self) -> int:
        return len(self._cameras)

    @property
    def online_count(self) -> int:
        return sum(1 for s in self._cameras.values() if s.state.is_online)
