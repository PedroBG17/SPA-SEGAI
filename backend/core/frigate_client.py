"""
SEGAI — Frigate NVR Integration
Integración completa con Frigate NVR para gestión de cámaras IP.

Funcionalidades:
- API REST: snapshots, eventos, recordings, configuración
- MQTT: eventos en tiempo real (detecciones, person/car/etc.)
- Restream: feeds RTSP/WebRTC via Frigate
- Sincronización de cámaras detectadas automáticamente
"""
import json
import time
import threading
import requests
import numpy as np
import cv2
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field
from datetime import datetime
from loguru import logger

from config import settings


@dataclass
class FrigateCamera:
    """Cámara detectada en Frigate."""
    name: str
    enabled: bool = True
    detect_enabled: bool = True
    record_enabled: bool = True
    snapshots_enabled: bool = True
    width: int = 1280
    height: int = 720
    fps: int = 5
    objects_tracked: List[str] = field(default_factory=list)
    zones: List[str] = field(default_factory=list)
    is_online: bool = False
    last_snapshot_time: float = 0.0


@dataclass
class FrigateEvent:
    """Evento de detección de Frigate."""
    id: str
    camera: str
    label: str  # person, car, dog, etc.
    sub_label: Optional[str] = None  # Face name if recognized
    score: float = 0.0
    top_score: float = 0.0
    start_time: float = 0.0
    end_time: Optional[float] = None
    has_snapshot: bool = False
    has_clip: bool = False
    thumbnail: Optional[str] = None
    zones: List[str] = field(default_factory=list)
    current_zones: List[str] = field(default_factory=list)
    entered_zones: List[str] = field(default_factory=list)
    box: Optional[List[float]] = None  # [y1, x1, y2, x2] normalized
    region: Optional[List[float]] = None
    stationary: bool = False
    false_positive: bool = False

    @property
    def duration(self) -> float:
        end = self.end_time or time.time()
        return end - self.start_time

    @property
    def is_active(self) -> bool:
        return self.end_time is None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "camera": self.camera,
            "label": self.label,
            "sub_label": self.sub_label,
            "score": round(self.score, 3),
            "top_score": round(self.top_score, 3),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": round(self.duration, 1),
            "is_active": self.is_active,
            "has_snapshot": self.has_snapshot,
            "has_clip": self.has_clip,
            "zones": self.zones,
            "current_zones": self.current_zones,
            "stationary": self.stationary,
        }


class FrigateClient:
    """
    Cliente para Frigate NVR.
    Conecta via REST API y MQTT para gestión completa de cámaras IP.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5000,
        mqtt_broker: str = "localhost",
        mqtt_port: int = 1883,
        mqtt_topic_prefix: str = "frigate",
    ):
        self.base_url = f"http://{host}:{port}"
        self.mqtt_broker = mqtt_broker
        self.mqtt_port = mqtt_port
        self.mqtt_topic_prefix = mqtt_topic_prefix

        self._cameras: Dict[str, FrigateCamera] = {}
        self._events: List[FrigateEvent] = []
        self._active_events: Dict[str, FrigateEvent] = {}
        self._mqtt_client = None
        self._mqtt_thread: Optional[threading.Thread] = None
        self._running = False
        self._connected = False

        self._event_callbacks: List[Callable] = []
        self._stats: Dict = {}

    # ═══════════════════════════════════════
    # REST API Methods
    # ═══════════════════════════════════════

    def connect(self) -> bool:
        """Verificar conexión con Frigate y cargar configuración."""
        try:
            res = requests.get(f"{self.base_url}/api/version", timeout=5)
            if res.status_code == 200:
                version = res.text.strip().strip('"')
                self._connected = True
                logger.success(f"✅ Frigate NVR conectado: v{version} @ {self.base_url}")

                # Cargar cámaras y config
                self._load_cameras()
                self._load_stats()
                return True
        except requests.ConnectionError:
            logger.warning(f"⚠️ Frigate no disponible en {self.base_url}")
        except Exception as e:
            logger.error(f"❌ Error conectando a Frigate: {e}")

        self._connected = False
        return False

    def _load_cameras(self):
        """Cargar cámaras desde la configuración de Frigate."""
        try:
            res = requests.get(f"{self.base_url}/api/config", timeout=10)
            if res.status_code != 200:
                return

            config = res.json()
            cameras_config = config.get("cameras", {})

            for cam_name, cam_data in cameras_config.items():
                detect = cam_data.get("detect", {})
                record = cam_data.get("record", {})
                snapshots = cam_data.get("snapshots", {})
                objects = cam_data.get("objects", {})
                zones_cfg = cam_data.get("zones", {})

                cam = FrigateCamera(
                    name=cam_name,
                    enabled=cam_data.get("enabled", True),
                    detect_enabled=detect.get("enabled", True),
                    record_enabled=record.get("enabled", False),
                    snapshots_enabled=snapshots.get("enabled", False),
                    width=detect.get("width", 1280),
                    height=detect.get("height", 720),
                    fps=detect.get("fps", 5),
                    objects_tracked=objects.get("track", ["person", "car"]),
                    zones=list(zones_cfg.keys()) if zones_cfg else [],
                )
                self._cameras[cam_name] = cam

            logger.info(
                f"📷 Frigate: {len(self._cameras)} cámaras detectadas: "
                f"{', '.join(self._cameras.keys())}"
            )

        except Exception as e:
            logger.error(f"Error cargando cámaras Frigate: {e}")

    def _load_stats(self):
        """Cargar estadísticas de Frigate."""
        try:
            res = requests.get(f"{self.base_url}/api/stats", timeout=5)
            if res.status_code == 200:
                self._stats = res.json()

                # Actualizar estado online de cámaras
                cameras_stats = self._stats.get("cameras", {})
                for cam_name, cam_stats in cameras_stats.items():
                    if cam_name in self._cameras:
                        cam_fps = cam_stats.get("camera_fps", 0)
                        self._cameras[cam_name].is_online = cam_fps > 0
                        self._cameras[cam_name].fps = int(cam_fps)

        except Exception as e:
            logger.error(f"Error cargando stats Frigate: {e}")

    def get_cameras(self) -> Dict[str, FrigateCamera]:
        """Obtener todas las cámaras de Frigate."""
        return self._cameras

    def get_camera_snapshot(
        self, camera_name: str, quality: int = 70
    ) -> Optional[np.ndarray]:
        """
        Obtener snapshot actual de una cámara.

        Args:
            camera_name: Nombre de la cámara en Frigate.
            quality: Calidad JPEG (1-100).

        Returns:
            Frame BGR de OpenCV o None.
        """
        try:
            url = f"{self.base_url}/api/{camera_name}/latest.jpg"
            params = {"quality": quality}
            res = requests.get(url, params=params, timeout=5)

            if res.status_code == 200:
                img_array = np.frombuffer(res.content, np.uint8)
                frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if frame is not None:
                    self._cameras[camera_name].last_snapshot_time = time.time()
                return frame
        except Exception as e:
            logger.error(f"Error obteniendo snapshot de {camera_name}: {e}")
        return None

    def get_camera_snapshot_bytes(
        self, camera_name: str, quality: int = 70
    ) -> Optional[bytes]:
        """Obtener snapshot JPEG bytes directamente."""
        try:
            url = f"{self.base_url}/api/{camera_name}/latest.jpg"
            res = requests.get(url, params={"quality": quality}, timeout=5)
            if res.status_code == 200:
                return res.content
        except Exception:
            pass
        return None

    def get_events(
        self,
        limit: int = 50,
        camera: Optional[str] = None,
        label: Optional[str] = None,
        after: Optional[float] = None,
        before: Optional[float] = None,
        has_snapshot: Optional[bool] = None,
        has_clip: Optional[bool] = None,
    ) -> List[FrigateEvent]:
        """
        Obtener eventos desde Frigate API.

        Args:
            limit: Número máximo de eventos.
            camera: Filtrar por cámara.
            label: Filtrar por tipo (person, car, etc.).
            after: Eventos después de este timestamp.
            before: Eventos antes de este timestamp.
        """
        try:
            params: Dict[str, Any] = {"limit": limit}
            if camera:
                params["camera"] = camera
            if label:
                params["label"] = label
            if after:
                params["after"] = after
            if before:
                params["before"] = before
            if has_snapshot is not None:
                params["has_snapshot"] = int(has_snapshot)
            if has_clip is not None:
                params["has_clip"] = int(has_clip)

            res = requests.get(
                f"{self.base_url}/api/events", params=params, timeout=10
            )
            if res.status_code != 200:
                return []

            events = []
            for e_data in res.json():
                event = FrigateEvent(
                    id=e_data.get("id", ""),
                    camera=e_data.get("camera", ""),
                    label=e_data.get("label", ""),
                    sub_label=e_data.get("sub_label"),
                    score=e_data.get("score", 0),
                    top_score=e_data.get("top_score", 0),
                    start_time=e_data.get("start_time", 0),
                    end_time=e_data.get("end_time"),
                    has_snapshot=e_data.get("has_snapshot", False),
                    has_clip=e_data.get("has_clip", False),
                    thumbnail=e_data.get("thumbnail"),
                    zones=e_data.get("zones", []),
                    current_zones=e_data.get("current_zones", []),
                    entered_zones=e_data.get("entered_zones", []),
                    box=e_data.get("box"),
                    region=e_data.get("region"),
                    stationary=e_data.get("stationary", False),
                    false_positive=e_data.get("false_positive", False),
                )
                events.append(event)

            return events

        except requests.ConnectionError:
            pass # No spam
        except Exception as e:
            logger.debug(f"Error obteniendo eventos Frigate: {e}")
            return []

    def get_event_snapshot(self, event_id: str) -> Optional[bytes]:
        """Obtener snapshot de un evento específico."""
        try:
            url = f"{self.base_url}/api/events/{event_id}/snapshot.jpg"
            res = requests.get(url, timeout=5)
            if res.status_code == 200:
                return res.content
        except Exception:
            pass
        return None

    def get_event_thumbnail(self, event_id: str) -> Optional[bytes]:
        """Obtener thumbnail de un evento."""
        try:
            url = f"{self.base_url}/api/events/{event_id}/thumbnail.jpg"
            res = requests.get(url, timeout=5)
            if res.status_code == 200:
                return res.content
        except Exception:
            pass
        return None

    def get_event_clip(self, event_id: str) -> Optional[bytes]:
        """Obtener clip de video de un evento."""
        try:
            url = f"{self.base_url}/api/events/{event_id}/clip.mp4"
            res = requests.get(url, timeout=30, stream=True)
            if res.status_code == 200:
                return res.content
        except Exception:
            pass
        return None

    def get_recordings(
        self,
        camera: str,
        after: Optional[float] = None,
        before: Optional[float] = None,
    ) -> List[Dict]:
        """Obtener lista de recordings de una cámara."""
        try:
            params = {}
            if after:
                params["after"] = after
            if before:
                params["before"] = before
            res = requests.get(
                f"{self.base_url}/api/{camera}/recordings",
                params=params,
                timeout=10,
            )
            if res.status_code == 200:
                return res.json()
        except Exception as e:
            logger.error(f"Error obteniendo recordings: {e}")
        return []

    def get_stats(self) -> Dict:
        """Obtener estadísticas actuales de Frigate."""
        self._load_stats()
        return self._stats

    def get_system_info(self) -> Dict:
        """Obtener información del sistema Frigate."""
        result = {
            "connected": self._connected,
            "url": self.base_url,
            "cameras_count": len(self._cameras),
            "cameras_online": sum(1 for c in self._cameras.values() if c.is_online),
            "cameras": {},
        }

        for name, cam in self._cameras.items():
            result["cameras"][name] = {
                "name": name,
                "enabled": cam.enabled,
                "is_online": cam.is_online,
                "resolution": f"{cam.width}x{cam.height}",
                "fps": cam.fps,
                "detect": cam.detect_enabled,
                "record": cam.record_enabled,
                "objects": cam.objects_tracked,
                "zones": cam.zones,
            }

        # Agregar stats del detector
        if self._stats:
            detectors = self._stats.get("detectors", {})
            for det_name, det_data in detectors.items():
                result[f"detector_{det_name}"] = {
                    "inference_speed_ms": det_data.get("inference_speed", 0),
                    "pid": det_data.get("pid", 0),
                }

            # CPU/memory usage
            service = self._stats.get("service", {})
            result["uptime"] = service.get("uptime", 0)
            result["version"] = service.get("version", "unknown")

        return result

    # ═══════════════════════════════════════
    # MQTT Real-Time Events
    # ═══════════════════════════════════════

    def on_event(self, callback: Callable):
        """Registrar callback para eventos en tiempo real."""
        self._event_callbacks.append(callback)

    def start_mqtt(self):
        """Iniciar suscripción MQTT para eventos en tiempo real."""
        try:
            import paho.mqtt.client as mqtt

            self._mqtt_client = mqtt.Client(
                client_id="segai-frigate-client",
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            )
            self._mqtt_client.on_connect = self._on_mqtt_connect
            self._mqtt_client.on_message = self._on_mqtt_message
            self._mqtt_client.on_disconnect = self._on_mqtt_disconnect

            self._running = True
            self._mqtt_thread = threading.Thread(
                target=self._mqtt_loop,
                name="frigate-mqtt",
                daemon=True,
            )
            self._mqtt_thread.start()

        except ImportError:
            logger.warning("⚠️ paho-mqtt no instalado. MQTT deshabilitado.")
        except Exception as e:
            logger.error(f"Error iniciando MQTT: {e}")

    def _mqtt_loop(self):
        """Bucle de conexión MQTT con reconexión automática."""
        while self._running:
            try:
                logger.info(
                    f"🔄 Conectando MQTT: {self.mqtt_broker}:{self.mqtt_port}..."
                )
                self._mqtt_client.connect(
                    self.mqtt_broker, self.mqtt_port, keepalive=60
                )
                self._mqtt_client.loop_forever()
            except Exception as e:
                logger.warning(f"⚠️ MQTT desconectado: {e}. Reintentando en 5s...")
                time.sleep(5)

    def _on_mqtt_connect(self, client, userdata, flags, rc, properties=None):
        """Callback de conexión MQTT."""
        logger.success(f"✅ MQTT conectado al broker")
        # Suscribirse a tópicos de Frigate
        topics = [
            (f"{self.mqtt_topic_prefix}/events", 0),
            (f"{self.mqtt_topic_prefix}/available", 0),
            (f"{self.mqtt_topic_prefix}/+/person", 0),
            (f"{self.mqtt_topic_prefix}/+/car", 0),
            (f"{self.mqtt_topic_prefix}/+/dog", 0),
            (f"{self.mqtt_topic_prefix}/+/cat", 0),
            (f"{self.mqtt_topic_prefix}/+/motion", 0),
        ]
        client.subscribe(topics)
        logger.info(f"📡 Suscrito a {len(topics)} tópicos MQTT de Frigate")

    def _on_mqtt_disconnect(self, client, userdata, flags, rc, properties=None):
        """Callback de desconexión MQTT."""
        logger.warning("⚠️ MQTT desconectado de Frigate")

    def _on_mqtt_message(self, client, userdata, msg):
        """
        Procesar mensajes MQTT de Frigate.

        Tópicos manejados:
        - frigate/events: Eventos de detección con payload JSON
        - frigate/<camera>/<object>: Conteo de objetos por cámara
        - frigate/available: Estado de Frigate (online/offline)
        """
        topic = msg.topic
        try:
            # Evento principal de Frigate
            if topic == f"{self.mqtt_topic_prefix}/events":
                payload = json.loads(msg.payload)
                self._handle_frigate_event(payload)

            # Estado de Frigate
            elif topic == f"{self.mqtt_topic_prefix}/available":
                status = msg.payload.decode()
                logger.info(f"Frigate status: {status}")

            # Conteo de objetos por cámara
            else:
                parts = topic.split("/")
                if len(parts) >= 3:
                    camera = parts[1]
                    obj_type = parts[2]
                    count = int(msg.payload.decode() or "0")
                    if count > 0:
                        logger.debug(
                            f"[{camera}] {obj_type}: {count} detectado(s)"
                        )

        except Exception as e:
            logger.error(f"Error procesando MQTT: {e}")

    def _handle_frigate_event(self, payload: Dict):
        """
        Procesar evento de detección de Frigate.

        Payload format:
        {
            "type": "new" | "update" | "end",
            "before": { ... event data ... },
            "after": { ... event data ... }
        }
        """
        event_type = payload.get("type", "")
        after_data = payload.get("after", {})

        if not after_data:
            return

        event = FrigateEvent(
            id=after_data.get("id", ""),
            camera=after_data.get("camera", ""),
            label=after_data.get("label", ""),
            sub_label=after_data.get("sub_label"),
            score=after_data.get("score", 0),
            top_score=after_data.get("top_score", 0),
            start_time=after_data.get("start_time", 0),
            end_time=after_data.get("end_time"),
            has_snapshot=after_data.get("has_snapshot", False),
            has_clip=after_data.get("has_clip", False),
            zones=after_data.get("zones", []),
            current_zones=after_data.get("current_zones", []),
            entered_zones=after_data.get("entered_zones", []),
            box=after_data.get("box"),
            region=after_data.get("region"),
            stationary=after_data.get("stationary", False),
            false_positive=after_data.get("false_positive", False),
        )

        if event_type == "new":
            self._active_events[event.id] = event
            self._events.append(event)
            if len(self._events) > 500:
                self._events = self._events[-500:]
            logger.info(
                f"🔔 Frigate [{event.camera}]: {event.label} detectado "
                f"(score: {event.score:.0%})"
            )

        elif event_type == "update":
            self._active_events[event.id] = event

        elif event_type == "end":
            self._active_events.pop(event.id, None)
            logger.debug(
                f"[{event.camera}] {event.label} evento finalizado "
                f"({event.duration:.1f}s)"
            )

        # Notificar callbacks
        for cb in self._event_callbacks:
            try:
                cb(event_type, event)
            except Exception as e:
                logger.error(f"Error en Frigate event callback: {e}")

    # ═══════════════════════════════════════
    # Camera Stream (RTSP via Frigate restream)
    # ═══════════════════════════════════════

    def get_restream_url(self, camera_name: str) -> str:
        """
        Obtener URL RTSP del restream de Frigate.

        Returns:
            URL RTSP para OpenCV VideoCapture.
        """
        host = self.base_url.replace("http://", "").split(":")[0]
        return f"rtsp://{host}:8554/{camera_name}"

    def get_jsmpeg_url(self, camera_name: str) -> str:
        """URL del stream JSMpeg (WebSocket) para frontend."""
        host = self.base_url.replace("http://", "").split(":")[0]
        return f"ws://{host}:8082/live/webrtc/api/ws?src={camera_name}"

    def get_mjpeg_url(self, camera_name: str) -> str:
        """URL del stream MJPEG para frontend."""
        return f"{self.base_url}/api/{camera_name}"

    # ═══════════════════════════════════════
    # Lifecycle
    # ═══════════════════════════════════════

    def start(self):
        """Iniciar cliente Frigate (API + MQTT)."""
        if self.connect():
            self.start_mqtt()
            # Auto-refresh stats cada 30s
            self._stats_thread = threading.Thread(
                target=self._stats_refresh_loop,
                name="frigate-stats",
                daemon=True,
            )
            self._stats_thread.start()

    def stop(self):
        """Detener cliente Frigate."""
        self._running = False
        if self._mqtt_client:
            try:
                self._mqtt_client.disconnect()
            except Exception:
                pass
        logger.info("⏹️ Frigate client detenido")

    def _stats_refresh_loop(self):
        """Actualizar stats periódicamente."""
        while self._running:
            time.sleep(30)
            try:
                self._load_stats()
            except Exception:
                pass

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def active_events(self) -> List[FrigateEvent]:
        return list(self._active_events.values())

    @property
    def recent_events(self) -> List[FrigateEvent]:
        return list(reversed(self._events[-50:]))
