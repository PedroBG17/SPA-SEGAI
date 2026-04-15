"""
SEGAI — Settings Manager
Gestión dinámica de configuración con persistencia en JSON.
Permite modificar configuración sin reiniciar el servidor.
"""
import json
import time
import threading
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict
from loguru import logger

from config import settings, SETTINGS_FILE, CameraConfig, DETECTED_DEVICE


class SettingsManager:
    """
    Gestor centralizado de configuración dinámica.
    Persiste cambios en JSON y permite hot-reload sin reiniciar.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._file = SETTINGS_FILE
        self._data: Dict[str, Any] = {}
        self._load()

    def _load(self):
        """Cargar configuración desde JSON o crear defaults."""
        if self._file.exists():
            try:
                with open(self._file, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
                logger.info(f"⚙️ Configuración cargada: {self._file}")
                return
            except Exception as e:
                logger.warning(f"⚠️ Error leyendo settings: {e}, usando defaults")

        # Defaults
        self._data = {
            "version": "2.0.0",
            "last_modified": time.time(),

            "server": {
                "host": settings.API_HOST,
                "port": settings.API_PORT,
            },

            "ai": {
                "yolo_model": settings.YOLO_MODEL,
                "yolo_confidence": settings.YOLO_CONFIDENCE,
                "yolo_iou_threshold": settings.YOLO_IOU_THRESHOLD,
                "yolo_device": DETECTED_DEVICE,
                "yolo_track_enabled": settings.YOLO_TRACK_ENABLED,
                "yolo_multi_class": settings.YOLO_MULTI_CLASS,
                "yolo_classes": settings.YOLO_CLASSES,
                "yolo_min_box_area": settings.YOLO_MIN_BOX_AREA,
                "detection_interval": settings.DETECTION_INTERVAL,
                "face_recognition_engine": settings.FACE_RECOGNITION_ENGINE,
                "face_match_threshold": settings.FACE_MATCH_THRESHOLD,
                "dlib_detector": settings.DLIB_DETECTOR,
            },

            "behavior": {
                "intrusion_zone_alert": settings.INTRUSION_ZONE_ALERT,
                "loitering_enabled": settings.LOITERING_ENABLED,
                "loitering_threshold_seconds": settings.LOITERING_THRESHOLD_SECONDS,
                "crowd_detection_enabled": settings.CROWD_DETECTION_ENABLED,
                "crowd_threshold": settings.CROWD_THRESHOLD,
            },

            "alerts": {
                "cooldown_seconds": settings.ALERT_COOLDOWN_SECONDS,
                "snapshot_quality": settings.ALERT_SNAPSHOT_QUALITY,
                "unknown_face_alert": settings.UNKNOWN_FACE_ALERT,
            },

            "recording": {
                "enabled": settings.RECORDING_ENABLED,
                "segment_minutes": settings.RECORDING_SEGMENT_MINUTES,
                "retention_days": settings.RECORDING_RETENTION_DAYS,
                "codec": settings.RECORDING_CODEC,
            },

            "storage": {
                "base_path": settings.STORAGE_BASE_PATH,
                "snapshot_quality": settings.STORAGE_SNAPSHOT_QUALITY,
            },

            "cameras": [],

            "intrusion_zones": {},

            "mobile": {
                "enabled": settings.MOBILE_API_ENABLED,
                "stream_quality": settings.MOBILE_STREAM_QUALITY,
                "stream_fps": settings.MOBILE_STREAM_FPS,
            },
        }
        self._save()

    def _save(self):
        """Persistir configuración en JSON."""
        with self._lock:
            self._data["last_modified"] = time.time()
            try:
                with open(self._file, "w", encoding="utf-8") as f:
                    json.dump(self._data, f, indent=2, ensure_ascii=False)
            except Exception as e:
                logger.error(f"❌ Error guardando settings: {e}")

    # ─── Getters ──────────────────────────────────

    def get_all(self) -> Dict:
        """Obtener toda la configuración."""
        return dict(self._data)

    def get_section(self, section: str) -> Dict:
        """Obtener una sección específica (ai, alerts, recording, etc.)."""
        return dict(self._data.get(section, {}))

    def get_ai_settings(self) -> Dict:
        return self.get_section("ai")

    def get_behavior_settings(self) -> Dict:
        return self.get_section("behavior")

    def get_alert_settings(self) -> Dict:
        return self.get_section("alerts")

    def get_recording_settings(self) -> Dict:
        return self.get_section("recording")

    def get_mobile_settings(self) -> Dict:
        return self.get_section("mobile")

    # ─── Setters ──────────────────────────────────

    def update_section(self, section: str, data: Dict) -> Dict:
        """Actualizar una sección completa."""
        if section not in self._data:
            self._data[section] = {}
        self._data[section].update(data)
        self._save()
        self._apply_to_runtime(section, data)
        logger.info(f"⚙️ Configuración actualizada: [{section}]")
        return self._data[section]

    def update_ai(self, data: Dict) -> Dict:
        return self.update_section("ai", data)

    def update_behavior(self, data: Dict) -> Dict:
        return self.update_section("behavior", data)

    def update_alerts(self, data: Dict) -> Dict:
        return self.update_section("alerts", data)

    def update_recording(self, data: Dict) -> Dict:
        return self.update_section("recording", data)

    # ─── Cameras CRUD ─────────────────────────────

    def get_cameras(self) -> List[Dict]:
        """Listar configuraciones de cámaras."""
        return list(self._data.get("cameras", []))

    def add_camera(self, camera: Dict) -> Dict:
        """Agregar nueva cámara."""
        cams = self._data.setdefault("cameras", [])
        # Verificar duplicado
        if any(c["cam_id"] == camera["cam_id"] for c in cams):
            raise ValueError(f"Cámara {camera['cam_id']} ya existe")
        cams.append(camera)
        self._save()
        logger.info(f"📷 Cámara agregada: {camera['cam_id']} — {camera.get('name', '')}")
        return camera

    def update_camera(self, cam_id: str, data: Dict) -> Optional[Dict]:
        """Actualizar configuración de una cámara."""
        cams = self._data.get("cameras", [])
        for i, cam in enumerate(cams):
            if cam["cam_id"] == cam_id:
                cams[i].update(data)
                self._save()
                logger.info(f"📷 Cámara actualizada: {cam_id}")
                return cams[i]
        return None

    def delete_camera(self, cam_id: str) -> bool:
        """Eliminar cámara."""
        cams = self._data.get("cameras", [])
        original = len(cams)
        self._data["cameras"] = [c for c in cams if c["cam_id"] != cam_id]
        if len(self._data["cameras"]) < original:
            self._save()
            logger.info(f"🗑️ Cámara eliminada: {cam_id}")
            return True
        return False

    # ─── Intrusion Zones ──────────────────────────

    def get_zones(self, cam_id: str) -> List[Dict]:
        """Obtener zonas de intrusión de una cámara."""
        return self._data.get("intrusion_zones", {}).get(cam_id, [])

    def set_zones(self, cam_id: str, zones: List[Dict]) -> List[Dict]:
        """Configurar zonas de intrusión para una cámara."""
        if "intrusion_zones" not in self._data:
            self._data["intrusion_zones"] = {}
        self._data["intrusion_zones"][cam_id] = zones
        self._save()
        logger.info(f"🔒 Zonas configuradas para {cam_id}: {len(zones)} zona(s)")
        return zones

    def get_all_zones(self) -> Dict[str, List[Dict]]:
        """Obtener todas las zonas de todas las cámaras."""
        return dict(self._data.get("intrusion_zones", {}))

    # ─── Hot-Reload to Runtime ────────────────────

    def _apply_to_runtime(self, section: str, data: Dict):
        """Aplicar cambios a la configuración de runtime (sin reiniciar)."""
        if section == "ai":
            if "yolo_confidence" in data:
                settings.YOLO_CONFIDENCE = data["yolo_confidence"]
            if "detection_interval" in data:
                settings.DETECTION_INTERVAL = data["detection_interval"]
            if "yolo_track_enabled" in data:
                settings.YOLO_TRACK_ENABLED = data["yolo_track_enabled"]
            if "yolo_min_box_area" in data:
                settings.YOLO_MIN_BOX_AREA = data["yolo_min_box_area"]
            if "face_match_threshold" in data:
                settings.FACE_MATCH_THRESHOLD = data["face_match_threshold"]
        elif section == "behavior":
            if "loitering_threshold_seconds" in data:
                settings.LOITERING_THRESHOLD_SECONDS = data["loitering_threshold_seconds"]
            if "crowd_threshold" in data:
                settings.CROWD_THRESHOLD = data["crowd_threshold"]
        elif section == "alerts":
            if "cooldown_seconds" in data:
                settings.ALERT_COOLDOWN_SECONDS = data["cooldown_seconds"]
            if "unknown_face_alert" in data:
                settings.UNKNOWN_FACE_ALERT = data["unknown_face_alert"]
        elif section == "recording":
            if "enabled" in data:
                settings.RECORDING_ENABLED = data["enabled"]
            if "segment_minutes" in data:
                settings.RECORDING_SEGMENT_MINUTES = data["segment_minutes"]

    def get_hardware_info(self) -> Dict:
        """Info de hardware detectado para el frontend."""
        info = {
            "device": DETECTED_DEVICE,
            "device_type": "GPU (CUDA)" if "cuda" in DETECTED_DEVICE else
                          "GPU (MPS)" if "mps" in DETECTED_DEVICE else "CPU",
        }
        try:
            import torch
            if torch.cuda.is_available():
                info["gpu_name"] = torch.cuda.get_device_name(0)
                info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_mem / 1e9, 1)
            info["torch_version"] = torch.__version__
        except ImportError:
            pass

        import platform
        info["os"] = platform.system()
        info["cpu"] = platform.processor() or platform.machine()

        try:
            import psutil
            info["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
            info["ram_used_percent"] = psutil.virtual_memory().percent
            info["cpu_count"] = psutil.cpu_count()
        except ImportError:
            pass

        return info
