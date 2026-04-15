"""
SEGAI — Alert Engine
Sistema de alertas en tiempo real con clasificación de prioridad,
cooldown para evitar spam, y snapshots de evidencia.
"""
import cv2
import time
import uuid
from pathlib import Path
from typing import List, Optional, Dict, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
from loguru import logger
from collections import defaultdict

from config import settings, ALERTS_DIR


class AlertPriority(str, Enum):
    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"


class AlertType(str, Enum):
    UNKNOWN_FACE = "unknown_face"
    KNOWN_FACE = "known_face"
    PERSON_DETECTED = "person_detected"
    INTRUSION = "intrusion"
    LOITERING = "loitering"
    CROWD = "crowd"
    CAMERA_OFFLINE = "camera_offline"
    CAMERA_ONLINE = "camera_online"
    SYSTEM = "system"


@dataclass
class Alert:
    """Estructura de una alerta de seguridad."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    alert_type: AlertType = AlertType.SYSTEM
    priority: AlertPriority = AlertPriority.INFO
    title: str = ""
    description: str = ""
    camera_id: str = ""
    camera_name: str = ""
    location: str = ""
    timestamp: float = field(default_factory=time.time)
    snapshot_path: Optional[str] = None
    metadata: Dict = field(default_factory=dict)
    acknowledged: bool = False

    @property
    def time_str(self) -> str:
        return datetime.fromtimestamp(self.timestamp).strftime("%H:%M:%S")

    @property
    def datetime_str(self) -> str:
        return datetime.fromtimestamp(self.timestamp).strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.alert_type.value,
            "priority": self.priority.value,
            "title": self.title,
            "description": self.description,
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "location": self.location,
            "timestamp": self.timestamp,
            "time": self.time_str,
            "datetime": self.datetime_str,
            "snapshot_path": self.snapshot_path,
            "metadata": self.metadata,
            "acknowledged": self.acknowledged,
        }


class AlertEngine:
    """
    Motor de alertas con:
    - Clasificación automática de prioridad
    - Cooldown por tipo+cámara para evitar spam
    - Snapshots de evidencia automáticos
    - Callbacks para notificación en tiempo real
    """

    def __init__(self):
        self._alerts: List[Alert] = []
        self._cooldowns: Dict[str, float] = defaultdict(float)
        self._callbacks: List[Callable] = []
        self._max_alerts: int = 1000
        self._alert_count_by_type: Dict[str, int] = defaultdict(int)

    def on_alert(self, callback: Callable):
        """Registrar callback para nuevas alertas."""
        self._callbacks.append(callback)

    def create_alert(
        self,
        alert_type: AlertType,
        title: str,
        camera_id: str = "",
        camera_name: str = "",
        location: str = "",
        description: str = "",
        frame: Optional["np.ndarray"] = None,
        priority: Optional[AlertPriority] = None,
        metadata: Optional[Dict] = None,
        bypass_cooldown: bool = False,
    ) -> Optional[Alert]:
        """
        Crear y emitir una alerta.

        Returns:
            Alert si se creó, None si está en cooldown.
        """
        # Verificar cooldown
        cooldown_key = f"{alert_type.value}:{camera_id}"
        now = time.time()

        if not bypass_cooldown:
            last_alert = self._cooldowns.get(cooldown_key, 0)
            if now - last_alert < settings.ALERT_COOLDOWN_SECONDS:
                return None

        # Auto-clasificar prioridad si no se especifica
        if priority is None:
            priority = self._classify_priority(alert_type)

        # Guardar snapshot si hay frame
        snapshot_path = None
        if frame is not None:
            snapshot_path = self._save_snapshot(frame, camera_id, alert_type)

        alert = Alert(
            alert_type=alert_type,
            priority=priority,
            title=title,
            description=description,
            camera_id=camera_id,
            camera_name=camera_name,
            location=location,
            snapshot_path=snapshot_path,
            metadata=metadata or {},
        )

        # Almacenar
        self._alerts.append(alert)
        if len(self._alerts) > self._max_alerts:
            self._alerts = self._alerts[-self._max_alerts:]

        self._cooldowns[cooldown_key] = now
        self._alert_count_by_type[alert_type.value] += 1

        # Notificar callbacks
        for cb in self._callbacks:
            try:
                cb(alert)
            except Exception as e:
                logger.error(f"Error en alert callback: {e}")

        icon = {
            AlertPriority.CRITICAL: "🚨",
            AlertPriority.WARNING: "⚠️",
            AlertPriority.INFO: "ℹ️",
        }.get(priority, "📋")

        logger.info(
            f"{icon} ALERTA [{priority.value.upper()}] "
            f"{title} | {camera_id} | {location}"
        )

        return alert

    def _classify_priority(self, alert_type: AlertType) -> AlertPriority:
        """Clasificar prioridad automáticamente según tipo."""
        priority_map = {
            AlertType.INTRUSION: AlertPriority.CRITICAL,
            AlertType.UNKNOWN_FACE: AlertPriority.WARNING,
            AlertType.LOITERING: AlertPriority.WARNING,
            AlertType.CROWD: AlertPriority.WARNING,
            AlertType.CAMERA_OFFLINE: AlertPriority.CRITICAL,
            AlertType.KNOWN_FACE: AlertPriority.INFO,
            AlertType.PERSON_DETECTED: AlertPriority.INFO,
            AlertType.CAMERA_ONLINE: AlertPriority.INFO,
            AlertType.SYSTEM: AlertPriority.INFO,
        }
        return priority_map.get(alert_type, AlertPriority.INFO)

    def _save_snapshot(
        self,
        frame: "np.ndarray",
        camera_id: str,
        alert_type: AlertType,
    ) -> Optional[str]:
        """Guardar snapshot de evidencia."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{camera_id}_{alert_type.value}_{timestamp}.jpg"
            filepath = ALERTS_DIR / filename

            cv2.imwrite(
                str(filepath),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, settings.ALERT_SNAPSHOT_QUALITY],
            )
            return str(filepath)
        except Exception as e:
            logger.error(f"Error guardando snapshot: {e}")
            return None

    def get_alerts(
        self,
        limit: int = 50,
        priority: Optional[AlertPriority] = None,
        camera_id: Optional[str] = None,
        alert_type: Optional[AlertType] = None,
    ) -> List[Alert]:
        """Obtener alertas con filtros."""
        filtered = self._alerts
        if priority:
            filtered = [a for a in filtered if a.priority == priority]
        if camera_id:
            filtered = [a for a in filtered if a.camera_id == camera_id]
        if alert_type:
            filtered = [a for a in filtered if a.alert_type == alert_type]
        return list(reversed(filtered[-limit:]))

    def acknowledge(self, alert_id: str) -> bool:
        """Marcar alerta como reconocida."""
        for alert in self._alerts:
            if alert.id == alert_id:
                alert.acknowledged = True
                return True
        return False

    def get_stats(self) -> Dict:
        """Estadísticas de alertas."""
        now = time.time()
        last_24h = [a for a in self._alerts if now - a.timestamp < 86400]
        return {
            "total": len(self._alerts),
            "last_24h": len(last_24h),
            "critical": len([a for a in last_24h if a.priority == AlertPriority.CRITICAL]),
            "warning": len([a for a in last_24h if a.priority == AlertPriority.WARNING]),
            "info": len([a for a in last_24h if a.priority == AlertPriority.INFO]),
            "by_type": dict(self._alert_count_by_type),
            "unacknowledged": len([a for a in self._alerts if not a.acknowledged]),
        }
