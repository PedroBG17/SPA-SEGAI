"""
SEGAI — Person Detector (YOLOv8)
Detección de personas y objetos en tiempo real con tracking persistente.
Auto-adapta rendimiento según hardware (CPU/CUDA/MPS).
"""
import numpy as np
import time
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
from collections import defaultdict
from loguru import logger

from config import settings


@dataclass
class PersonDetection:
    """Resultado de una detección de persona/objeto."""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int = 0
    class_name: str = "person"
    track_id: Optional[int] = None

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


class PersonDetector:
    """
    Detector de personas y objetos con YOLOv8.
    - Tracking persistente con ByteTrack (IDs únicos por persona)
    - Filtrado por tamaño mínimo (elimina falsos positivos lejanos)
    - Multi-clase: persona, vehículo, animal
    - Auto-adapta modelo según hardware disponible
    """

    def __init__(self):
        self._model = None
        self._initialized = False
        self._device = settings.YOLO_DEVICE

        # Tracking state per camera
        self._track_history: Dict[str, Dict[int, List]] = defaultdict(lambda: defaultdict(list))
        self._track_first_seen: Dict[str, Dict[int, float]] = defaultdict(lambda: defaultdict(float))

    def initialize(self):
        """Cargar modelo YOLO con warm-up."""
        if self._initialized:
            return

        try:
            from ultralytics import YOLO
            model_name = settings.YOLO_MODEL
            logger.info(f"🔄 Cargando modelo YOLO: {model_name} en {self._device}...")
            self._model = YOLO(model_name)

            # Warm-up
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self._model.predict(
                dummy,
                device=self._device,
                verbose=False,
                conf=settings.YOLO_CONFIDENCE,
            )

            self._initialized = True
            logger.success(
                f"✅ YOLO {model_name} cargado en {self._device.upper()} "
                f"(conf={settings.YOLO_CONFIDENCE}, iou={settings.YOLO_IOU_THRESHOLD})"
            )
        except Exception as e:
            logger.error(f"❌ Error cargando YOLO: {e}")
            raise

    def detect(
        self,
        frame: np.ndarray,
        confidence: Optional[float] = None,
        track: bool = None,
        cam_id: str = "",
    ) -> List[PersonDetection]:
        """
        Detectar personas (y opcionalmente otros objetos) en un frame.

        Args:
            frame: Imagen BGR de OpenCV.
            confidence: Umbral de confianza override.
            track: Usar tracking. None = usar config.
            cam_id: ID de cámara para tracking persistente.

        Returns:
            Lista de PersonDetection filtradas y con tracking IDs.
        """
        if not self._initialized:
            self.initialize()

        conf = confidence or settings.YOLO_CONFIDENCE
        use_track = track if track is not None else settings.YOLO_TRACK_ENABLED

        # Clases a detectar
        if settings.YOLO_MULTI_CLASS:
            classes = settings.YOLO_CLASSES
        else:
            classes = [settings.YOLO_PERSON_CLASS_ID]

        detections: List[PersonDetection] = []

        try:
            if use_track:
                results = self._model.track(
                    frame,
                    device=self._device,
                    verbose=False,
                    conf=conf,
                    iou=settings.YOLO_IOU_THRESHOLD,
                    classes=classes,
                    persist=True,
                    tracker="bytetrack.yaml",
                    max_det=settings.YOLO_MAX_DETECTIONS,
                )
            else:
                results = self._model.predict(
                    frame,
                    device=self._device,
                    verbose=False,
                    conf=conf,
                    iou=settings.YOLO_IOU_THRESHOLD,
                    classes=classes,
                    max_det=settings.YOLO_MAX_DETECTIONS,
                )

            names = results[0].names if results else {}

            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue

                for i in range(len(boxes)):
                    box = boxes[i]
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf_val = float(box.conf[0])
                    cls_id = int(box.cls[0])

                    # Filtrar por tamaño mínimo de bbox
                    area = (x2 - x1) * (y2 - y1)
                    if area < settings.YOLO_MIN_BOX_AREA:
                        continue

                    track_id = None
                    if use_track and box.id is not None:
                        track_id = int(box.id[0])

                        # Registrar tracking history
                        center = ((x1 + x2) // 2, (y1 + y2) // 2)
                        self._track_history[cam_id][track_id].append(center)
                        # Mantener solo últimos 60 puntos
                        if len(self._track_history[cam_id][track_id]) > 60:
                            self._track_history[cam_id][track_id] = \
                                self._track_history[cam_id][track_id][-60:]

                        # Registrar primera vez visto
                        if track_id not in self._track_first_seen[cam_id]:
                            self._track_first_seen[cam_id][track_id] = time.time()

                    class_name = names.get(cls_id, "unknown")
                    # Map to Spanish labels
                    label_map = {
                        "person": "Persona", "car": "Vehículo", "bus": "Bus",
                        "truck": "Camión", "cat": "Gato", "dog": "Perro",
                    }

                    det = PersonDetection(
                        bbox=(x1, y1, x2, y2),
                        confidence=conf_val,
                        class_id=cls_id,
                        class_name=label_map.get(class_name, class_name),
                        track_id=track_id,
                    )
                    detections.append(det)

        except Exception as e:
            logger.error(f"Error en detección YOLO: {e}")

        return detections

    def get_track_duration(self, cam_id: str, track_id: int) -> float:
        """Obtener cuánto tiempo lleva un track_id en escena (segundos)."""
        first_seen = self._track_first_seen.get(cam_id, {}).get(track_id)
        if first_seen is None:
            return 0.0
        return time.time() - first_seen

    def get_track_path(self, cam_id: str, track_id: int) -> List[Tuple[int, int]]:
        """Obtener historial de posiciones de un track_id."""
        return list(self._track_history.get(cam_id, {}).get(track_id, []))

    def cleanup_old_tracks(self, cam_id: str, max_age_seconds: float = 120):
        """Limpiar tracks antiguos para liberar memoria."""
        now = time.time()
        to_remove = []
        for tid, first_seen in self._track_first_seen.get(cam_id, {}).items():
            if now - first_seen > max_age_seconds:
                to_remove.append(tid)
        for tid in to_remove:
            self._track_first_seen[cam_id].pop(tid, None)
            self._track_history[cam_id].pop(tid, None)

    def detect_all_objects(
        self, frame: np.ndarray, confidence: Optional[float] = None
    ) -> List[PersonDetection]:
        """Detectar todos los objetos (todas las clases COCO)."""
        if not self._initialized:
            self.initialize()

        conf = confidence or settings.YOLO_CONFIDENCE
        detections = []

        try:
            results = self._model.predict(
                frame, device=self._device, verbose=False, conf=conf
            )
            for result in results:
                if result.boxes is None:
                    continue
                names = result.names
                for i in range(len(result.boxes)):
                    box = result.boxes[i]
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cls_id = int(box.cls[0])
                    detections.append(PersonDetection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(box.conf[0]),
                        class_id=cls_id,
                        class_name=names.get(cls_id, "unknown"),
                    ))
        except Exception as e:
            logger.error(f"Error en detección YOLO (all): {e}")

        return detections

    @property
    def is_ready(self) -> bool:
        return self._initialized
