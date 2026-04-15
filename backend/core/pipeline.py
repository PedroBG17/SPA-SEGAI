"""
SEGAI — Processing Pipeline Orchestrator
Orquesta el flujo: Captura → YOLO → Dlib → ArcFace → Alertas.
Procesamiento multi-hilo con cola de frames para cada cámara.
"""
import cv2
import time
import threading
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, field
from collections import defaultdict, deque
from loguru import logger

from config import settings
from core.camera_manager import CameraManager, CameraState
from core.person_detector import PersonDetector, PersonDetection
from core.face_recognizer import FaceDetector, FaceRecognizer, FaceDetection
from core.alert_engine import AlertEngine, AlertType, AlertPriority
from core.storage_manager import StorageManager


@dataclass
class FrameResult:
    """Resultado del procesamiento de un frame."""
    cam_id: str
    timestamp: float
    frame: np.ndarray
    annotated_frame: Optional[np.ndarray] = None
    persons: List[PersonDetection] = field(default_factory=list)
    faces: List[FaceDetection] = field(default_factory=list)
    person_count: int = 0
    face_count: int = 0
    known_faces: int = 0
    unknown_faces: int = 0
    processing_time_ms: float = 0.0


class ProcessingPipeline:
    """
    Pipeline principal que orquesta todo el procesamiento de IA.
    
    Flujo por frame:
    1. Captura de frame (CameraManager)
    2. Detección de personas (YOLOv8)
    3. Detección facial en regiones de personas (Dlib)
    4. Reconocimiento facial (ArcFace)
    5. Generación de alertas (AlertEngine)
    6. Anotación visual del frame
    7. Emisión via WebSocket
    """

    def __init__(
        self,
        camera_manager: CameraManager,
        person_detector: PersonDetector,
        face_detector: FaceDetector,
        face_recognizer: FaceRecognizer,
        alert_engine: AlertEngine,
        storage_manager: Optional['StorageManager'] = None,
    ):
        self.camera_manager = camera_manager
        self.person_detector = person_detector
        self.face_detector = face_detector
        self.face_recognizer = face_recognizer
        self.alert_engine = alert_engine
        self.storage = storage_manager or StorageManager()
        self._recorders: Dict[str, 'VideoRecorder'] = {}

        self._running = False
        self._threads: Dict[str, threading.Thread] = {}
        self._results: Dict[str, FrameResult] = {}
        self._results_lock = threading.Lock()
        self._frame_counter: Dict[str, int] = defaultdict(int)
        self._on_result_callbacks: List[Callable] = []

        # Estadísticas globales
        self._stats = {
            "total_frames_processed": 0,
            "total_persons_detected": 0,
            "total_faces_detected": 0,
            "total_faces_recognized": 0,
            "avg_processing_time_ms": 0.0,
        }
        self._processing_times: deque = deque(maxlen=100)

    def on_result(self, callback: Callable):
        """Registrar callback para resultados de procesamiento."""
        self._on_result_callbacks.append(callback)

    def start(self):
        """Iniciar pipeline para todas las cámaras."""
        if self._running:
            return

        self._running = True

        # Inicializar modelos
        logger.info("🔄 Inicializando modelos de IA...")
        self.person_detector.initialize()
        self.face_detector.initialize()
        self.face_recognizer.set_face_detector(self.face_detector)
        self.face_recognizer.initialize()

        # Iniciar thread de procesamiento por cámara
        for cam_id in self.camera_manager.get_camera_ids():
            self._start_camera_pipeline(cam_id)

        logger.success(
            f"✅ Pipeline iniciado para "
            f"{len(self._threads)} cámaras"
        )

    def stop(self):
        """Detener todo el procesamiento."""
        self._running = False
        for thread in self._threads.values():
            thread.join(timeout=5)
        self._threads.clear()
        logger.info("⏹️ Pipeline detenido")

    def _start_camera_pipeline(self, cam_id: str):
        """Iniciar procesamiento para una cámara específica."""
        thread = threading.Thread(
            target=self._process_camera_loop,
            args=(cam_id,),
            name=f"pipeline-{cam_id}",
            daemon=True,
        )
        self._threads[cam_id] = thread
        thread.start()

    def _process_camera_loop(self, cam_id: str):
        """Bucle de procesamiento para una cámara."""
        logger.info(f"🎬 [{cam_id}] Pipeline de procesamiento iniciado")

        while self._running:
            try:
                frame = self.camera_manager.get_frame(cam_id)
                if frame is None:
                    time.sleep(0.1)
                    continue

                # Procesar solo cada N frames para rendimiento
                self._frame_counter[cam_id] += 1
                if self._frame_counter[cam_id] % settings.DETECTION_INTERVAL != 0:
                    time.sleep(0.01)
                    continue

                result = self._process_frame(cam_id, frame)

                with self._results_lock:
                    self._results[cam_id] = result

                # Notificar callbacks
                for cb in self._on_result_callbacks:
                    try:
                        cb(result)
                    except Exception as e:
                        logger.error(f"Error en result callback: {e}")

                # Control de velocidad
                time.sleep(0.01)

            except Exception as e:
                logger.error(f"❌ [{cam_id}] Error en pipeline: {e}")
                time.sleep(1)

    def _process_frame(self, cam_id: str, frame: np.ndarray) -> FrameResult:
        """
        Procesar un frame completo a través del pipeline de IA.
        """
        start_time = time.time()
        cam_state = self.camera_manager.get_all_states().get(cam_id)
        cam_name = cam_state.name if cam_state else cam_id
        cam_location = cam_state.location if cam_state else ""

        # ─── 1) Detección de Personas (YOLO) ───
        persons = self.person_detector.detect(frame, track=True, cam_id=cam_id)

        # ─── 1.5) Behavior Analysis ───
        # Intrusion Zone Check
        if settings.INTRUSION_ZONE_ALERT and persons:
            self._check_intrusion_zones(cam_id, persons, frame, cam_name, cam_location)

        # Loitering Detection
        if settings.LOITERING_ENABLED and persons:
            self._check_loitering(cam_id, persons, frame, cam_name, cam_location)

        # Crowd Detection
        if settings.CROWD_DETECTION_ENABLED:
            person_only = [p for p in persons if p.class_name == "Persona"]
            if len(person_only) >= settings.CROWD_THRESHOLD:
                self.alert_engine.create_alert(
                    alert_type=AlertType.CROWD,
                    title=f"⚠️ Aglomeración: {len(person_only)} personas",
                    description=f"Se detectaron {len(person_only)} personas simultáneamente",
                    camera_id=cam_id,
                    camera_name=cam_name,
                    location=cam_location,
                    frame=frame,
                    priority=AlertPriority.WARNING,
                    metadata={"count": len(person_only)},
                )

        # ─── 2) Detección Facial (Dlib) ───
        faces: List[FaceDetection] = []

        # Detectar rostros dentro de regiones de personas detectadas
        if persons:
            for person in persons:
                if person.class_name != "Persona":
                    continue
                x1, y1, x2, y2 = person.bbox
                # Expandir región y enfocar en parte superior (cabeza)
                head_y2 = y1 + int((y2 - y1) * 0.5)  # Mitad superior
                pad = 20
                px1 = max(0, x1 - pad)
                py1 = max(0, y1 - pad)
                px2 = min(frame.shape[1], x2 + pad)
                py2 = min(frame.shape[0], head_y2 + pad)

                person_crop = frame[py1:py2, px1:px2]
                if person_crop.size == 0:
                    continue

                crop_faces = self.face_detector.detect_faces(person_crop)
                # Ajustar coordenadas al frame completo
                for face in crop_faces:
                    fx1, fy1, fx2, fy2 = face.bbox
                    face.bbox = (fx1 + px1, fy1 + py1, fx2 + px1, fy2 + py1)
                    if face.landmarks is not None:
                        face.landmarks[:, 0] += px1
                        face.landmarks[:, 1] += py1
                    faces.append(face)
        else:
            # Si no hay personas, buscar rostros en frame completo
            faces = self.face_detector.detect_faces(frame)

        # ─── 3) Reconocimiento Facial (ArcFace) ───
        if faces:
            faces = self.face_recognizer.detect_and_recognize(
                frame, face_detections=faces
            )

        # ─── 4) Generar Alertas ───
        known_count = 0
        unknown_count = 0

        for face in faces:
            if face.is_known:
                known_count += 1
                self.alert_engine.create_alert(
                    alert_type=AlertType.KNOWN_FACE,
                    title=f"Rostro reconocido: {face.identity}",
                    description=(
                        f"Confianza: {face.identity_confidence:.1%}"
                    ),
                    camera_id=cam_id,
                    camera_name=cam_name,
                    location=cam_location,
                    frame=frame,
                    metadata={
                        "identity": face.identity,
                        "confidence": face.identity_confidence,
                    },
                )
            else:
                unknown_count += 1
                if settings.UNKNOWN_FACE_ALERT:
                    self.alert_engine.create_alert(
                        alert_type=AlertType.UNKNOWN_FACE,
                        title="Rostro NO identificado",
                        description="Persona no registrada en el sistema",
                        camera_id=cam_id,
                        camera_name=cam_name,
                        location=cam_location,
                        frame=frame,
                        priority=AlertPriority.WARNING,
                    )

        # Alerta de persona detectada
        if persons:
            person_only = [p for p in persons if p.class_name == "Persona"]
            if person_only:
                self.alert_engine.create_alert(
                    alert_type=AlertType.PERSON_DETECTED,
                    title=f"{len(person_only)} persona(s) detectada(s)",
                    camera_id=cam_id,
                    camera_name=cam_name,
                    location=cam_location,
                    frame=frame,
                    metadata={"count": len(person_only)},
                )

        # ─── Guardar en OneDrive ───
        # Snapshots de eventos importantes
        if unknown_count > 0:
            self.storage.save_alert_snapshot(frame, cam_id, "rostro_desconocido")
        if known_count > 0:
            self.storage.save_alert_snapshot(frame, cam_id, "rostro_reconocido")
        if len(persons) > 0 and self._frame_counter[cam_id] % 30 == 0:
            self.storage.save_snapshot(frame, cam_id, "personas_detectadas")

        # Grabación continua (segmentos de 15 min)
        if settings.RECORDING_ENABLED:
            self._record_frame(cam_id, frame)

        # ─── 5) Anotar Frame ───
        annotated = self._annotate_frame(frame.copy(), persons, faces, cam_id)

        # ─── Estadísticas ───
        proc_time = (time.time() - start_time) * 1000
        self._processing_times.append(proc_time)
        self._stats["total_frames_processed"] += 1
        self._stats["total_persons_detected"] += len(persons)
        self._stats["total_faces_detected"] += len(faces)
        self._stats["total_faces_recognized"] += known_count
        self._stats["avg_processing_time_ms"] = round(
            sum(self._processing_times) / len(self._processing_times), 1
        )

        return FrameResult(
            cam_id=cam_id,
            timestamp=time.time(),
            frame=frame,
            annotated_frame=annotated,
            persons=persons,
            faces=faces,
            person_count=len(persons),
            face_count=len(faces),
            known_faces=known_count,
            unknown_faces=unknown_count,
            processing_time_ms=round(proc_time, 1),
        )

    def _annotate_frame(
        self,
        frame: np.ndarray,
        persons: List[PersonDetection],
        faces: List[FaceDetection],
        cam_id: str,
    ) -> np.ndarray:
        """Dibujar anotaciones de IA sobre el frame."""
        # Personas (bbox verde)
        for p in persons:
            x1, y1, x2, y2 = p.bbox
            color = (0, 255, 0)  # Verde
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"Persona {p.confidence:.0%}"
            if p.track_id is not None:
                label = f"ID:{p.track_id} {p.confidence:.0%}"
            self._draw_label(frame, label, (x1, y1 - 8), color)

        # Rostros
        for f in faces:
            x1, y1, x2, y2 = f.bbox
            if f.is_known:
                color = (0, 255, 128)  # Verde claro → conocido
                label = f"{f.identity} {f.identity_confidence:.0%}"
            else:
                color = (0, 0, 255)  # Rojo → desconocido
                label = "DESCONOCIDO"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            self._draw_label(frame, label, (x1, y1 - 8), color)

            # Dibujar landmarks
            if f.landmarks is not None:
                for point in f.landmarks:
                    cv2.circle(
                        frame,
                        (int(point[0]), int(point[1])),
                        1, (255, 255, 0), -1,
                    )

        # Info overlay
        h, w = frame.shape[:2]
        info = f"{cam_id} | Personas: {len(persons)} | Rostros: {len(faces)}"
        cv2.putText(
            frame, info, (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 212, 255), 1,
        )
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(
            frame, timestamp, (w - 200, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
        )

        return frame

    @staticmethod
    def _draw_label(
        frame: np.ndarray, text: str, position: tuple, color: tuple
    ):
        """Dibujar etiqueta con fondo semitransparente."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        x, y = position
        y = max(y, th + 4)
        cv2.rectangle(
            frame, (x, y - th - 4), (x + tw + 4, y + 2), (0, 0, 0), -1
        )
        cv2.putText(frame, text, (x + 2, y - 2), font, scale, color, thickness)

    def get_result(self, cam_id: str) -> Optional[FrameResult]:
        """Obtener último resultado de una cámara."""
        with self._results_lock:
            return self._results.get(cam_id)

    def get_all_results(self) -> Dict[str, FrameResult]:
        """Obtener resultados de todas las cámaras."""
        with self._results_lock:
            return dict(self._results)

    def get_stats(self) -> Dict:
        """Estadísticas globales del pipeline."""
        return {
            **self._stats,
            "active_cameras": len(self._threads),
            "results_buffer": len(self._results),
            "storage": self.storage.get_storage_stats() if self.storage else {},
        }

    def _record_frame(self, cam_id: str, frame: np.ndarray):
        """Grabar frame en segmento de video."""
        recorder = self._recorders.get(cam_id)

        # Crear nuevo segmento si no existe o si excedió duración
        if recorder is None or recorder.duration > settings.RECORDING_SEGMENT_MINUTES * 60:
            if recorder:
                recorder.stop()
            h, w = frame.shape[:2]
            recorder = self.storage.start_recording(
                cam_id=cam_id,
                resolution=(w, h),
                fps=10.0,
            )
            if recorder:
                self._recorders[cam_id] = recorder

        if recorder and recorder.is_recording:
            recorder.write_frame(frame)

    def _check_intrusion_zones(self, cam_id, persons, frame, cam_name, cam_location):
        """Verificar si alguna persona está dentro de una zona de intrusión."""
        try:
            from core.settings_manager import SettingsManager
            # Load zones for this camera
            sm = SettingsManager.__new__(SettingsManager)
            sm._file = settings.DATABASE_URL  # Fallback
            # Try to load zones from settings.json
            import json
            settings_file = Path(__file__).parent.parent / "data" / "settings.json"
            if settings_file.exists():
                with open(settings_file, "r") as f:
                    data = json.load(f)
                zones = data.get("intrusion_zones", {}).get(cam_id, [])
            else:
                zones = []

            if not zones:
                return

            for person in persons:
                if person.class_name != "Persona":
                    continue
                cx, cy = person.center
                for zone in zones:
                    polygon = zone.get("points", [])
                    zone_name = zone.get("name", "Zona")
                    if self._point_in_polygon(cx, cy, polygon):
                        self.alert_engine.create_alert(
                            alert_type=AlertType.INTRUSION,
                            title=f"🚨 INTRUSIÓN en {zone_name}",
                            description=f"Persona detectada dentro de zona restringida: {zone_name}",
                            camera_id=cam_id,
                            camera_name=cam_name,
                            location=cam_location,
                            frame=frame,
                            priority=AlertPriority.CRITICAL,
                            metadata={
                                "zone": zone_name,
                                "track_id": person.track_id,
                                "position": (cx, cy),
                            },
                        )
        except Exception as e:
            logger.debug(f"Zone check error: {e}")

    def _check_loitering(self, cam_id, persons, frame, cam_name, cam_location):
        """Detectar merodeo: persona en la misma área por mucho tiempo."""
        for person in persons:
            if person.track_id is None or person.class_name != "Persona":
                continue
            duration = self.person_detector.get_track_duration(cam_id, person.track_id)
            if duration >= settings.LOITERING_THRESHOLD_SECONDS:
                self.alert_engine.create_alert(
                    alert_type=AlertType.LOITERING,
                    title=f"⚠️ Merodeo detectado ({int(duration)}s)",
                    description=f"Persona ID#{person.track_id} lleva {int(duration)}s en escena",
                    camera_id=cam_id,
                    camera_name=cam_name,
                    location=cam_location,
                    frame=frame,
                    priority=AlertPriority.WARNING,
                    metadata={
                        "track_id": person.track_id,
                        "duration_seconds": int(duration),
                    },
                )

        # Cleanup old tracks periodically
        self.person_detector.cleanup_old_tracks(cam_id)

    @staticmethod
    def _point_in_polygon(x: int, y: int, polygon: list) -> bool:
        """Ray-casting para verificar si un punto está dentro de un polígono."""
        n = len(polygon)
        if n < 3:
            return False
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside

