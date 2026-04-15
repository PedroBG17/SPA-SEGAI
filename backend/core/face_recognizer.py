"""
SEGAI — Face Detector & Recognizer
Detección facial con Dlib + Reconocimiento con ArcFace/InsightFace.
Pipeline: Dlib HOG/CNN → Landmarks 68pts → ArcFace Embedding → Matching.
"""
import cv2
try:
    import dlib
except ImportError:
    dlib = None
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
from scipy.spatial.distance import cosine
from loguru import logger


from config import settings, KNOWN_FACES_DIR, MODELS_DIR


@dataclass
class FaceDetection:
    """Resultado de detección facial."""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    landmarks: Optional[np.ndarray] = None  # 68 or 5 landmarks
    embedding: Optional[np.ndarray] = None  # 512-d ArcFace or 128-d dlib
    identity: Optional[str] = None
    identity_confidence: float = 0.0
    is_known: bool = False

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


class FaceDetector:
    """
    Detección facial usando Dlib.
    Soporta detector HOG (rápido, CPU) y CNN (preciso, GPU).
    Incluye predictor de landmarks de 68 puntos.
    """

    def __init__(self):
        self._detector_hog = None
        self._detector_cnn = None
        self._shape_predictor = None
        self._initialized = False

    def initialize(self):
        """Inicializar detectores Dlib."""
        if self._initialized:
            return
        if dlib is None:
            logger.warning("⚠️ Dlib no está instalado. Face Detector desactivado.")
            self._initialized = True
            return
            
        try:
            # Detector HOG (siempre disponible, es built-in)
            self._detector_hog = dlib.get_frontal_face_detector()
            logger.info("✅ Dlib HOG detector cargado")

            # Detector CNN (más preciso, necesita modelo)
            cnn_model_path = MODELS_DIR / "mmod_human_face_detector.dat"
            if cnn_model_path.exists():
                self._detector_cnn = dlib.cnn_face_detection_model_v1(
                    str(cnn_model_path)
                )
                logger.info("✅ Dlib CNN detector cargado")
            else:
                logger.warning(
                    f"⚠️ CNN model no encontrado en {cnn_model_path}. "
                    f"Usando solo HOG. Descargar de: "
                    f"http://dlib.net/files/mmod_human_face_detector.dat.bz2"
                )

            # Shape predictor 68 landmarks
            shape_model_path = MODELS_DIR / "shape_predictor_68_face_landmarks.dat"
            if shape_model_path.exists():
                self._shape_predictor = dlib.shape_predictor(str(shape_model_path))
                logger.info("✅ Dlib 68-landmark predictor cargado")
            else:
                # Intentar con 5 landmarks (más ligero)
                shape5_path = MODELS_DIR / "shape_predictor_5_face_landmarks.dat"
                if shape5_path.exists():
                    self._shape_predictor = dlib.shape_predictor(str(shape5_path))
                    logger.info("✅ Dlib 5-landmark predictor cargado")
                else:
                    logger.warning(
                        f"⚠️ Shape predictor no encontrado. "
                        f"Descargar de: http://dlib.net/files/"
                        f"shape_predictor_68_face_landmarks.dat.bz2"
                    )

            self._initialized = True
            logger.success("✅ Face Detector inicializado")

        except Exception as e:
            logger.error(f"❌ Error inicializando Face Detector: {e}")
            raise

    def detect_faces(
        self,
        frame: np.ndarray,
        method: Optional[str] = None,
        upsample: int = 1,
    ) -> List[FaceDetection]:
        """
        Detectar rostros en un frame.

        Args:
            frame: Imagen BGR de OpenCV.
            method: "hog" o "cnn". None usa el configurado.
            upsample: Nivel de upsampling (1-2).

        Returns:
            Lista de FaceDetection con bounding boxes y landmarks.
        """
        if not self._initialized:
            self.initialize()
            
        if dlib is None:
            return []

        method = method or settings.DLIB_DETECTOR
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections: List[FaceDetection] = []

        try:
            if method == "cnn" and self._detector_cnn:
                dlib_dets = self._detector_cnn(rgb, upsample)
                for det in dlib_dets:
                    rect = det.rect
                    conf = det.confidence
                    face = self._process_face(frame, rgb, rect, conf)
                    if face:
                        detections.append(face)
            else:
                dlib_dets, scores, _ = self._detector_hog.run(rgb, upsample)
                for rect, score in zip(dlib_dets, scores):
                    face = self._process_face(frame, rgb, rect, float(score))
                    if face:
                        detections.append(face)

        except Exception as e:
            logger.error(f"Error en detección facial: {e}")

        return detections

    def _process_face(
        self,
        frame_bgr: np.ndarray,
        frame_rgb: np.ndarray,
        rect: "Any",  # type: ignore
        confidence: float,
    ) -> Optional[FaceDetection]:
        """Procesar una detección facial: extraer bbox y landmarks."""
        x1 = max(0, rect.left())
        y1 = max(0, rect.top())
        x2 = min(frame_bgr.shape[1], rect.right())
        y2 = min(frame_bgr.shape[0], rect.bottom())

        # Filtrar por tamaño mínimo
        if (x2 - x1) < settings.FACE_MIN_SIZE or (y2 - y1) < settings.FACE_MIN_SIZE:
            return None

        landmarks = None
        if self._shape_predictor:
            shape = self._shape_predictor(frame_rgb, rect)
            landmarks = np.array(
                [(shape.part(i).x, shape.part(i).y) for i in range(shape.num_parts)]
            )

        return FaceDetection(
            bbox=(x1, y1, x2, y2),
            confidence=confidence,
            landmarks=landmarks,
        )

    def extract_face_chip(
        self,
        frame: np.ndarray,
        face: FaceDetection,
        size: int = 112,
    ) -> Optional[np.ndarray]:
        """
        Extraer chip facial alineado para reconocimiento.
        Usa landmarks para alineación afín.
        """
        if face.landmarks is None:
            # Sin landmarks, crop directo
            x1, y1, x2, y2 = face.bbox
            chip = frame[y1:y2, x1:x2]
            return cv2.resize(chip, (size, size))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rect = dlib.rectangle(
            face.bbox[0], face.bbox[1], face.bbox[2], face.bbox[3]
        )
        shape = dlib.full_object_detection(
            rect,
            [dlib.point(int(p[0]), int(p[1])) for p in face.landmarks],
        )

        chip = dlib.get_face_chip(rgb, shape, size=size, padding=0.25)
        return cv2.cvtColor(np.array(chip), cv2.COLOR_RGB2BGR)

    @property
    def is_ready(self) -> bool:
        return self._initialized


class FaceRecognizer:
    """
    Reconocimiento facial usando ArcFace (InsightFace) o Dlib.
    Genera embeddings de 512-d (ArcFace) o 128-d (Dlib) para matching.
    """

    def __init__(self):
        self._engine = settings.FACE_RECOGNITION_ENGINE
        self._arcface_app = None
        self._dlib_encoder = None
        self._initialized = False
        self._known_faces: Dict[str, List[np.ndarray]] = {}
        self._face_detector = None

    def set_face_detector(self, detector: FaceDetector):
        """Inyectar el detector de rostros."""
        self._face_detector = detector

    def initialize(self):
        """Cargar modelo de reconocimiento facial."""
        if self._initialized:
            return

        try:
            if self._engine == "arcface":
                self._init_arcface()
            else:
                self._init_dlib()

            self._load_known_faces()
            self._initialized = True

        except Exception as e:
            logger.warning(f"⚠️ Reconocimiento Facial desactivado (Módulos no instalados): {e}")
            self._initialized = True  # Marca como inicializado para no reintentar en bucle

    def _init_arcface(self):
        """Inicializar ArcFace via InsightFace."""
        import insightface
        from insightface.app import FaceAnalysis

        logger.info(f"🔄 Cargando ArcFace modelo: {settings.ARCFACE_MODEL}...")
        self._arcface_app = FaceAnalysis(
            name=settings.ARCFACE_MODEL,
            root=str(MODELS_DIR),
            providers=["CPUExecutionProvider"],  # Cambiar a CUDAExecutionProvider para GPU
        )
        self._arcface_app.prepare(ctx_id=0, det_size=(640, 640))
        logger.success("✅ ArcFace (InsightFace) inicializado")

    def _init_dlib(self):
        """Inicializar encoder de Dlib."""
        model_path = MODELS_DIR / "dlib_face_recognition_resnet_model_v1.dat"
        if model_path.exists():
            self._dlib_encoder = dlib.face_recognition_model_v1(str(model_path))
            logger.success("✅ Dlib face encoder inicializado")
        else:
            logger.error(
                f"❌ Modelo Dlib no encontrado: {model_path}. "
                f"Descargar: http://dlib.net/files/"
                f"dlib_face_recognition_resnet_model_v1.dat.bz2"
            )
            raise FileNotFoundError(str(model_path))

    def get_embedding(
        self,
        frame: np.ndarray,
        face: FaceDetection,
    ) -> Optional[np.ndarray]:
        """
        Generar embedding facial para un rostro detectado.

        Args:
            frame: Frame original BGR.
            face: Detección facial con bbox y landmarks.

        Returns:
            Vector de embedding (512-d ArcFace / 128-d Dlib).
        """
        if not self._initialized:
            self.initialize()

        try:
            if self._engine == "arcface":
                return self._get_arcface_embedding(frame, face)
            else:
                return self._get_dlib_embedding(frame, face)
        except Exception as e:
            logger.error(f"Error generando embedding: {e}")
            return None

    def _get_arcface_embedding(
        self, frame: np.ndarray, face: FaceDetection
    ) -> Optional[np.ndarray]:
        """Embedding con ArcFace/InsightFace."""
        x1, y1, x2, y2 = face.bbox
        # Expandir región para mejor reconocimiento
        h, w = frame.shape[:2]
        pad = int(max(x2 - x1, y2 - y1) * 0.3)
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return None

        faces = self._arcface_app.get(face_crop)
        if faces:
            embedding = faces[0].embedding
            # Normalizar
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            return embedding
        return None

    def _get_dlib_embedding(
        self, frame: np.ndarray, face: FaceDetection
    ) -> Optional[np.ndarray]:
        """Embedding con Dlib ResNet."""
        if self._dlib_encoder is None or face.landmarks is None:
            return None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rect = dlib.rectangle(
            face.bbox[0], face.bbox[1], face.bbox[2], face.bbox[3]
        )
        shape = dlib.full_object_detection(
            rect,
            [dlib.point(int(p[0]), int(p[1])) for p in face.landmarks],
        )
        embedding = self._dlib_encoder.compute_face_descriptor(rgb, shape)
        return np.array(embedding)

    def identify(
        self,
        embedding: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Tuple[Optional[str], float]:
        """
        Identificar un rostro comparando con la base de datos.

        Args:
            embedding: Vector de embedding facial.
            threshold: Umbral de distancia coseno (menor = más estricto).

        Returns:
            (nombre, confianza) o (None, 0.0) si no se reconoce.
        """
        threshold = threshold or settings.FACE_MATCH_THRESHOLD
        best_match: Optional[str] = None
        best_distance: float = float("inf")

        for name, embeddings_list in self._known_faces.items():
            for known_emb in embeddings_list:
                dist = cosine(embedding, known_emb)
                if dist < best_distance:
                    best_distance = dist
                    best_match = name

        if best_distance < threshold and best_match:
            confidence = 1.0 - best_distance
            return best_match, confidence

        return None, 0.0

    def detect_and_recognize(
        self,
        frame: np.ndarray,
        face_detections: Optional[List[FaceDetection]] = None,
    ) -> List[FaceDetection]:
        """
        Pipeline completo: detectar rostros + generar embeddings + identificar.

        Args:
            frame: Frame BGR.
            face_detections: Detecciones previas (opcional, evita re-detectar).

        Returns:
            Lista de FaceDetection con identidad y embedding.
        """
        if not self._initialized:
            self.initialize()

        if face_detections is None and self._face_detector:
            face_detections = self._face_detector.detect_faces(frame)

        if not face_detections:
            return []

        results = []
        for face in face_detections:
            embedding = self.get_embedding(frame, face)
            if embedding is not None:
                face.embedding = embedding
                identity, conf = self.identify(embedding)
                face.identity = identity
                face.identity_confidence = conf
                face.is_known = identity is not None
            results.append(face)

        return results

    # ─── Known Faces Database ─────────────────────

    def _load_known_faces(self):
        """
        Cargar rostros conocidos desde el directorio.
        Estructura: known_faces/nombre_persona/imagen.jpg
        """
        self._known_faces.clear()
        if not KNOWN_FACES_DIR.exists():
            logger.warning(f"⚠️ Directorio de rostros no existe: {KNOWN_FACES_DIR}")
            return

        for person_dir in KNOWN_FACES_DIR.iterdir():
            if not person_dir.is_dir():
                continue
            name = person_dir.name
            embeddings = []

            for img_path in person_dir.glob("*"):
                if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
                    continue
                try:
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue

                    if self._engine == "arcface" and self._arcface_app:
                        faces = self._arcface_app.get(img)
                        if faces:
                            emb = faces[0].embedding
                            norm = np.linalg.norm(emb)
                            if norm > 0:
                                emb = emb / norm
                            embeddings.append(emb)
                    elif self._dlib_encoder and self._face_detector:
                        dets = self._face_detector.detect_faces(img)
                        for det in dets:
                            emb = self._get_dlib_embedding(img, det)
                            if emb is not None:
                                embeddings.append(emb)
                except Exception as e:
                    logger.warning(f"Error procesando {img_path}: {e}")

            if embeddings:
                self._known_faces[name] = embeddings
                logger.info(
                    f"👤 Registrado: {name} ({len(embeddings)} embeddings)"
                )

        total = sum(len(v) for v in self._known_faces.values())
        logger.success(
            f"✅ {len(self._known_faces)} personas cargadas "
            f"({total} embeddings total)"
        )

    def register_face(
        self,
        name: str,
        image: np.ndarray,
    ) -> bool:
        """
        Registrar un nuevo rostro en la base de datos.

        Args:
            name: Nombre de la persona.
            image: Imagen BGR con el rostro.

        Returns:
            True si se registró exitosamente.
        """
        try:
            person_dir = KNOWN_FACES_DIR / name
            person_dir.mkdir(parents=True, exist_ok=True)

            # Guardar imagen
            count = len(list(person_dir.glob("*.jpg")))
            img_path = person_dir / f"{name}_{count + 1}.jpg"
            cv2.imwrite(str(img_path), image)

            # Generar embedding
            embedding = None
            if self._engine == "arcface" and self._arcface_app:
                faces = self._arcface_app.get(image)
                if faces:
                    embedding = faces[0].embedding
                    norm = np.linalg.norm(embedding)
                    if norm > 0:
                        embedding = embedding / norm

            if embedding is not None:
                if name not in self._known_faces:
                    self._known_faces[name] = []
                self._known_faces[name].append(embedding)
                logger.success(f"✅ Rostro registrado: {name}")
                return True
            else:
                logger.warning(f"⚠️ No se detectó rostro en la imagen para {name}")
                return False

        except Exception as e:
            logger.error(f"Error registrando rostro {name}: {e}")
            return False

    def remove_face(self, name: str) -> bool:
        """Eliminar persona de la base de datos."""
        if name in self._known_faces:
            del self._known_faces[name]
            import shutil
            person_dir = KNOWN_FACES_DIR / name
            if person_dir.exists():
                shutil.rmtree(person_dir)
            logger.info(f"🗑️ Persona eliminada: {name}")
            return True
        return False

    def get_known_faces_list(self) -> List[Dict]:
        """Listar personas registradas."""
        return [
            {
                "name": name,
                "embeddings_count": len(embeddings),
            }
            for name, embeddings in self._known_faces.items()
        ]

    @property
    def known_faces_count(self) -> int:
        return len(self._known_faces)

    @property
    def is_ready(self) -> bool:
        return self._initialized
