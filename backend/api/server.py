"""
SEGAI — FastAPI Server
API REST + WebSocket para el dashboard de videovigilancia.
Streams de video en tiempo real via WebSocket con frames anotados.
"""
import cv2
import time
import json
import base64
import asyncio
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Set, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger

from config import settings, CameraConfig, ALERTS_DIR, KNOWN_FACES_DIR


# ─── Globals (initialized in lifespan) ────────────
pipeline = None
camera_manager = None
alert_engine = None
face_recognizer = None
face_detector = None
person_detector = None
frigate_client = None
settings_manager = None
camera_discovery = None
auth_manager = None

# ─── WebSocket Connections ────────────────────────
ws_clients: Set[WebSocket] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle del servidor."""
    global pipeline, camera_manager, alert_engine
    global face_recognizer, face_detector, person_detector
    global frigate_client, settings_manager, camera_discovery, auth_manager

    from core.camera_manager import CameraManager
    from core.person_detector import PersonDetector
    from core.face_recognizer import FaceDetector, FaceRecognizer
    from core.alert_engine import AlertEngine
    from core.pipeline import ProcessingPipeline
    from core.frigate_client import FrigateClient
    from core.settings_manager import SettingsManager
    from core.camera_discovery import CameraDiscovery

    from core.database import init_db
    from core.auth import AuthManager

    # Initialize database
    init_db()

    settings_manager = SettingsManager()
    camera_discovery = CameraDiscovery()
    auth_manager = AuthManager()

    logger.info("🚀 Iniciando SEGAI Server...")

    # Inicializar componentes
    camera_manager = CameraManager()
    person_detector = PersonDetector()
    face_detector = FaceDetector()
    face_recognizer = FaceRecognizer()
    alert_engine = AlertEngine()

    # Registrar callback de alertas para WebSocket
    alert_engine.on_alert(lambda a: _broadcast_alert(a))

    # Cargar cámaras configuradas
    from config import DEFAULT_CAMERAS
    for cam_config in DEFAULT_CAMERAS:
        try:
            camera_manager.add_camera(cam_config)
        except Exception as e:
            logger.error(f"Error añadiendo cámara {cam_config.cam_id}: {e}")

    # ─── Frigate NVR Integration ───
    if settings.FRIGATE_ENABLED:
        frigate_client = FrigateClient(
            host=settings.FRIGATE_HOST,
            port=settings.FRIGATE_PORT,
            mqtt_broker=settings.MQTT_BROKER,
            mqtt_port=settings.MQTT_PORT,
            mqtt_topic_prefix=settings.FRIGATE_MQTT_TOPIC,
        )

        # Callback para convertir eventos Frigate en alertas SEGAI
        def _on_frigate_event(event_type, event):
            if event_type == "new":
                from core.alert_engine import AlertType, AlertPriority
                label_map = {
                    "person": (AlertType.PERSON_DETECTED, "🚶 Persona detectada"),
                    "car": (AlertType.PERSON_DETECTED, "🚗 Vehículo detectado"),
                    "dog": (AlertType.PERSON_DETECTED, "🐕 Animal detectado"),
                    "cat": (AlertType.PERSON_DETECTED, "🐈 Animal detectado"),
                }
                alert_type, title = label_map.get(
                    event.label, (AlertType.SYSTEM, f"📦 {event.label} detectado")
                )
                # Obtener snapshot de Frigate para la alerta
                snapshot_frame = frigate_client.get_camera_snapshot(event.camera)
                alert_engine.create_alert(
                    alert_type=alert_type,
                    title=f"{title} (Frigate)",
                    description=f"{event.label} score: {event.score:.0%} | Zonas: {', '.join(event.zones) if event.zones else 'N/A'}",
                    camera_id=f"FRG-{event.camera}",
                    camera_name=event.camera,
                    location=f"Frigate - {event.camera}",
                    frame=snapshot_frame,
                    metadata={
                        "source": "frigate",
                        "event_id": event.id,
                        "label": event.label,
                        "score": event.score,
                        "zones": event.zones,
                    },
                )

        frigate_client.on_event(_on_frigate_event)
        frigate_client.start()

        # Auto-descubrir cámaras de Frigate y agregarlas al pipeline
        if settings.FRIGATE_AUTO_DISCOVER and frigate_client.is_connected:
            for cam_name, cam_info in frigate_client.get_cameras().items():
                restream_url = frigate_client.get_restream_url(cam_name)
                cam_config = CameraConfig(
                    cam_id=f"FRG-{cam_name}",
                    name=f"{cam_name} (Frigate)",
                    source=restream_url,
                    location=f"Frigate NVR",
                    fps_target=cam_info.fps or 5,
                    resolution=(cam_info.width, cam_info.height),
                )
                try:
                    camera_manager.add_camera(cam_config)
                    logger.info(f"📷 Frigate cámara añadida: {cam_name} → {restream_url}")
                except Exception as e:
                    logger.warning(f"⚠️ Error añadiendo cámara Frigate {cam_name}: {e}")

    # Crear pipeline
    pipeline = ProcessingPipeline(
        camera_manager=camera_manager,
        person_detector=person_detector,
        face_detector=face_detector,
        face_recognizer=face_recognizer,
        alert_engine=alert_engine,
    )

    # Iniciar procesamiento
    try:
        pipeline.start()
    except Exception as e:
        logger.error(f"Error iniciando pipeline: {e}")

    # Iniciar broadcast loop
    asyncio.create_task(_ws_broadcast_loop())

    logger.success("✅ SEGAI Server operativo")

    yield  # ─── Servidor corriendo ───

    # Cleanup
    logger.info("⏹️ Deteniendo SEGAI Server...")
    if frigate_client:
        frigate_client.stop()
    if pipeline:
        pipeline.stop()
    if camera_manager:
        camera_manager.stop_all()
    logger.info("👋 SEGAI Server detenido")


app = FastAPI(
    title="SEGAI API",
    description="Sistema de Videovigilancia Inteligente con IA",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Servir snapshots de alertas
if ALERTS_DIR.exists():
    app.mount("/snapshots", StaticFiles(directory=str(ALERTS_DIR)), name="snapshots")


# ═══════════════════════════════════════════
# Auth Endpoints
# ═══════════════════════════════════════════

@app.post("/api/auth/login")
async def login(data: dict, request: Request):
    """Autenticación de usuario."""
    if not auth_manager:
        raise HTTPException(500, "Auth not initialized")
    username = data.get("username", "")
    password = data.get("password", "")
    if not username or not password:
        raise HTTPException(400, "Username and password required")
    ip = request.client.host if request.client else ""
    result = auth_manager.login(username, password, ip)
    if result:
        return result
    raise HTTPException(401, "Credenciales incorrectas")


@app.post("/api/auth/register")
async def register(data: dict):
    """Registrar nuevo usuario."""
    if not auth_manager:
        raise HTTPException(500, "Auth not initialized")
    result = auth_manager.register(
        username=data.get("username", ""),
        password=data.get("password", ""),
        full_name=data.get("full_name", ""),
        email=data.get("email", ""),
        role=data.get("role", "operator"),
    )
    if "error" in result:
        raise HTTPException(400, result["error"])
    return result


@app.get("/api/auth/verify")
async def verify_token(request: Request):
    """Verificar token JWT."""
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(401, "Token not provided")
    token = auth_header[7:]
    payload = auth_manager.verify_token(token) if auth_manager else None
    if payload:
        return {"valid": True, "user": payload}
    raise HTTPException(401, "Token inválido o expirado")


@app.get("/api/auth/users")
async def list_users():
    """Listar usuarios (solo admin)."""
    return auth_manager.get_users() if auth_manager else []


@app.put("/api/auth/users/{user_id}")
async def update_user(user_id: int, data: dict):
    """Actualizar usuario."""
    if not auth_manager:
        raise HTTPException(500, "Auth not initialized")
    result = auth_manager.update_user(user_id, data)
    if result:
        return {"status": "ok", "user": result}
    raise HTTPException(404, "User not found")


@app.delete("/api/auth/users/{user_id}")
async def delete_user(user_id: int):
    """Eliminar usuario."""
    if auth_manager and auth_manager.delete_user(user_id):
        return {"status": "ok"}
    raise HTTPException(404, "User not found or cannot delete admin")


# ═══════════════════════════════════════════
# REST API Endpoints
# ═══════════════════════════════════════════

@app.get("/api/status")
async def get_system_status():
    """Estado general del sistema."""
    cam_states = camera_manager.get_all_states() if camera_manager else {}
    return {
        "status": "online",
        "cameras": {
            "total": camera_manager.camera_count if camera_manager else 0,
            "online": camera_manager.online_count if camera_manager else 0,
            "list": [
                {
                    "cam_id": s.cam_id,
                    "name": s.name,
                    "location": s.location,
                    "is_online": s.is_online,
                    "fps": s.fps_actual,
                    "resolution": list(s.resolution),
                    "frame_count": s.frame_count,
                }
                for s in cam_states.values()
            ],
        },
        "pipeline": pipeline.get_stats() if pipeline else {},
        "alerts": alert_engine.get_stats() if alert_engine else {},
        "ai": {
            "person_detector": person_detector.is_ready if person_detector else False,
            "face_detector": face_detector.is_ready if face_detector else False,
            "face_recognizer": face_recognizer.is_ready if face_recognizer else False,
            "known_faces": face_recognizer.known_faces_count if face_recognizer else 0,
        },
        "frigate": frigate_client.get_system_info() if frigate_client and frigate_client.is_connected else {"connected": False},
    }


@app.get("/api/cameras")
async def get_cameras():
    """Listar cámaras."""
    if not camera_manager:
        return []
    states = camera_manager.get_all_states()
    return [
        {
            "cam_id": s.cam_id, "name": s.name, "location": s.location,
            "is_online": s.is_online, "fps": s.fps_actual,
            "resolution": list(s.resolution),
        }
        for s in states.values()
    ]


@app.post("/api/cameras")
async def add_camera(
    cam_id: str, name: str, source: str,
    location: str = "", fps: int = 15,
):
    """Añadir nueva cámara."""
    config = CameraConfig(
        cam_id=cam_id, name=name, source=source,
        location=location, fps_target=fps,
    )
    try:
        camera_manager.add_camera(config)
        return {"status": "ok", "cam_id": cam_id}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/cameras/{cam_id}/snapshot")
async def get_camera_snapshot(cam_id: str):
    """Obtener snapshot JPEG de una cámara."""
    if not camera_manager:
        raise HTTPException(404, "Camera manager not initialized")
    frame = camera_manager.get_frame(cam_id)
    if frame is None:
        raise HTTPException(404, f"Camera {cam_id} not available")

    # Si hay resultado procesado, usar frame anotado
    if pipeline:
        result = pipeline.get_result(cam_id)
        if result and result.annotated_frame is not None:
            frame = result.annotated_frame

    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return StreamingResponse(
        iter([buffer.tobytes()]),
        media_type="image/jpeg",
    )


@app.get("/api/alerts")
async def get_alerts(
    limit: int = 50,
    priority: Optional[str] = None,
    camera_id: Optional[str] = None,
):
    """Obtener alertas."""
    if not alert_engine:
        return []
    from core.alert_engine import AlertPriority
    p = AlertPriority(priority) if priority else None
    alerts = alert_engine.get_alerts(limit=limit, priority=p, camera_id=camera_id)
    return [a.to_dict() for a in alerts]


@app.post("/api/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: str):
    """Reconocer alerta."""
    if alert_engine and alert_engine.acknowledge(alert_id):
        return {"status": "ok"}
    raise HTTPException(404, "Alert not found")


@app.get("/api/faces")
async def get_known_faces():
    """Listar personas registradas."""
    if not face_recognizer:
        return []
    return face_recognizer.get_known_faces_list()


@app.post("/api/faces/register")
async def register_face(name: str, file: UploadFile = File(...)):
    """Registrar un nuevo rostro."""
    if not face_recognizer:
        raise HTTPException(500, "Face recognizer not initialized")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(400, "Invalid image")

    success = face_recognizer.register_face(name, image)
    if success:
        return {"status": "ok", "name": name}
    raise HTTPException(400, "No face detected in image")


@app.delete("/api/faces/{name}")
async def delete_face(name: str):
    """Eliminar persona registrada."""
    if face_recognizer and face_recognizer.remove_face(name):
        return {"status": "ok"}
    raise HTTPException(404, "Person not found")


@app.get("/api/pipeline/stats")
async def get_pipeline_stats():
    """Estadísticas del pipeline de IA."""
    return pipeline.get_stats() if pipeline else {}


# ═══════════════════════════════════════════
# Frigate NVR Endpoints
# ═══════════════════════════════════════════

@app.get("/api/frigate/status")
async def get_frigate_status():
    """Estado de Frigate NVR."""
    if not frigate_client:
        return {"enabled": False, "connected": False}
    return frigate_client.get_system_info()


@app.get("/api/frigate/cameras")
async def get_frigate_cameras():
    """Listar cámaras de Frigate."""
    if not frigate_client or not frigate_client.is_connected:
        return []
    cams = frigate_client.get_cameras()
    return [
        {
            "name": name,
            "enabled": cam.enabled,
            "is_online": cam.is_online,
            "resolution": f"{cam.width}x{cam.height}",
            "fps": cam.fps,
            "detect": cam.detect_enabled,
            "record": cam.record_enabled,
            "objects": cam.objects_tracked,
            "zones": cam.zones,
            "restream_url": frigate_client.get_restream_url(name),
        }
        for name, cam in cams.items()
    ]


@app.get("/api/frigate/cameras/{camera_name}/snapshot")
async def get_frigate_snapshot(camera_name: str, quality: int = 70):
    """Snapshot de una cámara Frigate."""
    if not frigate_client:
        raise HTTPException(503, "Frigate not available")
    img_bytes = frigate_client.get_camera_snapshot_bytes(camera_name, quality)
    if img_bytes:
        return StreamingResponse(iter([img_bytes]), media_type="image/jpeg")
    raise HTTPException(404, f"Camera {camera_name} not available")


@app.get("/api/frigate/events")
async def get_frigate_events(
    limit: int = 50,
    camera: Optional[str] = None,
    label: Optional[str] = None,
    has_snapshot: Optional[bool] = None,
):
    """Eventos de detección de Frigate."""
    if not frigate_client:
        return []
    events = frigate_client.get_events(
        limit=limit, camera=camera, label=label, has_snapshot=has_snapshot
    )
    return [e.to_dict() for e in events]


@app.get("/api/frigate/events/{event_id}/snapshot")
async def get_frigate_event_snapshot(event_id: str):
    """Snapshot de un evento Frigate."""
    if not frigate_client:
        raise HTTPException(503, "Frigate not available")
    img_bytes = frigate_client.get_event_snapshot(event_id)
    if img_bytes:
        return StreamingResponse(iter([img_bytes]), media_type="image/jpeg")
    raise HTTPException(404, "Event snapshot not found")


@app.get("/api/frigate/events/{event_id}/clip")
async def get_frigate_event_clip(event_id: str):
    """Clip de video de un evento Frigate."""
    if not frigate_client:
        raise HTTPException(503, "Frigate not available")
    clip_bytes = frigate_client.get_event_clip(event_id)
    if clip_bytes:
        return StreamingResponse(iter([clip_bytes]), media_type="video/mp4")
    raise HTTPException(404, "Event clip not found")


@app.get("/api/frigate/stats")
async def get_frigate_stats():
    """Estadísticas de Frigate (CPU, detectors, cameras)."""
    if not frigate_client:
        return {}
    return frigate_client.get_stats()


@app.get("/api/frigate/recordings/{camera_name}")
async def get_frigate_recordings(
    camera_name: str,
    after: Optional[float] = None,
    before: Optional[float] = None,
):
    """Recordings de una cámara Frigate."""
    if not frigate_client:
        return []
    return frigate_client.get_recordings(camera_name, after=after, before=before)


# ═══════════════════════════════════════════
# Settings API (Dynamic Configuration)
# ═══════════════════════════════════════════

@app.get("/api/settings")
async def get_all_settings():
    """Obtener toda la configuración del sistema."""
    if not settings_manager:
        return {}
    data = settings_manager.get_all()
    data["hardware"] = settings_manager.get_hardware_info()
    return data


@app.get("/api/settings/{section}")
async def get_settings_section(section: str):
    """Obtener una sección específica de configuración."""
    if not settings_manager:
        return {}
    return settings_manager.get_section(section)


@app.put("/api/settings/{section}")
async def update_settings_section(section: str, data: dict):
    """Actualizar una sección de configuración (hot-reload)."""
    if not settings_manager:
        raise HTTPException(500, "Settings manager not initialized")
    try:
        updated = settings_manager.update_section(section, data)
        return {"status": "ok", "section": section, "data": updated}
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/api/settings/cameras/list")
async def get_camera_configs():
    """Listar configuraciones de cámaras."""
    return settings_manager.get_cameras() if settings_manager else []


@app.post("/api/settings/cameras/add")
async def add_camera_config(data: dict):
    """Agregar nueva cámara."""
    if not settings_manager:
        raise HTTPException(500, "Not initialized")
    required = ["cam_id", "name", "source"]
    for field in required:
        if field not in data:
            raise HTTPException(400, f"Missing field: {field}")
    try:
        cam = settings_manager.add_camera(data)
        # Add to live system
        if camera_manager:
            config = CameraConfig(
                cam_id=data["cam_id"], name=data["name"], source=data["source"],
                location=data.get("location", ""), fps_target=data.get("fps_target", 30),
                resolution=tuple(data.get("resolution", [1920, 1080])),
            )
            camera_manager.add_camera(config)
        return {"status": "ok", "camera": cam}
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.put("/api/settings/cameras/{cam_id}")
async def update_camera_config(cam_id: str, data: dict):
    """Actualizar configuración de cámara."""
    if not settings_manager:
        raise HTTPException(500, "Not initialized")
    result = settings_manager.update_camera(cam_id, data)
    if result:
        return {"status": "ok", "camera": result}
    raise HTTPException(404, f"Camera {cam_id} not found")


@app.delete("/api/settings/cameras/{cam_id}")
async def delete_camera_config(cam_id: str):
    """Eliminar cámara."""
    if not settings_manager:
        raise HTTPException(500, "Not initialized")
    if settings_manager.delete_camera(cam_id):
        return {"status": "ok"}
    raise HTTPException(404, f"Camera {cam_id} not found")


@app.get("/api/settings/zones/{cam_id}")
async def get_intrusion_zones(cam_id: str):
    """Obtener zonas de intrusión de una cámara."""
    return settings_manager.get_zones(cam_id) if settings_manager else []


@app.put("/api/settings/zones/{cam_id}")
async def set_intrusion_zones(cam_id: str, zones: list):
    """Configurar zonas de intrusión de una cámara."""
    if not settings_manager:
        raise HTTPException(500, "Not initialized")
    return settings_manager.set_zones(cam_id, zones)


@app.get("/api/hardware")
async def get_hardware_info():
    """Información de hardware del sistema."""
    return settings_manager.get_hardware_info() if settings_manager else {}


@app.get("/api/storage/stats")
async def get_storage_stats():
    """Estadísticas de almacenamiento."""
    if pipeline and pipeline.storage:
        return pipeline.storage.get_storage_stats()
    return {}


@app.get("/api/recordings")
async def get_recordings(limit: int = 20):
    """Listar grabaciones recientes."""
    if pipeline and pipeline.storage:
        return pipeline.storage.get_recent_files(limit=limit)
    return []


# ═══════════════════════════════════════════
# Mobile API — MJPEG Stream & Auth
# ═══════════════════════════════════════════

@app.get("/api/stream/{cam_id}")
async def mobile_mjpeg_stream(cam_id: str, quality: int = 65):
    """
    MJPEG stream individual optimizado para app móvil.
    Más eficiente que WebSocket para streaming en Flutter/React Native.
    """
    if not camera_manager:
        raise HTTPException(503, "Camera manager not available")

    async def _generate():
        while True:
            frame = camera_manager.get_frame(cam_id)
            if frame is not None:
                # Overlay AI detections if available
                if pipeline:
                    result = pipeline.get_result(cam_id)
                    if result and result.annotated_frame is not None:
                        frame = result.annotated_frame

                _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" +
                    buffer.tobytes() + b"\r\n"
                )
            await asyncio.sleep(0.066)  # ~15 fps for mobile

    return StreamingResponse(
        _generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ═══════════════════════════════════════════
# Camera Discovery API
# ═══════════════════════════════════════════

@app.post("/api/discovery/scan")
async def start_camera_scan(subnet: str = ""):
    """Iniciar escaneo completo de cámaras en la red."""
    if not camera_discovery:
        raise HTTPException(500, "Discovery not initialized")
    if camera_discovery.is_scanning:
        return {"status": "already_scanning", "progress": camera_discovery.progress}

    # Run scan in background
    asyncio.create_task(camera_discovery.full_scan(subnet))
    return {"status": "scanning", "subnet": subnet or camera_discovery.get_local_subnet()}


@app.post("/api/discovery/quick")
async def quick_camera_scan():
    """Escaneo rápido de cámaras (solo puertos comunes)."""
    if not camera_discovery:
        raise HTTPException(500, "Discovery not initialized")
    results = await asyncio.get_event_loop().run_in_executor(None, camera_discovery.quick_scan)
    return {"status": "complete", "cameras": [c.to_dict() for c in results]}


@app.get("/api/discovery/results")
async def get_discovery_results():
    """Obtener resultados del último escaneo."""
    if not camera_discovery:
        return {"cameras": [], "progress": {}}
    return {
        "cameras": [c.to_dict() for c in camera_discovery.results],
        "progress": camera_discovery.progress,
        "local_ip": camera_discovery.get_local_ip(),
        "subnet": camera_discovery.get_local_subnet(),
    }


@app.get("/api/discovery/progress")
async def get_discovery_progress():
    """Progreso del escaneo actual."""
    if not camera_discovery:
        return {"status": "idle"}
    return camera_discovery.progress


@app.post("/api/discovery/add")
async def add_discovered_camera(data: dict):
    """Agregar una cámara descubierta al sistema."""
    if not camera_manager or not settings_manager:
        raise HTTPException(500, "Not initialized")

    cam_id = data.get("cam_id", f"CAM-{data.get('ip', 'XX').split('.')[-1]}")
    name = data.get("name", f"Cámara {data.get('ip', '')}")
    source = data.get("source_url", "")
    location = data.get("location", "")

    if not source:
        raise HTTPException(400, "source_url is required")

    try:
        config = CameraConfig(
            cam_id=cam_id, name=name, source=source,
            location=location, fps_target=30, resolution=(1920, 1080),
        )
        camera_manager.add_camera(config)
        settings_manager.add_camera({
            "cam_id": cam_id, "name": name, "source": source,
            "location": location, "fps_target": 30, "resolution": [1920, 1080],
        })
        return {"status": "ok", "cam_id": cam_id, "name": name}
    except Exception as e:
        raise HTTPException(400, str(e))


# ═══════════════════════════════════════════
# WebSocket: Video Stream + Events
# ═══════════════════════════════════════════

# Thread pool for CPU-heavy frame encoding (keeps event loop non-blocking)
_frame_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="frame-enc")


def _encode_frame(cam_id: str, raw_frame, result, state) -> str | None:
    """
    CPU-heavy work: copy frame, draw overlays, encode JPEG, base64.
    Runs in a thread pool to avoid blocking the async event loop.
    """
    try:
        overlay = raw_frame.copy()
        p_count, f_count, k_count, u_count, proc_ms = 0, 0, 0, 0, 0

        try:
            from utils.drawing import draw_fancy_bbox, draw_hud_overlay

            if result:
                p_count = result.person_count
                f_count = result.face_count
                k_count = result.known_faces
                u_count = result.unknown_faces
                proc_ms = result.processing_time_ms

                for p in getattr(result, "persons", []):
                    draw_fancy_bbox(overlay, p.bbox, color=(0, 255, 0), label=f"Persona {p.confidence:.0%}")
                for f in getattr(result, "faces", []):
                    color = (0, 255, 255) if getattr(f, "is_known", False) else (0, 0, 255)
                    label = getattr(f, "identity", "Desconocido") or "Desconocido"
                    draw_fancy_bbox(overlay, f.bbox, color=color, label=label)

            fps_actual = getattr(state, "fps_actual", 0.0) if state else 0.0

            overlay = draw_hud_overlay(
                overlay,
                cam_id=cam_id,
                person_count=p_count,
                face_count=f_count,
                known_count=k_count,
                fps=float(fps_actual),
                processing_ms=float(proc_ms)
            )
        except Exception:
            pass

        _, buffer = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_b64 = base64.b64encode(buffer).decode("utf-8")

        return json.dumps({
            "type": "frame",
            "cam_id": cam_id,
            "frame": frame_b64,
            "detections": {
                "persons": p_count,
                "faces": f_count,
                "known": k_count,
                "unknown": u_count,
            },
            "processing_ms": proc_ms,
            "timestamp": time.time(),
        })
    except Exception:
        return None

@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    WebSocket para streaming de video y eventos en tiempo real.
    
    Envía frames JPEG en base64 + datos de detecciones como JSON.
    """
    await websocket.accept()
    ws_clients.add(websocket)
    logger.info(f"🔌 WebSocket conectado ({len(ws_clients)} total)")

    # Non-blocking client message listener
    async def _listen_client():
        try:
            while True:
                data = await websocket.receive_text()
                msg = json.loads(data)
                logger.debug(f"WS recibido: {msg}")
        except Exception:
            pass

    listener = asyncio.create_task(_listen_client())

    try:
        while True:
            # Enviar frames de todas las cámaras
            if camera_manager and pipeline:
                loop = asyncio.get_event_loop()
                frames = camera_manager.get_all_frames()
                for cam_id, raw_frame in frames.items():
                    if getattr(raw_frame, "size", 0) == 0:
                        continue

                    result = pipeline.get_result(cam_id)
                    state = camera_manager.get_all_states().get(cam_id)

                    # Offload CPU-heavy work to thread pool
                    payload = await loop.run_in_executor(
                        _frame_pool,
                        _encode_frame,
                        cam_id, raw_frame, result, state
                    )

                    if payload:
                        try:
                            await websocket.send_text(payload)
                        except Exception:
                            pass

            await asyncio.sleep(0.016)  # ~60 fps target

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        listener.cancel()
        ws_clients.discard(websocket)
        logger.info(f"🔌 WebSocket desconectado ({len(ws_clients)} restantes)")


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket):
    """WebSocket dedicado solo para eventos/alertas (ligero)."""
    await websocket.accept()
    ws_clients.add(websocket)

    try:
        while True:
            await asyncio.sleep(1)
            # Enviar status periódico
            if pipeline and camera_manager and alert_engine:
                await websocket.send_json({
                    "type": "status",
                    "cameras_online": camera_manager.online_count,
                    "cameras_total": camera_manager.camera_count,
                    "pipeline_stats": pipeline.get_stats(),
                    "alert_stats": alert_engine.get_stats(),
                })
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        ws_clients.discard(websocket)


async def _ws_broadcast_loop():
    """Background task para broadcast periódico."""
    while True:
        await asyncio.sleep(2)
        if not ws_clients:
            continue
        if pipeline and alert_engine:
            status = {
                "type": "heartbeat",
                "timestamp": time.time(),
                "stats": pipeline.get_stats(),
                "alerts": alert_engine.get_stats(),
            }
            dead = set()
            for ws in ws_clients:
                try:
                    await ws.send_json(status)
                except Exception:
                    dead.add(ws)
            ws_clients.difference_update(dead)


def _broadcast_alert(alert):
    """Broadcast alerta a todos los WebSocket clients (sync → async)."""
    import asyncio
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_async_broadcast_alert(alert))
    except RuntimeError:
        pass


async def _async_broadcast_alert(alert):
    """Enviar alerta a todos los clientes conectados."""
    data = {"type": "alert", "data": alert.to_dict()}
    dead = set()
    for ws in ws_clients:
        try:
            await ws.send_json(data)
        except Exception:
            dead.add(ws)
    ws_clients.difference_update(dead)
