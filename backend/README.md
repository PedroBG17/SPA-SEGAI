# 🛡️ SEGAI Backend — Sistema de Videovigilancia IA

## Stack Tecnológico
| Componente | Tecnología |
|---|---|
| API Server | FastAPI + Uvicorn |
| Detección de Personas | YOLOv8 (Ultralytics) |
| Detección Facial | Dlib HOG/CNN |
| Reconocimiento Facial | ArcFace (InsightFace) |
| NVR | Frigate NVR (Docker) |
| Mensajería | MQTT (Mosquitto) |
| Almacenamiento | OneDrive (auto-sync) |
| Base de Datos | SQLite + SQLAlchemy |

## 🚀 Instalación Rápida

### 1. Dependencias Python
```bash
cd backend
pip install -r requirements.txt
```

### 2. Configurar Cámaras (Celulares)

1. Instala **"IP Webcam"** en tus celulares Android:
   - [Google Play](https://play.google.com/store/apps/details?id=com.pas.webcam)
2. Abre la app → "Iniciar servidor"
3. Edita `config.py` y cambia las IPs:
```python
source="http://TU_IP_CELULAR:8080/video"
```

### 3. Iniciar Backend
```bash
# Modo servidor completo (con IA)
python main.py

# Modo demo (usa webcam USB)
python main.py --demo
```

### 4. Iniciar Frigate NVR (opcional)
```bash
cd infrastructure
docker compose up -d frigate mosquitto
```

## 📡 API Endpoints

### Sistema
| Método | Ruta | Descripción |
|---|---|---|
| GET | `/api/status` | Estado general del sistema |
| GET | `/api/cameras` | Listar cámaras |
| POST | `/api/cameras` | Agregar cámara |
| GET | `/api/cameras/{id}/snapshot` | Snapshot JPEG |
| GET | `/api/pipeline/stats` | Estadísticas del pipeline IA |

### Alertas
| Método | Ruta | Descripción |
|---|---|---|
| GET | `/api/alerts` | Listar alertas |
| POST | `/api/alerts/{id}/acknowledge` | Reconocer alerta |

### Reconocimiento Facial
| Método | Ruta | Descripción |
|---|---|---|
| GET | `/api/faces` | Listar rostros registrados |
| POST | `/api/faces/register` | Registrar nuevo rostro |
| DELETE | `/api/faces/{name}` | Eliminar rostro |

### Frigate NVR
| Método | Ruta | Descripción |
|---|---|---|
| GET | `/api/frigate/status` | Estado de Frigate |
| GET | `/api/frigate/cameras` | Cámaras IP en Frigate |
| GET | `/api/frigate/cameras/{name}/snapshot` | Snapshot Frigate |
| GET | `/api/frigate/events` | Eventos de detección |
| GET | `/api/frigate/events/{id}/snapshot` | Snapshot de evento |
| GET | `/api/frigate/events/{id}/clip` | Clip de video |
| GET | `/api/frigate/stats` | Estadísticas Frigate |
| GET | `/api/frigate/recordings/{name}` | Recordings por cámara |

### WebSocket
| Ruta | Descripción |
|---|---|
| `ws://localhost:8900/ws/stream` | Frames de video + detecciones en tiempo real |
| `ws://localhost:8900/ws/events` | Solo eventos/alertas (ligero) |

## 📁 Almacenamiento en OneDrive
Los snapshots y videos se guardan automáticamente en:
```
OneDrive/SEGAI-Recordings/
├── 2026-04-Abril/
│   ├── 2026-04-01_20-30-15_CAM-01_persona_detectada.jpg
│   ├── 2026-04-01_20-31-22_CAM-02_alerta_rostro_desconocido.jpg
│   └── 2026-04-01_20-45-00_CAM-01_recording.mp4
├── 2026-05-Mayo/
│   └── ...
```

## 🏗️ Arquitectura

```
backend/
├── api/
│   └── server.py           # FastAPI + WebSocket
├── core/
│   ├── camera_manager.py   # Multi-camera management
│   ├── person_detector.py  # YOLOv8 detection
│   ├── face_recognizer.py  # Dlib + ArcFace
│   ├── alert_engine.py     # Alert system
│   ├── pipeline.py         # AI processing pipeline
│   ├── storage_manager.py  # OneDrive storage
│   └── frigate_client.py   # Frigate NVR integration
├── utils/
│   └── drawing.py          # Visual annotations
├── config.py               # Centralized config
├── main.py                 # Entry point
└── requirements.txt        # Dependencies
```
