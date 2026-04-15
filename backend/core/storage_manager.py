"""
SEGAI — Storage Manager v2.0
Gestión de almacenamiento con:
- Grabación robusta con imageio/ffmpeg (NO más archivos corruptos)
- Upload automático a Google Drive
- Estructura en OneDrive local como respaldo
"""
import cv2
import os
import shutil
import time
import threading
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict
from loguru import logger

from config import settings

# Nombres de meses en español
MESES_ES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril",
    5: "Mayo", 6: "Junio", 7: "Julio", 8: "Agosto",
    9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre",
}


class StorageManager:
    """
    Gestiona almacenamiento local + Google Drive.
    """

    def __init__(self, base_path: Optional[str] = None):
        if base_path:
            self.base_path = Path(base_path)
        else:
            self.base_path = self._find_onedrive() / "SEGAI-Recordings"

        self.base_path.mkdir(parents=True, exist_ok=True)
        self._drive_uploader = None
        logger.info(f"📁 StorageManager inicializado: {self.base_path}")

    def _find_onedrive(self) -> Path:
        """Auto-detectar carpeta de OneDrive."""
        onedrive = os.environ.get("OneDrive") or os.environ.get("OneDriveConsumer")
        if onedrive and Path(onedrive).exists():
            return Path(onedrive)

        home = Path.home()
        candidates = [home / "OneDrive", home / "OneDrive - Personal"]
        for c in candidates:
            if c.exists():
                return c

        fallback = home / "OneDrive" / "Documentos" / "SEGAI-Recordings"
        fallback.mkdir(parents=True, exist_ok=True)
        logger.warning(f"⚠️ OneDrive no detectado, usando: {fallback.parent}")
        return fallback.parent

    def _get_month_folder(self, dt: Optional[datetime] = None) -> Path:
        dt = dt or datetime.now()
        month_name = MESES_ES.get(dt.month, f"Mes{dt.month}")
        folder_name = f"{dt.year}-{dt.month:02d}-{month_name}"
        folder = self.base_path / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _generate_filename(self, cam_id: str, event_type: str, extension: str = "jpg",
                           dt: Optional[datetime] = None) -> str:
        dt = dt or datetime.now()
        timestamp = dt.strftime("%Y-%m-%d_%H-%M-%S")
        event_clean = event_type.replace(" ", "_").replace(":", "").replace("/", "_").lower()
        return f"{timestamp}_{cam_id}_{event_clean}.{extension}"

    def save_snapshot(self, frame, cam_id: str, event_type: str = "snapshot",
                      quality: int = 90) -> Optional[str]:
        try:
            folder = self._get_month_folder()
            filename = self._generate_filename(cam_id, event_type, "jpg")
            filepath = folder / filename
            cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            logger.debug(f"💾 Snapshot guardado: {filepath.name}")
            return str(filepath)
        except Exception as e:
            logger.error(f"❌ Error guardando snapshot: {e}")
            return None

    def save_alert_snapshot(self, frame, cam_id: str, alert_type: str,
                            quality: int = 90) -> Optional[str]:
        return self.save_snapshot(frame, cam_id, f"alerta_{alert_type}", quality)

    def start_recording(self, cam_id: str, resolution: tuple = (1280, 720),
                        fps: float = 15.0) -> Optional["VideoRecorder"]:
        try:
            folder = self._get_month_folder()
            filename = self._generate_filename(cam_id, "recording", "mp4")
            filepath = folder / filename

            recorder = VideoRecorder(
                filepath=str(filepath),
                resolution=resolution,
                fps=fps,
            )
            logger.info(f"🎬 Grabación iniciada: {filepath.name}")
            return recorder
        except Exception as e:
            logger.error(f"❌ Error iniciando grabación: {e}")
            return None

    def get_storage_stats(self) -> dict:
        total_size = 0
        file_count = 0
        folders = {}

        try:
            for folder in self.base_path.iterdir():
                if folder.is_dir():
                    folder_size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
                    folder_files = sum(1 for f in folder.rglob("*") if f.is_file())
                    folders[folder.name] = {
                        "size_mb": round(folder_size / (1024 * 1024), 1),
                        "files": folder_files,
                    }
                    total_size += folder_size
                    file_count += folder_files
        except Exception:
            pass

        try:
            disk_usage = shutil.disk_usage(self.base_path)
            disk_free = round(disk_usage.free / (1024 ** 3), 1)
            disk_total = round(disk_usage.total / (1024 ** 3), 1)
        except Exception:
            disk_free = 0
            disk_total = 0

        return {
            "base_path": str(self.base_path),
            "total_size_mb": round(total_size / (1024 * 1024), 1),
            "total_size_gb": round(total_size / (1024 ** 3), 2),
            "total_files": file_count,
            "folders": folders,
            "disk_free_gb": disk_free,
            "disk_total_gb": disk_total,
        }

    def get_recent_files(self, limit: int = 20) -> list:
        all_files = []
        try:
            for f in self.base_path.rglob("*"):
                if f.is_file() and f.suffix in [".jpg", ".jpeg", ".png", ".mp4", ".avi"]:
                    all_files.append({
                        "name": f.name,
                        "path": str(f),
                        "size_kb": round(f.stat().st_size / 1024, 1),
                        "modified": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                        "folder": f.parent.name,
                    })
        except Exception:
            pass

        all_files.sort(key=lambda x: x["modified"], reverse=True)
        return all_files[:limit]

    def init_drive_uploader(self, folder_id: str):
        """Inicializar uploader de Google Drive."""
        self._drive_uploader = DriveUploader(folder_id=folder_id)

    def upload_to_drive(self, filepath: str) -> Optional[str]:
        """Subir archivo a Google Drive."""
        if self._drive_uploader:
            return self._drive_uploader.upload_file(filepath)
        return None


class VideoRecorder:
    """
    Grabador de video robusto usando imageio + ffmpeg.
    SOLUCIÓN al problema de archivos corruptos:
    - Usa H.264 codec (compatible con todos los reproductores)
    - Cierre seguro con finalización de contenedor MP4
    - Fallback a OpenCV si imageio no está disponible
    """

    def __init__(self, filepath: str, resolution: tuple = (1280, 720),
                 fps: float = 15.0):
        self.filepath = filepath
        self.resolution = resolution
        self.fps = fps
        self._frame_count = 0
        self._start_time = time.time()
        self._is_open = False
        self._writer = None
        self._use_imageio = False
        self._lock = threading.Lock()

        # Force .mp4 extension
        if not filepath.lower().endswith(".mp4"):
            self.filepath = filepath.rsplit(".", 1)[0] + ".mp4"

        self._init_writer()

    def _init_writer(self):
        """Inicializar writer con imageio (preferred) o OpenCV (fallback)."""
        # Try imageio first (produces valid MP4 files always)
        try:
            import imageio.v3 as iio
            self._writer = iio.imopen(
                self.filepath,
                "w",
                plugin="pyav",
            )
            self._writer.init_video_stream("libx264", fps=self.fps)
            self._use_imageio = True
            self._is_open = True
            logger.debug(f"🎬 VideoRecorder (imageio/H264): {self.filepath}")
            return
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"imageio init failed: {e}")

        # Try imageio with ffmpeg plugin
        try:
            import imageio
            self._writer = imageio.get_writer(
                self.filepath,
                fps=self.fps,
                codec="libx264",
                quality=None,
                bitrate="2000k",
                pixelformat="yuv420p",
                output_params=["-preset", "ultrafast", "-tune", "zerolatency"],
            )
            self._use_imageio = True
            self._is_open = True
            logger.debug(f"🎬 VideoRecorder (imageio-ffmpeg/H264): {self.filepath}")
            return
        except Exception as e:
            logger.debug(f"imageio-ffmpeg init failed: {e}")

        # Fallback: OpenCV with XVID (less compatible but always works)
        try:
            avi_path = self.filepath.rsplit(".", 1)[0] + ".avi"
            self.filepath = avi_path
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            self._writer = cv2.VideoWriter(avi_path, fourcc, self.fps, self.resolution)
            self._use_imageio = False
            self._is_open = self._writer.isOpened()
            if self._is_open:
                logger.debug(f"🎬 VideoRecorder (OpenCV/XVID fallback): {avi_path}")
            else:
                logger.error(f"❌ No se pudo crear VideoWriter: {avi_path}")
        except Exception as e:
            logger.error(f"❌ Error creando VideoRecorder: {e}")
            self._is_open = False

    def write_frame(self, frame) -> bool:
        """Escribir un frame al video."""
        if not self._is_open:
            return False
        with self._lock:
            try:
                resized = cv2.resize(frame, self.resolution)

                if self._use_imageio:
                    # imageio expects RGB, OpenCV gives BGR
                    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    self._writer.append_data(rgb)
                else:
                    self._writer.write(resized)

                self._frame_count += 1
                return True
            except Exception as e:
                logger.error(f"Error escribiendo frame: {e}")
                return False

    def stop(self) -> dict:
        """Detener grabación y liberar recursos (cierre limpio)."""
        with self._lock:
            if self._writer and self._is_open:
                try:
                    if self._use_imageio:
                        self._writer.close()
                    else:
                        self._writer.release()
                except Exception as e:
                    logger.error(f"Error cerrando recorder: {e}")

            self._is_open = False
            self._writer = None

        duration = time.time() - self._start_time
        file_size = 0
        try:
            file_size = os.path.getsize(self.filepath) / (1024 * 1024)
        except Exception:
            pass

        logger.info(
            f"⏹️ Grabación finalizada: {self._frame_count} frames, "
            f"{duration:.1f}s, {file_size:.1f}MB → {Path(self.filepath).name}"
        )
        return {
            "filepath": self.filepath,
            "frames": self._frame_count,
            "duration_seconds": round(duration, 1),
            "size_mb": round(file_size, 1),
        }

    def __del__(self):
        try:
            if self._writer and self._is_open:
                if self._use_imageio:
                    self._writer.close()
                else:
                    self._writer.release()
        except Exception:
            pass

    @property
    def is_recording(self) -> bool:
        return self._is_open

    @property
    def duration(self) -> float:
        return time.time() - self._start_time

    @property
    def frame_count(self) -> int:
        return self._frame_count


class DriveUploader:
    """
    Sube archivos a Google Drive usando la API REST.
    Usa API Key pública para carpetas compartidas públicamente.
    """

    DRIVE_FOLDER_ID = "1m_Rpc387q4b8Ub0N4cb1454wkxSZULeI"

    def __init__(self, folder_id: str = ""):
        self.folder_id = folder_id or self.DRIVE_FOLDER_ID
        self._service = None
        self._initialized = False
        self._init_service()

    def _init_service(self):
        """Inicializar Google Drive API service."""
        try:
            from googleapiclient.discovery import build
            from googleapiclient.http import MediaFileUpload
            from google.oauth2 import service_account

            # Check for service account credentials
            creds_file = Path(__file__).parent.parent / "data" / "drive_credentials.json"
            if creds_file.exists():
                creds = service_account.Credentials.from_service_account_file(
                    str(creds_file),
                    scopes=["https://www.googleapis.com/auth/drive.file"],
                )
                self._service = build("drive", "v3", credentials=creds)
                self._initialized = True
                logger.info("☁️ Google Drive API conectada (service account)")
            else:
                logger.warning(
                    f"⚠️ Google Drive: No se encontró {creds_file}. "
                    f"Para habilitar upload, genera credenciales en Google Cloud Console "
                    f"y guarda el JSON en data/drive_credentials.json"
                )
        except ImportError:
            logger.warning("⚠️ Google Drive API no disponible (pip install google-api-python-client)")
        except Exception as e:
            logger.error(f"❌ Error inicializando Google Drive: {e}")

    def upload_file(self, filepath: str, subfolder: str = "") -> Optional[str]:
        """
        Subir un archivo a Google Drive.
        Returns: URL pública del archivo o None.
        """
        if not self._initialized or not self._service:
            logger.debug("Drive upload skipped: not initialized")
            return None

        try:
            from googleapiclient.http import MediaFileUpload

            file_path = Path(filepath)
            if not file_path.exists():
                return None

            # Determine MIME type
            mime_map = {
                ".mp4": "video/mp4",
                ".avi": "video/x-msvideo",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
            }
            mime_type = mime_map.get(file_path.suffix.lower(), "application/octet-stream")

            # Upload
            target_folder = self.folder_id
            if subfolder:
                target_folder = self._get_or_create_folder(subfolder, self.folder_id)

            file_metadata = {
                "name": file_path.name,
                "parents": [target_folder],
            }

            media = MediaFileUpload(str(file_path), mimetype=mime_type, resumable=True)
            file = self._service.files().create(
                body=file_metadata, media_body=media, fields="id,webViewLink"
            ).execute()

            url = file.get("webViewLink", f"https://drive.google.com/file/d/{file['id']}")
            logger.info(f"☁️ Subido a Drive: {file_path.name} → {url}")
            return url

        except Exception as e:
            logger.error(f"❌ Error subiendo a Drive: {e}")
            return None

    def _get_or_create_folder(self, name: str, parent_id: str) -> str:
        """Obtener o crear subcarpeta en Drive."""
        try:
            # Search for existing folder
            query = (
                f"name='{name}' and '{parent_id}' in parents "
                f"and mimeType='application/vnd.google-apps.folder' and trashed=false"
            )
            results = self._service.files().list(q=query, fields="files(id)").execute()
            files = results.get("files", [])
            if files:
                return files[0]["id"]

            # Create folder
            metadata = {
                "name": name,
                "mimeType": "application/vnd.google-apps.folder",
                "parents": [parent_id],
            }
            folder = self._service.files().create(body=metadata, fields="id").execute()
            return folder["id"]
        except Exception:
            return parent_id

    def upload_async(self, filepath: str, subfolder: str = ""):
        """Subir archivo en background thread."""
        thread = threading.Thread(
            target=self.upload_file,
            args=(filepath, subfolder),
            daemon=True,
        )
        thread.start()

    @property
    def is_ready(self) -> bool:
        return self._initialized
