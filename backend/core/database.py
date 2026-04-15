"""
SEGAI — Database Models & Engine
Base de datos SQL (SQLite → PostgreSQL-ready) para:
- Usuarios y autenticación
- Historial de alertas persistente
- Configuración de cámaras
- Registros de grabaciones
- Logs de actividad
"""
import os
import time
from datetime import datetime
from pathlib import Path
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Boolean,
    DateTime, Text, JSON, ForeignKey, Index, event
)
from sqlalchemy.orm import sessionmaker, declarative_base, relationship
from loguru import logger

from config import DB_PATH


# ─── Engine Setup ─────────────────────────
DATABASE_URL = f"sqlite:///{DB_PATH}"
engine = create_engine(DATABASE_URL, echo=False, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ─── Enable WAL mode for SQLite (better concurrent reads) ───
@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_conn, connection_record):
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA cache_size=-64000")  # 64MB cache
    cursor.close()


# ═══════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════

class User(Base):
    """Usuarios del sistema con autenticación."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(120), unique=True, nullable=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(100), nullable=True)
    role = Column(String(20), default="operator")  # admin, operator, viewer
    is_active = Column(Boolean, default=True)
    avatar_url = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    last_login = Column(DateTime, nullable=True)
    login_count = Column(Integer, default=0)

    # Relationships
    activity_logs = relationship("ActivityLog", back_populates="user")

    def to_dict(self):
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "full_name": self.full_name,
            "role": self.role,
            "is_active": self.is_active,
            "avatar_url": self.avatar_url,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "last_login": self.last_login.isoformat() if self.last_login else None,
            "login_count": self.login_count,
        }


class AlertRecord(Base):
    """Historial persistente de alertas."""
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(String(20), unique=True, index=True)
    alert_type = Column(String(30), nullable=False, index=True)
    priority = Column(String(15), nullable=False, index=True)
    title = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    camera_id = Column(String(20), nullable=True, index=True)
    camera_name = Column(String(100), nullable=True)
    location = Column(String(100), nullable=True)
    snapshot_path = Column(String(500), nullable=True)
    metadata_json = Column(JSON, nullable=True)
    acknowledged = Column(Boolean, default=False)
    acknowledged_by = Column(String(50), nullable=True)
    acknowledged_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "alert_id": self.alert_id,
            "type": self.alert_type,
            "priority": self.priority,
            "title": self.title,
            "description": self.description,
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "location": self.location,
            "snapshot_path": self.snapshot_path,
            "metadata": self.metadata_json,
            "acknowledged": self.acknowledged,
            "acknowledged_by": self.acknowledged_by,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class CameraRecord(Base):
    """Configuración persistente de cámaras."""
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, autoincrement=True)
    cam_id = Column(String(20), unique=True, nullable=False, index=True)
    name = Column(String(100), nullable=False)
    source = Column(String(500), nullable=False)
    location = Column(String(100), nullable=True)
    enabled = Column(Boolean, default=True)
    detect_persons = Column(Boolean, default=True)
    detect_faces = Column(Boolean, default=True)
    record = Column(Boolean, default=True)
    fps_target = Column(Integer, default=30)
    resolution_w = Column(Integer, default=1920)
    resolution_h = Column(Integer, default=1080)
    intrusion_zones_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def to_dict(self):
        return {
            "cam_id": self.cam_id,
            "name": self.name,
            "source": self.source,
            "location": self.location,
            "enabled": self.enabled,
            "detect_persons": self.detect_persons,
            "detect_faces": self.detect_faces,
            "record": self.record,
            "fps_target": self.fps_target,
            "resolution": [self.resolution_w, self.resolution_h],
            "intrusion_zones": self.intrusion_zones_json or [],
        }


class RecordingRecord(Base):
    """Registro de grabaciones de video."""
    __tablename__ = "recordings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    camera_id = Column(String(20), nullable=False, index=True)
    filepath = Column(String(500), nullable=False)
    filename = Column(String(200), nullable=False)
    duration_seconds = Column(Float, nullable=True)
    file_size_mb = Column(Float, nullable=True)
    frame_count = Column(Integer, nullable=True)
    resolution = Column(String(20), nullable=True)
    codec = Column(String(10), default="H264")
    drive_url = Column(String(500), nullable=True)  # Google Drive URL
    uploaded_to_drive = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "filename": self.filename,
            "duration": self.duration_seconds,
            "size_mb": self.file_size_mb,
            "frames": self.frame_count,
            "resolution": self.resolution,
            "drive_url": self.drive_url,
            "uploaded": self.uploaded_to_drive,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ActivityLog(Base):
    """Log de actividad del sistema."""
    __tablename__ = "activity_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    action = Column(String(50), nullable=False)  # login, logout, config_change, etc.
    details = Column(Text, nullable=True)
    ip_address = Column(String(45), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    user = relationship("User", back_populates="activity_logs")

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "username": self.user.username if self.user else None,
            "action": self.action,
            "details": self.details,
            "ip_address": self.ip_address,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


# ═══════════════════════════════════════════
# DATABASE INITIALIZATION
# ═══════════════════════════════════════════

def init_db():
    """Crear todas las tablas."""
    Base.metadata.create_all(bind=engine)
    logger.info("🗄️ Base de datos inicializada")

    # Crear usuario admin por defecto si no existe
    _create_default_admin()


def _create_default_admin():
    """Crear usuario admin por defecto."""
    import bcrypt
    session = SessionLocal()
    try:
        existing = session.query(User).filter_by(username="admin").first()
        if not existing:
            hashed = bcrypt.hashpw("admin123".encode(), bcrypt.gensalt()).decode()
            admin = User(
                username="admin",
                email="admin@segai.local",
                password_hash=hashed,
                full_name="Administrador SEGAI",
                role="admin",
            )
            session.add(admin)
            session.commit()
            logger.info("👤 Usuario admin creado (user: admin, pass: admin123)")
    except Exception as e:
        session.rollback()
        logger.error(f"Error creando admin: {e}")
    finally:
        session.close()


def get_db():
    """Obtener sesión de base de datos."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
