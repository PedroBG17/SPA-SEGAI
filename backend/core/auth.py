"""
SEGAI — Authentication System
JWT-based auth con bcrypt password hashing.
Soporta login desde web dashboard y app móvil.
"""
import jwt
import bcrypt
import time
from datetime import datetime, timedelta
from typing import Optional, Dict
from loguru import logger

from config import settings
from core.database import SessionLocal, User, ActivityLog


class AuthManager:
    """Sistema de autenticación con JWT."""

    def __init__(self):
        self._secret = settings.API_SECRET_KEY
        self._mobile_secret = settings.MOBILE_JWT_SECRET
        self._algorithm = "HS256"

    def hash_password(self, password: str) -> str:
        """Hash password con bcrypt."""
        return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

    def verify_password(self, password: str, hashed: str) -> bool:
        """Verificar password contra hash."""
        try:
            return bcrypt.checkpw(password.encode(), hashed.encode())
        except Exception:
            return False

    def create_token(self, user_id: int, username: str, role: str, hours: int = 24) -> str:
        """Crear JWT token."""
        payload = {
            "sub": user_id,
            "username": username,
            "role": role,
            "iat": time.time(),
            "exp": time.time() + (hours * 3600),
        }
        return jwt.encode(payload, self._secret, algorithm=self._algorithm)

    def create_mobile_token(self, user_id: int, username: str, role: str) -> str:
        """Crear JWT token de larga duración para app móvil."""
        hours = settings.MOBILE_JWT_EXPIRE_HOURS
        payload = {
            "sub": user_id,
            "username": username,
            "role": role,
            "platform": "mobile",
            "iat": time.time(),
            "exp": time.time() + (hours * 3600),
        }
        return jwt.encode(payload, self._mobile_secret, algorithm=self._algorithm)

    def verify_token(self, token: str) -> Optional[Dict]:
        """Verificar JWT token. Returns payload or None."""
        for secret in [self._secret, self._mobile_secret]:
            try:
                payload = jwt.decode(token, secret, algorithms=[self._algorithm])
                return payload
            except jwt.ExpiredSignatureError:
                continue
            except jwt.InvalidTokenError:
                continue
        return None

    def login(self, username: str, password: str, ip: str = "") -> Optional[Dict]:
        """
        Autenticar usuario.
        Returns: {token, user} or None
        """
        session = SessionLocal()
        try:
            user = session.query(User).filter_by(username=username, is_active=True).first()
            if not user:
                logger.warning(f"🔒 Login fallido: usuario '{username}' no encontrado")
                return None

            if not self.verify_password(password, user.password_hash):
                logger.warning(f"🔒 Login fallido: contraseña incorrecta para '{username}'")
                return None

            # Update login stats
            user.last_login = datetime.utcnow()
            user.login_count = (user.login_count or 0) + 1

            # Log activity
            log = ActivityLog(
                user_id=user.id,
                action="login",
                details=f"Login exitoso desde {ip}",
                ip_address=ip,
            )
            session.add(log)
            session.commit()

            token = self.create_token(user.id, user.username, user.role)

            logger.info(f"✅ Login exitoso: {username} ({user.role})")

            return {
                "token": token,
                "user": user.to_dict(),
            }

        except Exception as e:
            session.rollback()
            logger.error(f"Error en login: {e}")
            return None
        finally:
            session.close()

    def register(self, username: str, password: str, full_name: str = "",
                 email: str = "", role: str = "operator") -> Optional[Dict]:
        """Registrar nuevo usuario."""
        session = SessionLocal()
        try:
            # Check if exists
            if session.query(User).filter_by(username=username).first():
                return {"error": "Usuario ya existe"}

            hashed = self.hash_password(password)
            user = User(
                username=username,
                email=email or None,
                password_hash=hashed,
                full_name=full_name,
                role=role,
            )
            session.add(user)
            session.commit()
            session.refresh(user)

            logger.info(f"👤 Usuario registrado: {username} ({role})")
            return {"user": user.to_dict()}

        except Exception as e:
            session.rollback()
            logger.error(f"Error registrando usuario: {e}")
            return {"error": str(e)}
        finally:
            session.close()

    def get_users(self) -> list:
        """Listar todos los usuarios."""
        session = SessionLocal()
        try:
            users = session.query(User).all()
            return [u.to_dict() for u in users]
        finally:
            session.close()

    def update_user(self, user_id: int, data: dict) -> Optional[Dict]:
        """Actualizar usuario."""
        session = SessionLocal()
        try:
            user = session.query(User).filter_by(id=user_id).first()
            if not user:
                return None
            if "full_name" in data:
                user.full_name = data["full_name"]
            if "email" in data:
                user.email = data["email"]
            if "role" in data:
                user.role = data["role"]
            if "is_active" in data:
                user.is_active = data["is_active"]
            if "password" in data:
                user.password_hash = self.hash_password(data["password"])
            session.commit()
            session.refresh(user)
            return user.to_dict()
        except Exception as e:
            session.rollback()
            return None
        finally:
            session.close()

    def delete_user(self, user_id: int) -> bool:
        """Eliminar usuario."""
        session = SessionLocal()
        try:
            user = session.query(User).filter_by(id=user_id).first()
            if user and user.username != "admin":
                session.delete(user)
                session.commit()
                return True
            return False
        except Exception:
            session.rollback()
            return False
        finally:
            session.close()
