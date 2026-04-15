"""
SEGAI — Drawing Utilities
Funciones avanzadas para anotación visual de frames.
"""
import cv2
import numpy as np
from typing import Tuple, Optional, List


def draw_fancy_bbox(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    corner_length: int = 20,
    label: Optional[str] = None,
    label_bg: bool = True,
) -> np.ndarray:
    """
    Dibujar bounding box con esquinas estilizadas.
    Estilo: esquinas en L en lugar de rectángulo completo.
    """
    x1, y1, x2, y2 = bbox
    cl = min(corner_length, (x2 - x1) // 3, (y2 - y1) // 3)

    # Esquinas superiores
    cv2.line(frame, (x1, y1), (x1 + cl, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + cl), color, thickness)
    cv2.line(frame, (x2, y1), (x2 - cl, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + cl), color, thickness)

    # Esquinas inferiores
    cv2.line(frame, (x1, y2), (x1 + cl, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - cl), color, thickness)
    cv2.line(frame, (x2, y2), (x2 - cl, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - cl), color, thickness)

    # Líneas tenues conectando esquinas
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    # Label
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
        if label_bg:
            cv2.rectangle(
                frame, (x1, y1 - th - 8), (x1 + tw + 8, y1),
                color, -1,
            )
            cv2.putText(
                frame, label, (x1 + 4, y1 - 4),
                font, scale, (0, 0, 0), 1,
            )
        else:
            cv2.putText(
                frame, label, (x1 + 4, y1 - 4),
                font, scale, color, 1,
            )

    return frame


def draw_face_landmarks(
    frame: np.ndarray,
    landmarks: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 255),
    radius: int = 1,
    draw_connections: bool = True,
) -> np.ndarray:
    """Dibujar landmarks faciales con conexiones."""
    for point in landmarks:
        cv2.circle(frame, (int(point[0]), int(point[1])), radius, color, -1)

    if draw_connections and len(landmarks) == 68:
        # Conexiones del contorno facial
        jaw = list(range(0, 17))
        right_eyebrow = list(range(17, 22))
        left_eyebrow = list(range(22, 27))
        nose_bridge = list(range(27, 31))
        nose_tip = list(range(31, 36))
        right_eye = list(range(36, 42))
        left_eye = list(range(42, 48))
        outer_lip = list(range(48, 60))
        inner_lip = list(range(60, 68))

        connections = [
            jaw, right_eyebrow, left_eyebrow,
            nose_bridge, nose_tip,
            right_eye + [right_eye[0]],
            left_eye + [left_eye[0]],
            outer_lip + [outer_lip[0]],
            inner_lip + [inner_lip[0]],
        ]

        for conn in connections:
            points = [(int(landmarks[i][0]), int(landmarks[i][1])) for i in conn]
            for j in range(len(points) - 1):
                cv2.line(frame, points[j], points[j + 1], color, 1)

    return frame


def draw_hud_overlay(
    frame: np.ndarray,
    cam_id: str = "",
    person_count: int = 0,
    face_count: int = 0,
    known_count: int = 0,
    fps: float = 0.0,
    processing_ms: float = 0.0,
) -> np.ndarray:
    """Dibujar HUD de información sobre el frame."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Fondo semitransparente arriba
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Info
    cv2.putText(frame, f"SEGAI | {cam_id}", (10, 20), font, 0.5, (0, 212, 255), 1)
    cv2.putText(
        frame,
        f"Personas: {person_count} | Rostros: {face_count} | "
        f"Conocidos: {known_count} | {fps:.1f}fps | {processing_ms:.0f}ms",
        (10, 40), font, 0.4, (200, 200, 200), 1,
    )

    # Timestamp
    import time
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, ts, (w - 180, 20), font, 0.45, (255, 255, 255), 1)

    # REC indicator
    cv2.circle(frame, (w - 20, 35), 6, (0, 0, 255), -1)
    cv2.putText(frame, "REC", (w - 55, 40), font, 0.4, (0, 0, 255), 1)

    return frame


def create_mosaic(
    frames: List[Optional[np.ndarray]],
    labels: Optional[List[str]] = None,
    cols: int = 2,
    cell_size: Tuple[int, int] = (640, 360),
) -> np.ndarray:
    """
    Crear mosaico de múltiples feeds de cámara.
    """
    w, h = cell_size
    n = len(frames)
    rows = (n + cols - 1) // cols

    mosaic = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)

    for i, frame in enumerate(frames):
        row = i // cols
        col = i % cols
        y1 = row * h
        x1 = col * w

        if frame is not None:
            resized = cv2.resize(frame, (w, h))
            mosaic[y1:y1 + h, x1:x1 + w] = resized

            if labels and i < len(labels):
                cv2.putText(
                    mosaic, labels[i], (x1 + 10, y1 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 212, 255), 1,
                )
        else:
            # Offline indicator
            cv2.putText(
                mosaic, "SIN SEÑAL", (x1 + w // 3, y1 + h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
            )
            if labels and i < len(labels):
                cv2.putText(
                    mosaic, labels[i], (x1 + 10, y1 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1,
                )

    return mosaic
