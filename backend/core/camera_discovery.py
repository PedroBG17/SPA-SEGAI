"""
SEGAI — Camera Discovery System
Auto-descubre cámaras en la red local y dispositivos USB.

Protocolos soportados:
- ONVIF (estándar industrial para cámaras IP)
- RTSP (Real Time Streaming Protocol, puerto 554)
- MJPEG / HTTP (IP Webcam Android, cámaras web, puerto 8080/80)
- USB / Webcam local (OpenCV device index)
- Hikvision / Dahua (puertos 8000, 37777)
"""
import cv2
import json
import time
import socket
import struct
import asyncio
import threading
import ipaddress
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger


@dataclass
class DiscoveredCamera:
    """Cámara descubierta en la red."""
    ip: str
    port: int
    protocol: str  # "rtsp", "mjpeg", "onvif", "http", "usb"
    name: str = ""
    manufacturer: str = ""
    model: str = ""
    source_url: str = ""
    thumbnail_available: bool = False
    is_reachable: bool = True
    discovery_method: str = ""
    extra: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class CameraDiscovery:
    """
    Sistema de auto-descubrimiento de cámaras.
    Escanea la red local buscando dispositivos de video.
    """

    # Puertos comunes de cámaras IP
    CAMERA_PORTS = {
        554:   "rtsp",      # RTSP estándar
        8554:  "rtsp",      # RTSP alternativo (Frigate restream)
        80:    "http",      # Web interface
        443:   "https",     # Web interface seguro
        8080:  "mjpeg",     # IP Webcam (Android), cámaras genéricas
        8081:  "mjpeg",     # IP Webcam alternativo
        8000:  "hikvision", # Hikvision SDK
        8200:  "http",      # Algunos DVR/NVR
        37777: "dahua",     # Dahua SDK
        34567: "http",      # XMEye / genéricos chinos
        5000:  "http",      # Frigate NVR
    }

    # Rutas RTSP comunes por fabricante
    RTSP_PATHS = [
        "/",                           # Genérico
        "/stream1",                    # Genérico
        "/live",                       # Genérico
        "/cam/realmonitor",            # Dahua
        "/Streaming/Channels/101",     # Hikvision
        "/Streaming/Channels/102",     # Hikvision sub
        "/h264Preview_01_main",        # Dahua antiguo
        "/h264Preview_01_sub",         # Dahua antiguo sub
        "/user=admin&password=&channel=1&stream=0.sdp",  # XMEye
        "/videoMain",                  # Foscam
        "/video.mjpg",                 # Axis
        "/mjpg/video.mjpg",            # Axis
        "/video",                      # IP Webcam (Android)
        "/videofeed",                  # Genérico
    ]

    # Rutas HTTP para snapshots (verificar si es cámara)
    SNAPSHOT_PATHS = [
        "/shot.jpg",                   # IP Webcam (Android)
        "/snap.jpg",                   # Genérico
        "/snapshot.jpg",               # Genérico
        "/cgi-bin/snapshot.cgi",       # Dahua
        "/ISAPI/Streaming/channels/101/picture",  # Hikvision
        "/capture",                    # Genérico
        "/image/jpeg.cgi",            # Axis
    ]

    def __init__(self):
        self._scanning = False
        self._results: List[DiscoveredCamera] = []
        self._scan_progress: Dict = {
            "status": "idle",
            "progress": 0,
            "total": 0,
            "found": 0,
            "current_ip": "",
        }
        self._lock = threading.Lock()

    @property
    def is_scanning(self) -> bool:
        return self._scanning

    @property
    def progress(self) -> Dict:
        return dict(self._scan_progress)

    @property
    def results(self) -> List[DiscoveredCamera]:
        return list(self._results)

    def get_local_subnet(self) -> str:
        """Detectar la subred local del equipo."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
            # Asumir /24
            parts = local_ip.split(".")
            return f"{parts[0]}.{parts[1]}.{parts[2]}.0/24"
        except Exception:
            return "192.168.1.0/24"

    def get_local_ip(self) -> str:
        """Obtener IP local."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"

    async def full_scan(self, subnet: str = "") -> List[DiscoveredCamera]:
        """
        Escaneo completo: red + USB.
        Ejecuta en background para no bloquear.
        """
        if self._scanning:
            return self._results

        self._scanning = True
        self._results = []
        self._scan_progress = {
            "status": "scanning",
            "progress": 0,
            "total": 0,
            "found": 0,
            "current_ip": "",
        }

        try:
            if not subnet:
                subnet = self.get_local_subnet()

            logger.info(f"🔍 Iniciando escaneo de red: {subnet}")

            # 1. USB cameras
            usb_cams = self._scan_usb_cameras()
            self._results.extend(usb_cams)
            self._scan_progress["found"] = len(self._results)

            # 2. Network scan
            network_cams = await asyncio.get_event_loop().run_in_executor(
                None, self._scan_network, subnet
            )
            self._results.extend(network_cams)
            self._scan_progress["found"] = len(self._results)

            # 3. ONVIF discovery
            onvif_cams = await asyncio.get_event_loop().run_in_executor(
                None, self._scan_onvif
            )
            # Deduplicate with network results
            existing_ips = {c.ip for c in self._results}
            for cam in onvif_cams:
                if cam.ip not in existing_ips:
                    self._results.append(cam)

            self._scan_progress["status"] = "complete"
            self._scan_progress["found"] = len(self._results)
            logger.success(f"✅ Escaneo completo: {len(self._results)} cámara(s) encontrada(s)")

        except Exception as e:
            logger.error(f"❌ Error en escaneo: {e}")
            self._scan_progress["status"] = "error"
        finally:
            self._scanning = False

        return self._results

    def _scan_usb_cameras(self) -> List[DiscoveredCamera]:
        """Detectar cámaras USB/webcam conectadas al equipo."""
        cameras = []
        logger.info("🔍 Buscando cámaras USB/webcam...")

        for idx in range(5):  # Probar índices 0-4
            try:
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    cap.release()

                    cam = DiscoveredCamera(
                        ip="localhost",
                        port=0,
                        protocol="usb",
                        name=f"Webcam USB #{idx}",
                        manufacturer="Local",
                        model=f"{w}x{h}",
                        source_url=str(idx),
                        discovery_method="usb_enum",
                        extra={"device_index": idx, "resolution": f"{w}x{h}"},
                    )
                    cameras.append(cam)
                    logger.info(f"  📷 USB #{idx}: {w}x{h}")
                else:
                    cap.release()
            except Exception:
                pass

        return cameras

    def _scan_network(self, subnet: str) -> List[DiscoveredCamera]:
        """Escanear la red local buscando puertos de cámaras."""
        cameras = []
        local_ip = self.get_local_ip()

        try:
            network = ipaddress.IPv4Network(subnet, strict=False)
            hosts = [str(ip) for ip in network.hosts() if str(ip) != local_ip]
        except Exception as e:
            logger.error(f"Error parseando subred {subnet}: {e}")
            return cameras

        self._scan_progress["total"] = len(hosts)
        logger.info(f"🔍 Escaneando {len(hosts)} hosts en {subnet}...")

        # Scan cada host con ThreadPool
        with ThreadPoolExecutor(max_workers=50) as executor:
            futures = {}
            for ip in hosts:
                future = executor.submit(self._probe_host, ip)
                futures[future] = ip

            for i, future in enumerate(as_completed(futures)):
                ip = futures[future]
                self._scan_progress["progress"] = i + 1
                self._scan_progress["current_ip"] = ip

                try:
                    host_cameras = future.result(timeout=10)
                    cameras.extend(host_cameras)
                    self._scan_progress["found"] = len(self._results) + len(cameras)
                except Exception:
                    pass

        return cameras

    def _probe_host(self, ip: str) -> List[DiscoveredCamera]:
        """Probar un host específico en múltiples puertos."""
        cameras = []

        for port, protocol in self.CAMERA_PORTS.items():
            if self._check_port(ip, port, timeout=0.5):
                cam = self._identify_camera(ip, port, protocol)
                if cam:
                    cameras.append(cam)

        return cameras

    def _check_port(self, ip: str, port: int, timeout: float = 0.5) -> bool:
        """Verificar si un puerto está abierto."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            result = sock.connect_ex((ip, port))
            sock.close()
            return result == 0
        except Exception:
            return False

    def _identify_camera(self, ip: str, port: int, protocol: str) -> Optional[DiscoveredCamera]:
        """Identificar qué tipo de cámara hay en un ip:puerto."""
        source_url = ""
        name = f"Cámara {ip}"
        manufacturer = "Desconocido"
        model = ""
        method = "port_scan"

        if protocol == "mjpeg":
            # Probar rutas de IP Webcam / MJPEG
            for path in ["/video", "/videofeed", "/video.mjpg"]:
                url = f"http://{ip}:{port}{path}"
                if self._test_http_url(url):
                    source_url = url
                    name = f"Cámara IP ({ip})"
                    manufacturer = "IP Webcam" if port == 8080 else "HTTP Camera"
                    method = "http_probe"
                    break

            # Probar snapshot
            if not source_url:
                for path in self.SNAPSHOT_PATHS:
                    url = f"http://{ip}:{port}{path}"
                    if self._test_http_url(url):
                        source_url = f"http://{ip}:{port}/video"
                        name = f"Cámara HTTP ({ip})"
                        method = "snapshot_probe"
                        break

        elif protocol == "rtsp":
            # Probar rutas RTSP comunes
            for path in self.RTSP_PATHS[:5]:  # Solo las más comunes
                url = f"rtsp://{ip}:{port}{path}"
                if self._test_rtsp_url(url):
                    source_url = url
                    name = f"Cámara RTSP ({ip})"
                    manufacturer = "RTSP Camera"
                    method = "rtsp_probe"
                    break

            if not source_url:
                source_url = f"rtsp://{ip}:{port}/"
                name = f"Cámara RTSP ({ip})"
                method = "rtsp_guess"

        elif protocol == "http" or protocol == "https":
            # Probar si es interfaz web de cámara
            scheme = "https" if protocol == "https" else "http"
            for path in self.SNAPSHOT_PATHS:
                url = f"{scheme}://{ip}:{port}{path}"
                if self._test_http_url(url):
                    source_url = f"rtsp://{ip}:554/"
                    name = f"Cámara Web ({ip})"
                    method = "web_probe"
                    break

            if not source_url:
                return None  # Probablemente no es una cámara

        elif protocol == "hikvision":
            source_url = f"rtsp://{ip}:554/Streaming/Channels/101"
            name = f"Hikvision ({ip})"
            manufacturer = "Hikvision"
            method = "hikvision_probe"

        elif protocol == "dahua":
            source_url = f"rtsp://{ip}:554/cam/realmonitor?channel=1&subtype=0"
            name = f"Dahua ({ip})"
            manufacturer = "Dahua"
            method = "dahua_probe"

        if not source_url:
            return None

        return DiscoveredCamera(
            ip=ip,
            port=port,
            protocol=protocol,
            name=name,
            manufacturer=manufacturer,
            model=model,
            source_url=source_url,
            discovery_method=method,
        )

    def _test_http_url(self, url: str, timeout: float = 2.0) -> bool:
        """Verificar si una URL HTTP responde con contenido de imagen/video."""
        try:
            import urllib.request
            req = urllib.request.Request(url, method="HEAD")
            req.add_header("User-Agent", "SEGAI-Discovery/2.0")
            resp = urllib.request.urlopen(req, timeout=timeout)
            ct = resp.headers.get("Content-Type", "")
            return any(t in ct.lower() for t in ["image", "video", "multipart", "octet"])
        except Exception:
            # Fallback: try GET with small read
            try:
                import urllib.request
                req = urllib.request.Request(url)
                req.add_header("User-Agent", "SEGAI-Discovery/2.0")
                resp = urllib.request.urlopen(req, timeout=timeout)
                data = resp.read(512)
                resp.close()
                # Check for JPEG/MJPEG markers
                return len(data) > 10 and (data[:2] == b'\xff\xd8' or b'boundary' in data[:256])
            except Exception:
                return False

    def _test_rtsp_url(self, url: str, timeout: float = 3.0) -> bool:
        """Verificar si un stream RTSP es válido."""
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                ret, _ = cap.read()
                cap.release()
                return ret
            cap.release()
            return False
        except Exception:
            return False

    def _scan_onvif(self) -> List[DiscoveredCamera]:
        """Descubrir cámaras ONVIF en la red usando WS-Discovery."""
        cameras = []
        logger.info("🔍 Buscando cámaras ONVIF (WS-Discovery)...")

        try:
            # WS-Discovery multicast probe
            MULTICAST_ADDR = "239.255.255.250"
            MULTICAST_PORT = 3702

            probe = '<?xml version="1.0" encoding="UTF-8"?>' \
                    '<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope" ' \
                    'xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing" ' \
                    'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" ' \
                    'xmlns:dn="http://www.onvif.org/ver10/network/wsdl">' \
                    '<e:Header>' \
                    '<w:MessageID>uuid:84ede3de-7dec-11d0-c360-f01234567890</w:MessageID>' \
                    '<w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>' \
                    '<w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>' \
                    '</e:Header>' \
                    '<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body>' \
                    '</e:Envelope>'

            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
            sock.settimeout(4)

            sock.sendto(probe.encode(), (MULTICAST_ADDR, MULTICAST_PORT))

            while True:
                try:
                    data, addr = sock.recvfrom(65535)
                    ip = addr[0]
                    response = data.decode(errors="ignore")

                    # Extract device info from response
                    name = f"ONVIF Camera ({ip})"
                    if "Hikvision" in response or "hikvision" in response:
                        name = f"Hikvision ONVIF ({ip})"
                        manufacturer = "Hikvision"
                    elif "Dahua" in response or "dahua" in response:
                        name = f"Dahua ONVIF ({ip})"
                        manufacturer = "Dahua"
                    elif "Axis" in response:
                        name = f"Axis ONVIF ({ip})"
                        manufacturer = "Axis"
                    elif "Reolink" in response:
                        name = f"Reolink ONVIF ({ip})"
                        manufacturer = "Reolink"
                    else:
                        manufacturer = "ONVIF Compatible"

                    cam = DiscoveredCamera(
                        ip=ip,
                        port=554,
                        protocol="onvif",
                        name=name,
                        manufacturer=manufacturer,
                        source_url=f"rtsp://{ip}:554/",
                        discovery_method="onvif_ws_discovery",
                    )
                    cameras.append(cam)
                    logger.info(f"  📷 ONVIF: {name} @ {ip}")

                except socket.timeout:
                    break
                except Exception:
                    break

            sock.close()

        except Exception as e:
            logger.debug(f"ONVIF scan error: {e}")

        return cameras

    def quick_scan(self) -> List[DiscoveredCamera]:
        """
        Escaneo rápido: solo USB + puertos comunes en subred local.
        Más rápido que full_scan, para uso en startup.
        """
        results = []

        # USB
        results.extend(self._scan_usb_cameras())

        # Quick network scan - only most common camera ports
        local_ip = self.get_local_ip()
        subnet_prefix = ".".join(local_ip.split(".")[:3])

        quick_ports = [554, 8080, 80, 8000, 37777]
        common_hosts = [f"{subnet_prefix}.{i}" for i in range(1, 255) if f"{subnet_prefix}.{i}" != local_ip]

        logger.info(f"🔍 Escaneo rápido: {len(common_hosts)} hosts, {len(quick_ports)} puertos...")

        with ThreadPoolExecutor(max_workers=100) as executor:
            futures = {}
            for ip in common_hosts:
                for port in quick_ports:
                    future = executor.submit(self._check_port, ip, port, 0.3)
                    futures[future] = (ip, port)

            for future in as_completed(futures):
                ip, port = futures[future]
                try:
                    if future.result(timeout=2):
                        protocol = self.CAMERA_PORTS.get(port, "http")
                        cam = self._identify_camera(ip, port, protocol)
                        if cam:
                            results.append(cam)
                            logger.info(f"  📷 Encontrada: {cam.name} ({cam.protocol}://{ip}:{port})")
                except Exception:
                    pass

        return results
