# Configuración de Google Drive para SEGAI

## Paso 1: Crear Service Account en Google Cloud

1. Ve a https://console.cloud.google.com/
2. Crea un proyecto o selecciona uno existente
3. Habilita la **Google Drive API**:
   - APIs & Services → Library → Busca "Google Drive API" → Enable
4. Crea credenciales:
   - APIs & Services → Credentials → Create Credentials → Service Account
   - Nombre: "segai-uploader"
   - Click "Create and Continue"
5. Descarga el archivo JSON de la key:
   - Click en la service account creada
   - Keys → Add Key → Create New Key → JSON → Create
6. Guarda el archivo como: `backend/data/drive_credentials.json`

## Paso 2: Compartir la carpeta de Drive

1. Abre la carpeta de Google Drive donde quieres subir los archivos
2. Click derecho → Share / Compartir
3. Agrega el email de la service account (está en el JSON, campo `client_email`)
   - Ejemplo: segai-uploader@mi-proyecto.iam.gserviceaccount.com
4. Dale permisos de **Editor**

## Paso 3: Configurar SEGAI

El folder ID ya está configurado en `config.py`:
```
GOOGLE_DRIVE_FOLDER_ID = "1m_Rpc387q4b8Ub0N4cb1454wkxSZULeI"
```

Las grabaciones se subirán automáticamente cuando `GOOGLE_DRIVE_AUTO_UPLOAD = True`.

## Estructura en Drive

```
SEGAI-Recordings/
├── 2026-04-Abril/
│   ├── 2026-04-05_20-30-15_CAM-01_recording.mp4
│   ├── 2026-04-05_20-35-00_CAM-01_alerta_persona.jpg
│   └── ...
```
