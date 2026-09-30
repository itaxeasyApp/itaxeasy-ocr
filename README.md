# OCR Project

A FastAPI-based OCR (Optical Character Recognition) application that processes documents using YOLO models and Tesseract OCR. This project includes support for Aadhaar card processing and various document types.

## Features

- FastAPI REST API for document processing
- YOLO model integration for object detection
- Tesseract OCR for text extraction
- Aadhaar card specific processing
- Support for multiple document formats (PDF, images)
- CORS enabled for web applications

## Project Structure

```
OCR-/
├── api/
│   ├── app/
│   │   ├── main.py          # FastAPI application entry point
│   │   ├── routers/
│   │   │   └── uploads.py   # Upload endpoints
│   │   └── utils/
│   │       └── helpers.py   # Helper functions
│   └── requirements.txt     # Python dependencies
├── README.md               # This file
└── ocr.pem                # SSL certificate
```

## Run with Docker

The quickest way to run the API. The image bundles Tesseract, Poppler and all Python dependencies, so nothing else needs to be installed on the host.

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine + Compose v2)

### Steps

1. **Start Docker** (macOS, if Docker Desktop is not already running)
   ```bash
   open -a Docker
   ```

2. **Build and start the container** (from the repo root)
   ```bash
   docker compose up -d --build
   ```
   The first build takes several minutes (torch/ultralytics). Later builds reuse the cached layers.

3. **Check it's up**
   ```bash
   docker ps                          # ocr-ocr-api-1 -> (healthy), 0.0.0.0:3004->8000/tcp
   curl http://localhost:3004/api/    # 200 OK
   ```
   The API needs up to ~60s after the container starts to load the ML models.

### Access

- API Documentation: http://localhost:3004/docs
- API Base URL: http://localhost:3004/api
- Health Check: http://localhost:3004/

The container listens on port `8000` internally; `docker-compose.yml` publishes it on host port `3004`.

### Common commands

```bash
docker compose logs -f               # follow logs
docker compose restart               # restart
docker compose up -d --build         # rebuild after code or requirements.txt changes
docker compose down                  # stop and remove the container
```

App code is copied into the image at build time, so code changes need a rebuild (`docker compose up -d --build`).

### Uploaded files (server storage)

Uploaded files are stored on the **host / server disk**, not inside the container, so they survive rebuilds and redeploys:

- The app writes every upload under `UPLOAD_DIR` (`/app/uploads` in the container).
- `docker-compose.yml` bind-mounts that path from the host — `./uploads` in the repo checkout by default.
- To use a different directory on the server, set `OCR_UPLOAD_DIR`:
  ```bash
  OCR_UPLOAD_DIR=/data/ocr/uploads docker compose up -d
  ```

If the container is started without this mount, the app logs a `UPLOAD_DIR ... is not a host mount` warning at startup.

### Without Compose

```bash
docker build -t itaxeasy-ocr .
docker run -d --name ocr-ocr-api-1 -p 3004:8000 -v "$PWD/uploads:/app/uploads" itaxeasy-ocr
```
Keep the `-v` flag — without it, uploads are written inside the container and lost when it is removed.

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Tesseract OCR installed on your system

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd OCR-
   ```

2. **Install Tesseract OCR** (if not already installed)
   
   **Ubuntu/Debian:**
   ```bash
   sudo apt-get update
   sudo apt-get install tesseract-ocr
   ```
   
   **macOS:**
   ```bash
   brew install tesseract
   ```
   
   **Windows:**
   Download and install from: https://github.com/UB-Mannheim/tesseract/wiki

3. **Create and activate virtual environment**
   ```bash
   python -m venv myenv
   
   # On Linux/macOS:
   source myenv/bin/activate
   
   # On Windows:
   myenv\Scripts\activate
   ```

4. **Install Python dependencies**
   ```bash
   cd api
   pip install -r requirements.txt
   ```

5. **Run the application**
   ```bash
   # Development mode with auto-reload
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   
   # Or production mode
   gunicorn app.main:app -w 4 -k uvicorn.workers.UnicornWorker --bind 0.0.0.0:8000
   ```

### Access the Application

- API Documentation: http://localhost:8000/docs
- API Base URL: http://localhost:8000/api
- Health Check: http://localhost:8000/api (if health endpoint exists)

## API Endpoints

The application provides REST API endpoints for:
- Document upload and processing
- OCR text extraction
- YOLO model inference
- Aadhaar card processing

Visit http://localhost:8000/docs for interactive API documentation.

## Dependencies

Key libraries used:
- **FastAPI**: Modern web framework for building APIs
- **Ultralytics**: YOLO model implementation
- **Pytesseract**: Python wrapper for Tesseract OCR
- **OpenCV**: Computer vision library
- **Pillow**: Image processing
- **PyPDF2/pdf2image**: PDF processing
- **Torch/Torchvision**: Deep learning framework

## Development

To contribute to this project:

1. Follow the installation steps above
2. Make your changes
3. Test the API endpoints
4. Submit a pull request

## Troubleshooting

- **Tesseract not found**: Ensure Tesseract is installed and in your PATH
- **CUDA issues**: Install appropriate PyTorch version for your GPU
- **Port conflicts**: Change the port in the uvicorn command if 8000 is busy
- **Permission issues**: Ensure proper file permissions for uploads directory
- **Docker: `failed to connect to the docker API`**: The Docker daemon isn't running — start Docker Desktop (`open -a Docker`) and retry
- **Docker: port 3004 already in use**: Find the process with `lsof -nP -iTCP:3004 -sTCP:LISTEN`, or change the host side of `"3004:8000"` in `docker-compose.yml`
- **Docker: container stuck in `health: starting`**: Check `docker compose logs -f`; model loading can take up to ~60s on first start