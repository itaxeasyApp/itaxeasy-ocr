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