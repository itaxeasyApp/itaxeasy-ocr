from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import uploads
from app.utils.helpers import UPLOAD_DIR
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# In Docker, uploads must sit on a host bind mount; otherwise they are written to
# the container's writable layer and lost on every rebuild/redeploy.
if os.path.exists("/.dockerenv") and not os.path.ismount(UPLOAD_DIR):
    logger.warning(
        "UPLOAD_DIR %s is not a host mount -- uploaded files will be stored inside "
        "the container. Mount a host directory there (see docker-compose.yml).",
        UPLOAD_DIR,
    )

app = FastAPI()

# Allow all origins, or you can customize the list of allowed origins
origins = [
    "http://localhost:3000",  # Example for a frontend running on a different port
    "https://itaxeasy.com",  # Replace with your actual frontend domain
]

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # Allows specific origins, or use "*" to allow all
    allow_credentials=True,
    allow_methods=["*"],  # Allows all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)

# Include the uploads router
app.include_router(uploads.router, prefix="/api", tags=["uploads"])


# Root health endpoint (uptime checks + avoids a bare-domain 404).
@app.get("/")
def root():
    return {"service": "ocr", "status": "ok"}

