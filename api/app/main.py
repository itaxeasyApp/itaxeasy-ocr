from fastapi import FastAPI
from app.routers import uploads
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app = FastAPI()

# Include the uploads router
app.include_router(uploads.router, prefix="/api", tags=["uploads"])

# Run the app with: uvicorn app.main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)