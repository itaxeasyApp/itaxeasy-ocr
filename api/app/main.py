from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import uploads
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

# Run the app with: uvicorn app.main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)