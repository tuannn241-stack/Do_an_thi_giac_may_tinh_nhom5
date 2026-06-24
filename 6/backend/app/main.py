
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware

from .config import UPLOAD_DIR, MODEL_OPTIONS

from .inference import (
    predict_video_file,
    predict_frame_for_session,
    reset_realtime_session,
)


app = FastAPI(title="Sign Language Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "Backend is running",
    }


@app.get("/models")
def get_models():
    return {
        "models": list(MODEL_OPTIONS.keys()),
    }


@app.post("/predict-video")
async def predict_video(
    video: UploadFile = File(...),
    model_type: str = Form("BiLSTM"),
):
    try:
        suffix = Path(video.filename).suffix.lower()

        if suffix not in [".mp4", ".avi", ".mov", ".mkv"]:
            return {
                "success": False,
                "error": "File video không hợp lệ. Chỉ hỗ trợ mp4, avi, mov, mkv.",
            }

        save_name = f"{uuid.uuid4().hex}{suffix}"
        save_path = UPLOAD_DIR / save_name

        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

        result = predict_video_file(save_path, model_type=model_type)

        return {
            "success": True,
            "model": model_type,
            "label": result["label"],
            "confidence": result["confidence"],
            "top3": result["top3"],
            "seq_len": result["seq_len"],
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }
        
        
        
@app.post("/reset-realtime")
async def reset_realtime(session_id: str = Form("default")):
    try:
        reset_realtime_session(session_id)

        return {
            "success": True,
            "message": "Realtime session reset",
            "session_id": session_id,
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }


@app.post("/predict-frame")
async def predict_frame(
    frame: UploadFile = File(...),
    model_type: str = Form("BiLSTM"),
    session_id: str = Form("default"),
):
    try:
        image_bytes = await frame.read()

        result = predict_frame_for_session(
            image_bytes=image_bytes,
            model_type=model_type,
            session_id=session_id,
        )

        return {
            "success": True,
            "model": model_type,
            **result,
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }        