from fastapi import FastAPI, UploadFile, File, HTTPException,Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import requests
import io
import uuid
import numpy as np
from PIL import Image
from core.ollama_client import judge_with_ollama
from core.schemas import AgentResponse
from core.viz_utils import base64_png_to_mask, save_mask_and_overlay

EDGESAM_URL = "http://127.0.0.1:8001/infer"

app = FastAPI(title="Agent Service")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")
templates = Jinja2Templates(directory="templates")

def call_edgesam_service(file_bytes: bytes, filename: str = "image.png") -> dict:
    files = {
        "file": (filename, file_bytes, "application/octet-stream")
    }
    resp = requests.post(EDGESAM_URL, files=files, timeout=180)
    resp.raise_for_status()
    return resp.json()


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/ui")
def ui(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {}
    )


@app.post("/inspect", response_model=AgentResponse)
async def inspect(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()

        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        image_np = np.array(image)

        edgesam_result = call_edgesam_service(file_bytes, file.filename or "image.png")
        print("=== EDGESAM RESULT ===")
        print(edgesam_result)

        features = edgesam_result["features"]
        mask_base64 = edgesam_result["mask_base64"]

        mask = base64_png_to_mask(mask_base64)

        decision = judge_with_ollama(features)
        print("=== DECISION RESULT ===")
        print(decision)

        stem = uuid.uuid4().hex[:8]
        # 保存原图
        import os, cv2
        os.makedirs("outputs", exist_ok=True)
        original_path = f"outputs/{stem}_original.png"
        cv2.imwrite(original_path, cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))

        mask_path, overlay_path = save_mask_and_overlay(
            image_rgb=image_np,
            mask=mask,
            out_dir="outputs",
            stem=stem
        )

        return {
            "ok": True,
            "features": features,
            "decision": decision,
            "artifacts": {
                "mask_path": mask_path,
                "overlay_path": overlay_path,
                "mask_url": f"outputs/{stem}_mask.png",
                "overlay_url": f"outputs/{stem}_overlay.png",
                "original_url": f"outputs/{stem}_original.png"
            }
        }
    except Exception as e:
        print(f"[AGENT ERROR] {repr(e)}")
        raise HTTPException(status_code=500, detail=str(e))