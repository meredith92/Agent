from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io
import numpy as np
import cv2
import os

from core.feature_utils import extract_mask_features
from core.schemas import EdgeSAMResponse
from core.trt_edgesam import ONNXEdgeSAMInferencer  # 假设你把上面的代码放在这里
from core.viz_utils import mask_to_base64_png

app = FastAPI(title="EdgeSAM Service")

ONNX_PATH = r"D:\Agent1\models\best_iou.onnx"
inferencer = None


def get_inferencer():
    global inferencer
    if inferencer is None:
        inferencer = ONNXEdgeSAMInferencer(
            onnx_path=ONNX_PATH,
            threshold=0.5,
            use_cuda=True
        )
    return inferencer


def run_edgesam_inference(image_np: np.ndarray) -> np.ndarray:
    inferencer = get_inferencer()
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    mask = inferencer.infer(image_bgr)

    print("mask shape:", mask.shape)
    print("mask unique:", np.unique(mask))
    return mask


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/infer", response_model=EdgeSAMResponse)
async def infer(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_np = np.array(image)

        mask = run_edgesam_inference(image_np)
        features = extract_mask_features(mask)
        mask_base64 = mask_to_base64_png(mask)

        return {
            "ok": True,
            "features": features,
            "mask_base64": mask_base64
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))