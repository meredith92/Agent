import cv2
import numpy as np
import onnxruntime as ort


def sigmoid(x: np.ndarray):
    return 1.0 / (1.0 + np.exp(-x))


def preprocess_bgr_to_nchw_fp32(img_bgr: np.ndarray, hw=(1024, 1024)) -> np.ndarray:
    img = cv2.resize(img_bgr, hw, interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = img.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None, ...]  # (1,3,H,W)
    return x.astype(np.float32)


class ONNXEdgeSAMInferencer:
    def __init__(self, onnx_path: str, threshold: float = 0.5, use_cuda: bool = True):
        self.onnx_path = onnx_path
        self.threshold = threshold

        providers = ["CPUExecutionProvider"]
        if use_cuda:
            # 如果本机装了 onnxruntime-gpu 且 CUDA 可用，会优先用 GPU
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        print(f"[ONNX] Loaded model: {onnx_path}")
        print(f"[ONNX] Providers: {self.session.get_providers()}")
        print(f"[ONNX] Input: {self.input_name}")
        print(f"[ONNX] Output: {self.output_name}")

    def infer(self, image_bgr: np.ndarray) -> np.ndarray:
        orig_h, orig_w = image_bgr.shape[:2]

        x = preprocess_bgr_to_nchw_fp32(image_bgr, hw=(1024, 1024))

        outputs = self.session.run([self.output_name], {self.input_name: x})
        out = outputs[0]

        # 常见情况：(1,1,H,W)
        if out.ndim == 4:
            pred = out[0, 0]
        elif out.ndim == 3:
            pred = out[0]
        else:
            raise RuntimeError(f"Unexpected ONNX output shape: {out.shape}")

        # 如果输出像 logits，就走 sigmoid；如果已经是 0~1 概率，也兼容
        if pred.min() < 0 or pred.max() > 1:
            pred = sigmoid(pred.astype(np.float32))
        else:
            pred = pred.astype(np.float32)

        mask = (pred > self.threshold).astype(np.uint8)
        mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.uint8)

        return mask