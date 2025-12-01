import os
import cv2
import numpy as np
import onnxruntime as ort

# Konfigurasi Model
MODEL_PATH = "models/mobilefacenet.onnx"
INPUT_SIZE = (368, 368)  # Ukuran standar input MobileFaceNet (112x112)

# Global variable untuk session
ort_session = None

def load_model():
    """
    Memuat model ONNX ke memory.
    Hanya dijalankan sekali saat aplikasi start atau saat pertama kali dipanggil.
    """
    global ort_session
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file '{MODEL_PATH}' not found. "
            "Please copy 'mobilefacenet.onnx' into the 'models' folder."
        )
    
    # Provider: Gunakan CPU. Ganti ke ['CUDAExecutionProvider'] jika punya GPU & onnxruntime-gpu
    providers = ['CPUExecutionProvider']
    ort_session = ort.InferenceSession(MODEL_PATH, providers=providers)
    print(f"Model loaded from {MODEL_PATH}")

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Decode gambar, resize, normalisasi, dan ubah layout untuk model ONNX.
    """
    # 1. Decode bytes ke OpenCV Image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Could not decode image bytes")

    # 2. Convert BGR (OpenCV default) ke RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 3. Resize ke ukuran input model (112x112)
    img = cv2.resize(img, INPUT_SIZE)

    # 4. Normalisasi (Standard MobileFaceNet: (x - 127.5) / 128.0)
    #    Rentang menjadi [-1, 1]
    img = (img.astype(np.float32) - 127.5) / 128.0

    # 5. Transpose HWC -> CHW (Channel, Height, Width)
    img = np.transpose(img, (2, 0, 1))

    # 6. Tambahkan dimensi batch -> [1, C, H, W]
    img = np.expand_dims(img, axis=0)

    return img

def get_embedding(image_bytes: bytes) -> list[float]:
    """
    Pipeline utama: Image Bytes -> Preprocessing -> Inference -> Embedding List
    """
    global ort_session
    if ort_session is None:
        load_model()

    # Preprocessing
    input_tensor = preprocess_image(image_bytes)

    # Inference ONNX
    input_name = ort_session.get_inputs()[0].name
    outputs = ort_session.run(None, {input_name: input_tensor})

    # Output biasanya array shape [1, 128] atau [1, 512]
    embedding = outputs[0][0]

    # Normalisasi embedding (L2 Norm) agar siap dibandingkan dengan Cosine/Euclidean
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm

    return embedding.tolist()