# Face Recognition Backend (FastAPI + ONNX)

Backend ini digunakan untuk sistem **presensi wajah** yang terhubung dengan aplikasi Flutter.  
Tugas utamanya:

- Menerima foto wajah dari client (Flutter)
- Menghitung embedding wajah menggunakan model **FaceNet ONNX**
- Menyimpan embedding saat **enroll / register**
- Membandingkan embedding saat **verify / presensi**

---

## 📁 Struktur Project

```text
Face_recog_backend/
├── app.py              # FastAPI app (endpoint /enroll dan /verify)
├── inference.py        # Load model ONNX + preprocessing + get_embedding()
├── face_db.py          # Simpan & ambil embedding user (pakai file .pkl di folder data/)
├── requirements.txt    # Dependency Python
├── models/             # (dibuat manual) tempat menyimpan model ONNX
└── data/               # (dibuat otomatis / manual) tempat menyimpan embeddings.pkl


Model unduh di sini : https://huggingface.co/doguscank/facenet-onnx/tree/main




tambahan di file app.py :
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(title="Face Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # untuk dev, bebas. Nanti bisa dipersempit.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
