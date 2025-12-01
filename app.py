import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse

# Import modul custom
import inference
import face_db

app = FastAPI(title="Face Recognition API")

# Load model saat aplikasi mulai agar request pertama tidak lambat
@app.on_event("startup")
def startup_event():
    try:
        inference.load_model()
    except Exception as e:
        print(f"WARNING: {e}")

@app.get("/")
def read_root():
    return {"message": "Face recognition backend is running"}

@app.post("/enroll")
async def enroll_user(
    user_id: str = Form(...),
    image: UploadFile = File(...)
):
    """
    Mendaftarkan wajah user.
    """
    try:
        # Baca file gambar
        image_bytes = await image.read()
        
        # Dapatkan embedding
        embedding = inference.get_embedding(image_bytes)
        
        # Simpan ke database
        face_db.save_user_embedding(user_id, embedding)
        
        return {
            "status": "ok",
            "message": f"User {user_id} enrolled successfully",
            "user_id": user_id,
            "embedding_dim": len(embedding)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/verify")
async def verify_user(
    user_id: str = Form(...),
    image: UploadFile = File(...)
):
    """
    Verifikasi wajah: Membandingkan wajah input dengan wajah tersimpan milik user_id.
    """
    try:
        # 1. Ambil embedding tersimpan
        stored_embedding = face_db.get_user_embedding(user_id)
        if stored_embedding is None:
            return JSONResponse(
                status_code=404,
                content={"status": "error", "message": "User not enrolled"}
            )

        # 2. Proses gambar input
        image_bytes = await image.read()
        current_embedding = inference.get_embedding(image_bytes)

        # 3. Hitung Jarak (Euclidean Distance / L2 Norm)
        # Karena embedding sudah dinormalisasi di inference.py, 
        # Euclidean Distance berkorelasi langsung dengan Cosine Similarity.
        # Rumus: dist = ||u - v||
        
        vec_a = np.array(stored_embedding)
        vec_b = np.array(current_embedding)
        
        distance = np.linalg.norm(vec_a - vec_b)
        
        # Threshold: 
        # Untuk MobileFaceNet yang ternormalisasi:
        # Distance < 1.0 biasanya berarti "Match" (Cosine Similarity > 0.5)
        # Anda bisa memperketat threshold (misal 0.8) atau melonggarkan (misal 1.1)
        THRESHOLD = 1.5 
        match = bool(distance < THRESHOLD)

        return {
            "status": "ok",
            "user_id": user_id,
            "match": match,
            "distance": float(distance),
            "threshold": THRESHOLD
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/users")
def list_users():
    """
    Endpoint debug untuk melihat siapa saja yang sudah terdaftar.
    """
    users = face_db.get_all_users()
    return {"status": "ok", "count": len(users), "users": users}

# Konfigurasi agar file ini bisa dijalankan langsung
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)