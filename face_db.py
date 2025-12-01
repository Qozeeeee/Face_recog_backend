import os
import joblib

DB_FOLDER = "data"
DB_FILE = os.path.join(DB_FOLDER, "embeddings.pkl")

def _ensure_data_dir():
    if not os.path.exists(DB_FOLDER):
        os.makedirs(DB_FOLDER)

def load_db() -> dict:
    """
    Memuat database dari file pickle.
    Return dict kosong jika file belum ada.
    """
    if not os.path.exists(DB_FILE):
        return {}
    try:
        return joblib.load(DB_FILE)
    except Exception as e:
        print(f"Error loading DB: {e}")
        return {}

def save_db(db: dict) -> None:
    """
    Menyimpan seluruh dict database ke file pickle.
    """
    _ensure_data_dir()
    joblib.dump(db, DB_FILE)

def save_user_embedding(user_id: str, embedding: list[float]) -> None:
    """
    Simpan atau update embedding untuk user_id tertentu.
    """
    db = load_db()
    db[user_id] = {
        "embedding": embedding
    }
    save_db(db)

def get_user_embedding(user_id: str) -> list[float] | None:
    """
    Ambil embedding user berdasarkan user_id.
    Return None jika user tidak ditemukan.
    """
    db = load_db()
    user_data = db.get(user_id)
    if user_data:
        return user_data["embedding"]
    return None

def get_all_users() -> list[str]:
    """
    Mengambil daftar semua user ID yang terdaftar.
    """
    db = load_db()
    return list(db.keys())