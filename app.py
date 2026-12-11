"""Rice leaf disease detector - backend.

Run:   uvicorn app:app --reload        then open http://127.0.0.1:8000
Needs: rice_leaf_model.keras and class_names.json (saved by the notebook) in this folder.
Try the UI without a model:  RICE_DEMO=1 uvicorn app:app   (returns placeholder results)
"""
import io, json, os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

HERE = Path(__file__).parent
IMG_SIZE = 224                       # must match the notebook
MAX_BYTES = 10 * 1024 * 1024
DEMO = os.getenv("RICE_DEMO") == "1"

app = FastAPI(title="Rice leaf disease detector")

if DEMO:
    CLASSES = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]
    model = None
else:
    import tensorflow as tf
    CLASSES = json.loads((HERE / "class_names.json").read_text())
    # safe_mode=False: the transfer-learning models contain a Lambda preprocessing layer.
    # Load only model files you created yourself, with the same Python version used to save them.
    model = tf.keras.models.load_model(HERE / "rice_leaf_model.keras", safe_mode=False)


def to_array(raw: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file isn't a readable image. Upload a JPG or PNG.")
    return np.asarray(img, dtype=np.float32)[None]   # raw 0-255: the model rescales internally


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "demo": DEMO, "classes": CLASSES}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB. Upload a smaller photo.")
    x = to_array(raw)
    if DEMO:   # placeholder output so the UI can be tried without a trained model
        rng = np.random.default_rng(int(x.mean() * 1000))
        p = rng.dirichlet(np.ones(len(CLASSES)) * 0.8)
    else:
        p = model.predict(x, verbose=0)[0]
    probs = {c: float(v) for c, v in zip(CLASSES, p)}
    top = max(probs, key=probs.get)
    return {"label": top, "confidence": probs[top], "probs": probs, "demo": DEMO}
