from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / os.getenv("MODEL_PATH", "models/plant_disease_model.keras")
CLASS_NAMES_PATH = BASE_DIR / os.getenv("CLASS_NAMES_PATH", "models/class_names.json")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "development-only-change-me")
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_CONTENT_LENGTH_MB", "8")) * 1024 * 1024

_model = None
_class_names: list[str] = []
_model_error = "Model has not been trained yet. Follow the training instructions in README.md."


DISEASE_INFO = {
    "healthy": {
        "crop": "Plant",
        "title": "Healthy leaf",
        "title_te": "ఆరోగ్యకరమైన ఆకు",
        "description": "No supported disease pattern was detected in this image.",
        "description_te": "ఈ చిత్రంలో గుర్తించిన వ్యాధి లక్షణాలు కనిపించలేదు.",
        "advice": ["Continue regular monitoring.", "Use balanced irrigation and nutrition.", "Keep the field clean."],
        "advice_te": ["మొక్కను క్రమం తప్పకుండా పరిశీలించండి.", "సరైన నీరు మరియు పోషకాలు అందించండి.", "పొలాన్ని శుభ్రంగా ఉంచండి."],
    },
    "early_blight": {
        "crop": "Tomato / Potato",
        "title": "Early blight",
        "title_te": "ఎర్లీ బ్లైట్ (ఆకు మచ్చ తెగులు)",
        "description": "Often appears as brown spots with concentric, target-like rings, commonly on older leaves.",
        "description_te": "పాత ఆకులపై వలయాల్లాంటి గోధుమ రంగు మచ్చలు కనిపించవచ్చు.",
        "advice": ["Remove badly affected plant debris.", "Avoid overhead watering; keep foliage dry.", "Use crop rotation and seek locally approved treatment advice."],
        "advice_te": ["తీవ్రంగా ప్రభావితమైన ఆకులు, మొక్కల అవశేషాలను తొలగించండి.", "ఆకులపై నేరుగా నీరు పడకుండా చూడండి.", "పంట మార్పిడి చేయండి; స్థానిక వ్యవసాయ అధికారిని సంప్రదించండి."],
    },
    "late_blight": {
        "crop": "Tomato / Potato",
        "title": "Late blight",
        "title_te": "లేట్ బ్లైట్",
        "description": "Can cause rapidly expanding, water-soaked or dark lesions; cool, humid conditions favor spread.",
        "description_te": "నీటితో తడిసినట్లుగా లేదా ముదురు మచ్చలు వేగంగా విస్తరించవచ్చు.",
        "advice": ["Isolate and remove affected plant material safely.", "Avoid prolonged leaf wetness.", "Seek prompt local agricultural advice because the disease can spread quickly."],
        "advice_te": ["ప్రభావిత భాగాలను జాగ్రత్తగా తొలగించండి.", "ఆకులు ఎక్కువసేపు తడిగా ఉండకుండా చూడండి.", "వ్యాధి వేగంగా వ్యాపించవచ్చు కాబట్టి వెంటనే వ్యవసాయ నిపుణుడిని సంప్రదించండి."],
    },
    "bacterial_spot": {
        "crop": "Bell pepper",
        "title": "Bacterial spot",
        "title_te": "బ్యాక్టీరియల్ స్పాట్ (బాక్టీరియా మచ్చ తెగులు)",
        "description": "May show small dark, sometimes water-soaked spots on leaves and fruit.",
        "description_te": "ఆకులు లేదా పండ్లపై చిన్న ముదురు మచ్చలు కనిపించవచ్చు.",
        "advice": ["Avoid handling plants while wet.", "Remove infected debris and disinfect tools.", "Use clean seed/transplants and ask an agricultural expert about local control options."],
        "advice_te": ["మొక్కలు తడిగా ఉన్నప్పుడు తాకడం తగ్గించండి.", "వ్యాధి సోకిన అవశేషాలను తొలగించి పనిముట్లను శుభ్రం చేయండి.", "శుభ్రమైన విత్తనాలు/మొక్కలు వాడండి; స్థానిక నిపుణుడి సలహా తీసుకోండి."],
    },
}


def load_model_once() -> None:
    global _model, _class_names, _model_error
    if _model is not None:
        return
    if not MODEL_PATH.is_file() or not CLASS_NAMES_PATH.is_file():
        return
    try:
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
        _class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        _model_error = ""
    except Exception as exc:  # Keep the web page available when model files are invalid.
        _model_error = f"Could not load model: {exc}"


def describe_class(class_name: str) -> dict:
    normalized = class_name.lower()
    if "healthy" in normalized:
        return DISEASE_INFO["healthy"]
    if "early_blight" in normalized or "early blight" in normalized:
        return DISEASE_INFO["early_blight"]
    if "late_blight" in normalized or "late blight" in normalized:
        return DISEASE_INFO["late_blight"]
    if "bacterial_spot" in normalized or "bacterial spot" in normalized:
        return DISEASE_INFO["bacterial_spot"]
    return {
        "crop": class_name.split("___")[0].replace("_", " "),
        "title": class_name.replace("___", " — ").replace("_", " "),
        "title_te": class_name.replace("___", " — ").replace("_", " "),
        "description": "The model predicted this class, but detailed guidance is not available.",
        "description_te": "ఈ తరగతికి సంబంధించిన వివరాలు ప్రస్తుతం అందుబాటులో లేవు.",
        "advice": ["Confirm the result with an agricultural expert."],
        "advice_te": ["ఫలితాన్ని వ్యవసాయ నిపుణుడితో నిర్ధారించండి."],
    }


def save_history(crop: str, label: str, confidence: float, healthy: bool) -> bool:
    required = ["MYSQL_HOST", "MYSQL_USER", "MYSQL_PASSWORD", "MYSQL_DATABASE"]
    if not all(os.getenv(key) for key in required):
        return False
    try:
        import mysql.connector
        connection = mysql.connector.connect(
            host=os.getenv("MYSQL_HOST"),
            port=int(os.getenv("MYSQL_PORT", "3306")),
            user=os.getenv("MYSQL_USER"),
            password=os.getenv("MYSQL_PASSWORD"),
            database=os.getenv("MYSQL_DATABASE"),
            connection_timeout=3,
        )
        try:
            cursor = connection.cursor()
            cursor.execute(
                "INSERT INTO prediction_history (crop, predicted_class, confidence, is_healthy) VALUES (%s, %s, %s, %s)",
                (crop, label, confidence, healthy),
            )
            connection.commit()
            cursor.close()
        finally:
            connection.close()
        return True
    except Exception:
        app.logger.exception("Could not save prediction history")
        return False


@app.get("/")
def home():
    load_model_once()
    return render_template("index.html", model_ready=bool(_model), model_error=_model_error)


@app.get("/api/health")
def health():
    load_model_once()
    return jsonify({"status": "ok", "model_ready": bool(_model), "supported_classes": len(_class_names)})


@app.post("/api/predict")
def predict():
    load_model_once()
    if _model is None:
        return jsonify({"error": _model_error or "Model is not ready. Train it first."}), 503
    if "leaf_image" not in request.files:
        return jsonify({"error": "Please choose a leaf image."}), 400
    file = request.files["leaf_image"]
    if not file.filename:
        return jsonify({"error": "Please choose a file."}), 400
    filename = secure_filename(file.filename)
    if "." not in filename or filename.rsplit(".", 1)[1].lower() not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Use a JPG, JPEG, PNG, or WEBP image."}), 400

    raw = np.frombuffer(file.read(), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "The uploaded file is not a readable image."}), 400
    if image.shape[0] < 40 or image.shape[1] < 40:
        return jsonify({"error": "Image is too small. Upload a clearer leaf photo."}), 400

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    batch = np.expand_dims(image.astype("float32"), axis=0)
    scores = _model.predict(batch, verbose=0)[0]
    best_index = int(np.argmax(scores))
    confidence = float(scores[best_index])
    class_name = _class_names[best_index]
    details = describe_class(class_name)
    uncertain = confidence < CONFIDENCE_THRESHOLD
    crop = class_name.split("___")[0].replace("_", " ")
    saved = save_history(crop, class_name, confidence, "healthy" in class_name.lower())

    return jsonify({
        "class_name": class_name,
        "crop": crop,
        "title": details["title"],
        "title_te": details["title_te"],
        "description": details["description"],
        "description_te": details["description_te"],
        "advice": details["advice"],
        "advice_te": details["advice_te"],
        "confidence": round(confidence * 100, 2),
        "uncertain": uncertain,
        "history_saved": saved,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    })


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image is too large. Maximum upload size is 8 MB."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=os.getenv("FLASK_DEBUG", "false").lower() == "true")
