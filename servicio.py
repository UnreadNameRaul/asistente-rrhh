import json
import logging
import re
import unicodedata
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import perf_counter

from flask import Flask, jsonify, request
from nltk.stem import SnowballStemmer
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artefactos"
Image.MAX_IMAGE_PIXELS = 12_000_000
STEM = SnowballStemmer("spanish")
STOP = set("a al de del el la los las un una unos unas por para como que en se con me mi te tu su es son y o".split())
ANSWERS = {
    "saludo": "Hola, soy el asistente de Recursos Humanos. ¿En qué puedo ayudarte?",
    "vacaciones": "Consulta el procedimiento y registra tu solicitud en el portal interno.",
    "vacaciones_disponibles": "Consulta tu saldo personal en el portal interno de Recursos Humanos.",
    "permisos": "Confirma con tu supervisor el procedimiento para solicitar un permiso.",
    "incapacidad": "Consulta el canal oficial de RH para enviar un comprobante de incapacidad.",
    "horario": "Confirma tu jornada asignada en el portal interno o con tu supervisor.",
    "nomina": "Consulta el calendario de pagos y tus recibos en el portal interno.",
    "prestaciones": "Consulta las prestaciones aplicables a tu puesto en el portal interno.",
    "capacitacion": "Consulta el catálogo de capacitación de Recursos Humanos.",
    "contacto": "Usa el directorio interno para comunicarte con Recursos Humanos.",
    "despedida": "Gracias por utilizar el asistente de Recursos Humanos.",
}


def normalize(text):
    return re.sub(r"[^a-zñ]+", " ", "".join(
        c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c)
    )).strip()


def preprocess(text):
    return " ".join(STEM.stem(word) for word in normalize(text).split() if word not in STOP)


def text_data():
    return json.loads((ROOT / "intenciones.json").read_text(encoding="utf-8-sig"))


def fit_text(rows):
    model = make_pipeline(
        TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"),
        MultinomialNB(alpha=0.35),
    )
    model.fit([r["texto"] for r in rows], [r["intencion"] for r in rows])
    return model


def text_split(rows):
    return train_test_split(rows, test_size=0.30, random_state=42,
                            stratify=[r["intencion"] for r in rows])


@lru_cache(maxsize=1)
def text_model():
    return fit_text(text_data())


def intent(text):
    normalized = normalize(text)
    if re.search(r"\b(saldo|cuantos|cuantas|quedan|restan)\b", normalized) and "vacacion" in normalized:
        return "vacaciones_disponibles", None
    if re.search(r"\bprestacion(?:es)?\b", normalized):
        return "prestaciones", None
    model = text_model()
    vectorizer, classifier = model.steps[0][1], model.steps[1][1]
    vector = vectorizer.transform([text])
    if not vector.nnz:
        return None, None
    proba = classifier.predict_proba(vector)[0]
    index = proba.argmax()
    confidence = float(proba[index])
    return (str(classifier.classes_[index]) if confidence >= 0.25 else None), confidence


@lru_cache(maxsize=1)
def visual_model():
    import tensorflow as tf

    path = ART / "modelo_visual.keras"
    labels = json.loads((ART / "clases.json").read_text(encoding="utf-8"))
    return tf.keras.models.load_model(path, compile=False), labels


def read_picture(data):
    with Image.open(BytesIO(data)) as image:
        if image.format not in {"JPEG", "PNG", "WEBP"} or image.width * image.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError("Usa una imagen JPEG, PNG o WebP de hasta 12 megapíxeles.")
        return ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)


def classify_picture(picture):
    import numpy as np

    model, labels = visual_model()
    probabilities = model(np.asarray(picture, dtype="float32")[None, ...], training=False).numpy()[0]
    index = int(probabilities.argmax())
    confidence = float(probabilities[index])
    return {"categoria": labels[index] if confidence >= 0.60 else None, "confianza": confidence}


def coordinate(text, document):
    label, confidence = intent(text) if text else (None, None)
    reply = ANSWERS.get(label, "No pude identificar la consulta. Reformúlala o contacta a Recursos Humanos.") if text else ""
    category = document["categoria"] if document else None
    if document and category is None:
        guidance = "El resultado visual es incierto. Confirma el tipo de documento con Recursos Humanos."
        route = "revision_manual"
    elif category and label in {"vacaciones", "vacaciones_disponibles", "capacitacion", "incapacidad"} and category != label and not (
        label == "vacaciones_disponibles" and category == "vacaciones"
    ):
        guidance = "La consulta y el documento parecen corresponder a trámites distintos. Confirma el trámite con RH."
        route = "confirmar_discrepancia"
    elif category:
        guidance = f"Tipo sugerido de documento: {category}. Confirma el trámite en el canal oficial de RH."
        route = "consulta_y_documento" if text else "documento"
    else:
        guidance = ""
        route = "consulta" if label else "aclaracion"
    result = {"respuesta": "\n\n".join(filter(None, (reply, guidance))),
              "intencion": label, "confianza_texto": confidence, "documento": document, "ruta": route}
    return result


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
logging.basicConfig(level=logging.INFO)


@app.get("/salud")
def health():
    return jsonify(estado="ok", modelo_visual=all((ART / name).is_file() for name in ("modelo_visual.keras", "clases.json")))


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="La solicitud excede 8 MB."), 413


@app.post("/inferir")
def infer():
    started = perf_counter()
    payload = request.get_json(silent=True) if request.is_json else request.form
    text = payload.get("consulta", "") if hasattr(payload, "get") else None
    upload = request.files.get("imagen")
    if not isinstance(text, str) or len(text) > 1000 or (not text.strip() and not upload):
        return jsonify(error="Escribe una consulta de hasta 1000 caracteres o adjunta una imagen."), 400
    document = None
    if upload:
        try:
            picture = read_picture(upload.read())
        except (ValueError, UnidentifiedImageError, Image.DecompressionBombError, OSError):
            return jsonify(error="La imagen no se pudo leer o supera el tamaño permitido."), 422
        try:
            document = classify_picture(picture)
        except (OSError, ImportError, ValueError) as exc:
            app.logger.warning("modelo_visual_no_disponible tipo=%s", type(exc).__name__)
            return jsonify(error="El clasificador visual no está disponible en este momento."), 503
    result = coordinate(text.strip(), document)
    app.logger.info("inferencia ruta=%s ms=%.1f", result["ruta"], (perf_counter() - started) * 1000)
    return jsonify(result)
