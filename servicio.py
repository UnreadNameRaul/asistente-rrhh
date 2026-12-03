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
    "vacaciones": "Para pedir días de vacaciones, elige las fechas, verifica que tengas saldo y registra tu solicitud en el portal interno de Recursos Humanos. Confirma con tu supervisor cómo se aprueba antes de asumir que las fechas ya están autorizadas.",
    "vacaciones_disponibles": "Consulta tu saldo personal en el portal interno de Recursos Humanos. Ahí puedes verificar cuántos días te quedan antes de solicitar fechas. El asistente no tiene acceso a tu saldo.",
    "vacaciones_aclaracion": "¿Quieres pedir días de vacaciones o saber cuántos te quedan? También puedo orientarte si necesitas un permiso personal.",
    "permisos": "Indica la fecha y cuánto tiempo necesitas ausentarte. Consulta con tu supervisor cómo registrar el permiso y quién debe autorizarlo.",
    "incapacidad": "Si ya tienes un comprobante de incapacidad, avisa a tu supervisor y consulta el canal oficial de RH para enviarlo. Usa ese canal para compartir datos médicos.",
    "horario": "Revisa tu jornada en el portal interno. Si quieres cambiar de turno o confirmar tu hora de entrada, consulta con tu supervisor.",
    "nomina": "Consulta el calendario de pagos y tus recibos en el portal interno. Si falta un depósito o el importe es distinto, revisa el recibo del periodo antes de reportarlo.",
    "prestaciones": "Consulta en el portal interno qué prestaciones aplican a tu puesto. Si buscas una en particular, dime cuál te interesa.",
    "capacitacion": "Consulta el catálogo de capacitación en el portal interno. Si ya elegiste un curso, revisa sus fechas, requisitos y cómo inscribirte.",
    "contacto": "Usa el directorio interno para comunicarte con Recursos Humanos.",
    "despedida": "Gracias por utilizar el asistente de Recursos Humanos.",
}

TOPICS = {
    "permisos": r"\b(?:permisos?|ausentarme|salir temprano|salir antes|faltar(?: al trabajo)?|asuntos? personales?)\b",
    "incapacidad": r"\b(?:incapacidad(?:es)?|justificante medico|comprobante medico|reposo medico|licencia medica|me enferme|estoy enferm[oa])\b",
    "horario": r"\b(?:horarios?|turnos?|entrada y salida|hora de (?:entrada|salida)|a que hora (?:entro|salgo))\b",
    "nomina": r"\b(?:nomina|quincena|deposit(?:an|aron|o)|recibos? de (?:pago|nomina)|talon(?:es)? de pago|sueldo|salario|pagan|pago|pagos)\b",
    "prestaciones": r"\b(?:prestacion(?:es)?|beneficios?|aguinaldo|prima vacacional|vales(?: de despensa)?)\b",
    "capacitacion": r"\b(?:capacitacion(?:es)?|cursos?|taller(?:es)?|entrenamiento)\b",
    "contacto": r"\b(?:correo|telefono|contacto|contactar|comunicarme|hablar)\b.*\b(?:recursos humanos|rh)\b|\b(?:recursos humanos|rh)\b.*\b(?:correo|telefono|contacto)\b",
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
    vacation = re.search(r"\bvacacion(?:es)?\b", normalized)
    days = re.search(r"\bdias?\b", normalized)
    other_leave = re.search(r"\b(?:permisos?|incapacidad(?:es)?|enferm\w*|licencia(?:s)?|falt\w*)\b", normalized)
    topics = [label for label, pattern in TOPICS.items() if re.search(pattern, normalized)]
    if vacation or (days and not other_leave and not topics):
        balance = re.search(r"\b(?:saldo|me (?:quedan|restan|tocan|corresponden)|dias? disponibles)\b", normalized)
        request_days = re.search(
            r"\b(?:pido|pedir|saco|sacar|solicito|solicitar|tramito|tramitar|agendo|agendar|"
            r"programo|programar|aparto|apartar|tomo|tomar|tomarme|agarro|agarrar|"
            r"meto|meter|registro|registrar|reservar)\b", normalized,
        )
        if balance or request_days or vacation or re.fullmatch(r"(?:oye )?dias?", normalized):
            label = "vacaciones_aclaracion"
            if bool(balance) != bool(request_days):
                label = "vacaciones_disponibles" if balance else "vacaciones"
            topics.insert(0, label)
    # Preguntar por el pago de una prestación o el envío de un comprobante
    # tiene un tema principal aunque se mencione nómina o a RH.
    if "prestaciones" in topics and re.search(r"\b(?:aguinaldo|prima vacacional|vales)\b", normalized):
        topics = [label for label in topics if label != "nomina"]
    if "contacto" in topics and len(topics) > 1:
        topics.remove("contacto")
    if set(topics) == {"permisos", "incapacidad"} and re.search(r"\b(?:enferm\w*|medic\w*)\b", normalized):
        return "incapacidad", None
    if len(topics) > 1:
        return "varios_temas", None
    if topics:
        return topics[0], None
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
    reply = ANSWERS.get(label, "No pude identificar la consulta. ¿Se trata de vacaciones, permisos, nómina, horario, prestaciones, incapacidad o capacitación?") if text else ""
    if label == "varios_temas":
        reply = "Veo más de un trámite en tu pregunta. ¿Cuál quieres revisar primero? Puedes escribirme una consulta a la vez."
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
        route = "consulta" if label and label not in {"vacaciones_aclaracion", "varios_temas"} else "aclaracion"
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
