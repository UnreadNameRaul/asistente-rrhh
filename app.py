import os

import requests
import streamlit as st

st.set_page_config(page_title="Asistente de Recursos Humanos", page_icon="💬")
st.title("Asistente de Recursos Humanos")
st.caption("Pulsa Enter para enviar. Si adjuntas una foto, usa un documento sin datos personales.")

try:
    api_url = st.secrets.get("API_URL")
except FileNotFoundError:
    api_url = None
api_url = (os.getenv("API_URL") or api_url or "http://127.0.0.1:5000").rstrip("/")

def ask(text, photo):
    if photo and photo.size > 7_500_000:
        return "La imagen debe pesar menos de 7.5 MB.", None

    files = {"imagen": ("documento", photo.getvalue(), photo.type)} if photo else None
    try:
        response = requests.post(f"{api_url}/inferir", data={"consulta": text}, files=files, timeout=(8, 45))
        result = response.json()
    except (requests.RequestException, ValueError):
        return "El servicio no está disponible. Intenta de nuevo en unos momentos.", None
    if not response.ok:
        return result.get("error", "El servicio no pudo completar la consulta."), None
    document = result["documento"]
    return result["respuesta"], document["confianza"] if document else None


def show_message(message):
    with st.chat_message(message["role"]):
        if message["text"]:
            st.text(message["text"])
        if message.get("photo"):
            st.caption(f"📎 {message['photo']}")
        if message.get("confidence") is not None:
            st.caption(f"Puntuación visual: {message['confidence']:.0%}")


if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "text": "Hola, ¿en qué puedo ayudarte? Puedes preguntar por un trámite de RH o adjuntar una foto.",
    }]

for message in st.session_state.messages:
    show_message(message)

prompt = st.chat_input(
    "Escribe un mensaje",
    accept_file=True,
    file_type=["jpg", "jpeg", "png", "webp"],
    max_chars=1000,
)

if prompt and (prompt.text.strip() or prompt.files):
    photo = prompt.files[0] if prompt.files else None
    user_message = {"role": "user", "text": prompt.text.strip(), "photo": photo.name if photo else None}
    st.session_state.messages.append(user_message)
    show_message(user_message)
    with st.spinner("Procesando…"):
        reply, confidence = ask(user_message["text"], photo)
    answer = {"role": "assistant", "text": reply, "confidence": confidence}
    st.session_state.messages.append(answer)
    show_message(answer)
