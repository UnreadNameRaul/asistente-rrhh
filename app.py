import os
from io import BytesIO

import requests
import streamlit as st

st.set_page_config(page_title="Asistente de Recursos Humanos", page_icon="💬")
st.title("Asistente de Recursos Humanos")
st.caption("Consulta trámites internos o clasifica un documento de demostración.")

try:
    api_url = st.secrets.get("API_URL")
except FileNotFoundError:
    api_url = None
api_url = (os.getenv("API_URL") or api_url or "http://127.0.0.1:5000").rstrip("/")

with st.form("consulta"):
    text = st.text_area("Consulta", max_chars=1000, placeholder="¿Dónde consulto mi saldo de vacaciones?")
    file = st.file_uploader("Documento de prueba (opcional)", type=["jpg", "jpeg", "png", "webp"])
    st.caption("Para la demostración, usa documentos autorizados y sin datos personales.")
    submitted = st.form_submit_button("Consultar", type="primary")

if submitted:
    if not text.strip() and not file:
        st.warning("Escribe una consulta o adjunta una imagen.")
    elif file and file.size > 7_500_000:
        st.warning("La imagen debe pesar menos de 7.5 MB.")
    else:
        try:
            with st.spinner("Procesando consulta…"):
                files = {"imagen": ("documento", BytesIO(file.getvalue()), file.type)} if file else None
                response = requests.post(f"{api_url}/inferir", data={"consulta": text}, files=files, timeout=(8, 45))
                result = response.json()
            if response.ok:
                st.subheader("Respuesta")
                st.write(result["respuesta"])
                if result["documento"]:
                    st.caption(f"Puntuación visual: {result['documento']['confianza']:.0%}")
            else:
                st.warning(result.get("error", "El servicio no pudo completar la consulta."))
        except (requests.RequestException, ValueError):
            st.error("El servicio no está disponible. Intenta de nuevo en unos momentos.")
