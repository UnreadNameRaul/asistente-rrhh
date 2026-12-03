# Asistente de Recursos Humanos

Prototipo académico de atención a empleados. El clasificador textual usa TF-IDF y Naive Bayes con los ejemplos del cuaderno original. El clasificador visual usa transferencia de aprendizaje con ResNet50. El agente reactivo combina ambas predicciones, identifica discrepancias y deriva resultados inciertos a revisión humana.

## Ejecución local

```powershell
python -m pip install -r requirements-modelo.txt
python entrenar.py --imagenes 'C:\ruta\a\imagenes_rrhh'
python -m flask --app servicio run
```

En otra terminal del mismo entorno:

```powershell
python -m streamlit run app.py
```

La carpeta de imágenes debe incluir los subdirectorios `capacitacion`, `incapacidad` y `vacaciones`. Para las demostraciones, usa formatos autorizados y sin datos personales. El entrenamiento escribe el modelo, las clases y los informes en `artefactos`. Para evaluar solo texto, ejecuta `python entrenar.py`.

En local, Streamlit se comunica con Flask mediante `127.0.0.1`. Ambos procesos y los modelos se ejecutan en la misma computadora. El entrenamiento inicial necesita los pesos de ImageNet para ResNet50. La inferencia utiliza el modelo guardado en `artefactos`.

El entrenamiento usa las imágenes que ya están en las carpetas originales. Primero reserva una prueba estratificada. Para incorporar nuevas fotos, agrega archivos a los tres subdirectorios originales y vuelve a entrenar.

```powershell
python verificar.py --imagen 'C:\ruta\a\imagenes_rrhh\vacaciones\2.jpg'
```

La verificación guarda los resultados en `artefactos/pruebas.json`. Para regenerar el informe, instala ReportLab y ejecuta `python informe.py`.

## Flujo

```mermaid
flowchart LR
    U[Colaborador] --> S[Streamlit]
    S --> F[API REST Flask]
    F --> T[TF-IDF y Naive Bayes]
    F --> V[ResNet50]
    T --> A[Agente reactivo]
    V --> A
    A --> F
    F --> S
```

- `GET /salud` informa si el servicio encuentra los artefactos visuales.
- `POST /inferir` recibe JSON con `consulta` o formulario multipart con `consulta` e `imagen`. Devuelve la respuesta, la intención, la categoría visual y la ruta elegida por el agente.
- Los registros operativos contienen la ruta y la latencia. Los documentos y consultas se procesan en memoria.

## Despliegue

Publica el código de la interfaz y del servicio en el repositorio de la entrega. Configura Streamlit Community Cloud con `app.py` y define el secreto `API_URL` con la dirección HTTPS del backend Flask. Ejecuta el backend con un servidor WSGI, el modelo entrenado y un túnel de Cloudflare. Mantén activo el host del backend mientras la demostración esté disponible. Comprueba `/salud`, la URL de Streamlit y las consultas de texto, imagen y texto con imagen desde una sesión externa.

Las puntuaciones de los modelos orientan la revisión. Antes de cualquier uso real hacen falta autenticación, controles de acceso, validación con un conjunto independiente y criterios aprobados por Recursos Humanos.
