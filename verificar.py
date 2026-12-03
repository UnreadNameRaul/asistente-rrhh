import argparse
import io
import json
from pathlib import Path
from time import perf_counter

from servicio import ART, app, coordinate


def verify(image):
    checks = []

    def check(name, expected, call, expected_key=None):
        started = perf_counter()
        response = call()
        value = response.get_json()
        observed = response.status_code if expected_key is None else value.get(expected_key)
        checks.append({"caso": name, "esperado": expected, "observado": observed,
                       "correcto": expected == observed, "ms": round((perf_counter() - started) * 1000, 2)})

    with app.test_client() as client:
        check("salud", 200, lambda: client.get("/salud"))
        check("solicitud vacía", 400, lambda: client.post("/inferir", json={}))
        check("tipo JSON incorrecto", 400, lambda: client.post("/inferir", json={"consulta": 7}))
        check("imagen corrupta", 422, lambda: client.post(
            "/inferir", data={"imagen": (io.BytesIO(b"invalid"), "prueba.png")},
        ))
        queries = {
            "Hola": "saludo",
            "Quiero pedir vacaciones": "vacaciones",
            "¿Cuántos días de vacaciones me quedan?": "vacaciones_disponibles",
            "Necesito un permiso": "permisos",
            "Tengo una incapacidad médica": "incapacidad",
            "¿Cuál es mi horario?": "horario",
            "¿Cuándo depositan la nómina?": "nomina",
            "¿Cuáles son mis prestaciones?": "prestaciones",
            "¿Hay cursos de capacitación?": "capacitacion",
            "¿Cuál es el correo de recursos humanos?": "contacto",
            "Hasta luego": "despedida",
            "xyzxy abcdzz": None,
        }
        for text, expected in queries.items():
            check(text, expected, lambda: client.post("/inferir", json={"consulta": text}), "intencion")
        if image:
            def send_picture(text):
                return client.post("/inferir", data={
                    "consulta": text, "imagen": (io.BytesIO(image.read_bytes()), image.name),
                })
            check("inferencia visual", 200, lambda: send_picture(""))
            check("inferencia multimodal", 200, lambda: send_picture("Quiero pedir vacaciones"))
    for name, expected, value in (
        ("discrepancia entre intención e imagen", "confirmar_discrepancia",
         coordinate("Quiero solicitar vacaciones", {"categoria": "capacitacion", "confianza": 0.94})),
        ("imagen incierta", "revision_manual", coordinate("", {"categoria": None, "confianza": 0.43})),
    ):
        observed = value["ruta"]
        checks.append({"caso": name, "esperado": expected, "observado": observed, "correcto": observed == expected})
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ejecuta las pruebas funcionales de Flask y del agente.")
    parser.add_argument("--imagen", type=Path)
    checks = verify(parser.parse_args().imagen)
    ART.mkdir(exist_ok=True)
    (ART / "pruebas.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
    passed = sum(check["correcto"] for check in checks)
    print(f"{passed}/{len(checks)} casos correctos")
    raise SystemExit(passed != len(checks))
