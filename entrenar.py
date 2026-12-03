import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from servicio import ART, fit_text, read_picture, text_data, text_split


def report(actual, predictions, labels):
    return {
        "clases": labels,
        "metricas": classification_report(actual, predictions, labels=labels, zero_division=0, output_dict=True),
        "matriz": confusion_matrix(actual, predictions, labels=labels).tolist(),
    }


def write_json(name, value):
    ART.mkdir(exist_ok=True)
    (ART / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate_text():
    rows = text_data()
    train, test = text_split(rows)
    predicted = fit_text(train).predict([r["texto"] for r in test])
    result = report([r["intencion"] for r in test], predicted, sorted({r["intencion"] for r in rows}))
    result.update(entrenamiento=len(train), prueba=len(test), total_por_clase=Counter(r["intencion"] for r in rows))
    write_json("metricas_texto.json", result)


def train_vision(directory):
    import numpy as np
    import tensorflow as tf

    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.keras.utils.set_random_seed(42)
    labels = ["capacitacion", "incapacidad", "vacaciones"]
    pictures, targets, seen = [], [], {}
    for index, label in enumerate(labels):
        for path in sorted((directory / label).iterdir()):
            if path.suffix.lower() not in {".jpeg", ".jpg", ".png", ".webp"}:
                continue
            picture = np.asarray(read_picture(path.read_bytes()), dtype=np.uint8)
            digest = hashlib.sha256(picture.tobytes()).hexdigest()
            if digest in seen:
                if seen[digest] != index:
                    raise ValueError("Hay imágenes idénticas con etiquetas incompatibles.")
                continue
            seen[digest] = index
            pictures.append(picture)
            targets.append(index)
    counts = Counter(targets)
    if any(counts[index] < 5 for index in range(len(labels))):
        raise ValueError("Se requieren al menos cinco imágenes distintas por categoría para dividir los datos.")
    x_train, x_test, y_train, y_test = train_test_split(
        np.stack(pictures), np.asarray(targets), test_size=0.25, random_state=42, stratify=targets,
    )
    base = tf.keras.applications.ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    # ResNet50 espera canales BGR y la media de ImageNet por canal.
    b, g, r = (inputs[..., index:index + 1] for index in (2, 1, 0))
    centered = tf.keras.layers.Concatenate()([b - 103.939, g - 116.779, r - 123.68])
    pooling = tf.keras.layers.GlobalAveragePooling2D()
    extractor = tf.keras.Model(inputs, pooling(base(centered, training=False)))
    features = extractor.predict(x_train, batch_size=8, verbose=0)

    head = tf.keras.Sequential([
        tf.keras.Input(shape=(features.shape[1],)),
        tf.keras.layers.Dense(len(labels), activation="softmax"),
    ])
    head.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    head.fit(features, y_train, batch_size=8, epochs=20, verbose=0)
    model = tf.keras.Model(inputs, head(extractor(inputs, training=False)))
    probabilities = model.predict(x_test, batch_size=8, verbose=0)
    predicted = probabilities.argmax(axis=1)
    result = report([labels[i] for i in y_test], [labels[i] for i in predicted], labels)
    result.update(entrenamiento=len(y_train), prueba=len(y_test),
                  total_por_clase={label: counts[i] for i, label in enumerate(labels)})
    ART.mkdir(exist_ok=True)
    model.save(ART / "modelo_visual.keras")
    write_json("clases.json", labels)
    write_json("metricas_visual.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evalúa texto y entrena el clasificador visual.")
    parser.add_argument("--imagenes", type=Path)
    args = parser.parse_args()
    evaluate_text()
    if args.imagenes:
        train_vision(args.imagenes)
