"""
app.py - Interfaz web (Gradio) del detector de lenguaje ofensivo entrenado con OLID.

Proyecto de la Unidad 4 - Aprendizaje Automático Avanzado
Maestría en Inteligencia Artificial - TecNM Virtual
Equipo: Arturo Pérez y María D. Camacho

Este archivo cumple dos funciones:

1. Contiene la lógica de inferencia (normalización, validación de la entrada y
   predicción). El notebook de entrenamiento importa estas mismas funciones, de modo
   que entrenamiento y despliegue usan exactamente el mismo preprocesamiento.
2. Al ejecutarse con ``python app.py`` levanta la interfaz web de Gradio.

Uso educativo: el modelo no debe usarse para tomar decisiones automáticas sobre personas.
"""
from __future__ import annotations

import html
import re
from functools import lru_cache
from pathlib import Path

import joblib

RUTA_MODELO = Path(__file__).resolve().parent / "models" / "modelo_final.joblib"
LONGITUD_MAXIMA = 1000   # caracteres admitidos por solicitud
COBERTURA_MINIMA = 0.5   # fracción de palabras conocidas por debajo de la cual se advierte

_ESPACIOS = re.compile(r"\s+")


def normalizar_texto(texto: str) -> str:
    """Normalización ligera que se aplica igual en entrenamiento y en producción.

    - Decodifica entidades HTML (por ejemplo, ``&amp;`` se convierte en ``&``).
    - Colapsa espacios, tabuladores y saltos de línea repetidos.

    El resto de la normalización (minúsculas, eliminación de acentos, tokenización y
    n-gramas) lo realiza el TfidfVectorizer que forma parte del pipeline guardado.
    """
    return _ESPACIOS.sub(" ", html.unescape(str(texto))).strip()


@lru_cache(maxsize=1)
def cargar_artefacto(ruta: str = str(RUTA_MODELO)) -> dict:
    """Carga una sola vez el artefacto guardado: pipeline, umbral y metadatos."""
    return joblib.load(ruta)


def _vectorizador_palabras(pipeline):
    """Devuelve el TfidfVectorizer de palabras del pipeline (simple o FeatureUnion)."""
    vectorizador = pipeline.named_steps["tfidf"]
    if hasattr(vectorizador, "transformer_list"):  # FeatureUnion: palabras + caracteres
        vectorizador = dict(vectorizador.transformer_list)["palabras"]
    return vectorizador


def cobertura_vocabulario(texto_normalizado: str, pipeline) -> tuple[int, int]:
    """Cuenta cuántas palabras (unigramas) del texto forman parte del vocabulario."""
    vectorizador = _vectorizador_palabras(pipeline)
    analizador = vectorizador.build_analyzer()
    unigramas = [t for t in analizador(texto_normalizado) if " " not in t]
    conocidas = sum(1 for t in unigramas if t in vectorizador.vocabulary_)
    return conocidas, len(unigramas)


def predecir(texto: str, artefacto: dict | None = None) -> dict:
    """Clasifica un texto y devuelve una respuesta estructurada (lista para JSON).

    Estados posibles:
    - ``ok``: el modelo calculó una puntuación (puede incluir una advertencia).
    - ``no_evaluable``: el texto no contiene ninguna palabra conocida por el modelo
      (por ejemplo, está en otro idioma); se evita así que el modelo responda solo
      con su sesgo, que fue el problema de la práctica 2.2.
    - ``error``: entrada vacía o demasiado larga.

    Con estado ``ok``, ``etiqueta`` es la clase hacia la que se inclina el modelo según
    el umbral, y ``decision`` es lo que se muestra al usuario: la misma etiqueta o, si la
    puntuación cae en la zona de duda alrededor del umbral, «Dudoso» con
    ``requiere_revision=True``. En esa zona el modelo acierta poco, así que el caso se
    deja a revisión humana en lugar de etiquetarlo (clasificación con opción de rechazo).
    """
    artefacto = artefacto or cargar_artefacto()
    pipeline, umbral = artefacto["pipeline"], float(artefacto["umbral"])
    zona = artefacto.get("zona_duda")          # {'inferior': .., 'superior': .., 'margen': ..}
    respuesta = {
        "estado": "error", "decision": None, "etiqueta": None, "requiere_revision": False,
        "probabilidad_ofensivo": None, "umbral": umbral,
        "zona_duda": [zona["inferior"], zona["superior"]] if zona else None,
        "palabras_reconocidas": 0, "palabras_totales": 0,
        "cobertura": None, "advertencia": "", "mensaje": "",
    }

    if not isinstance(texto, str) or not texto.strip():
        respuesta["mensaje"] = "Escribe un texto no vacío."
        return respuesta
    if len(texto) > LONGITUD_MAXIMA:
        respuesta["mensaje"] = f"El texto supera el máximo de {LONGITUD_MAXIMA} caracteres."
        return respuesta

    limpio = normalizar_texto(texto)
    conocidas, totales = cobertura_vocabulario(limpio, pipeline)
    cobertura = conocidas / totales if totales else 0.0
    respuesta.update(palabras_reconocidas=conocidas, palabras_totales=totales,
                     cobertura=round(cobertura, 3))

    if conocidas == 0:
        respuesta["estado"] = "no_evaluable"
        respuesta["mensaje"] = ("El modelo no reconoce ninguna palabra del texto. "
                                "Fue entrenado con tweets en inglés.")
        return respuesta

    probabilidad = float(pipeline.predict_proba([limpio])[0, 1])
    etiqueta = "Ofensivo" if probabilidad >= umbral else "No ofensivo"
    en_zona = bool(zona) and zona["inferior"] <= probabilidad < zona["superior"]
    respuesta.update(
        estado="ok",
        decision="Dudoso" if en_zona else etiqueta,
        etiqueta=etiqueta,
        requiere_revision=en_zona,
        probabilidad_ofensivo=round(probabilidad, 4),
    )
    if cobertura < COBERTURA_MINIMA:
        respuesta["advertencia"] = (f"Solo se reconocieron {conocidas} de {totales} palabras; "
                                    "el resultado es poco confiable.")
    return respuesta


def clasificar_para_interfaz(texto: str):
    """Clasifica un texto en inglés. Devuelve la puntuación por clase, la decisión y la respuesta en JSON."""
    r = predecir(texto)
    if r["estado"] != "ok":
        icono = "⚠️" if r["estado"] == "no_evaluable" else "❌"
        return None, f"### {icono} {r['mensaje']}", r

    p = r["probabilidad_ofensivo"]
    if r["requiere_revision"]:
        inferior, superior = r["zona_duda"]
        puntuaciones = "Dudoso: requiere revisión humana"
        detalle = [
            "### 🟡 Decisión: **Dudoso, requiere revisión humana**",
            f"- Se inclina a: **{r['etiqueta']}**, con puntuación de clase ofensiva de **{p:.1%}** "
            f"(umbral de decisión: {r['umbral']:.2f})",
            f"- La puntuación cae en la zona de duda ({inferior:.2f} a {superior:.2f}), donde el modelo "
            "acierta poco; conviene que lo revise una persona.",
        ]
    else:
        puntuaciones = {"Ofensivo": p, "No ofensivo": round(1 - p, 4)}
        icono = "🔴" if r["etiqueta"] == "Ofensivo" else "🟢"
        detalle = [
            f"### {icono} Decisión: **{r['etiqueta']}**",
            f"- Puntuación de clase ofensiva: **{p:.1%}** (umbral de decisión: {r['umbral']:.2f})",
        ]
    detalle.append(f"- Palabras reconocidas: {r['palabras_reconocidas']} de {r['palabras_totales']}")
    if r["advertencia"]:
        detalle.append(f"- ⚠️ {r['advertencia']}")
    return puntuaciones, "\n".join(detalle), r


EJEMPLOS = [
    "Thank you for your help. Have a wonderful day!",
    "I completely disagree with your opinion.",
    "My father doesn't like to live in a big city",
    "You are a stupid idiot.",
    "Shut up, nobody cares about your dumb opinion.",
    "Hola, buenos días a todos",
]


def construir_interfaz():
    """Construye la interfaz web con Gradio (se importa aquí para no exigirlo al notebook)."""
    import gradio as gr

    artefacto = cargar_artefacto()
    metricas = artefacto.get("metricas_test", {})
    f1 = metricas.get("f1_macro")
    zona = artefacto.get("zona_duda")
    resumen_modelo = (
        f"**Modelo:** {artefacto.get('nombre_modelo', 'Pipeline TF-IDF')} · "
        f"**Umbral:** {float(artefacto['umbral']):.2f}"
        + (f" · **Zona de duda:** {zona['inferior']:.2f} a {zona['superior']:.2f}" if zona else "")
        + (f" · **F1-macro en prueba:** {f1:.3f}" if f1 is not None else "")
        + f" · **Entrenado:** {artefacto.get('fecha_entrenamiento', 's/f')}"
    )

    with gr.Blocks(title="Detector de lenguaje ofensivo (OLID)") as demo:
        gr.Markdown(
            "# Detector de lenguaje ofensivo en tweets\n"
            "Clasifica un texto **en inglés** como *Ofensivo* o *No ofensivo*. El modelo se entrenó "
            "con el dataset OLID (OffensEval 2019). Si la puntuación queda muy cerca del umbral, "
            "la app responde *Dudoso* y recomienda revisión humana.\n\n"
            "Es un prototipo académico de la Unidad 4 (Aprendizaje Automático Avanzado, TecNM Virtual). "
            "La puntuación no es una certeza y **no debe usarse para tomar decisiones automáticas sobre personas**."
        )
        with gr.Row():
            with gr.Column(scale=3):
                entrada = gr.Textbox(lines=4, label=f"Texto en inglés (máximo {LONGITUD_MAXIMA} caracteres)",
                                     placeholder="Escribe o pega un comentario...")
                with gr.Row():
                    boton = gr.Button("Clasificar", variant="primary")
                    gr.ClearButton(components=[entrada], value="Limpiar")
                gr.Examples(examples=EJEMPLOS, inputs=entrada, label="Ejemplos")
            with gr.Column(scale=2):
                puntuacion = gr.Label(num_top_classes=2, label="Puntuación del modelo")
                decision = gr.Markdown(label="Decisión")
        with gr.Accordion("Respuesta en formato JSON (como la recibiría otra aplicación)", open=False):
            respuesta_json = gr.JSON(label="Respuesta")
        gr.Markdown(resumen_modelo)

        boton.click(clasificar_para_interfaz, inputs=entrada,
                    outputs=[puntuacion, decision, respuesta_json], api_name="clasificar")
    return demo


if __name__ == "__main__":
    construir_interfaz().launch()
