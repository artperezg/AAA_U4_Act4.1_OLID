# Detector de lenguaje ofensivo en tweets (OLID)

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/artperezg/AAA_U4_Act4.1_OLID/blob/main/notebooks/AAA_U4_Act4.1_entrenamiento.ipynb)

Proyecto de la **Actividad 4.1**: diseño, entrenamiento y despliegue de un modelo inteligente.
Aprendizaje Automático Avanzado · Maestría en Inteligencia Artificial · TecNM Virtual.

**Autores:** Arturo Pérez y María D. Camacho

El proyecto construye un pipeline completo de aprendizaje automático: carga y auditoría de datos → limpieza → TF-IDF → comparación de modelos con validación cruzada → selección de umbral → evaluación → persistencia. Al final, el modelo se despliega en una interfaz web con **Gradio**, accesible mediante un enlace público y consumible como API.

> Prototipo académico. La puntuación del modelo no es una certeza y no debe usarse para tomar decisiones automáticas sobre personas. El dataset contiene lenguaje ofensivo real.

## Dataset

**OLID**, *Offensive Language Identification Dataset* (Zampieri et al., 2019a), subtarea A de OffensEval 2019: 13 240 tweets en inglés, con **1 = ofensivo** (4400) y **0 = no ofensivo** (8840). Las menciones vienen anonimizadas como `@USER` y las ligas como `URL`. Se usa la versión del curso, `OLID_Clasificacion_Ofensiva_Alumnos.csv`, guardada como `data/dataset.csv`.

## Estructura

```
proyecto_unidad4/
├── data/
│   ├── dataset.csv               # dataset original del curso
│   └── dataset_limpio.csv        # generado por el notebook
├── notebooks/
│   └── AAA_U4_Act4.1_entrenamiento.ipynb   # pipeline completo, comentado por secciones
├── models/
│   └── modelo_final.joblib       # pipeline + umbral + metadatos
├── resultados/
│   ├── metricas.csv              # métricas en el conjunto de prueba
│   ├── matriz_confusion.png
│   └── ...                       # búsqueda de hiperparámetros, umbral, rendimiento, CPU vs GPU, prueba de la API
├── app.py                        # lógica de inferencia + interfaz Gradio
├── requirements.txt              # dependencias con versiones exactas (las genera el notebook)
└── README.md
```

## Cómo ejecutar

### Opción A: Google Colab (recomendada)
1. Abrir el cuaderno con el botón **Open in Colab** de arriba ([enlace directo](https://colab.research.google.com/github/artperezg/AAA_U4_Act4.1_OLID/blob/main/notebooks/AAA_U4_Act4.1_entrenamiento.ipynb)).
2. Verificar que el entorno tenga GPU: *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4*. Solo la usa la sección 12.
3. *Entorno de ejecución → Ejecutar todas*. Si Colab advierte que el cuaderno no fue creado por Google, elegir *Ejecutar de todos modos*. La primera celda descarga el proyecto desde este repositorio: no hay que subir archivos.
4. La sección 13 despliega la interfaz y muestra un **enlace público** (`https://….gradio.live`) para abrir la aplicación en el navegador; la misma sección prueba la API a través de ese enlace.
5. Al final, el proyecto con el modelo y los resultados de esa ejecución queda empaquetado en `/content/proyecto_unidad4_resultados.zip`.

**Para ver solo la aplicación, sin reentrenar:** ejecutar las celdas de la sección 1 y después las de la sección 13. El modelo entrenado ya viene en `models/`, así que la interfaz queda lista en un par de minutos.

### Opción B: local
```bash
python -m venv .venv && source .venv/bin/activate     # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/AAA_U4_Act4.1_entrenamiento.ipynb   # opcional: reentrenar
python app.py                                         # interfaz en http://127.0.0.1:7860
```

## Despliegue

- **Enlace público (Colab):** `share=True` de Gradio crea una liga `https://….gradio.live` que redirige al servidor que corre en la sesión de Colab. Funciona mientras la sesión siga activa y caduca después de un tiempo, así que sirve como despliegue de demostración.
- **Local:** `python app.py` levanta la misma interfaz en `http://127.0.0.1:7860`.
- **Hugging Face Spaces:** desde 2026 exige un plan de pago para crear Spaces de Gradio o Docker (solo los Spaces estáticos son gratuitos), por lo que no se usó. Un despliegue permanente requeriría ese plan u otro servicio de cómputo en la nube.

## Cómo probar la interfaz y la API

- **Interfaz web:** se escribe un texto en inglés y se pulsa *Clasificar*. La aplicación muestra la decisión, la puntuación de la clase ofensiva, el umbral, cuántas palabras reconoció el modelo y la respuesta en JSON.
- **Textos sin vocabulario conocido** (por ejemplo, en español): la app responde «no evaluable» en lugar de inventar una etiqueta.
- **Casos dudosos:** si la puntuación cae en la zona de duda alrededor del umbral, la app responde «Dudoso: requiere revisión humana» e indica hacia qué clase se inclina el modelo (en el JSON: `decision`, `etiqueta` y `requiere_revision`).
- **API:** Gradio expone una API automáticamente (liga «Use via API», o «Usar vía API» si el navegador está en español, al pie de la app). Desde Python:

```python
from gradio_client import Client
cliente = Client("https://xxxxxxxx.gradio.live")   # enlace público, o "http://127.0.0.1:7860" en local
puntuacion, decision, respuesta = cliente.predict("You are a stupid idiot.", api_name="/clasificar")
print(respuesta)   # {'estado': 'ok', 'decision': 'Ofensivo', 'etiqueta': 'Ofensivo', 'requiere_revision': False, ...}
```

## Resultados principales

Valores de la ejecución que acompaña a esta carpeta; el notebook los regenera en `resultados/`.

| Modelo (validación cruzada estratificada, 5 particiones) | Mejores hiperparámetros | F1-macro |
|---|---|---|
| Línea base (siempre «No ofensivo») | — | 0.400 |
| TF-IDF palabras + Naive Bayes complementario | alpha=1.0, unigramas | 0.683 |
| TF-IDF palabras + Regresión logística | C=2, pesos balanceados, n-gramas 1–2 | 0.709 |
| **TF-IDF palabras + caracteres + Regresión logística** | **C=1, pesos balanceados** | **0.731 ± 0.011** |

**Modelo final en el conjunto de prueba** (2640 tweets, umbral 0.51 elegido sin usar la prueba): F1-macro **0.725** · exactitud 0.761 · precisión (ofensivo) 0.652 · recall (ofensivo) 0.600 · ROC-AUC 0.802.

**Zona de duda** (0.46 a 0.56, elegida con predicciones fuera de muestra del entrenamiento): en la prueba cae ahí el 13.1% de los tweets; dentro de la zona la exactitud es 0.571, frente a 0.789 fuera de ella. La app marca esos casos como «Dudoso» y recomienda revisión humana.

**Rendimiento** (medido en la sesión de Colab, en CPU): modelo de 1.3 MB, carga en 0.22 s, latencia mediana de 2.6 ms por solicitud y unos 2 700 textos por segundo en lotes de 1000. A través del enlace público, una llamada completa a la API tardó 723 ms (mediana de 10 llamadas).

**CPU vs GPU** (256 tweets de la prueba): el modelo final tarda 0.28 ms por texto en CPU; DistilBERT, usado solo para inferencia y sin ajuste fino, tarda 53.3 ms en CPU y 1.6 ms en GPU Tesla T4. El modelo final no necesita GPU para responder en tiempo real.

Detalles en `resultados/rendimiento.csv`, `resultados/cpu_vs_gpu.csv` y `resultados/prueba_api.csv`.

## Limitaciones y uso responsable

- Solo funciona con **inglés** y con el estilo de Twitter de 2019.
- Se apoya en palabras y fragmentos de palabras: no entiende ironía ni contexto. Una frase inocente puede quedar cerca del umbral porque comparte fragmentos con insultos; por eso existe la zona de duda.
- Hereda los sesgos del dataset, por ejemplo asociar temas políticos con ofensa. Debe usarse como apoyo a la revisión humana.
- El enlace público es accesible para cualquiera que lo tenga: no debe escribirse información personal en la demostración.

## Referencias

- Abid, A., Abdalla, A., Abid, A., Khan, D., Alfozan, A., y Zou, J. (2019). *Gradio: Hassle-free sharing and testing of ML models in the wild* (arXiv:1906.02569). https://doi.org/10.48550/arXiv.1906.02569
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Zampieri, M., Malmasi, S., Nakov, P., Rosenthal, S., Farra, N., y Kumar, R. (2019a). Predicting the type and target of offensive posts in social media. *Proceedings of NAACL-HLT 2019*, 1415–1420. https://doi.org/10.18653/v1/N19-1144
- Zampieri, M., Malmasi, S., Nakov, P., Rosenthal, S., Farra, N., y Kumar, R. (2019b). SemEval-2019 Task 6: Identifying and categorizing offensive language in social media (OffensEval). *Proceedings of SemEval-2019*, 75–86. https://doi.org/10.18653/v1/S19-2010
