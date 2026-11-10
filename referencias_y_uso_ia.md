# Referencias, licencias y uso de IA generativa — Proyecto Parte 2

Documento adicional exigido en la entrega (punto 3 de "Entregables en Bloque Neón").
Proyecto: clasificación multilingüe de sentimiento (ISIS-2611 Aprendizaje de Máquina, 2026-20).

## 1. Modelos preentrenados

| Recurso | Uso en el proyecto | Fuente (enlace) | Licencia | Revisión usada |
|---|---|---|---|---|
| XLM-RoBERTa base (`FacebookAI/xlm-roberta-base`), 278M parámetros | Encoder multilingüe ajustado (fine-tuning) para clasificación: E1, E3 y uno de los dos modelos del ensamble final (`modelo_final/base/`) | https://huggingface.co/FacebookAI/xlm-roberta-base | MIT | `e73636d4f7` |
| XLM-RoBERTa large (`FacebookAI/xlm-roberta-large`), 560M parámetros | Encoder multilingüe ajustado: E2, E4 y el segundo modelo del ensamble final (`modelo_final/large/`) | https://huggingface.co/FacebookAI/xlm-roberta-large | MIT | `c23d21b062` |
| mDeBERTa-v3 base (`microsoft/mdeberta-v3-base`), 276M parámetros | Encoder multilingüe alternativo comparado en E2 | https://huggingface.co/microsoft/mdeberta-v3-base | MIT | `a0484667b2` |
| OPUS-MT es→en (`Helsinki-NLP/opus-mt-es-en`) | Traducción para aumentación de datos (traducción cruzada y code-switching) | https://huggingface.co/Helsinki-NLP/opus-mt-es-en | Apache-2.0 | `c96e2c5399` |
| OPUS-MT en→es (`Helsinki-NLP/opus-mt-en-es`) | Traducción para aumentación | https://huggingface.co/Helsinki-NLP/opus-mt-en-es | Apache-2.0 | `5bc4493d46` |
| OPUS-MT es→fr (`Helsinki-NLP/opus-mt-es-fr`) | Traducción para aumentación | https://huggingface.co/Helsinki-NLP/opus-mt-es-fr | Apache-2.0 | `f8be65b3af` |
| OPUS-MT fr→es (`Helsinki-NLP/opus-mt-fr-es`) | Traducción para aumentación | https://huggingface.co/Helsinki-NLP/opus-mt-fr-es | Apache-2.0 | `f4263aff46` |
| OPUS-MT en→fr (`Helsinki-NLP/opus-mt-en-fr`) | Traducción para aumentación | https://huggingface.co/Helsinki-NLP/opus-mt-en-fr | Apache-2.0 | `dd7f6540a7` |
| OPUS-MT fr→en (`Helsinki-NLP/opus-mt-fr-en`) | Traducción para aumentación | https://huggingface.co/Helsinki-NLP/opus-mt-fr-en | Apache-2.0 | `c4aed37b31` |
| OPUS-MT ROMANCE→en (`Helsinki-NLP/opus-mt-ROMANCE-en`) | Traducción pt→en para aumentación | https://huggingface.co/Helsinki-NLP/opus-mt-ROMANCE-en | Apache-2.0 | `e9ca9975e3` |
| OPUS-MT-tc-big en→pt (`Helsinki-NLP/opus-mt-tc-big-en-pt`) | Traducción en→pt (variante brasileña, token `>>pob<<`) | https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-pt | CC-BY-4.0 | `9f2863d807` |

Referencias académicas de los modelos:

- Conneau, A. et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale.* ACL. (XLM-RoBERTa)
- He, P., Gao, J., Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* ICLR. (mDeBERTa-v3)
- Tiedemann, J., Thottingal, S. (2020). *OPUS-MT — Building open translation services for the World.* EAMT. (modelos OPUS-MT / MarianMT)
- Junczys-Dowmunt, M. et al. (2018). *Marian: Fast Neural Machine Translation in C++.* ACL (demo).

## 2. Datos

| Dataset / recurso | Uso | Fuente | Licencia / condiciones |
|---|---|---|---|
| `train.csv`, `eval.csv`, `sample_submission.csv` (Parte 2) | Entrenamiento / validación (train) e inferencia (eval) | Competencia Kaggle del curso (enlace de invitación del enunciado) | Uso académico dentro del curso |
| `train.csv` de la Parte 1 | Solo para marcar qué reseñas del train de la Parte 2 provienen de la Parte 1 (coincidencia exacta de texto). No aporta ejemplos nuevos: esas 12 000 reseñas ya están dentro del train de la Parte 2 con la misma etiqueta | Competencia Kaggle de la Parte 1 del curso | Uso académico dentro del curso |

**No se usaron datasets externos etiquetados.** Todos los ejemplos adicionales son sintéticos y se derivan del propio train (sección 3).

## 3. Datos sintéticos (aumentación)

Toda la aumentación se genera en la sección 3.1 del notebook (`proyecto_parte2.ipynb`), a partir de reseñas de `train.csv` únicamente. Cada ejemplo sintético guarda el `id` de la reseña de origen (`source_id`); cuando un modelo se evalúa en validación, se descartan todos los sintéticos cuyo origen pertenece a validación. **`eval.csv` nunca se usa para generar datos.**

| Técnica | Qué se transforma | Cómo se preserva la etiqueta | Tamaño | Parámetros |
|---|---|---|---|---|
| Traducción cruzada (`translate`) | Cada reseña monolingüe (es/en/pt/fr) se traduce a **un** idioma distinto elegido al azar entre {es, en, pt, fr}; traducción oración por oración con OPUS-MT (pivote por inglés cuando no hay modelo directo, p. ej. es→pt = es→en→pt) | La traducción conserva el contenido y por tanto el sentimiento; la etiqueta se hereda. Se verificó con una prueba de estrés: el modelo de control (sin aumentación) clasifica las traducciones de reseñas de validación con accuracy cercana a la de los originales | 19 755 (≈1 traducción por reseña monolingüe) | semilla 0, decodificación greedy, fp16 |
| Code-switching sintético (`codeswitch`) | 4 000 reseñas polares (80 % en español, 20 % en inglés): se parten en oraciones y cláusulas y se traduce al otro idioma una fracción aleatoria (30–60 %) de los segmentos, conservando mayúsculas y puntuación del original | Igual que arriba; solo se usan reseñas positivas/negativas porque en el train real el code-switching es neutral en apenas el 0.4 % de los casos | 4 000 | semilla 0 |
| Ruido ortográfico (`noise`) | 30 % de las reseñas: quitar tildes (50 % de probabilidad), errores de tipeo en ~4 % de las palabras (letra duplicada, omitida o intercambiada) y, con 15 % de probabilidad, una palabra corta en alfabeto cirílico (ruido observado en el train) | Transformaciones superficiales que no cambian el significado | 6 140 (30 % del train) | semilla 0 |

La comparación con y sin aumentación (mismo modelo, misma configuración, mismo split y varias semillas) está en la sección 7 del notebook final.

## 4. Modelo final entregado

`modelo_final/` contiene el ensamble de dos clasificadores en formato Hugging Face (`config.json`, `model.safetensors` en float16, tokenizador):

| Carpeta | Modelo base | Datos de entrenamiento | Licencia de los pesos de partida |
|---|---|---|---|
| `modelo_final/base/` | XLM-RoBERTa base | Todo `train.csv` (20 466 reseñas) + sus aumentaciones, 4 épocas | MIT |
| `modelo_final/large/` | XLM-RoBERTa large (embeddings congelados) | Todo `train.csv` + sus aumentaciones, 3 épocas | MIT |

La predicción final es el promedio de las probabilidades de los dos modelos (sección 10 del notebook).

## 5. Librerías principales

PyTorch 2.14 (BSD-3), Hugging Face Transformers 5.22 (Apache-2.0), scikit-learn 1.9 (BSD-3), pandas 3.1 (BSD-3), NumPy 2.4 (BSD-3), Matplotlib 3.11 (PSF/BSD), lingua-language-detector 2.1 (Apache-2.0; usado solo para el análisis por idioma), SentencePiece (Apache-2.0). Versiones exactas impresas en la sección 1 del notebook.

## 6. Uso de IA generativa

**Restricción respetada:** ningún modelo generativo se usó para etiquetar `eval.csv` ni ningún otro texto. Todas las predicciones enviadas a Kaggle provienen de los modelos entrenados en este proyecto. Los modelos de traducción OPUS-MT se usaron solo para crear datos sintéticos a partir del train, como permite el enunciado.

| Fecha | Herramienta | Propósito | Aporte de la IA | Verificación / decisión del equipo |
|---|---|---|---|---|
| 2026-11 | ChatGPT | Diseño inicial del protocolo y de la estructura del repositorio | Propuesta de split fijo, registro de experimentos E0–E5 y estructura de archivos | Se contrastó con el enunciado y el material del curso |
| 2026-11 | Claude (Anthropic), mediante Claude Code en VS Code | Implementación y experimentación | Escritura del código del notebook (detector de idioma, aumentación, loops de entrenamiento, evaluación), ejecución de los experimentos en la GPU local, análisis de resultados y borrador de la documentación del notebook y de este documento | El equipo revisó el código y los resultados, verificó las reglas del enunciado (sin uso de eval en entrenamiento, licencias) y tomó las decisiones de qué enviar a Kaggle |

> **Pendiente del equipo antes de entregar:** revisar y ajustar esta tabla para que describa con exactitud cómo usó cada integrante la IA generativa.
