# Referencias, licencias y uso de IA generativa

Documento complementario del Proyecto 2.

## Modelos preentrenados de clasificación

| Recurso | Fuente | Licencia | Uso |
|---|---|---|---|
| FacebookAI/xlm-roberta-base | https://huggingface.co/FacebookAI/xlm-roberta-base | MIT | Fine-tuning multilingüe; E1/E2/E3 y componente base del ensamble |
| FacebookAI/xlm-roberta-large | https://huggingface.co/FacebookAI/xlm-roberta-large | MIT | Modelo de mayor capacidad; E2/E4 y componente large del ensamble |
| microsoft/mdeberta-v3-base | https://huggingface.co/microsoft/mdeberta-v3-base | MIT | Alternativa multilingüe evaluada durante selección de modelo |

## Modelos usados para traducción en augmentation

El notebook utiliza MarianMT/OPUS-MT de Helsinki-NLP.

| Recurso | Licencia |
|---|---|
| Helsinki-NLP/opus-mt-es-en | Apache-2.0 |
| Helsinki-NLP/opus-mt-en-es | Apache-2.0 |
| Helsinki-NLP/opus-mt-es-fr | Apache-2.0 |
| Helsinki-NLP/opus-mt-fr-es | Apache-2.0 |
| Helsinki-NLP/opus-mt-en-fr | Apache-2.0 |
| Helsinki-NLP/opus-mt-fr-en | Apache-2.0 |
| Helsinki-NLP/opus-mt-ROMANCE-en | Apache-2.0 |
| Helsinki-NLP/opus-mt-tc-big-en-pt | CC-BY-4.0 |

Fuente general: https://huggingface.co/Helsinki-NLP

## Datos externos

No se incorporan datasets externos etiquetados al entrenamiento. Las fuentes adicionales son transformaciones sintéticas de ejemplos permitidos del split de entrenamiento.

## Datos sintéticos / augmentation

### Traducción cruzada
Reseñas monolingües de train se traducen a otro idioma entre ES/EN/PT/FR usando OPUS-MT. La etiqueta original se conserva. La traducción se realiza por oraciones para reducir omisiones de segmentos largos.

### Code-switching
Se segmentan reseñas ES/EN y se traduce una fracción de sus segmentos al otro idioma. Se conserva `source_id` para trazabilidad y para garantizar que ningún derivado de validation entre al entrenamiento.

### Ruido ortográfico
Sobre ejemplos de train se aplican transformaciones como eliminación de tildes, duplicación/omisión/intercambio de letras y ruido ligero inspirado en los textos observados.

## Uso de IA generativa

Se utilizó ChatGPT como apoyo para:

- revisar el enunciado y la rúbrica;
- discutir el diseño experimental y controles anti-fuga;
- revisar código y documentación;
- proponer pruebas de robustez frente al leaderboard público/privado;
- organizar la trazabilidad de experimentos y preparación de sustentación.

Las propuestas se contrastaron con los datos, las ejecuciones del notebook y las reglas de la competencia. Las decisiones finales se tomaron a partir de resultados experimentales del grupo.

No se utilizó ningún LLM generativo para etiquetar directamente `eval.csv`, y `eval.csv` no se utilizó para entrenar ni seleccionar hiperparámetros.

## Nota de reproducibilidad

Antes de entregar, conservar las versiones de librerías y, si es posible, el commit/revisión exacta de los checkpoints descargados. Los pesos finales se entregan por Bloque Neón porque exceden el límite de GitHub.
