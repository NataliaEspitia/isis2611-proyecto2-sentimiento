# ISIS-2611 — Proyecto 2: sentimiento multilingüe

Proyecto de clasificación de sentimiento (negativo, neutral, positivo) con deep learning y aumentación de datos.

## Estado actual

El notebook principal es `proyecto_parte2.ipynb`. Contiene el flujo completo y reproducible:

- E0: Embedding + BiGRU entrenado desde cero.
- E1: XLM-RoBERTa base con transferencia de aprendizaje.
- E2: comparación de hiperparámetros/modelos (incluye mDeBERTa-v3 base y XLM-R large).
- E3: comparación controlada con/sin aumentación (traducción, code-switching y ruido).
- E4: XLM-R large + aumentación, dirigido por el análisis de errores.
- E5: ensamble 50/50 XLM-R base + XLM-R large sobre el split fijo; mejor validación y mejor public score observado.
- E6: reentrenamiento de ese ensamble con todo el train; experimento posterior que no mejoró el public.
- Análisis por idioma, fenómenos lingüísticos, varias semillas, errores y limitaciones.

Las submissions versionadas están en `envios/` y su trazabilidad en `envios/bitacora_envios.csv`.

## Datos

Por reglas de la competencia no se versionan los CSV oficiales. Colocar en la raíz:

```
train.csv
eval.csv
sample_submission.csv
```

El notebook verifica el esquema y mantiene `eval.csv` fuera de fit, selección de hiperparámetros, early stopping y aumentación.

## Regla para seleccionar modelo

No se optimiza únicamente contra el leaderboard público. La decisión final usa:

1. accuracy del split local congelado;
2. estabilidad entre semillas;
3. desempeño en reseñas nuevas e idiomas;
4. slices difíciles y pruebas de estrés;
5. leaderboard público como evidencia adicional, no como validación.

Ver `docs/PRIVATE_LEADERBOARD_GUARD.md`.

## Entrega

Además del notebook final, Bloque Neón requiere el modelo entrenado y un documento de referencias/licencias/uso de IAG. El notebook apunta a `referencias_y_uso_ia.md`.

## Modelo final actual

El candidato seleccionado es **entrega5 / E5**, un ensamble 50/50 de:

- `E3_xlmr_base_all`: `FacebookAI/xlm-roberta-base` + aumentación, seed 42, entrenado sobre el split de entrenamiento;
- `E4_xlmr_large_all`: `FacebookAI/xlm-roberta-large` + aumentación, seed 42, entrenado sobre el mismo split.

E5 alcanza 0.9201 en validation y 0.90324 en Kaggle público. El posterior reentrenamiento full (E6/entrega6) obtuvo 0.89685 en public, por lo que se conserva como experimento pero no como modelo seleccionado.

Los pesos se excluyen de GitHub por tamaño y se entregan por Bloque Neón. Ver `docs/FINAL_MODEL_DECISION.md`.

## Sustentación

Ver `docs/SUSTENTACION.md`. Ambos integrantes deben poder explicar todas las decisiones, especialmente split, transfer learning, cross-entropy, AdamW, augmentation, análisis por idioma, leakage y selección frente al leaderboard privado.
