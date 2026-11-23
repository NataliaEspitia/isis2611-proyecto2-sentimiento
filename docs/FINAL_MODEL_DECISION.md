# Decisión del modelo final

## Evidencia disponible

| Candidato | Validación | Validación nuevas | Kaggle público conocido |
|---|---:|---:|---:|
| E3 XLM-R base + augmentation | 0.9111 | 0.8947 | — |
| E4 XLM-R large + augmentation | 0.9148 | 0.9103 | — |
| E3 + E4, 50/50, entrenados con split (entrega5) | **0.9201** | **0.9146** | **0.90324** |
| E3 + E4 reentrenados con todo train (entrega6) | sin validación independiente posterior | — | 0.89685 |
| EmbeddingBag auxiliar | ~0.686 | — | 0.69941 |

## Decisión provisional

Con la evidencia actual, **entrega5 es el candidato más sólido**:

1. es el mejor resultado de validación del proyecto;
2. mejora tanto global como en reseñas nuevas;
3. tiene mejor public score observado que el reentrenamiento full;
4. su mejora proviene de diversidad de modelos: E3 y E4 discrepan en 7.5 % de validation y el promedio acierta ~59.6 % cuando discrepan;
5. mantiene una partición de validación independiente, cosa que se pierde después de reentrenar con todo train.

Por tanto, **no se considera que usar todo train sea automáticamente una mejora**. E6 se conserva como experimento útil que demuestra que más datos sin una referencia independiente para seleccionar época no garantizan mejor generalización.

## Última prueba permitida

`scripts/ensemble_sweep.py` prueba solo cinco pesos predefinidos entre E3 y E4 usando **exclusivamente validation**. Si 50/50 sigue siendo el mejor, se congela sin más cambios. Si otro peso mejora de forma clara global + nuevas sin deteriorar el peor idioma, se puede enviar como candidato adicional.

No seleccionar el peso mirando Kaggle.

## Reproducibilidad del modelo final

El entregable del curso pide el modelo entrenado correspondiente al mejor modelo público. Si entrega5 continúa siendo el mejor public, se deben conservar/entregar los dos checkpoints del ensamble E3/E4 entrenados sobre el split de entrenamiento (semilla 42), junto con el código de inferencia que promedia sus probabilidades.

Si esos checkpoints no fueron guardados en la corrida original, volver a entrenar exactamente E3 y E4 con la misma configuración y `save_model=True`, guardar ambos y producir una nueva submission reproducible. Esa nueva submission debe verificarse en Kaggle antes de sustituir entrega5 como modelo final.
