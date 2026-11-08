# Protocolo experimental

## Regla principal

El conjunto de validación es fijo. Kaggle **no sustituye** la validación local y no se usa `eval.csv` para ajustar el modelo.

## Antes de correr un experimento

1. Crear/actualizar una fila en `reports/experiment_log.csv`.
2. Escribir una hipótesis concreta: "si cambio X, espero Y porque Z".
3. Definir exactamente qué cambia frente al experimento anterior.
4. Mantener iguales las demás condiciones siempre que sea posible.

## Después de entrenar

Registrar:
- accuracy de validación global;
- accuracy por idioma;
- matriz de confusión;
- train/validation loss y señales de sobreajuste;
- tiempo aproximado de entrenamiento;
- errores representativos;
- decisión: conservar / descartar / investigar.

## Si se envía a Kaggle

Agregar score público, nombre/fecha de la submission y comentarios. No ocultar experimentos que empeoraron: también son evidencia de iteración.

## Comparación de augmentation

El experimento con augmentation debe mantener, idealmente, el mismo modelo, split y configuración que su control sin augmentation. Así la diferencia es atribuible al aumento de datos y no a múltiples cambios simultáneos.
