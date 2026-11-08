# Checklist del enunciado — Parte 2

## Requisitos técnicos que no se pueden incumplir

- [ ] El modelo final usa **aprendizaje profundo** (MLP, CNN, RNN/LSTM/GRU, Transformer u otra arquitectura profunda).
- [ ] Se documenta el modelo/embedding preentrenado utilizado y su fuente, si aplica.
- [ ] Se implementa **al menos una estrategia de aumento de datos**.
- [ ] Se presenta una comparación experimental **con vs. sin aumento**.
- [ ] `eval.csv` **no** se usa para entrenamiento.
- [ ] No se usa un LLM/API generativa para etiquetar directamente los textos de `eval`.
- [ ] La solución es reproducible desde los entregables.

## Notebook final

- [ ] Implementación, entrenamiento y evaluación del modelo final.
- [ ] Justificación de decisiones importantes.
- [ ] Evidencia clara de iteración: cambios en modelos, datos o parámetros que llevaron (o no) a mejoras.
- [ ] Comparación con/sin augmentation.
- [ ] Análisis de errores **por idioma** en validación.
- [ ] Métricas globales y ejemplos cualitativos de errores.

## Competencia

- [ ] Al menos **5 submissions diferentes** en Kaggle.
- [ ] Superar la línea base en el leaderboard privado para obtener el rubro correspondiente.
- [ ] Guardar el score público de cada submission en el registro de experimentos.

## Entregables

- [ ] Notebook final.
- [ ] Archivo del modelo entrenado.
- [ ] Documento adicional con fuentes/licencias de datos externos y modelos preentrenados.
- [ ] Descripción del uso de IA generativa durante el desarrollo.

## Sustentación

Preparar explicación de:
- arquitectura y representación del texto;
- función de pérdida, optimizador y backpropagation;
- hiperparámetros y regularización;
- por qué el modelo es apropiado para datos multilingües/code-switching;
- qué cambió en cada iteración;
- efecto real del augmentation;
- fallos por idioma y limitaciones;
- prevención de leakage desde `eval`.
