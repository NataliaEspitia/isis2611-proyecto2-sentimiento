# Preparación de sustentación

## Historia del proyecto en 45 segundos

El problema es clasificación multilingüe de sentimiento en tres clases. Primero usamos un BiGRU desde cero como baseline profundo. El mayor salto vino de transfer learning con XLM-R. Después comparamos modelos e hiperparámetros, aislamos el efecto de tres estrategias de augmentation y analizamos errores por idioma/origen. Ese análisis motivó XLM-R large. Como base y large cometen errores parcialmente distintos, el modelo final promedia sus probabilidades. El split se mantuvo fijo y `eval.csv` solo se usó para inferencia.

## Preguntas que ambos deben responder

### ¿Por qué XLM-R?
Porque train/eval contienen español, inglés, portugués, francés y code-switching. XLM-R aprende representaciones compartidas multilingües y permite fine-tuning para clasificación.

### ¿Qué aportó transfer learning?
En el notebook es el salto más grande frente al BiGRU, sobre todo en reseñas nuevas. El encoder ya trae representaciones lingüísticas aprendidas a gran escala y el fine-tuning adapta esas representaciones al sentimiento.

### ¿Qué optimizan?
Cross-entropy multiclase. Backpropagation calcula gradientes y AdamW actualiza pesos. El learning rate controla el tamaño del paso.

### ¿Por qué varias semillas?
Porque diferencias pequeñas pueden venir de inicialización/orden de batches. Comparar semillas evita presentar ruido como mejora real.

### ¿Cómo probaron augmentation?
Mismo XLM-R base, mismo split y semillas; cambia la fuente de datos. Además se incluyó un control con más épocas para descartar que la mejora venga solo de más pasos.

### ¿Qué augmentations usaron?
1. Traducción cruzada entre idiomas del conjunto.
2. Code-switching ES-EN sintético traduciendo segmentos.
3. Ruido ortográfico parecido al observado en los datos.

Todos se construyen solo desde train y guardan `source_id`.

### ¿Por qué XLM-R large?
El análisis de errores mostró fenómenos que requerían más capacidad contextual. Large + augmentation mejoró sobre las decisiones aisladas.

### ¿Por qué un ensamble?
Base y large no fallan exactamente en los mismos ejemplos. Promediar probabilidades aprovecha esa diversidad y superó a usar un solo modelo.

### ¿Cómo evitaron leakage?
Split congelado; derivados sintéticos solo desde train; validation nunca entra a augmentation; eval nunca participa en fit, early stopping ni selección de hiperparámetros.

### ¿Por qué no confiar solo en Kaggle public?
Porque el public representa solo una fracción del test. Elegir repetidamente por esa muestra puede sobreajustar al leaderboard. La selección se apoya primero en validación y subgrupos.

### ¿Qué limitaciones quedan?
Ruido de etiquetas, ironía/consecuencias narradas, pocos ejemplos ES-EN, no determinismo GPU, errores de traducción y costo del ensamble.

## Números que deben memorizar

Tomarlos directamente de las salidas finales del notebook antes de sustentar:

- E0 BiGRU validation.
- E1 XLM-R base validation promedio/rango de semillas.
- E3 augmentation: diferencia frente al control.
- E4 large + augmentation validation.
- Ensamble validation.
- Peor idioma y tamaño de ES-EN.
- Mejor score público y posición/percentil al cierre.

No inventar valores si cambian al reejecutar.
