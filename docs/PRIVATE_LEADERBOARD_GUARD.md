# Blindaje frente al leaderboard privado

## Riesgo

Kaggle muestra durante la competencia un score calculado sobre una fracción del test. El resultado final usa la fracción privada restante. Optimizar repetidamente contra la parte pública puede producir leaderboard overfitting: una variante parece mejor por azar en esa muestra y cae en el private.

## Regla de selección usada

El leaderboard público no reemplaza la validación local.

Para cada cambio importante se consideran, en este orden:

1. accuracy en el split fijo de validación;
2. consistencia entre semillas cuando aplica;
3. accuracy en reseñas nuevas respecto a Parte 1;
4. desempeño por idioma, especialmente ES-EN;
5. desempeño en fenómenos difíciles (negación, concesión, comparación, consecuencias);
6. pruebas de estrés de las transformaciones de augmentation;
7. score público de Kaggle como señal externa/desempate.

Si una variante solo mejora unas décimas en public pero empeora de forma clara en validación o subgrupos, no se selecciona.

## Evidencia ya disponible

El notebook principal incluye:

- E1 con tres semillas;
- E3 control y augmentation comparados por semilla;
- un control con más épocas para separar el efecto de augmentation del efecto de entrenar más;
- análisis por idioma y origen;
- prueba de estrés sobre transformaciones de validación;
- comparación de modelos con distinta capacidad;
- ensamble de base + large cuando sus errores son complementarios.

## Pruebas adicionales recomendadas antes de congelar E5

- Bootstrap del accuracy de validación para dimensionar incertidumbre.
- Reportar el peor idioma y la brecha mejor-peor.
- Reportar slices de negación/concesión/comparación/consecuencias.
- Verificar que la distribución de predicciones de `eval` no sea anómala respecto a train/validation.
- Comparar desacuerdo entre E3 y E4 en `eval`; mucho desacuerdo indica mayor incertidumbre.

## Qué NO hacer

- No usar `eval.csv` para fit, early stopping, selección de épocas o augmentation.
- No inferir labels de `eval.csv` con un LLM.
- No cambiar el split después de mirar Kaggle.
- No seleccionar un modelo únicamente por una mejora marginal en public.
- No ocultar experimentos que fallan: documentarlos mejora la evidencia del proceso.

## Submission auxiliar EmbeddingBag

`envios/entrega7_embeddingbag.csv` es un control de capacidad preparado a partir de un EmbeddingBag + MLP. Su validación (~0.686) es muy inferior al BiGRU y a los transformers actuales, por lo que sirve como evidencia experimental, no como candidato final.
