# Mapa de rúbrica → evidencia

## Documentación del notebook — 15 %

Evidencia: `proyecto_parte2.ipynb`.

El notebook contiene EDA, split/reproducibilidad, E0-E5, decisiones, métricas, comparación de augmentation, análisis por idioma, errores, modelo final, conclusiones y limitaciones.

## Calidad del proceso — 15 %

Evidencia:

- secciones E0–E5 del notebook;
- varias semillas en E1 y E3;
- E2 compara arquitectura/capacidad e hiperparámetros;
- E3 aísla augmentation con control pareado y control de más épocas;
- E4 nace explícitamente del análisis de errores;
- `envios/bitacora_envios.csv` conecta cada submission con un experimento;
- `docs/PRIVATE_LEADERBOARD_GUARD.md` documenta la selección sin sobreajustar al public.

Esto corrige directamente el problema de Parte 1: ahora cada salto entre submissions tiene una hipótesis, cambio y evidencia.

## Aporte individual — 15 %

Evidencia:

- historial de commits/PRs de GitHub;
- `docs/INDIVIDUAL_CONTRIBUTIONS.md`.

Antes de entregar, completar la tabla con commits reales de cada integrante.

## Superar baseline con 5+ envíos — 10 %

El repo ya contiene seis submissions principales en `envios/`, más una submission auxiliar EmbeddingBag preparada. Confirmar en Kaggle que al menos cinco envíos válidos aparecen y que el modelo final supera baseline en el leaderboard privado.

## Competencia + sustentación — 45 %

Modelo final actual: ensamble E3 + E4 reentrenado con todo train.

Para maximizar este rubro:

- no depender únicamente del public leaderboard;
- conservar la evidencia de validación por idioma/origen;
- usar varias semillas cuando se comparan cambios pequeños;
- preparar ambos integrantes con `docs/SUSTENTACION.md`.

## Requisitos técnicos

- Deep learning: BiGRU y transformers.
- Transfer learning multilingüe: XLM-R / mDeBERTa.
- Augmentation obligatorio: traducción, code-switching y ruido.
- Comparación con/sin augmentation: sección E3.
- No entrenamiento con eval: protocolo anti-fuga del notebook.
- Análisis de errores por idioma: sección 8.
- Modelo final guardado: sección E5.
- Fuentes/licencias/IAG: `referencias_y_uso_ia.md`.
