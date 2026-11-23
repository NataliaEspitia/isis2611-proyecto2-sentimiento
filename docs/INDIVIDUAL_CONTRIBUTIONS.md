# Aportes individuales

Este documento resume los aportes de cada integrante con evidencia trazable en el repositorio y en el historial de la competencia. La implementación y las decisiones finales fueron revisadas de forma conjunta, por lo que ambos integrantes deben poder sustentar el pipeline completo.

## Natalia Valentina Espitia Muñoz

Natalia inició la estructura del proyecto y del repositorio, coordinó la organización de los entregables y participó en la revisión final, documentación, robustez y preparación de las submissions. También compartió con Juan José la responsabilidad de subir los diferentes candidatos a Kaggle y registrar sus resultados.

| Evidencia | Archivo/experimento | Aporte concreto | Qué puede sustentar |
|---|---|---|---|
| `9501257` — *Initial scaffold Proyecto 2 ML* | Estructura inicial del repositorio | Creación de la base del proyecto, organización inicial de archivos y punto de partida del trabajo colaborativo. | Organización del proyecto, objetivo de clasificación y flujo general. |
| PR #2 + `217b335`, `4b71984`, `3e117f9` | EmbeddingBag auxiliar | Preparación de un modelo auxiliar de menor capacidad, generación reproducible de submission y registro de sus métricas como evidencia adicional de iteración. | Por qué un modelo simple sirve como control y por qué fue descartado frente a los Transformers. |
| `6ec90b6`, `9e4cdfa`, `64aaf62` | Robustez y selección de modelo | Herramientas para análisis de robustez, comparación de pesos del ensamble y documentación de la decisión final basada en validation y leaderboard público. | Selección del modelo, riesgo de sobreajuste al public leaderboard, ensamble y validación independiente. |
| `73d20a9`, `70c046c`, `548504c` | Documentación final | Consolidación de referencias/licencias/uso de IA, cobertura de rúbrica y material de preparación para sustentación. | Licencias, augmentation, uso de IA generativa, trazabilidad y criterios de evaluación. |
| `b22a12c`, `9a1a656`, `43ce5c6` | Notebook, README y checklist final | Revisión y alineación del entregable con la evidencia real: entrega5 como mejor candidato público, entrega6 como experimento full no seleccionado y checklist de cierre. Trabajo revisado conjuntamente con Juan José. | Por qué entrega5 se selecciona como final y qué falta para reproducibilidad. |
| Historial de Kaggle | `envios/entrega*.csv` | Las submissions se repartieron entre los integrantes para cumplir el proceso iterativo de la competencia. | Evolución de resultados y decisiones tomadas después de cada envío. |

## Juan José Penha

Juan José concentró gran parte del desarrollo experimental: avanzó el pipeline de modelos, realizó la búsqueda y comparación de arquitecturas, ejecutó entrenamientos y consolidó el notebook con los experimentos que llevaron al modelo final. También compartió con Natalia la responsabilidad de realizar submissions a Kaggle y participó en la revisión final del README y la entrega.

| Evidencia | Archivo/experimento | Aporte concreto | Qué puede sustentar |
|---|---|---|---|
| `7bce379` — *Pipeline Parte 2: detector de idioma, aumentación, entrenamiento BiGRU/transformers y runner de experimentos* | Pipeline principal | Desarrollo del detector/análisis de idioma, mecanismos de augmentation, entrenamiento BiGRU y Transformers y runner de experimentos. | Pipeline de entrenamiento, split, métricas, augmentation y prevención de leakage. |
| `874059d` — *Entrega final Parte 2: notebook autocontenido ejecutado, envíos y referencias* | E0–E5 y notebook ejecutado | Consolidación y ejecución de E0 BiGRU, E1 XLM-R base con varias semillas, E2 selección de modelos, E3 augmentation, análisis de errores, E4 large + augmentation y ensamble. | Comparación de modelos, transfer learning, hiperparámetros, semillas, análisis de errores y ensamble. |
| `8eb7c44` | Cierre experimental | Revisión del proyecto después de la ejecución completa y preparación del estado previo a la entrega. | Decisiones de cierre, resultados y limitaciones. |
| PR #1 / `76e1d5c` | Integración del modelo final experimental | Integración a `main` del trabajo desarrollado en la rama `feature/parte2-modelo-final`. | Evolución completa de los experimentos y justificación de la arquitectura seleccionada. |
| Historial de Kaggle | `envios/entrega*.csv` | Las submissions se repartieron entre los integrantes para probar candidatos y registrar el avance competitivo. | Diferencias entre candidatos y lectura del leaderboard. |
| Revisión final conjunta | README, selección E5/E6 y preparación de entrega | Revisión con Natalia de la narrativa final, documentación y decisión de conservar entrega5 como candidato seleccionado mientras E6 queda como experimento posterior. | Decisión final, reproducibilidad y riesgos del full retrain. |

## Trabajo conjunto

Las siguientes decisiones fueron discutidas y revisadas por ambos integrantes:

1. mantener una partición fija de validación y no utilizar `eval` para entrenamiento o selección;
2. avanzar desde modelos profundos entrenados desde cero hacia transferencia multilingüe;
3. comparar augmentation con controles sin augmentation;
4. analizar los resultados por idioma y por subconjuntos difíciles;
5. probar distintos candidatos mediante submissions repartidas entre ambos integrantes;
6. usar el ensamble E3 + E4 como mejor candidato y conservar E6 como evidencia de que reentrenar con todo el train no garantizó una mejora;
7. revisar conjuntamente README, documentación y preparación de la sustentación.

## Revisión cruzada para la sustentación

Aunque existió división de trabajo, ambos integrantes deben poder:

1. explicar el pipeline completo;
2. defender al menos un experimento que ejecutaron o revisaron directamente;
3. explicar por qué se descartaron alternativas;
4. interpretar accuracy, macro-F1, resultados por idioma y errores;
5. justificar augmentation, transfer learning y el ensamble;
6. explicar por qué `eval` nunca se utilizó para entrenamiento;
7. justificar por qué entrega5 es el modelo seleccionado y entrega6 no lo reemplazó.

La división anterior describe responsabilidades principales, no conocimiento exclusivo: las decisiones finales fueron revisadas en conjunto.
