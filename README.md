# Proyecto 2 — Clasificación multilingüe de sentimiento

Proyecto de **ISIS-2611 Aprendizaje de Máquina (2026-20)**. La tarea es clasificar reseñas de productos como `negativo`, `neutral` o `positivo` usando **aprendizaje profundo**, con evaluación en Kaggle.

> **Recomendación:** mantener este repositorio **privado mientras la competencia esté activa**. Los archivos `train.csv`, `eval.csv` y `sample_submission.csv` no se versionan; cada integrante debe obtenerlos por los canales oficiales del curso/Kaggle y colocarlos en `data/raw/`.

## Objetivos de trabajo

1. Mantener un split train/validation fijo y reproducible.
2. Construir una línea base profunda (E0).
3. Evaluar transferencia de aprendizaje multilingüe (E1+).
4. Implementar y medir al menos una estrategia de **data augmentation**.
5. Analizar errores globales y **por idioma**.
6. Registrar cada iteración y cada submission de Kaggle para que el proceso de mejora sea auditable.

## Estructura

```text
proyecto2-sentimiento/
├── data/
│   ├── raw/                  # train.csv, eval.csv, sample_submission.csv (NO git)
│   └── processed/            # derivados locales (NO git)
├── notebooks/
│   ├── 00_eda_split.ipynb
│   ├── 01_e0_baseline_gru.ipynb
│   ├── 02_e1_xlmr.ipynb
│   ├── 03_augmentation.ipynb
│   ├── 04_error_analysis.ipynb
│   └── 05_final_submission.ipynb
├── src/
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── language.py
│   └── reproducibility.py
├── splits/
│   └── train_validation_ids.csv  # split fijo, sí se versiona
├── reports/
│   └── experiment_log.csv
├── docs/
│   ├── PROJECT_REQUIREMENTS.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── TEAM_WORKFLOW.md
│   └── REFERENCES_AND_AI.md
├── models/                   # ignorado por git; usar LFS/Drive si se comparte
├── submissions/              # CSV locales de Kaggle
├── legacy/                   # notas de la Parte 1
├── requirements.txt
└── .gitignore
```

## Inicio rápido

```bash
git clone <URL-DEL-REPO>
cd proyecto2-sentimiento
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Luego coloque los datos como:

```text
data/raw/train.csv
data/raw/eval.csv
data/raw/sample_submission.csv
```

Verifique que todo esté bien:

```bash
python scripts/check_data.py
```

Abra primero `notebooks/00_eda_split.ipynb`.

## Protocolo experimental

El split `splits/train_validation_ids.csv` fue generado una sola vez con `random_state=42`, reservando 20% para validación y procurando estratificación conjunta por sentimiento + idioma estimado. **No se debe regenerar para perseguir una mejor métrica.**

Cada experimento debe registrarse en `reports/experiment_log.csv` antes/depués de un envío a Kaggle. El notebook final debe poder reconstruir qué cambió y por qué.

Experimentos previstos:

- **E0:** baseline Deep Learning (Embedding + BiGRU/GRU).
- **E1:** XLM-RoBERTa multilingüe con fine-tuning.
- **E2:** ajuste controlado de hiperparámetros.
- **E3:** comparación sin/con data augmentation.
- **E4:** augmentation o ajuste dirigido por análisis de errores.
- **E5:** configuración final / posible ensemble solo si la evidencia lo justifica.

## Reglas de colaboración

- `main` debe representar una versión reproducible y revisada.
- Trabajar en ramas cortas (`feature/e0-baseline`, `feature/xlmr`, `analysis/error-language`, etc.).
- Antes de un PR, actualizar el registro de experimentos y explicar el cambio.
- No subir credenciales, tokens de Kaggle, datasets crudos ni checkpoints grandes.

Vea `docs/TEAM_WORKFLOW.md` para el flujo recomendado.
