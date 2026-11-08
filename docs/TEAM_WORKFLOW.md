# Flujo de trabajo en pareja

## Ramas

Mantener `main` estable y usar ramas cortas:

```text
feature/e0-baseline-gru
feature/e1-xlmr
feature/augmentation
analysis/error-language
fix/reproducibility
```

## Pull requests

Cada PR debe decir:
1. Qué hipótesis o problema aborda.
2. Qué archivos/modelos cambia.
3. Qué métricas cambian.
4. Si modifica el protocolo/split (normalmente: no).
5. Qué fila del registro de experimentos corresponde al cambio.

## Evitar conflictos en notebooks

Idealmente cada persona trabaja en un notebook distinto. Si ambos necesitan el mismo notebook:
- coordinar antes de editar;
- hacer commits pequeños;
- evitar reordenar celdas sin necesidad;
- antes del merge, ejecutar de arriba abajo y limpiar outputs enormes.

## Datos/modelos

Los CSV de Kaggle y checkpoints no se suben normalmente a Git. Para compartir checkpoints grandes, usar almacenamiento externo o Git LFS de forma consciente.
