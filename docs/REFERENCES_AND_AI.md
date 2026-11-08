# Referencias, licencias y uso de IA generativa

> Este archivo está pensado como base del documento adicional exigido en la entrega. Completar antes de entregar.

## 1. Modelos preentrenados

| Recurso | Fuente / URL | Licencia | Uso en el proyecto | Versión/commit |
|---|---|---|---|---|
| XLM-RoBERTa (si se usa) | PENDIENTE | PENDIENTE verificar al momento de congelar el experimento | Clasificación multilingüe | PENDIENTE |

## 2. Datos externos

| Dataset/recurso | Fuente | Licencia | Uso |
|---|---|---|---|
| Ninguno por ahora | — | — | — |

## 3. Datos sintéticos / augmentation

Documentar exactamente:
- técnica usada;
- qué ejemplos se transformaron;
- cómo se preservó la etiqueta;
- proporción de datos sintéticos;
- semilla y parámetros;
- comparación con el control sin augmentation.

## 4. Uso de IA generativa

Registrar las interacciones relevantes usadas para:
- discutir arquitectura/experimentos;
- revisar código;
- redactar o revisar documentación;
- investigar alternativas.

**Restricción del proyecto:** no usar modelos generativos para etiquetar directamente `eval.csv`.

### Registro

| Fecha | Herramienta | Propósito | Aporte de la IA | Verificación/decisión propia |
|---|---|---|---|---|
| 2026-11 | ChatGPT | Diseño inicial del protocolo y estructura del repositorio | Propuesta de split fijo, registro E0–E5 y estructura de archivos | Se contrasta con el enunciado y material del curso |
