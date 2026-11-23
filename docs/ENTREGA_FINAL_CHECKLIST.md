# Checklist de entrega final

## Se puede cerrar hoy

- [x] Notebook con EDA multilingüe, split fijo y protocolo anti-fuga.
- [x] Evidencia de iteración E0–E6 y experimento auxiliar EmbeddingBag.
- [x] Comparación con/sin augmentation.
- [x] Varias semillas y controles.
- [x] Análisis de errores por idioma y fenómenos.
- [x] Historial de 5+ submissions.
- [x] Selección explícita de entrega5 como mejor candidato público observado.
- [x] Documento de referencias/licencias/uso de IA generativa.
- [x] Guía de sustentación.
- [x] Mapa de rúbrica.
- [ ] Completar aportes individuales con commits/PRs reales.

## Pendiente cuando lleguen los artefactos del compañero

Necesitamos recuperar exactamente:

```
experimentos/E3_xlmr_base_all/
experimentos/E4_xlmr_large_all/
modelos/E3_xlmr_base_all/
modelos/E4_xlmr_large_all/
```

Mínimo imprescindible si no puede compartir todo:

```
experimentos/E3_xlmr_base_all/val_predictions.csv
experimentos/E3_xlmr_base_all/eval_predictions.csv
experimentos/E4_xlmr_large_all/val_predictions.csv
experimentos/E4_xlmr_large_all/eval_predictions.csv

modelos/E3_xlmr_base_all/    # checkpoint Hugging Face completo
modelos/E4_xlmr_large_all/   # checkpoint Hugging Face completo
```

## Verificación al recibirlos

1. Copiar las carpetas al mismo árbol del repo local.
2. Ejecutar:
   ```powershell
   python scripts\ensemble_sweep.py
   ```
3. Confirmar que el 50/50 sigue siendo razonable; no escoger pesos mirando Kaggle.
4. Crear:
   ```
   modelo_final_entrega5/
   ├── base/
   └── large/
   ```
   copiando los checkpoints correspondientes.
5. Regenerar la submission desde esos pesos y comparar contra `envios/entrega5.csv`.
6. Si la reproducción es consistente, empaquetar esos pesos como modelo final.
7. Ejecutar el notebook en modo `cargar` con los artefactos disponibles y revisar que no existan celdas con error.
8. Exportar/guardar la versión final del notebook con outputs.
9. Completar `docs/INDIVIDUAL_CONTRIBUTIONS.md` con evidencia real.
10. Ensayar sustentación con `docs/SUSTENTACION.md`.

## Entregables de Bloque Neón

- `proyecto_parte2.ipynb`.
- Modelo entrenado seleccionado: ensamble E3 + E4 de entrega5.
- `referencias_y_uso_ia.md`.

Conservar también `envios/bitacora_envios.csv` y la evidencia experimental como respaldo de la sustentación.

## No hacer a última hora

- No volver a buscar arquitecturas.
- No seleccionar hiperparámetros por Kaggle public.
- No usar eval para entrenamiento, early stopping o selección.
- No sustituir entrega5 por E6 solo porque E6 usa todo train.
- No atribuir aportes individuales sin commits/evidencia real.
