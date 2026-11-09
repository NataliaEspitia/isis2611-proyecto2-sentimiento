"""Calcula metadatos de análisis para train y eval (no modifica los datos ni se usa para entrenar).

* split fijo (se regenera y se verifica contra splits/train_validation_ids.csv)
* origen de cada reseña de train: 'parte1' (las 12 000 de la Parte 1) o 'nueva'
* idioma (es, en, pt, fr, es-en, mixto) con src.language.LanguageAnalyzer
* fenómenos heurísticos (negación larga, comparación, consecuencia, ironía, duda, contraste)

Uso:  python scripts/prepare_metadata.py
Salida: data/processed/train_meta.csv, data/processed/eval_meta.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import DATA_PROCESSED
from src.data import load_origin, load_raw, load_split
from src.language import add_language_columns
from src.phenomena import add_phenomena_columns


def main():
    train, eval_df, _ = load_raw()
    split = load_split(train, verify=True)
    print('Split fijo verificado (coincide con el regenerado):', split['split'].value_counts().to_dict())
    origin = load_origin(train)
    train = train.merge(split, on='id').merge(origin, on='id')

    _, (train_m, eval_m) = add_language_columns(train, [eval_df])
    train_m = add_phenomena_columns(train_m)
    eval_m = add_phenomena_columns(eval_m)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    cols_drop = ['text']
    train_m.drop(columns=cols_drop).to_csv(DATA_PROCESSED / 'train_meta.csv', index=False)
    eval_m.drop(columns=cols_drop).to_csv(DATA_PROCESSED / 'eval_meta.csv', index=False)

    print('\nIdioma x origen (train):')
    print(pd.crosstab(train_m['origin'], train_m['lang'], margins=True))
    print('\nIdioma (eval):')
    print(eval_m['lang'].value_counts())
    print('\nIdioma x split (train):')
    print(pd.crosstab(train_m['split'], train_m['lang'], margins=True))
    print('\nEtiqueta x idioma (train, % por fila):')
    print((pd.crosstab(train_m['lang'], train_m['label'], normalize='index') * 100).round(1))


if __name__ == '__main__':
    main()
