from pathlib import Path

import pandas as pd

from .config import DATA_PROCESSED, DATA_RAW, ORIGIN_FILE, PART1_TRAIN, RANDOM_STATE, SPLIT_FILE, VALIDATION_SIZE


def load_raw(data_dir=DATA_RAW):
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / 'train.csv')
    eval_df = pd.read_csv(data_dir / 'eval.csv')
    sample = pd.read_csv(data_dir / 'sample_submission.csv')
    validate_schema(train, eval_df, sample)
    return train, eval_df, sample


def validate_schema(train, eval_df, sample):
    assert list(train.columns) == ['id', 'text', 'label'], train.columns.tolist()
    assert list(eval_df.columns) == ['id', 'text'], eval_df.columns.tolist()
    assert list(sample.columns) == ['id', 'answer'], sample.columns.tolist()
    assert train[['id','text','label']].isna().sum().sum() == 0
    assert eval_df[['id','text']].isna().sum().sum() == 0
    assert train['id'].is_unique and eval_df['id'].is_unique
    assert set(train['label'].unique()) <= {'negativo','neutral','positivo'}
    assert len(sample) == len(eval_df)


def regenerate_split(train):
    """Reconstruye el split fijo: 20 % de validación estratificado por etiqueta + idioma heurístico.

    Es exactamente el procedimiento con el que se generó ``splits/train_validation_ids.csv``.
    """
    from sklearn.model_selection import train_test_split

    from .language import estimate_language

    strat = train['label'] + '|' + train['text'].map(estimate_language)
    _, val = train_test_split(train, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE, stratify=strat)
    out = pd.DataFrame({'id': train['id']})
    out['split'] = 'train'
    out.loc[out['id'].isin(set(val['id'])), 'split'] = 'validation'
    return out


def load_split(train, split_file=SPLIT_FILE, verify=True):
    split = pd.read_csv(split_file) if Path(split_file).exists() else regenerate_split(train)
    if verify:
        regen = regenerate_split(train)
        merged = split.merge(regen, on='id', suffixes=('', '_regen'))
        assert len(merged) == len(train) and (merged['split'] == merged['split_regen']).all(), \
            'El split guardado no coincide con el regenerado.'
    return split


def apply_fixed_split(train, split_file=SPLIT_FILE):
    split = load_split(train, split_file, verify=False)
    out = train.merge(split, on='id', how='left', validate='one_to_one')
    if out['split'].isna().any():
        raise ValueError('Hay IDs sin asignación en el split fijo.')
    return out[out.split == 'train'].copy(), out[out.split == 'validation'].copy()


def compute_origin(train, part1_train_csv=PART1_TRAIN):
    """Marca qué reseñas del train de la Parte 2 son las 12 000 de la Parte 1 (coincidencia exacta de texto)."""
    p1 = pd.read_csv(part1_train_csv)
    origin = pd.DataFrame({'id': train['id']})
    origin['origin'] = train['text'].isin(set(p1['text'])).map({True: 'parte1', False: 'nueva'}).values
    return origin


def load_origin(train, origin_file=ORIGIN_FILE, part1_train_csv=PART1_TRAIN):
    if Path(part1_train_csv).exists():
        origin = compute_origin(train, part1_train_csv)
        if not Path(origin_file).exists():
            origin.to_csv(origin_file, index=False)
        return origin
    return pd.read_csv(origin_file)


def load_metadata(processed_dir=DATA_PROCESSED):
    """Metadatos precalculados por scripts/prepare_metadata.py (idioma, origen, split)."""
    processed_dir = Path(processed_dir)
    return (pd.read_csv(processed_dir / 'train_meta.csv', keep_default_na=False),
            pd.read_csv(processed_dir / 'eval_meta.csv', keep_default_na=False))
