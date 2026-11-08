from pathlib import Path
import pandas as pd
from .config import DATA_RAW, SPLIT_FILE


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


def apply_fixed_split(train, split_file=SPLIT_FILE):
    split = pd.read_csv(split_file)
    out = train.merge(split, on='id', how='left', validate='one_to_one')
    if out['split'].isna().any():
        raise ValueError('Hay IDs sin asignación en el split fijo.')
    return out[out.split == 'train'].copy(), out[out.split == 'validation'].copy()
