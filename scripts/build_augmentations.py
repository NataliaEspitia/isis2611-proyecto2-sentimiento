"""Genera los conjuntos de datos aumentados (sintéticos) a partir de train.csv.

Se generan para TODAS las reseñas de train (split de entrenamiento + validación) y se
guarda el ``source_id`` de cada ejemplo. Al entrenar un modelo evaluado en validación,
scripts/run_experiment.py descarta todo ejemplo cuyo source_id pertenezca a validación,
de modo que ningún derivado de una reseña de validación llega al entrenamiento.

Uso:
    python scripts/build_augmentations.py --which translate codeswitch noise
Salida: data/processed/augmented/{translate,codeswitch,noise}.csv
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.augment import MarianTranslator, make_codeswitch_aug, make_noise_aug, make_translation_aug
from src.config import DATA_PROCESSED
from src.data import load_metadata, load_raw

OUT = DATA_PROCESSED / 'augmented'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', nargs='+', default=['translate', 'codeswitch', 'noise'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--codeswitch-n', type=int, default=4000)
    ap.add_argument('--batch-size', type=int, default=64)
    args = ap.parse_args()

    train, _, _ = load_raw()
    meta, _ = load_metadata()
    train = train.merge(meta.drop(columns=['label']), on='id', validate='one_to_one')
    OUT.mkdir(parents=True, exist_ok=True)
    translator = None

    for name in args.which:
        t0 = time.time()
        print(f'== {name} ==', flush=True)
        if name in ('translate', 'codeswitch') and translator is None:
            translator = MarianTranslator(batch_size=args.batch_size)
        if name == 'translate':
            aug = make_translation_aug(train, translator, seed=args.seed)
        elif name == 'codeswitch':
            aug = make_codeswitch_aug(train, translator, n=args.codeswitch_n, seed=args.seed)
        elif name == 'noise':
            aug = make_noise_aug(train, frac=0.3, seed=args.seed)
        else:
            raise ValueError(name)
        aug = aug.merge(train[['id', 'origin', 'split']].rename(columns={'id': 'source_id', 'split': 'source_split'}),
                        on='source_id', how='left')
        aug.to_csv(OUT / f'{name}.csv', index=False)
        print(f'   {len(aug)} ejemplos en {time.time() - t0:.0f}s -> {OUT / (name + ".csv")}', flush=True)
        print(aug.groupby(['aug_type', 'label']).size().unstack(fill_value=0), flush=True)


if __name__ == '__main__':
    main()
