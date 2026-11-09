"""CLI para ejecutar experimentos del registro (src/experiments.py).

Ejemplos:
    python scripts/run_experiment.py --exp E1_xlmr_base
    python scripts/run_experiment.py --exp E3_xlmr_base_all --seeds 42 43 44
    python scripts/run_experiment.py --exp E5_final --full --save-model   # entrena con train+validación

La lógica (reglas anti-fuga, artefactos, registro) está en src/runner.py.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.runner import load_data, run_experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42])
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--save-model', action='store_true')
    ap.add_argument('--override', type=str, default=None, help='JSON con cambios a la config, p. ej. {"epochs": 3}')
    args = ap.parse_args()
    overrides = json.loads(args.override) if args.override else None
    data = load_data()
    for seed in args.seeds:
        run_experiment(args.exp, seed, args.full, args.save_model, overrides, data=data)


if __name__ == '__main__':
    main()
