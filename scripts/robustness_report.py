"""Reporte de robustez para los artefactos generados por proyecto_parte2.ipynb.

Uso:
    python scripts/robustness_report.py E3_xlmr_base_all
    python scripts/robustness_report.py E3_xlmr_base_all --compare-eval E4_xlmr_large_all

No usa etiquetas de eval.csv. Eval solo se usa para medir desacuerdo entre modelos.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experimentos"


def bootstrap_accuracy(y_true, y_pred, n_boot=5000, seed=42):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores[i] = np.mean(y_true[idx] == y_pred[idx])
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "ci95_low": float(np.quantile(scores, .025)),
        "ci95_high": float(np.quantile(scores, .975)),
        "n": int(len(y_true)),
    }


def group_accuracy(df, col):
    rows = []
    for value, g in df.groupby(col, dropna=False):
        rows.append({
            col: value,
            "n": len(g),
            "accuracy": float((g.label == g.prediction).mean()),
        })
    return pd.DataFrame(rows).sort_values("accuracy")


def phenomenon_accuracy(df):
    rows = []
    for col in sorted(c for c in df.columns if c.startswith("fen_")):
        mask = df[col].astype(bool)
        if mask.any():
            rows.append({
                "phenomenon": col.removeprefix("fen_"),
                "n": int(mask.sum()),
                "accuracy": float((df.loc[mask, "label"] == df.loc[mask, "prediction"]).mean()),
            })
    return pd.DataFrame(rows).sort_values("accuracy") if rows else pd.DataFrame()


def load_validation(run_id):
    path = EXPERIMENTS / run_id / "val_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecuta/carga primero ese experimento desde proyecto_parte2.ipynb."
        )
    df = pd.read_csv(path, keep_default_na=False)
    required = {"id", "label", "prediction", "lang", "origin"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en val_predictions.csv: {sorted(missing)}")
    return df


def load_eval(run_id):
    path = EXPERIMENTS / run_id / "eval_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}")
    return pd.read_csv(path, keep_default_na=False)


def eval_disagreement(a, b):
    pa = load_eval(a)
    pb = load_eval(b)
    x = pa[["id", "answer"]].merge(
        pb[["id", "answer"]], on="id", suffixes=(f"_{a}", f"_{b}"), validate="one_to_one"
    )
    ca, cb = x.columns[1], x.columns[2]
    return {
        "model_a": a,
        "model_b": b,
        "n_eval": int(len(x)),
        "disagreement_rate": float((x[ca] != x[cb]).mean()),
        "agreement_rate": float((x[ca] == x[cb]).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--compare-eval", default=None)
    ap.add_argument("--bootstrap", type=int, default=5000)
    args = ap.parse_args()

    val = load_validation(args.run_id)
    overall = bootstrap_accuracy(val.label, val.prediction, args.bootstrap)
    by_lang = group_accuracy(val, "lang")
    by_origin = group_accuracy(val, "origin")
    by_phen = phenomenon_accuracy(val)

    report = {
        "run_id": args.run_id,
        "validation": overall,
        "worst_language": (
            by_lang.iloc[0].to_dict() if len(by_lang) else None
        ),
        "language_gap": (
            float(by_lang.accuracy.max() - by_lang.accuracy.min()) if len(by_lang) else None
        ),
        "by_language": by_lang.to_dict(orient="records"),
        "by_origin": by_origin.to_dict(orient="records"),
        "by_phenomenon": by_phen.to_dict(orient="records"),
    }
    if args.compare_eval:
        report["eval_disagreement"] = eval_disagreement(args.run_id, args.compare_eval)

    out_dir = ROOT / "reportes_robustez"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{args.run_id}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report["validation"], indent=2))
    print("\nPor idioma:")
    print(by_lang.to_string(index=False))
    print("\nPor origen:")
    print(by_origin.to_string(index=False))
    if len(by_phen):
        print("\nFenómenos:")
        print(by_phen.to_string(index=False))
    if args.compare_eval:
        print("\nDesacuerdo en eval (SIN usar labels):")
        print(json.dumps(report["eval_disagreement"], indent=2))
    print(f"\nReporte guardado en {out}")


if __name__ == "__main__":
    main()
