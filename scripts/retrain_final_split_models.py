"""Reentrena únicamente los dos componentes del ensamble de entrega5.

Objetivo
--------
Reproducir el candidato final basado en:
  - E3_xlmr_base_all, seed=42, split fijo, augmentation
  - E4_xlmr_large_all, seed=42, split fijo, augmentation
y guardar checkpoints + predicciones + submission 50/50.

NO reentrena E0/E1/E2 ni las otras variantes E3.

Uso:
    python scripts/retrain_final_split_models.py --preflight
    python scripts/retrain_final_split_models.py

Opcional:
    python scripts/retrain_final_split_models.py --force
para borrar artefactos E3/E4 parciales y recomenzar esas dos corridas.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "proyecto_parte2.ipynb"

REQUIRED_FILES = [
    ROOT / "train.csv",
    ROOT / "eval.csv",
    ROOT / "sample_submission.csv",
    NOTEBOOK,
]
REQUIRED_MODULES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "torch": "torch",
    "transformers": "transformers",
    "huggingface_hub": "huggingface-hub",
    "safetensors": "safetensors",
    "lingua": "lingua-language-detector",
    "sentencepiece": "sentencepiece",
    "sacremoses": "sacremoses",
}

# Celdas puramente de definición/preparación necesarias para E3/E4.
# Deliberadamente NO incluye las celdas que ejecutan E0/E1/E2/E3/E4.
BOOTSTRAP_CELLS = [3, 5, 8, 10, 12, 14, 15, 18, 28, 30, 32, 33, 36, 37, 45]

E3 = "E3_xlmr_base_all"
E4 = "E4_xlmr_large_all"


def missing_modules():
    return [
        pip_name
        for module, pip_name in REQUIRED_MODULES.items()
        if importlib.util.find_spec(module) is None
    ]


def preflight(require_cuda=True):
    problems = []

    missing_files = [str(p.name) for p in REQUIRED_FILES if not p.exists()]
    if missing_files:
        problems.append("Faltan archivos en la raíz: " + ", ".join(missing_files))

    missing = missing_modules()
    if missing:
        problems.append(
            "Faltan paquetes: " + ", ".join(missing)
            + "\nInstálalos en ESTE mismo Python con:\n  "
            + sys.executable + " -m pip install " + " ".join(missing)
        )

    if not missing and importlib.util.find_spec("torch"):
        import torch
        print("Python:", sys.executable)
        print("PyTorch:", torch.__version__)
        print("CUDA disponible:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
            try:
                print("VRAM total (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
            except Exception:
                pass
        elif require_cuda:
            problems.append(
                "PyTorch no detecta CUDA. E3/E4 son demasiado pesados para esta reejecución en CPU. "
                "Usa el entorno/GPU con el que se entrenó el proyecto o una GPU compatible."
            )

    if problems:
        print("\nPRE-FLIGHT: NO LISTO")
        for i, p in enumerate(problems, 1):
            print(f"\n{i}. {p}")
        return False

    print("\nPRE-FLIGHT: OK")
    return True


def load_notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def exec_cells(indices):
    nb = load_notebook()
    ns = {
        "__name__": "__retrain_final__",
        "__file__": str(NOTEBOOK),
        # Las celdas EDA llaman display(); en script no necesitamos renderizar tablas.
        "display": lambda *args, **kwargs: None,
    }
    old_cwd = Path.cwd()
    try:
        # El notebook define ROOT = Path.cwd(), por eso ejecutamos desde la raíz.
        import os
        os.chdir(ROOT)
        for idx in indices:
            cell = nb["cells"][idx]
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            print(f"\n[bootstrap] celda {idx}")
            exec(compile(source, f"{NOTEBOOK.name}:cell_{idx}", "exec"), ns, ns)
    finally:
        os.chdir(old_cwd)
    return ns


def remove_run_artifacts(run_id):
    for base in (ROOT / "experimentos", ROOT / "modelos"):
        p = base / run_id
        if p.exists():
            print("Eliminando artefacto parcial/anterior:", p)
            shutil.rmtree(p)


def ensemble_from_predictions():
    import numpy as np
    import pandas as pd

    P = ["p_negativo", "p_neutral", "p_positivo"]
    labels = np.array(["negativo", "neutral", "positivo"])

    def load(run, kind):
        p = ROOT / "experimentos" / run / f"{kind}_predictions.csv"
        if not p.exists():
            raise FileNotFoundError(p)
        return pd.read_csv(p, keep_default_na=False).sort_values("id").reset_index(drop=True)

    vb, vl = load(E3, "val"), load(E4, "val")
    assert (vb.id.values == vl.id.values).all()
    assert (vb.label.values == vl.label.values).all()

    val_probs = (vb[P].values + vl[P].values) / 2
    val_pred = labels[val_probs.argmax(1)]
    val_ok = val_pred == vb.label.values
    val_acc = float(val_ok.mean())
    nuevas = float(val_ok[vb.origin.values == "nueva"].mean())

    by_lang = {}
    for lang in ["es", "en", "pt", "fr", "es-en"]:
        m = vb.lang.values == lang
        if m.any():
            by_lang[lang] = float(val_ok[m].mean())

    eb, el = load(E3, "eval"), load(E4, "eval")
    assert (eb.id.values == el.id.values).all()
    eval_probs = (eb[P].values + el[P].values) / 2

    sample = pd.read_csv(ROOT / "sample_submission.csv")
    sub = pd.DataFrame({"id": eb.id.values, "answer": labels[eval_probs.argmax(1)]})
    sub = sub.set_index("id").loc[sample.id].reset_index()

    assert len(sub) == len(sample)
    assert (sub.id.values == sample.id.values).all()
    assert sub.answer.isin(labels).all()

    out = ROOT / "envios" / "entrega8_repro_entrega5.csv"
    sub.to_csv(out, index=False)

    print("\n=== ENSAMBLE REEJECUTADO 50/50 ===")
    print("Validation accuracy:", round(val_acc, 4))
    print("Validation nuevas :", round(nuevas, 4))
    print("Por idioma        :", {k: round(v, 4) for k, v in by_lang.items()})
    print("Submission        :", out)
    print("Distribución eval :", sub.answer.value_counts(normalize=True).round(4).to_dict())

    old = ROOT / "envios" / "entrega5.csv"
    if old.exists():
        prev = pd.read_csv(old).sort_values("id").reset_index(drop=True)
        cur = sub.sort_values("id").reset_index(drop=True)
        if len(prev) == len(cur) and (prev.id.values == cur.id.values).all():
            same = (prev.answer.values == cur.answer.values)
            print(
                "Coincidencia con entrega5:",
                f"{same.mean():.4%}",
                f"({same.sum()}/{len(same)})",
            )
            print("Predicciones distintas:", int((~same).sum()))

    report = {
        "validation_accuracy": val_acc,
        "validation_nuevas": nuevas,
        "by_language": by_lang,
        "submission": str(out.relative_to(ROOT)),
    }
    rep = ROOT / "reportes_robustez"
    rep.mkdir(exist_ok=True)
    (rep / "retrain_final_split_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def copy_final_models():
    target = ROOT / "modelo_final_entrega5"
    pairs = {"base": E3, "large": E4}
    for name, run in pairs.items():
        src = ROOT / "modelos" / run
        if not src.exists():
            raise FileNotFoundError(f"No se guardó el modelo esperado: {src}")
        dst = target / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print("Modelo final reproducible:", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true", help="solo revisa archivos, dependencias y CUDA")
    ap.add_argument("--force", action="store_true", help="borra E3/E4 existentes antes de reentrenar")
    args = ap.parse_args()

    if not preflight(require_cuda=True):
        raise SystemExit(2)
    if args.preflight:
        return

    if args.force:
        remove_run_artifacts(E3)
        remove_run_artifacts(E4)

    ns = exec_cells(BOOTSTRAP_CELLS)

    # Se ejecutan DIRECTAMENTE para que save_model=True se respete incluso si
    # existe algún config.json parcial. full=False conserva validation independiente.
    run_experiment = ns["run_experiment"]
    data = ns["DATA"]

    for run_id in (E3, E4):
        exp_dir = ROOT / "experimentos" / run_id
        model_dir = ROOT / "modelos" / run_id
        if exp_dir.exists() or model_dir.exists():
            raise RuntimeError(
                f"Ya existen artefactos para {run_id}. Para una reejecución limpia usa --force."
            )

        print("\n" + "=" * 80)
        print("ENTRENANDO", run_id, "| seed=42 | full=False | save_model=True")
        print("=" * 80)
        run_experiment(run_id, seed=42, full=False, save_model=True, data=data)

    copy_final_models()
    ensemble_from_predictions()

    print("\nLISTO.")
    print("Siguiente paso:")
    print("  python scripts\\ensemble_sweep.py")
    print("y después subir envios\\entrega8_repro_entrega5.csv a Kaggle para verificar reproducibilidad.")


if __name__ == "__main__":
    main()
