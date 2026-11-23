"""Evalúa pesos del ensamble E3/E4 usando únicamente validation y genera un candidato.

No toca labels de eval. El peso se selecciona exclusivamente con val_predictions.csv.
Después aplica ese mismo peso a eval_predictions.csv.

Ejecutar desde la raíz:
    python scripts/ensemble_sweep.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experimentos"
OUT = ROOT / "envios"
ROBUST = ROOT / "reportes_robustez"
LABELS = np.array(["negativo", "neutral", "positivo"])
P = ["p_negativo", "p_neutral", "p_positivo"]

BASE = "E3_xlmr_base_all"
LARGE = "E4_xlmr_large_all"
WEIGHTS_LARGE = [0.40, 0.45, 0.50, 0.55, 0.60]


def load(kind, run):
    p = EXP / run / f"{kind}_predictions.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"Falta {p}. Ejecuta/carga primero el experimento en proyecto_parte2.ipynb."
        )
    return pd.read_csv(p, keep_default_na=False).sort_values("id").reset_index(drop=True)


vb, vl = load("val", BASE), load("val", LARGE)
assert (vb.id.values == vl.id.values).all()
assert (vb.label.values == vl.label.values).all()

rows = []
for w_large in WEIGHTS_LARGE:
    probs = (1 - w_large) * vb[P].values + w_large * vl[P].values
    pred = LABELS[probs.argmax(1)]
    ok = pred == vb.label.values
    row = {
        "w_base": 1 - w_large,
        "w_large": w_large,
        "accuracy": ok.mean(),
        "nuevas": ok[vb.origin.values == "nueva"].mean(),
    }
    for lang in ["es", "en", "pt", "fr", "es-en"]:
        m = vb.lang.values == lang
        row[lang] = ok[m].mean() if m.any() else np.nan
    row["worst_lang"] = min(row[x] for x in ["es", "en", "pt", "fr", "es-en"])
    rows.append(row)

table = pd.DataFrame(rows).sort_values(
    ["accuracy", "nuevas", "worst_lang"], ascending=False
).reset_index(drop=True)
print(table.round(4).to_string(index=False))

best = table.iloc[0]
w = float(best.w_large)
print(f"\nPeso seleccionado SOLO con validación: base={1-w:.2f}, large={w:.2f}")

eb, el = load("eval", BASE), load("eval", LARGE)
assert (eb.id.values == el.id.values).all()
probs = (1 - w) * eb[P].values + w * el[P].values
sub = pd.DataFrame({"id": eb.id.values, "answer": LABELS[probs.argmax(1)]})

OUT.mkdir(exist_ok=True)
ROBUST.mkdir(exist_ok=True)
out = OUT / "entrega8_weighted_split_ensemble.csv"
sub.to_csv(out, index=False)
table.to_csv(ROBUST / "ensemble_weight_sweep.csv", index=False)

print(f"Candidato guardado: {out}")
print("Distribución:", sub.answer.value_counts(normalize=True).round(4).to_dict())
