import math

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LABELS = ('negativo', 'neutral', 'positivo')


def classification_metrics(y_true, y_pred, labels=LABELS):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_f1': f1_score(y_true, y_pred, labels=list(labels), average='macro', zero_division=0),
        'report': classification_report(y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=list(labels)),
    }


def wilson_ci(k, n, z=1.96):
    """Intervalo de confianza de Wilson (95 %) para una proporción k/n."""
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    den = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return center - half, center + half


def accuracy_by_group(df, true_col='label', pred_col='prediction', group_col='lang', ci=True):
    rows = []
    for group, g in df.groupby(group_col, dropna=False):
        k = int((g[true_col] == g[pred_col]).sum())
        row = {group_col: group, 'n': len(g), 'accuracy': k / len(g)}
        if ci:
            row['ci_low'], row['ci_high'] = wilson_ci(k, len(g))
        rows.append(row)
    return pd.DataFrame(rows).sort_values('n', ascending=False).reset_index(drop=True)


def accuracy_by_phenomenon(df, true_col='label', pred_col='prediction', prefix='fen_'):
    rows = []
    for col in [c for c in df.columns if c.startswith(prefix)]:
        g = df[df[col].astype(bool)]
        if len(g):
            k = int((g[true_col] == g[pred_col]).sum())
            lo, hi = wilson_ci(k, len(g))
            rows.append({'fenomeno': col[len(prefix):], 'n': len(g), 'accuracy': k / len(g), 'ci_low': lo, 'ci_high': hi})
    return pd.DataFrame(rows).sort_values('accuracy').reset_index(drop=True)


def probs_to_labels(probs, labels=LABELS):
    return np.array(labels)[np.asarray(probs).argmax(1)]


def summarize(val_df, probs, labels=LABELS):
    """Resumen compacto para el registro de experimentos (val_df con columnas label, lang, origin)."""
    pred = probs_to_labels(probs, labels)
    out = {'val_accuracy': accuracy_score(val_df['label'], pred),
           'val_macro_f1': f1_score(val_df['label'], pred, average='macro')}
    for lang, g in val_df.assign(prediction=pred).groupby('lang'):
        out[f'val_{lang}'] = accuracy_score(g['label'], g['prediction'])
    if 'origin' in val_df:
        for origin, g in val_df.assign(prediction=pred).groupby('origin'):
            out[f'val_origen_{origin}'] = accuracy_score(g['label'], g['prediction'])
    return out


def language_weighted_accuracy(acc_by_lang, target_dist):
    """Accuracy esperada si la mezcla de idiomas fuera ``target_dist`` (dict idioma -> proporción).

    Sirve para entender por qué el score de Kaggle puede diferir de la accuracy de validación
    cuando eval tiene otra composición de idiomas. No se usa para seleccionar modelos.
    """
    total = sum(target_dist.values())
    return sum(acc_by_lang.get(lang, np.nan) * w / total for lang, w in target_dist.items())
