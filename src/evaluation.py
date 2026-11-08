import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def classification_metrics(y_true, y_pred, labels=('negativo','neutral','positivo')):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'report': classification_report(y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=list(labels)),
    }


def accuracy_by_group(df, true_col='label', pred_col='prediction', group_col='language'):
    rows = []
    for group, g in df.groupby(group_col, dropna=False):
        rows.append({
            group_col: group,
            'n': len(g),
            'accuracy': accuracy_score(g[true_col], g[pred_col]),
        })
    return pd.DataFrame(rows).sort_values('n', ascending=False)
