"""Ejecución de un experimento del registro y guardado de todos sus artefactos.

Reglas anti-fuga que este código hace cumplir:
* eval.csv solo se usa al final, para inferencia (nunca en entrenamiento ni selección).
* La selección de época / modelo usa únicamente el split fijo de validación.
* Los ejemplos aumentados se filtran por ``source_id``: solo entran derivados de
  reseñas del split de entrenamiento (en modo ``full`` validación también es train).

Artefactos en reports/experiments/<run_id>/: config.json, history.csv, train.log,
metrics.json, val_predictions.csv, eval_predictions.csv; envío en submissions/<run_id>.csv;
una fila por corrida en reports/experiment_runs.csv.
"""
import json
import subprocess
import time
from datetime import datetime

import pandas as pd

from .config import DATA_PROCESSED, EXPERIMENTS_DIR, MODELS_DIR, REPORTS_DIR, ROOT, SUBMISSIONS_DIR
from .data import load_metadata, load_raw
from .evaluation import LABELS, accuracy_by_group, accuracy_by_phenomenon, classification_metrics, probs_to_labels, summarize
from .experiments import get_experiment

AUG_DIR = DATA_PROCESSED / 'augmented'


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception:
        return ''


def load_data():
    """train (con split, origen, idioma y fenómenos) y eval (con idioma y fenómenos)."""
    train, eval_df, _ = load_raw()
    train_meta, eval_meta = load_metadata()
    train = train.merge(train_meta.drop(columns=['label']), on='id', validate='one_to_one')
    eval_df = eval_df.merge(eval_meta, on='id', validate='one_to_one')
    return train, eval_df


def load_augmentation(names, allowed_ids, options):
    frames = []
    for name in names:
        path = AUG_DIR / f'{name}.csv'
        if not path.exists():
            raise FileNotFoundError(f'Falta {path}. Genérelo con scripts/build_augmentations.py')
        aug = pd.read_csv(path, keep_default_na=False)
        aug = aug[aug['source_id'].isin(allowed_ids)]          # anti-fuga: solo derivados del split de entrenamiento
        origins = options.get(f'{name}_origins')
        if origins is not None:
            aug = aug[aug['origin'].isin(origins)]
        frac = options.get(f'{name}_frac')
        if frac is not None and frac < 1:
            aug = aug.sample(frac=frac, random_state=0)
        frames.append(aug[['source_id', 'text', 'label', 'aug_type']])
    if not frames:
        return pd.DataFrame(columns=['source_id', 'text', 'label', 'aug_type'])
    return pd.concat(frames, ignore_index=True)


def run_experiment(exp_name, seed=42, full=False, save_model=False, overrides=None, data=None):
    exp = get_experiment(exp_name)
    cfg_dict = dict(exp['cfg'], seed=seed, **(overrides or {}))
    run_id = exp_name + (f'_s{seed}' if seed != 42 else '') + ('_full' if full else '')
    out_dir = EXPERIMENTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(out_dir / 'train.log', 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + '\n')
        log_file.flush()

    train, eval_df = data if data is not None else load_data()
    tr = train if full else train[train['split'] == 'train']
    va = None if full else train[train['split'] == 'validation']
    aug = load_augmentation(exp['augment'], set(tr['id']), exp['aug_options'])
    train_texts = tr['text'].tolist() + aug['text'].tolist()
    train_labels = tr['label'].tolist() + aug['label'].tolist()
    log(f'[{run_id}] originales={len(tr)} aumentados={len(aug)} total={len(train_texts)} '
        f'aug_por_tipo={aug["aug_type"].value_counts().to_dict() if len(aug) else {}}')

    t0 = time.time()
    if exp['kind'] == 'rnn':
        from .baseline_rnn import RNNConfig, predict_proba_rnn, train_rnn
        cfg = RNNConfig(**cfg_dict)
        res = train_rnn(train_texts, train_labels, cfg, None if full else va['text'].tolist(),
                        None if full else va['label'].tolist(), log=log)

        def predict_fn(texts):
            return predict_proba_rnn(res['model'], res['vocab'], texts, cfg.max_len)
    else:
        from .train_transformer import TransformerConfig, predict_proba, train_transformer
        cfg = TransformerConfig(**cfg_dict)
        res = train_transformer(train_texts, train_labels, cfg, None if full else va['text'].tolist(),
                                None if full else va['label'].tolist(), log=log)

        def predict_fn(texts):
            return predict_proba(res['model'], res['tokenizer'], texts, cfg.max_length, cfg.eval_batch_size, cfg.bf16)
    minutes = (time.time() - t0) / 60
    eval_probs = predict_fn(eval_df['text'].tolist())

    # Prueba de estrés: versiones sintéticas (traducidas / code-switching / ruido) de reseñas de VALIDACIÓN.
    # Ningún modelo evaluado en validación ve estos textos ni sus originales durante el entrenamiento.
    if not full and AUG_DIR.exists():
        val_ids = set(va['id'])
        stress = [pd.read_csv(p, keep_default_na=False) for p in sorted(AUG_DIR.glob('*.csv'))]
        stress = [s[s['source_id'].isin(val_ids)] for s in stress]
        stress = pd.concat(stress, ignore_index=True) if stress else pd.DataFrame()
        if len(stress):
            sp = predict_fn(stress['text'].tolist())
            out = stress[['source_id', 'label', 'aug_type', 'src_lang', 'tgt_lang']].copy()
            out['prediction'] = probs_to_labels(sp)
            out.to_csv(out_dir / 'val_stress_predictions.csv', index=False)
            acc = out.assign(ok=out['label'] == out['prediction']).groupby('aug_type')['ok'].mean().round(4).to_dict()
            log(f'[{run_id}] prueba de estrés (accuracy en derivados sintéticos de validación): {acc}')

    (out_dir / 'config.json').write_text(json.dumps({
        'experiment': exp_name, 'run_id': run_id, 'kind': exp['kind'], 'config': cfg.to_dict(),
        'augment': exp['augment'], 'aug_options': exp['aug_options'], 'full': full, 'n_original': len(tr),
        'n_augmented': len(aug), 'info': res['info'], 'best_epoch': res['best_epoch'], 'git_commit': git_commit(),
        'date': datetime.now().isoformat(timespec='seconds')}, indent=2, default=str), encoding='utf-8')
    res['history'].to_csv(out_dir / 'history.csv', index=False)
    ev = pd.DataFrame({'id': eval_df['id'].values, 'answer': probs_to_labels(eval_probs)})
    ev[[f'p_{label}' for label in LABELS]] = eval_probs
    ev.to_csv(out_dir / 'eval_predictions.csv', index=False)
    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    ev[['id', 'answer']].to_csv(SUBMISSIONS_DIR / f'{run_id}.csv', index=False)

    row = {'run_id': run_id, 'experiment': exp_name, 'seed': seed, 'full': full,
           'date': datetime.now().isoformat(timespec='seconds'), 'git_commit': git_commit(),
           'model': cfg_dict.get('model_name', 'BiGRU'), 'augment': '+'.join(exp['augment']),
           'n_train_total': len(train_texts), 'best_epoch': res['best_epoch'], 'train_minutes': round(minutes, 1),
           'max_memory_gb': res['info'].get('max_memory_gb')}
    if not full:
        val_probs = res['val_probs']
        vp = va[['id', 'label', 'lang', 'origin'] + [c for c in va.columns if c.startswith('fen_')]].copy()
        vp['prediction'] = probs_to_labels(val_probs)
        vp[[f'p_{label}' for label in LABELS]] = val_probs
        vp.to_csv(out_dir / 'val_predictions.csv', index=False)
        metrics = classification_metrics(vp['label'], vp['prediction'])
        summary = summarize(vp, val_probs)
        (out_dir / 'metrics.json').write_text(json.dumps({
            'summary': summary, 'report': metrics['report'], 'confusion_matrix': metrics['confusion_matrix'].tolist(),
            'by_lang': accuracy_by_group(vp, group_col='lang').to_dict(orient='records'),
            'by_origin': accuracy_by_group(vp, group_col='origin').to_dict(orient='records'),
            'by_phenomenon': accuracy_by_phenomenon(vp).to_dict(orient='records')}, indent=2, default=float),
            encoding='utf-8')
        row.update({k: round(v, 4) for k, v in summary.items()})
        log(f'[{run_id}] VAL accuracy={summary["val_accuracy"]:.4f} macroF1={summary["val_macro_f1"]:.4f} ' +
            ' '.join(f'{k[4:]}={v:.3f}' for k, v in summary.items()
                     if k.startswith('val_') and k not in ('val_accuracy', 'val_macro_f1')))

    runs_file = REPORTS_DIR / 'experiment_runs.csv'
    runs = pd.read_csv(runs_file) if runs_file.exists() else pd.DataFrame()
    if len(runs):
        runs = runs[runs['run_id'] != run_id]
    pd.concat([runs, pd.DataFrame([row])], ignore_index=True).to_csv(runs_file, index=False)

    if save_model:
        model_dir = MODELS_DIR / run_id
        if exp['kind'] == 'rnn':
            import torch
            model_dir.mkdir(parents=True, exist_ok=True)
            torch.save({'state_dict': res['model'].state_dict(), 'itos': res['vocab'].itos, 'config': cfg.to_dict()},
                       model_dir / 'bigru.pt')
        else:
            from .train_transformer import save_model as save_hf
            save_hf(res['model'], res['tokenizer'], model_dir, half=True)
        log(f'[{run_id}] modelo guardado en {model_dir}')
    log_file.close()
    del res
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return row
