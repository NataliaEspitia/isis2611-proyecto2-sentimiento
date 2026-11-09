"""Registro de experimentos: cada entrada fija completamente modelo, hiperparámetros y datos.

Convención de nombres:
    E0  línea base profunda desde cero (BiGRU)
    E1  transferencia de aprendizaje con XLM-RoBERTa base
    E2  selección de modelo / hiperparámetros sin aumentación
    E3  efecto aislado de la aumentación (mismo modelo y config que su control)
    E4  ajuste dirigido por el análisis de errores
    E5  modelo final
"""

XLMR_BASE = dict(model_name='FacebookAI/xlm-roberta-base', lr=2e-5, epochs=4, batch_size=16, warmup_ratio=0.1,
                 weight_decay=0.01, max_length=256)
MDEBERTA = dict(model_name='microsoft/mdeberta-v3-base', lr=2e-5, epochs=4, batch_size=16, warmup_ratio=0.1,
                weight_decay=0.01, max_length=256)
XLMR_LARGE = dict(model_name='FacebookAI/xlm-roberta-large', lr=1e-5, epochs=4, batch_size=16, warmup_ratio=0.1,
                  weight_decay=0.01, max_length=256, freeze_embeddings=True, gradient_checkpointing=True,
                  eval_batch_size=32)

EXPERIMENTS = {
    # ---------------- E0: baseline desde cero ----------------
    'E0_bigru': dict(kind='rnn', cfg=dict()),

    # ---------------- E1: transferencia multilingüe ----------------
    'E1_xlmr_base': dict(kind='transformer', cfg=dict(XLMR_BASE)),

    # ---------------- E2: modelo e hiperparámetros (sin aumentación) ----------------
    'E2_mdeberta_base': dict(kind='transformer', cfg=dict(MDEBERTA)),
    'E2_xlmr_large': dict(kind='transformer', cfg=dict(XLMR_LARGE)),
    'E2_xlmr_base_lr3e-5': dict(kind='transformer', cfg=dict(XLMR_BASE, lr=3e-5)),
    'E2_xlmr_base_frozenemb': dict(kind='transformer', cfg=dict(XLMR_BASE, freeze_embeddings=True)),

    # ---------------- E3: aumentación (control = E1_xlmr_base, misma config) ----------------
    'E3_xlmr_base_translate': dict(kind='transformer', cfg=dict(XLMR_BASE), augment=['translate']),
    'E3_xlmr_base_codeswitch': dict(kind='transformer', cfg=dict(XLMR_BASE), augment=['codeswitch']),
    'E3_xlmr_base_noise': dict(kind='transformer', cfg=dict(XLMR_BASE), augment=['noise']),
    'E3_xlmr_base_all': dict(kind='transformer', cfg=dict(XLMR_BASE), augment=['translate', 'codeswitch', 'noise']),
    # control de "más pasos": sin aumentación pero con el doble de épocas (≈ mismos pasos que con aumentación)
    'E3_xlmr_base_ctrl_8ep': dict(kind='transformer', cfg=dict(XLMR_BASE, epochs=8)),
}


def get_experiment(name):
    if name not in EXPERIMENTS:
        raise KeyError(f'Experimento desconocido: {name}. Opciones: {list(EXPERIMENTS)}')
    exp = EXPERIMENTS[name]
    return dict(kind=exp['kind'], cfg=dict(exp['cfg']), augment=list(exp.get('augment', [])),
                aug_options=dict(exp.get('aug_options', {})))
