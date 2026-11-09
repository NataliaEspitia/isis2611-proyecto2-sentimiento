"""Estrategias de aumentación de datos para texto multilingüe.

Todas generan ejemplos sintéticos a partir de reseñas del split de ENTRENAMIENTO y
heredan su etiqueta (la transformación pretende preservar el sentimiento). Cada
ejemplo sintético guarda ``source_id`` para poder (1) excluir cualquier derivado de
validación y (2) auditar las transformaciones.

1. ``translate``  — traducción cruzada con MarianMT (Helsinki-NLP, OPUS-MT).
   Cada reseña monolingüe se traduce a otro idioma del conjunto {es, en, pt, fr}
   elegido al azar. Motivación: el train es ~63 % español, mientras que el
   enunciado advierte que eval tiene otra distribución de idiomas.
2. ``codeswitch`` — code-switching español-inglés sintético: se parte la reseña
   en segmentos (oraciones y cláusulas separadas por comas o conectores) y se
   traduce al inglés una fracción aleatoria de ellos. Solo se aplica a reseñas
   polares porque el code-switching real del train casi nunca es neutral (0.4 %).
   Motivación: es-en duplica su proporción en eval (6.9 %) frente a train (3.4 %).
3. ``noise``      — ruido ortográfico: quitar tildes, errores de tipeo (letra
   duplicada / omitida / intercambiada) y, ocasionalmente, una palabra en otro
   alfabeto, imitando el ruido presente en las reseñas nuevas.

La traducción se hace oración por oración (los modelos OPUS-MT se entrenan con
oraciones; con párrafos largos tienden a omitir frases, lo que podría borrar
justamente el veredicto final).
"""
from __future__ import annotations

import random
import re
import unicodedata

import numpy as np
import pandas as pd

# ---- modelos de traducción (todos Apache-2.0, salvo tc-big-en-pt: CC-BY-4.0) ----
MT_MODELS = {
    ('es', 'en'): 'Helsinki-NLP/opus-mt-es-en',
    ('en', 'es'): 'Helsinki-NLP/opus-mt-en-es',
    ('es', 'fr'): 'Helsinki-NLP/opus-mt-es-fr',
    ('fr', 'es'): 'Helsinki-NLP/opus-mt-fr-es',
    ('en', 'fr'): 'Helsinki-NLP/opus-mt-en-fr',
    ('fr', 'en'): 'Helsinki-NLP/opus-mt-fr-en',
    ('pt', 'en'): 'Helsinki-NLP/opus-mt-ROMANCE-en',
    ('en', 'pt'): 'Helsinki-NLP/opus-mt-tc-big-en-pt',
}
# El modelo en->pt es multilingüe en el lado destino y requiere el token de idioma;
# las reseñas en portugués del train son de variante brasileña ("tô", "pra", "né") -> >>pob<<.
MT_PREFIX = {('en', 'pt'): '>>pob<< '}


def route(src, tgt):
    """Ruta de traducción: directa si existe el modelo; si no, pivote por inglés."""
    if (src, tgt) in MT_MODELS:
        return [(src, tgt)]
    return [(src, 'en'), ('en', tgt)]


_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')


def split_sentences(text):
    return [s for s in _SENT_SPLIT.split(str(text).strip()) if s]


class MarianTranslator:
    """Traductor por lotes con caché de modelos cargados (uno a la vez en GPU)."""

    def __init__(self, device=None, batch_size=64, num_beams=2, max_new_tokens=200):
        import torch

        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self._loaded = (None, None, None)

    def _load(self, pair):
        if self._loaded[0] == pair:
            return self._loaded[1], self._loaded[2]
        from transformers import MarianMTModel, MarianTokenizer

        name = MT_MODELS[pair]
        if self._loaded[1] is not None:
            del self._loaded
            self.torch.cuda.empty_cache()
        tok = MarianTokenizer.from_pretrained(name)
        model = MarianMTModel.from_pretrained(name).to(self.device).eval()
        if self.device == 'cuda':
            model = model.half()
        self._loaded = (pair, tok, model)
        return tok, model

    def translate_pair(self, sentences, pair):
        tok, model = self._load(pair)
        prefix = MT_PREFIX.get(pair, '')
        order = np.argsort([len(s) for s in sentences])[::-1]
        out = [None] * len(sentences)
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            batch = [prefix + sentences[i] for i in idx]
            enc = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=256).to(self.device)
            with self.torch.no_grad():
                gen = model.generate(**enc, num_beams=self.num_beams, max_length=self.max_new_tokens)
            for i, txt in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                out[i] = txt
        return out

    def translate(self, sentences, src, tgt):
        current = list(sentences)
        for pair in route(src, tgt):
            current = self.translate_pair(current, pair)
        return current


def translate_documents(translator, docs, src_langs, tgt_langs, log=print):
    """Traduce documentos (lista de str) oración por oración, agrupando por par de idiomas."""
    results = [None] * len(docs)
    df = pd.DataFrame({'doc': range(len(docs)), 'src': src_langs, 'tgt': tgt_langs})
    for (src, tgt), g in df.groupby(['src', 'tgt']):
        sents, owners = [], []
        for d in g['doc']:
            ss = split_sentences(docs[d])
            sents.extend(ss)
            owners.extend([d] * len(ss))
        log(f'  traduciendo {src}->{tgt}: {len(g)} reseñas, {len(sents)} oraciones, ruta={route(src, tgt)}')
        trans = translator.translate(sents, src, tgt)
        buckets = {}
        for d, t in zip(owners, trans):
            buckets.setdefault(d, []).append(t.strip())
        for d, parts in buckets.items():
            results[d] = ' '.join(parts)
    return results


# --------------------------------------------------------------------------------------
# 1) Traducción cruzada
# --------------------------------------------------------------------------------------
def make_translation_aug(train_df, translator, seed=0, langs=('es', 'en', 'pt', 'fr'), log=print):
    """Una traducción por reseña monolingüe, a un idioma destino aleatorio distinto del original."""
    rng = random.Random(seed)
    src = train_df[train_df['lang'].isin(langs)].copy()
    src['tgt'] = [rng.choice([l for l in langs if l != s]) for s in src['lang']]
    texts = translate_documents(translator, src['text'].tolist(), src['lang'].tolist(), src['tgt'].tolist(), log)
    return pd.DataFrame({'source_id': src['id'].values, 'text': texts, 'label': src['label'].values,
                         'aug_type': 'translate', 'src_lang': src['lang'].values, 'tgt_lang': src['tgt'].values})


# --------------------------------------------------------------------------------------
# 2) Code-switching sintético español-inglés
# --------------------------------------------------------------------------------------
_CLAUSE_SPLIT = re.compile(r'(?<=[,;:])\s+|\s+(?=(?:pero|aunque|porque|y la|y el|y me|sin embargo|así que|ya que)\b)',
                           flags=re.IGNORECASE)


def split_segments(text):
    segs = []
    for sent in split_sentences(text):
        segs.extend(s for s in _CLAUSE_SPLIT.split(sent) if s and s.strip())
    return segs


def _match_surface(original, translated):
    """Ajusta mayúscula inicial y puntuación final del segmento traducido a las del original.

    OPUS-MT traduce cada segmento como si fuera una oración completa ("Because I needed ...");
    dentro de una oración mezclada debe continuar en minúscula y conservar la coma original.
    """
    t = translated.strip()
    o = original.strip()
    if not t or not o:
        return t
    if o[0].islower() and t[:2] != 'I ' and t[:2] != "I'":
        t = t[0].lower() + t[1:]
    end_o = o[-1] if o[-1] in '.,;:!?' else ''
    t = t.rstrip('.,;:!?')
    return t + end_o


def make_codeswitch_aug(train_df, translator, n=3000, frac_range=(0.3, 0.6), seed=0, log=print):
    """Toma reseñas polares en español (y algunas en inglés) y traduce una fracción de sus segmentos."""
    rng = random.Random(seed)
    pool_es = train_df[(train_df['lang'] == 'es') & (train_df['label'] != 'neutral')]
    pool_en = train_df[(train_df['lang'] == 'en') & (train_df['label'] != 'neutral')]
    n_en = n // 5
    chosen = pd.concat([pool_es.sample(min(n - n_en, len(pool_es)), random_state=seed),
                        pool_en.sample(min(n_en, len(pool_en)), random_state=seed)])
    plans, to_translate = [], {('es', 'en'): [], ('en', 'es'): []}
    for _, row in chosen.iterrows():
        segs = split_segments(row['text'])
        src = row['lang']
        tgt = 'en' if src == 'es' else 'es'
        k = max(1, round(rng.uniform(*frac_range) * len(segs)))
        picked = set(rng.sample(range(len(segs)), min(k, len(segs))))
        plan = []
        for j, seg in enumerate(segs):
            if j in picked:
                plan.append(('T', len(to_translate[(src, tgt)])))
                to_translate[(src, tgt)].append(seg)
            else:
                plan.append(('K', seg))
        plans.append((row, (src, tgt), plan))
    translated = {}
    for pair, segs in to_translate.items():
        if segs:
            log(f'  code-switching {pair[0]}->{pair[1]}: {len(segs)} segmentos')
            translated[pair] = translator.translate(segs, *pair)
    rows = []
    for row, pair, plan in plans:
        segs_orig = split_segments(row['text'])
        parts = [_match_surface(segs_orig[j], translated[pair][v]) if kind == 'T' else v
                 for j, (kind, v) in enumerate(plan)]
        text = ' '.join(p.strip() for p in parts)
        rows.append({'source_id': row['id'], 'text': text, 'label': row['label'], 'aug_type': 'codeswitch',
                     'src_lang': row['lang'], 'tgt_lang': 'es-en'})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 3) Ruido ortográfico
# --------------------------------------------------------------------------------------
_FOREIGN = ['ни', 'да', 'и', 'не', 'что', 'это']   # palabras cirílicas cortas como las vistas en el train
_LETTERS = 'abcdefghijklmnopqrstuvwxyz'


def strip_accents(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', text) if not unicodedata.combining(c)).replace('̃', '')


def add_typos(text, rng, word_prob=0.04):
    words = text.split(' ')
    out = []
    for w in words:
        letters = [i for i, c in enumerate(w) if c.isalpha()]
        if len(letters) >= 4 and rng.random() < word_prob:
            op = rng.choice(['dup', 'drop', 'swap'])
            i = rng.choice(letters[1:-1])
            if op == 'dup':
                w = w[:i] + w[i] + w[i:]
            elif op == 'drop':
                w = w[:i] + w[i + 1:]
            elif i + 1 < len(w) and w[i + 1].isalpha():
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    return ' '.join(out)


def make_noise_aug(train_df, frac=0.3, seed=0, p_strip=0.5, p_foreign=0.15):
    rng = random.Random(seed)
    src = train_df.sample(frac=frac, random_state=seed)
    rows = []
    for _, row in src.iterrows():
        text = row['text']
        if rng.random() < p_strip:
            text = strip_accents(text)
        text = add_typos(text, rng)
        if rng.random() < p_foreign:
            words = text.split(' ')
            pos = rng.randrange(1, max(2, len(words)))
            words.insert(pos, rng.choice(_FOREIGN))
            text = ' '.join(words)
        rows.append({'source_id': row['id'], 'text': text, 'label': row['label'], 'aug_type': 'noise',
                     'src_lang': row['lang'], 'tgt_lang': row['lang']})
    return pd.DataFrame(rows)
