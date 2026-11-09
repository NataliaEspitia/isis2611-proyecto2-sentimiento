"""Detección de idioma y de code-switching para el análisis por subgrupos.

Dos herramientas:

1. ``estimate_language``: la heurística ligera original (palabras funcionales).
   Se conserva SOLO porque el split fijo de validación se estratificó con ella
   (``label|estimate_language``); sirve para regenerar y verificar ese split.
   Como detector es poco confiable: confunde portugués y francés con "es-en".

2. ``LanguageAnalyzer``: detector usado en todo el análisis.
   * Idioma dominante: ``lingua`` restringido a {es, en, pt, fr} sobre el texto
     completo (muy preciso para textos de varias oraciones).
   * Cambio de idioma entre oraciones: se detecta el idioma de cada oración con
     al menos 4 palabras y confianza >= 0.9.
   * Cambio de idioma dentro de la oración (Spanglish): proporción de palabras
     "exclusivas" de otro idioma. Los vocabularios se construyen con el propio
     train (documentos con idioma dominante de alta confianza): una palabra es
     exclusiva del inglés si aparece en >= 3 reseñas inglesas y en a lo sumo el
     0.3 % de las reseñas de cada otro idioma. Se comparan las palabras sin
     tildes para que el portugués escrito sin acentos no parezca español.

   Grupo final: es, en, pt, fr, es-en (code-switching español-inglés) y mixto
   (otras mezclas por oración, p. ej. español->francés).
"""
import collections
import re
import unicodedata

import pandas as pd

# --------------------------------------------------------------------------------------
# 1) Heurística original (solo para reproducir el split fijo)
# --------------------------------------------------------------------------------------
SPANISH = {'el','la','los','las','de','que','y','en','un','una','es','muy','pero','para','con','lo','me','se','no','por','del','al','este','esta','llegó','compré','producto'}
ENGLISH = {'the','and','is','it','i','a','to','of','for','this','but','with','was','my','not','on','very','bought','product','works','got'}
PORTUGUESE = {'o','a','os','as','de','que','e','em','um','uma','é','muito','mas','para','com','não','por','do','da','produto','comprei'}
FRENCH = {'le','la','les','de','des','et','en','un','une','est','très','mais','pour','avec','pas','du','je','produit','acheté'}


def _tokens(text):
    return re.findall(r"[a-záéíóúüñçàâêîôûëïüœ']+", str(text).lower())


def estimate_language(text):
    ts = _tokens(text)
    counts = {
        'es': sum(t in SPANISH for t in ts),
        'en': sum(t in ENGLISH for t in ts),
        'pt': sum(t in PORTUGUESE for t in ts),
        'fr': sum(t in FRENCH for t in ts),
    }
    if counts['es'] >= 2 and counts['en'] >= 2 and abs(counts['es'] - counts['en']) <= max(3, 0.75 * max(counts['es'], counts['en'])):
        return 'es-en'
    best = max(counts, key=counts.get)
    if counts[best] == 0:
        s = str(text).lower()
        if re.search(r'[ñ¿¡]', s): return 'es'
        if re.search(r'[çãõ]', s): return 'pt'
        if re.search(r'[œàâêîôûëï]', s): return 'fr'
        return 'unknown'
    return best


# --------------------------------------------------------------------------------------
# 2) Detector principal
# --------------------------------------------------------------------------------------
LANGS = ('es', 'en', 'pt', 'fr')
LANG_GROUPS = ['es', 'en', 'pt', 'fr', 'es-en', 'mixto']
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)
_SENT = re.compile(r"(?<=[.!?])\s+")


def _strip_accents(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))


def _words(text):
    return [_strip_accents(w.lower()) for w in _WORD.findall(str(text))]


class LanguageAnalyzer:
    def __init__(self, min_conf_lexicon=0.95, min_df=3, max_other_rate=0.003, cs_share=0.03, cs_share_en_main=0.05,
                 sent_min_words=4, sent_min_conf=0.9):
        from lingua import Language, LanguageDetectorBuilder

        self._lmap = {Language.SPANISH: 'es', Language.ENGLISH: 'en', Language.PORTUGUESE: 'pt', Language.FRENCH: 'fr'}
        self._detector = (LanguageDetectorBuilder.from_languages(*self._lmap)
                          .with_preloaded_language_models().build())
        self.min_conf_lexicon = min_conf_lexicon
        self.min_df = min_df
        self.max_other_rate = max_other_rate
        self.cs_share = cs_share
        self.cs_share_en_main = cs_share_en_main
        self.sent_min_words = sent_min_words
        self.sent_min_conf = sent_min_conf
        self.doc_freq = None
        self.n_docs = None

    # ---- idioma dominante -------------------------------------------------------------
    def dominant(self, texts):
        res = self._detector.compute_language_confidence_values_in_parallel([str(t) for t in texts])
        return [self._lmap[r[0].language] for r in res], [float(r[0].value) for r in res]

    # ---- vocabularios exclusivos (solo con train) ---------------------------------------
    def fit(self, texts):
        main, conf = self.dominant(texts)
        self.doc_freq = {lang: collections.Counter() for lang in LANGS}
        self.n_docs = {lang: 0 for lang in LANGS}
        for text, lang, c in zip(texts, main, conf):
            if c >= self.min_conf_lexicon:
                self.doc_freq[lang].update(set(_words(text)))
                self.n_docs[lang] += 1
        self._exclusive = {lang: self._exclusive_vocab(lang) for lang in LANGS}
        return self

    def _exclusive_vocab(self, lang):
        out = set()
        for w, f in self.doc_freq[lang].items():
            if f < self.min_df:
                continue
            if all(self.doc_freq[o][w] / max(self.n_docs[o], 1) <= self.max_other_rate for o in LANGS if o != lang):
                out.add(w)
        return out

    def _share(self, words, lang):
        return sum(w in self._exclusive[lang] for w in words) / max(len(words), 1)

    # ---- detección por oración ----------------------------------------------------------
    def _sentence_languages(self, texts):
        sents = [(i, s) for i, t in enumerate(texts) for s in _SENT.split(str(t)) if len(_WORD.findall(s)) >= self.sent_min_words]
        langs = [set() for _ in texts]
        if sents:
            main, conf = self.dominant([s for _, s in sents])
            for (i, _), lang, c in zip(sents, main, conf):
                if c >= self.sent_min_conf:
                    langs[i].add(lang)
        return langs

    def transform(self, texts):
        if self.doc_freq is None:
            raise RuntimeError('Llamar fit(train_texts) antes de transform().')
        texts = [str(t) for t in texts]
        main, conf = self.dominant(texts)
        sent_langs = self._sentence_languages(texts)
        rows = []
        for text, m, c, sl in zip(texts, main, conf, sent_langs):
            words = _words(text)
            sh = {lang: self._share(words, lang) for lang in LANGS}
            if len(sl) >= 2:
                group = 'es-en' if sl <= {'es', 'en'} else 'mixto'
            elif m == 'es' and sh['en'] >= self.cs_share:
                group = 'es-en'
            elif m == 'en' and sh['es'] >= self.cs_share_en_main:
                group = 'es-en'
            else:
                group = m
            rows.append({'lang_main': m, 'lang_conf': c, 'share_en': sh['en'], 'share_es': sh['es'],
                         'sentence_langs': '+'.join(sorted(sl)), 'lang': group})
        return pd.DataFrame(rows)


def add_language_columns(train_df, other_dfs=(), text_col='text'):
    """Ajusta el detector con train y añade columnas de idioma a train y a otros DataFrames."""
    analyzer = LanguageAnalyzer().fit(train_df[text_col].tolist())
    outs = []
    for df in (train_df, *other_dfs):
        info = analyzer.transform(df[text_col].tolist())
        info.index = df.index
        outs.append(pd.concat([df, info], axis=1))
    return analyzer, outs
