"""Heurística ligera para EDA por idioma.

No pretende reemplazar un detector de idioma validado. Se usa para construir
un primer análisis y el split reproducible. Para el análisis final conviene
contrastar/validar el detector sobre una muestra manual.
"""
import re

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
