"""Etiquetado heurístico de fenómenos lingüísticos para el análisis de errores.

El enunciado de la Parte 2 describe reseñas que expresan la opinión de forma
indirecta: ironía/sarcasmo, negaciones de largo alcance, comparaciones,
concesiones con el veredicto al inicio y reseñas que solo describen
consecuencias. Estas reglas NO se usan para entrenar ni para predecir: solo
sirven para agrupar los errores de validación y ver en qué tipo de reseña falla
cada modelo. Son marcadores aproximados (alta precisión, recall incompleto).
"""
import re

_PATTERNS = {
    # "no diría que la batería sea mala", "I wouldn't say", "je ne dirais pas"
    'negacion_larga': [
        r"\bno (?:diría|diria|es que|creo que|puedo decir que|voy a decir que)\b",
        r"\bni (?:siquiera|de lejos)\b",
        r"\b(?:wouldn't|would not|can't|cannot|couldn't) say\b", r"\bit'?s not that\b", r"\bnot that it'?s\b",
        r"\bje ne (?:dirais|dirai|peux pas dire)\b", r"\bce n'est pas que\b", r"\bpas vraiment\b",
        r"\bn[ãa]o (?:diria|é que|e que|posso dizer)\b",
    ],
    # "esperaba bastante más", "el anterior rendía más", "better than my old one"
    'comparacion': [
        r"\besperaba (?:más|mas|bastante|mucho|algo)\b", r"\b(?:que|como) (?:el|la|mi|mis|los|las) (?:anterior|viej[oa]|otr[oa])\b",
        r"\b(?:mejor|peor|más|mas|menos) que (?:el|la|mi|los|las|este|esta|ese|esa)\b",
        r"\bexpected (?:more|better|much)\b", r"\b(?:better|worse|more|less) than\b", r"\bmy (?:old|previous|last) one\b",
        r"\bj'attendais (?:plus|mieux|beaucoup)\b", r"\b(?:mieux|pire|plus|moins) que\b", r"\bmon ancien\b", r"\bl'ancien\b",
        r"\besperava (?:mais|bem mais|muito)\b", r"\b(?:melhor|pior|mais|menos) (?:do )?que\b", r"\bo anterior\b", r"\ba anterior\b",
    ],
    # "lo devolví a la semana", "I returned it", "parei de usar"
    'consecuencia': [
        r"\b(?:lo|la|los|las) devolv(?:í|i)\b", r"\bdevolverl[oa]\b", r"\bdej(?:é|e) de usarl[oa]\b", r"\breembolso\b",
        r"\bvolver(?:í|i)a a comprar\b", r"\blo uso todos los días\b",
        r"\breturned it\b", r"\bsent it back\b", r"\brefund\b", r"\bstopped using\b", r"\bwould buy (?:it )?again\b",
        r"\b(?:je l'ai|on l'a) (?:renvoyé|retourné|rendu)\b", r"\bremboursement\b", r"\barrêté de l'utiliser\b", r"\brachèterais\b",
        r"\bdevolvi\b", r"\bparei de usar\b", r"\bcompraria de novo\b",
    ],
    # "qué maravilla... se rompió", "Ótimo mesmo", "great, just great"
    'ironia_marcador': [
        r"\bqué (?:maravilla|bien|genial|suerte)\b", r"\b(?:genial|perfecto|maravilloso),? (?:de verdad|eh)\b", r"\bclaro que sí\b", r"\bcómo no\b",
        r"\b(?:just|oh|so) (?:great|perfect|wonderful|fantastic)\b", r"\bwhat a (?:great|wonderful|fantastic|perfect)\b", r"\byeah,? right\b",
        r"\bquelle (?:belle|bonne|merveille)\b", r"\bgénial,? vraiment\b", r"\bbravo\b", r"\bparfait,? vraiment\b",
        r"\b(?:ótimo|otimo|maravilha) mesmo\b", r"\bque (?:ótima|otima|maravilha|beleza)\b", r", né\b",
    ],
    # "no sé si me la quedo", "mixed feelings", "fico na dúvida"
    'duda_cierre': [
        r"\bno s(?:é|e) si\b", r"\btengo dudas\b", r"\bsigo con dudas\b", r"\bsentimientos encontrados\b", r"\bni tan bueno ni tan malo\b",
        r"\bno termino de decidir\b", r"\bme quedo pensando\b",
        r"\bmixed feelings\b", r"\bnot sure\b", r"\bcan'?t decide\b", r"\bstill (?:can't|don't) (?:decide|know)\b", r"\bon the fence\b",
        r"\bje ne sais pas\b", r"\bpartagée?\b", r"\bj'hésite\b", r"\bmitigée?\b",
        r"\bn[ãa]o sei se\b", r"\bfico na d[úu]vida\b", r"\bainda n[ãa]o (?:sei|decidi)\b", r"\bdividid[oa]\b",
    ],
    # conectores de contraste / concesión
    'contraste': [
        r"\b(?:pero|aunque|sin embargo|aun así|aún así|eso sí|no obstante|con todo)\b",
        r"\b(?:but|although|though|however|still|even so|that said)\b",
        r"\b(?:mais|pourtant|cependant|quand même|par contre|toutefois)\b",
        r"\b(?:mas|porém|porem|no entanto|mesmo assim|contudo|embora)\b",
    ],
}

_COMPILED = {k: re.compile('|'.join(v), flags=re.IGNORECASE) for k, v in _PATTERNS.items()}
PHENOMENA = list(_PATTERNS)


def tag_phenomena(text):
    """Devuelve el conjunto de fenómenos heurísticos presentes en el texto."""
    return {name: bool(rx.search(str(text))) for name, rx in _COMPILED.items()}


def add_phenomena_columns(df, text_col='text', prefix='fen_'):
    tags = df[text_col].map(tag_phenomena)
    out = df.copy()
    for name in PHENOMENA:
        out[prefix + name] = tags.map(lambda d, n=name: d[n])
    return out
