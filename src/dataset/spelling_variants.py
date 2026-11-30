"""Attested alternate Romanized-Hindi spellings for causal tokenization controls.

Two respelling directions are supported:

- ``compressed``: schwa-dropped / clipped spellings common in informal typed
  Hinglish (``nahi`` -> ``nhi``, ``hai`` -> ``hy``, ``accha`` -> ``acha``).
- ``expanded``: the reverse mapping, restoring fuller spellings.

Only spellings present in the versioned Hindi lexicon are used, so respelling
preserves the measured CMI of the text. English words and neutral tokens are
never touched. Spellings that collide with common English words (``or``,
``to``, ``do``, ``is``, ``us`` ...) are deliberately excluded.
"""

from __future__ import annotations

import re

from metrics.cmi import classify_token

_WORD_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")

# compressed -> expanded canonical spelling
EXPANDED_SPELLINGS: dict[str, str] = {
    # negation / copula / auxiliaries
    "nhi": "nahi", "nhin": "nahin", "hy": "hai", "hn": "hain",
    "hga": "hoga", "hgi": "hogi", "hgiye": "hogiye",
    # pronouns / determiners
    "mra": "mera", "mri": "meri", "mre": "mere", "tra": "tera",
    "tri": "teri", "tre": "tere", "hmra": "hamara", "hmri": "hamari",
    "tmra": "tumhara", "tmri": "tumhari", "inki": "inki",
    "isk": "iska", "iski": "iski", "mnko": "mujhko", "tm": "tum",
    "sb": "sab", "sbhi": "sabhi",
    # wh-words / interrogatives
    "kyon": "kyun", "kyu": "kyun", "kitna": "kitna",
    "kitni": "kitni", "kitne": "kitne", "kaunse": "kaunse", "kisko": "kisko",
    "kiski": "kiski", "kiske": "kiske", "kisne": "kisne",
    # common verbs / verb endings
    "kr": "kar", "kre": "kare", "kro": "karo", "krna": "karna",
    "krne": "karne", "krt": "karta", "krti": "karti", "krte": "karte",
    "gya": "gaya", "gyi": "gayi", "gye": "gaye", "rha": "raha",
    "rhi": "rahi", "rhe": "rahe", "skta": "sakta", "skti": "sakti",
    "skte": "sakte", "pde": "pade", "pdega": "padega", "pdegi": "padegi",
    "chahie": "chahiye", "mil": "mil", "pna": "pana", "ln": "len",
    # adverbs / quantifiers / connectives
    "mn": "mein", "sbse": "sabse", "bht": "bahut",
    "jyada": "zyada", "acha": "accha", "achi": "acchi",
    "khas": "khaas", "bhot": "bohot", "thodaa": "thoda", "thodi": "thodi",
    "poora": "poora", "ahista": "aahista",
    "magr": "magar", "phr": "phir", "dobr": "dobara",
    "yhn": "yahan", "whn": "wahan", "matlb": "matlab",
    "sath": "saath", "phle": "pehle",
    "baad": "baad", "bhale": "bhale", "bhalehi": "bhalehi",
    # nouns / adjectives (attested chat spellings)
    "insan": "insaan", "shehr": "sheher", "shahr": "shahar",
    "kitab": "kitaab", "kemat": "keemat",
    "qemat": "qeemat", "hajar": "hazaar",
    "bura": "bura", "naya": "naya", "nayi": "nayi", "naye": "naye",
    "purana": "purana", "purani": "purani", "purane": "purane", "sahi": "sahi", "galat": "galat",
    "jaldi": "jaldi", "tez": "tez", "roz": "roz", "kabhi": "kabhi",
    "hamesha": "hamesha", "aksar": "aksar", "aam": "aam", "ek": "ek", "paanch": "paanch",
    "chhah": "chhah", "saat": "saat", "aath": "aath", "nau": "nau",
    "das": "das", "lakh": "lakh", "paisa": "paisa", "paise": "paise",
    "rupaye": "rupaye", "din": "din", "maheena": "mahina", "hafte": "hafte",
    "aaj": "aaj", "parso": "parso", "kal": "kal", "abhi": "abhi",
    "aajkal": "aajkal", "ab": "ab", "tab": "tab",
    "bhi": "bhi", "hi": "hi",
    # imperatives / polite forms
    "bnao": "banao", "btado": "batao", "btaiye": "bataiye",
    "kijiye": "kijiye", "dijiye": "dijiye", "lijiye": "lijiye",
    "samjho": "samjho", "socho": "socho", "likho": "likho", "bolo": "bolo",
    "sunao": "sunao", "dekho": "dekho", "milao": "milao", "janao": "janao",
    "padh": "padh", "suno": "suno", "jao": "jao", "aao": "aao", "kaho": "kaho", "gino": "gino",
    # second-tier attested variants (schwa-clipped chat spellings)
    "jese": "jaise", "krke": "karke", "nam": "naam",
    "wesa": "waisa", "wesi": "waisi", "wese": "waise",
    "esa": "aise", "esi": "aisi", "ese": "aise",
    "sara": "saara", "sare": "saare", "bahot": "bahut",
    # high-frequency function-word compressed spellings (attested informal
    # Romanized Hinglish); all forms are in the versioned Hindi lexicon so
    # respelling preserves measured CMI.
    "wo": "woh", "agr": "agar", "konsa": "kaunsa", "bare": "baare",
    "ap": "aap", "tezab": "tezaab", "mehman": "mehmaan", "rup": "roop",
    "duran": "dauran", "likh": "likho", "ye": "yeh",
    # lengthened alternants (more subword tokens at equal CMI)
    "tarika": "tareeka",
}

# Drop self-maps and digit-suffixed accidental duplicates defensively.
EXPANDED_SPELLINGS = {
    k: v for k, v in EXPANDED_SPELLINGS.items()
    if k != v and k.isalpha() and v.isalpha()
}
COMPRESSED_SPELLINGS: dict[str, str] = {
    expanded: compressed for compressed, expanded in EXPANDED_SPELLINGS.items()
}


def respell(text: str, direction: str) -> str:
    """Respell Hindi-classified word tokens; leave everything else untouched.

    ``direction`` is ``"compressed"`` or ``"expanded"``. Casing of the first
    letter is preserved for sentence-initial tokens.
    """
    if direction == "compressed":
        table = COMPRESSED_SPELLINGS
    elif direction == "expanded":
        table = EXPANDED_SPELLINGS
    else:
        raise ValueError("direction must be 'compressed' or 'expanded'")

    def _replace(match: re.Match[str]) -> str:
        word = match.group(0)
        low = word.lower()
        if classify_token(low) != "hindi" or low not in table:
            return word
        repl = table[low]
        if word[:1].isupper():
            repl = repl[:1].upper() + repl[1:]
        return repl

    return _WORD_RE.sub(_replace, text)
