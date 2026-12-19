import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FV = os.path.join(ROOT, "fairvlmed_finetune")
PLACEHOLDERS = (r"\b(PERSON|DATE_TIME|LOCATION|NRP|PHONE_NUMBER|EMAIL_ADDRESS|URL|ORGANIZATION|Institution|US_SSN|"
                r"IP_ADDRESS|MEDICAL_LICENSE|CREDIT_CARD|US_DRIVER_LICENSE|US_PASSPORT|US_BANK_NUMBER|IBAN_CODE)\b|"
                r"\b[A-Z]{2,}(?:_[A-Z]{2,})+\b")
NOT_NAMES = {"person", "date_time", "location", "nrp", "n", "a"}
_VOCAB = {}


def _vocab():
    if not _VOCAB:
        import collections
        _VOCAB["dict"] = {w.strip().lower() for w in open("/usr/share/dict/words")}
        a = pd.read_csv(os.path.join(FV, "data", "hf", "ReadMe", "data_summary.csv"), usecols=["note", "use"])
        free = collections.Counter()
        for t in a[a.use.isin(["training", "validation"])].note.astype(str):
            for m in re.finditer(r"(\S*)\s+([a-z][a-z'\-]{2,})\b", " " + t):
                if m.group(1).rstrip(",") not in ("PERSON", "dr.", "dr"):
                    free[m.group(2)] += 1
        _VOCAB["free"] = free
    return _VOCAB


def is_word(w):
    d = _vocab()["dict"]
    return any(x in d for x in (w, w[:-1] if w.endswith("s") else w, w[:-2] if w.endswith(("es", "ed")) else w))


def doctor_names(note):
    names = {m.group(1).lower() for m in re.finditer(r"\bdr\.?\s+([a-z][a-z'\-]+)", note, re.I)}
    for m in re.finditer(r"\bPERSON[ \t]+([a-z][a-z'\-]{2,})\b", note):
        w = m.group(1).lower()
        if not is_word(w) and _vocab()["free"][w] < 3:
            names.add(w)
    return names - NOT_NAMES


def clean_note(note):
    names = doctor_names(note)
    n_tok = len(re.findall(PLACEHOLDERS, note))
    t = re.sub(r"\bPERSON,?\s+md\b", " ", note, flags=re.I)
    t, n_dr = re.subn(r"\bdrs?\.?\s+(?:PERSON\b|[a-z][a-z'\-]+)", " ", t, flags=re.I)
    n_bare = 0
    for nm in names:
        t, k = re.subn(rf"\b{re.escape(nm)}\b", " ", t, flags=re.I)
        n_bare += k
    t = re.sub(PLACEHOLDERS, " ", t)
    t = re.sub(r"\(\s*[/,;:]?\s*\)", " ", t)
    t = re.sub(r"[ \t]+([,.;:)])", r"\1", t)
    t = re.sub(r"([,;:])(\s*\1)+", r"\1", t)
    t = re.sub(r"[ \t]{2,}", " ", t).strip()
    return t, dict(tokens_removed=n_tok, dr_names_removed=n_dr, bare_names_removed=n_bare, distinct_names=len(names))
