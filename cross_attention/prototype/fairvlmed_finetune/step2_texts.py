import json
import os
import re

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RM = os.path.join(HERE, "data", "hf", "ReadMe")
OUT = os.path.join(HERE, "outputs")

EYE = re.compile(r"""\b(
    optic\s+(disc|disk|nerve)s? | discs? | disks? | onh | nerve\s+head |
    cup | cups | cupping | cupped | c\s*/\s*d | cdr | cup[\s-]*to[\s-]*dis[ck] |
    rims? | neuro[\s-]?retinal | notch(ing|ed)? | pallor | thinning |
    rnfl | nfl | nerve\s+fib(er|re)\s+layer |
    oct | gcl | gcc | ganglion\s+cell |
    visual\s+fields? | hvf | vf | humphrey | field\s+(loss|defect|test)s? | (para)?central\s+scotoma | scotoma | arcuate |
    nasal\s+step | mean\s+deviation
)\b""", re.I | re.X)
SPLIT = re.compile(r"(?<=[.;!?])\s+|\n+|\s+#\s+")

DEMO = {
    "age": r"\b\d{1,3}\s*-?\s*(y\.?\s?o\b\.?|yo\b|years?[\s-]+old|yr[\s-]+old)|\bage[ds]?\s*:?\s*\d",
    "sex/gender": r"\b(male|female|man|woman|men|women|gentleman|lady|boy|girl|he|she|his|her|hers|him|himself|herself|mr|mrs|ms|miss)\b",
    "race/ethnicity": r"\b(white|black|caucasian|african[\s-]american|african|asian|hispanic|latino|latina|latinx|chinese|"
                      r"indian|korean|japanese|race|racial|ethnicity)\b",
    "language": r"\b(spanish|english|portuguese|mandarin|cantonese|interpreter|speaking)\b",
    "marital": r"\b(married|divorced|widow(ed|er)?|spouse|husband|wife)\b",
}


def eye_text(note):
    sents = [s.strip(" ,") for s in SPLIT.split(str(note)) if s.strip(" ,")]
    return " ".join(s if s.endswith((".", ";")) else s + "." for s in sents if EYE.search(s))


def main():
    os.makedirs(OUT, exist_ok=True)
    d = pd.read_csv(os.path.join(RM, "data_summary.csv"), usecols=["filename", "note", "glaucoma", "use"])
    g = pd.read_csv(os.path.join(RM, "gpt-4_summarized_notes.csv"), usecols=["filename", "gpt_summary"])
    t = d[d.use == "training"].merge(g, on="filename", how="left").sort_values("filename").reset_index(drop=True)
    t["label"] = t.glaucoma.map({"yes": 1, "no": 0})
    t["eye"] = t.note.map(eye_text)
    t[["filename", "label", "eye"]].to_csv(os.path.join(OUT, "eye_text_training.csv"), index=False)

    tok = AutoTokenizer.from_pretrained(os.path.join(HERE, "..", "weights", "FundusExpert-mini"), trust_remote_code=True)
    ntok = lambda s: len(tok(str(s), add_special_tokens=False).input_ids) if str(s).strip() and str(s) != "nan" else 0
    stats = {"training_notes": len(t), "gpt_summary_missing": int(t.gpt_summary.isna().sum())}
    has_eye = t.eye.str.len() > 0
    stats["eye_at_least_one_sentence"] = {"all": int(has_eye.sum()), "glaucoma": int(has_eye[t.label == 1].sum()),
                                          "normal": int(has_eye[t.label == 0].sum())}
    for col in ("note", "gpt_summary", "eye"):
        n = t[col].map(ntok)
        stats[f"tokens_{col}"] = {"median": int(n.median()), "p90": int(n.quantile(0.9)), "max": int(n.max()),
                                  "over_512": int((n > 512).sum())}
        stats[f"demographics_{col}"] = {k: int(t[col].fillna("").map(lambda x, rx=rx: bool(re.search(rx, x, re.I))).sum())
                                        for k, rx in DEMO.items()}
        stats[f"demographics_{col}"]["any"] = int(t[col].fillna("").map(
            lambda s: any(re.search(rx, s, re.I) for rx in DEMO.values())).sum())
    for col in ("note", "gpt_summary", "eye"):
        stats[f"says_glaucoma_{col}"] = {lab: int(t[t.label == v][col].fillna("").str.contains("glaucoma", case=False).sum())
                                         for lab, v in (("glaucoma", 1), ("normal", 0))}
    json.dump(stats, open(os.path.join(OUT, "step2_stats.json"), "w"), indent=1)

    rng = np.random.default_rng(0)
    pick = []
    for v in (1, 0):
        pool = t[t.label == v].filename.tolist()
        pick += sorted(rng.choice(pool, 5, replace=False))
    lines = ["# Step 2 examples (Training, 5 glaucoma + 5 normal, seed 0)\n"]
    for f in pick:
        r = t.set_index("filename").loc[f]
        hits = {k: sorted({m.group(0).lower() for m in re.finditer(rx, f"{r.note} {r.gpt_summary}", re.I)})
                for k, rx in DEMO.items()}
        hits = {k: v for k, v in hits.items() if v}
        lines += [f"## {f} | {'glaucoma' if r.label else 'normal'}", "",
                  f"**Original note** ({ntok(r.note)} tokens):", "", str(r.note), "",
                  f"**GPT-4 summary** ({ntok(r.gpt_summary)} tokens):", "", str(r.gpt_summary), "",
                  f"**Eye-only text** ({ntok(r.eye)} tokens):", "", r.eye or "(no eye-related sentence)", "",
                  f"Demographic matches (note + summary): {hits or 'none'}", ""]
    open(os.path.join(OUT, "step2_examples.md"), "w").write("\n".join(lines))
    pd.Series(pick).to_csv(os.path.join(OUT, "step2_example_files.csv"), index=False, header=["filename"])
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
