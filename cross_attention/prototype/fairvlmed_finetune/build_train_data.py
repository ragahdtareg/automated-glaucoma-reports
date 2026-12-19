import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
sys.path.insert(0, HERE)
from step2_texts import DEMO

DESCRIBE = "Describe the optic disc in this fundus image."
Q_CD = "What is the cup-to-disc ratio of this optic disc?"
Q_RIM = "Is there neuroretinal rim thinning? Answer yes, no, or not visible."
Q_NOTCH = "Is there a notch or disc haemorrhage? Answer yes, no, or not visible."

DISC = re.compile(r"""\b(cups?|cupping|cupped|c\s*/\s*d|cdr|cup[\s-]*(to|/)[\s-]*dis[ck]|rims?|neuro[\s-]?retinal|
    notch(ing|ed|es)?|dh|drance|disc\s+hem\w*|disc\s+heme|splinter|pallor|pale|onh|nerve\s+head|optic\s+(nerves?|dis[ck]s?)|
    (large|small|big|healthy|cupped|pink|pale|tilted|crowded)\s+(optic\s+)?nerves?|dis[ck]s?|peri[\s-]?papillary|ppa|beta[\s-]zone|tilted|saucerized|excavat\w*)\b""", re.I | re.X)
OFF = re.compile(r"""\b(oct|rnfl|nfl|gcl|gcc|ganglion|fib(er|re)\s+layer|hvf|vf|visual\s+fields?|fields?|humphrey|scotoma|
    iop|tmax|t\s*max|tgoal|target|pressures?|mmhg|gat|cct|pachy\w*|gonio\w*|angles?|drops|gtt|qhs|bid|tid|qd|daily|
    latanoprost|timolol|cosopt|combigan|xalatan|lumigan|travatan|brimonidine|dorzolamide|rhopressa|vyzulta|diamox|
    surgery|trab\w*|tube|slt|alt|laser|phaco|iol|cataract|exam\s+performed|performed|photos?|imaging|stereo|
    rtc|return|f/?u|follow|monitor|repeat|recheck|discussed|discussion|risks?|counsel\w*|precautions|ordered|obtain\w*|
    dilat\w*|dfe|refraction|glasses|retina\w*|macula\w*|vitreous|cornea\w*|lens|lid|lids|eyelid|arcuate|nasal\s+step|defects?|losses|fixation|artifact|reliab\w*|peroneal|pit|syndrome|tomography|apd|headache|mother|father|family|fhx|
    swelling|edema|hemangioma|formulation)\b""", re.I | re.X)
DIAG = re.compile(r"""\b(primary\s+)?(open[\s-]angle|angle[\s-]closure|normal[\s-]tension|low[\s-]tension|pigmentary|
    pseudo[\s-]?exfoliati\w*|neovascular|juvenile|chronic|early|moderate|advanced|severe|mild|indeterminate)?\s*
    (glaucoma|glaucomatous|glc)\b(\s+suspect)?|\b(glaucoma|glc)\b|\bglaucomatous\b|
    \b(suspects?|suspected|suspicion|suspicious|susp|r/o|rule\s+out|concern(ing)?\s+for|consistent\s+with|c/w|
    likely|probably|possible|possibly|physiologic(al)?|pathologic(al)?|benign|stage|staging|diagnos\w*|impression|assessment|
    mixed\s+mechanism|poag|pacg|pacs|pac|ntg|oht|nvg|pxg|pxf|pdg|joag|cacg|aacg|ocular\s+hypertension|hypertensive|
    (optic\s+)?neuropathy|ion|ischemic|arteritic)\b""", re.I | re.X)
PLACEHOLDER = re.compile(r"DATE_TIME|PERSON|LOCATION|PHONE_NUMBER|EMAIL|Institution|NRP|URL", re.I)
DEMO_ALL = re.compile("|".join(f"(?:{rx})" for rx in DEMO.values()) + r"|\b(age|aged|years?\s+old|y/o)\b", re.I)
CLAUSE = re.compile(r"(?<=[.;!?])\s+|\n+|\s+#\s*|\s*\[\s*|\s+-\s*(?=[a-z(])|\s-(?=[a-z])|^-\s*|\s+\d\.\s+", re.I)
COMMA = re.compile(r",\s*|\s+(?:and|but)\s+(?=(?:oct|hvf|vf|iop|cct|tmax)\b)", re.I)
HEDGE = re.compile(r"\?|\b(question|possible|possibly|probable|cannot|can't|unable|missing|rely|unclear|may|might|vs|context|"
                   r"concern\w*|rule\s+out|r/o|diagnosis|new)\b", re.I)
HIST = re.compile(r"\b(h/o|hx|history|historical|previous(ly)?|prior|past|resolved|initial(ly)?|baseline|was|were|had)\b", re.I)
FINDING = re.compile(r"\d|\b(large|larger|enlarg\w*|increas\w*|incr|high|small|big|asym\w*|symmetric|cupp\w*|deep|shallow|thin\w*|notch\w*|pallor|pale|pink|healthy|sharp|tilted|atroph\w*|ppa|hem\w*|heme|dh|drance|elongated|vertical\w*|inferior|superior|temporal|nasal|intact|full|good|normal|crowded|excavat\w*|saucer\w*|>|<)", re.I)
LEAD = re.compile(r"^(?:[\s\-:>.()&/+#*]|ou\b|evidence\s+of\b|highly\b|high\b|low\b|may\s+just\s+be\b|secondary\s+to\b|ou\s+secondary\s+to\b|including\b|though\b|or\b|but\b|with\b|based\s+on\b|due\s+to\b|because\s+of\b|given\b|for\b|of\b|"
                  r"is\b|was\b|are\b|as\b|by\b|in\b|on\b|the\b|a\b|an\b|to\b|ou\s+(?=\W))+", re.I)
TRAIL = re.compile(r"(?:[\s\-:>(&/]|\bplan|\bplans|\bp|\ba/p|\btoday|\bnow|\band|\bor|\bwith|\bbased\s+on|\bdue\s+to|\bfor|\bof|\bis|\bwas|\bthe|\ba|\bto|\bvs\.?)+$", re.I)

EYE_OD, EYE_OS, EYE_OU = re.compile(r"\b(od|re|right)\b", re.I), re.compile(r"\b(os|le|left)\b", re.I), re.compile(r"\b(ou|both)\b", re.I)
NUM = r"(?:0?\.\d{1,2}|1\.0)"
CD = re.compile(rf"""\b(?:c\s*/\s*d|cdr|cup[\s-]*(?:to|/)[\s-]*dis[ck])(?:\s+ratios?)?\s*(?:of|is|was|are|:|=|-|~)*\s*
    \(?\s*(?P<a>{NUM}(?:\s*-\s*{NUM})?)(?:\s*(?:/|,|\.\s|\s|and|&)\s*(?P<b>{NUM}(?:\s*-\s*{NUM})?))?(?P<eye>\s*(?:ou|od|os|both))?""",
                re.I | re.X)
NEG = r"(?:no|not|without|w/o|neg|negative\s+for|denies|absent|-)\s+(?:\w+\s+){0,3}?"
RIM_YES = re.compile(r"\b(thin\w*|narrow\w*|loss|lost|erosion|eroded|attenuat\w*|focal)\s+(?:\w+\s+){0,2}?rims?\b|"
                     r"\brims?\s+(?:\w+\s+){0,2}?(thin\w*|narrow\w*|loss|erosion|eroded|attenuat\w*)", re.I)
RIM_NO = re.compile(r"\b(healthy|intact|full|good|normal|pink|robust|nice|thick)\s+(?:(?:and|&)\s+\w+\s+)?(?:\w+\s+)?rims?\b|"
                    r"\brims?\s+(?:is\s+|are\s+)?(healthy|intact|full|good|normal|pink|robust)|\bno\s+(?:focal\s+)?rim\s+(thin\w*|loss)",
                    re.I)
NOTCH_KW = r"(?:notch\w*|dh|drance(?:\s+hem\w*)?|dis[ck]\s+hem\w*|dis[ck]\s+heme|splinter\s+hem\w*|(?:optic\s+)?nerve\s+hem\w*|notch/heme)"
NOTCH_NO = re.compile(rf"\b{NEG}{NOTCH_KW}\b", re.I)
NOTCH_ANY = re.compile(rf"\b{NOTCH_KW}\b", re.I)


def clauses(note):
    return [c.strip() for c in CLAUSE.split(str(note)) if c and c.strip(" .,-")]


def tidy(s):
    s = re.sub(r"[ÿ?]+|\bimp\s*:|\bnot\s*$", " ", s, flags=re.I)
    s = re.sub(r"\s+,|,\s*(?=,|$)|\bfor\s*,", ",", re.sub(r"\s+", " ", s))
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\(\s*\)", "", s)
    for _ in range(3):
        s = LEAD.sub("", s).strip()
        s = TRAIL.sub("", s).strip()
    return s.strip(" .,;:-")


def disc_text(note, tok, cap=128):
    kept = []
    parts = []
    for c in clauses(note):
        if DISC.search(c) and OFF.search(c):
            parts += [x for x in COMMA.split(c) if x and x.strip()]
        else:
            parts.append(c)
    for c in parts:
        if not DISC.search(c) or OFF.search(c) or PLACEHOLDER.search(c) or DEMO_ALL.search(c) or HIST.search(c):
            continue
        c2 = tidy(DIAG.sub(" ", c))
        if (not c2 or not DISC.search(c2) or not FINDING.search(c2) or DIAG.search(c2) or len(c2) < 4
                or len(c2.split()) > 30 or re.search(r"\b(question|whether|felt|component|presentation|explained|expect\w*|mri|i|we|my)\b", c2, re.I)):
            continue
        if c2.lower() not in (k.lower() for k in kept):
            kept.append(c2)
    out = ""
    for k in kept:
        cand = f"{out}; {k}" if out else k
        if len(tok(cand, add_special_tokens=False).input_ids) > cap:
            break
        out = cand
    return out


def eye_of(clause):
    od, os_, ou = bool(EYE_OD.search(clause)), bool(EYE_OS.search(clause)), bool(EYE_OU.search(clause))
    if ou or (od and os_) or not (od or os_):
        return "any"
    return "single"


def cd_answer(note):
    """C/D for the image: every C/D in the note gives one value for both eyes (OU, a/b equal, or no eye given)."""
    vals = set()
    for m in CD.finditer(str(note)):
        a, b, eye = m.group("a"), m.group("b"), (m.group("eye") or "").strip().lower()
        ctx = str(note)[max(0, m.start() - 25): m.end() + 15]
        if HIST.search(ctx) or OFF.search(str(note)[max(0, m.start() - 12): m.start()]):
            continue
        if b is not None and re.sub(r"\s", "", a) != re.sub(r"\s", "", b):
            return None
        if b is None and eye in ("od", "os"):
            return None
        if b is None and not eye and eye_of(ctx) == "single":
            return None
        vals.add(re.sub(r"\s", "", a))
    if len(vals) != 1:
        return None
    v = vals.pop()
    nums = [float(x) for x in re.findall(NUM, v)]
    return (v if not v.startswith(".") else "0" + v) if all(0 <= n <= 1 for n in nums) else None


def yes_no(note, yes_rx, no_rx, any_rx=None):
    ans = set()
    for c0 in clauses(note):
      for c in (COMMA.split(c0) if OFF.search(c0) else [c0]):
        if not c or OFF.search(c) or HIST.search(c):
            continue
        if PLACEHOLDER.search(c) or HEDGE.search(c) or re.fullmatch(r"\W*(no\s+)?notch/heme\W*", c, re.I):
            continue
        n = bool(no_rx.search(c))
        ym = yes_rx.search(c)
        if ym and not n and re.search(rf"\b(no|not|without|w/o|negative\s+for)\b(?:\W+\w+){{0,5}}\W+$", c[:ym.end()].rsplit(ym.group(0), 1)[0] + " ", re.I):
            n = True
        y = bool(ym) and not n
        if not (y or n):
            continue
        km = (ym or no_rx.search(c))
        if eye_of(c[max(0, km.start() - 30): km.end() + 30]) == "single":
            return None
        ans.add("yes" if y else "no")
    return ans.pop() if len(ans) == 1 else None


def rim_answer(note):
    return yes_no(note, RIM_YES, RIM_NO)


def notch_answer(note):
    return yes_no(note, NOTCH_ANY, NOTCH_NO, any_rx=NOTCH_ANY)


def build(split_use, tok):
    d = pd.read_csv(os.path.join(HERE, "data", "hf", "ReadMe", "data_summary.csv"), usecols=["filename", "note", "glaucoma", "use"])
    d = d[d.use == split_use].sort_values("filename").reset_index(drop=True)
    d["label"] = d.glaucoma.map({"yes": 1, "no": 0})
    d["disc_text"] = d.note.map(lambda s: disc_text(s, tok))
    d["cd"] = d.note.map(cd_answer)
    d["rim"] = d.note.map(rim_answer)
    d["notch"] = d.note.map(notch_answer)
    return d.drop(columns=["glaucoma", "use"])


def check_clean(texts):
    bad = []
    for name, t in texts:
        t = str(t)
        for kind, rx in (("diagnosis", DIAG), ("demographic", DEMO_ALL), ("placeholder", PLACEHOLDER)):
            m = rx.search(t)
            if m:
                bad.append((name, kind, m.group(0), t[:120]))
    return bad


def main():
    from transformers import AutoTokenizer
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(os.path.join(HERE, "..", "weights", "FundusExpert-mini"), trust_remote_code=True)
    tr = build("training", tok)
    tr.drop(columns=["note"]).to_csv(os.path.join(OUT, "train_data_all.csv"), index=False)
    va = build("validation", tok)
    va.drop(columns=["note"]).to_csv(os.path.join(OUT, "val_targets.csv"), index=False)

    has = tr.disc_text.str.len() > 0
    print("Training images with disc text:", int(has.sum()), {lab: int(has[tr.label == v].sum()) for lab, v in (("glaucoma", 1), ("normal", 0))})
    for q in ("cd", "rim", "notch"):
        for scope, sub in (("all Training", tr), ("with disc text", tr[has])):
            c = {lab: int(sub[sub.label == v][q].notna().sum()) for lab, v in (("glaucoma", 1), ("normal", 0))}
            vc = sub[q].value_counts().to_dict() if q != "cd" else {}
            print(f"  {q} answer stated ({scope}): {c} {vc}")
    ntoks = tr[has].disc_text.map(lambda s: len(tok(s, add_special_tokens=False).input_ids))
    print("disc text tokens: median", int(ntoks.median()), "p90", int(ntoks.quantile(0.9)), "max", int(ntoks.max()))

    rng = np.random.default_rng(0)
    pick = []
    for v in (1, 0):
        pool = sorted(tr[has & (tr.label == v)].filename)
        pick += sorted(rng.choice(pool, 250, replace=False))
    sel = tr.set_index("filename").loc[sorted(pick)]
    desc = [dict(filename=f, task="describe", prompt=DESCRIBE, target=r.disc_text) for f, r in sel.iterrows()]
    feat = []
    for f, r in sel.iterrows():
        if r.cd is not None and not pd.isna(r.cd):
            feat.append(dict(filename=f, task="cd", prompt=Q_CD, target=r.cd))
        if isinstance(r.rim, str):
            feat.append(dict(filename=f, task="rim", prompt=Q_RIM, target=r.rim))
        if isinstance(r.notch, str):
            feat.append(dict(filename=f, task="notch", prompt=Q_NOTCH, target=r.notch))
    print(f"500-image set: {len(desc)} descriptions, {len(feat)} feature questions "
          f"({pd.Series([x['task'] for x in feat]).value_counts().to_dict()}), labels {sel.label.value_counts().to_dict()}")
    with open(os.path.join(OUT, "train_examples_unmixed.jsonl"), "w") as fh:
        for x in desc + feat:
            fh.write(json.dumps(x) + "\n")

    texts = [(f"train {r.filename} disc_text", r.disc_text) for r in tr[has].itertuples()]
    texts += [(f"train {r.filename} {q}", getattr(r, q)) for r in tr.itertuples() for q in ("cd", "rim", "notch")
              if isinstance(getattr(r, q), str)]
    texts += [("prompt", p) for p in (DESCRIBE, Q_CD, Q_RIM, Q_NOTCH)]
    bad = check_clean(texts)
    print(f"cleanliness check over {len(texts)} texts/answers/prompts: {len(bad)} with diagnosis/demographic/placeholder words")
    for b in bad[:20]:
        print("  ", b)

    rng = np.random.default_rng(0)
    vpick = []
    for v in (1, 0):
        vpick += sorted(rng.choice(sorted(va[va.label == v].filename), 25, replace=False))
    vs = va.set_index("filename").loc[sorted(vpick)]
    vs.drop(columns=["note"]).reset_index().to_csv(os.path.join(OUT, "val50.csv"), index=False)
    print("Validation 50: feature answers stated in the note:",
          {q: {lab: int(vs[vs.label == v][q].notna().sum()) for lab, v in (("glaucoma", 1), ("normal", 0))} for q in ("cd", "rim", "notch")},
          "| disc text:", int((vs.disc_text.str.len() > 0).sum()))
    rng = np.random.default_rng(0)
    ex = list(rng.choice(sorted(sel[sel.label == 1].index), 2, replace=False)) + list(rng.choice(sorted(sel[sel.label == 0].index), 3, replace=False))
    for f in ex:
        r = tr.set_index("filename").loc[f]
        print(f"\n--- {f} ({'glaucoma' if r.label else 'normal'}) | cd={r.cd} rim={r.rim} notch={r.notch}\nDISC TEXT: {r.disc_text}")


if __name__ == "__main__":
    main()
