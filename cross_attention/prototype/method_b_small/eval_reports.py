import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FV = os.path.join(ROOT, "fairvlmed_finetune")
sys.path.insert(0, os.path.join(ROOT, "harvard_reports"))
from run_pipeline import PLACEHOLDERS, _vocab, doctor_names, is_word

NUM = r"(?<![\d.])(\d{0,2}\.\d+|\d{1,3})(?![\d])"
CD_TERM = re.compile(r"c\s*/\s*d|\bcdr\b|cup[\s\-]*(?:to|/)[\s\-]*dis[ck]", re.I)
IOP_TERM = re.compile(r"\biop\b|intraocular pressure|\bpressures?\b|\btension\b|\bta\b|\bt\s*a\b", re.I)
GL_ANY = re.compile(r"glaucom|\bpoag\b|\bntg\b|\bpxg\b|\bpdg\b|\bpacg\b|angle[\s\-]closure|\boht\b|ocular hypertension|"
                    r"glc\b|\bsuspect", re.I)
GL_STATE = re.compile(r"glaucom\w*|\bpoag\b|\bntg\b|\bpxg\b|\bpdg\b|\bpacg\b", re.I)
NEG = re.compile(r"(?:\bno\b|\bnot\b|without|negative|\br/o\b|rule out|ruled out|risk|family history|\bfhx?\b|"
                 r"\bfamily\b|mother|father|parents?|brother|sister|\bsusp|suspect|\bvs\.?\b|\?|f/u)[^.;]{0,25}$", re.I)
NOT_DX_AFTER = re.compile(r"\s*(?:suspect|susp\b|risk|procedures?|testing|tests?|eval|evaluation|work[\s-]?up|meds?\b|"
                          r"medications?|drops|clinic|service|specialist|follow)", re.I)


def tokens(t):
    return re.findall(r"[a-z0-9]+(?:[./][a-z0-9]+)*|[^\sa-z0-9]", str(t).lower())


def numbers_near(text, term, window=30, lo=0.0, hi=1.0):
    out = []
    for m in term.finditer(text):
        seg = text[m.end(): m.end() + window]
        for n in re.findall(NUM, seg):
            try:
                v = float(n)
            except ValueError:
                continue
            if lo <= v <= hi:
                out.append(v)
    return out


def all_numbers(text):
    s = set()
    for n in re.findall(NUM, str(text)):
        try:
            s.add(round(float(n), 3))
        except ValueError:
            pass
    return s


def states_glaucoma(t):
    t = str(t)
    for m in GL_STATE.finditer(t):
        if NEG.search(t[max(0, m.start() - 40): m.start()]) or NOT_DX_AFTER.match(t[m.end(): m.end() + 15]):
            continue
        return True
    return False


def name_check(gen, raw_note):
    v = _vocab()["free"]
    toks = len(re.findall(PLACEHOLDERS, gen))
    drs = len(re.findall(r"\bdrs?\.?\s+[a-z][a-z'\-]+", gen, re.I))
    note_names = doctor_names(raw_note)
    leaked = sum(bool(re.search(rf"\b{re.escape(n)}\b", gen, re.I)) for n in note_names)
    rare = sum(1 for w in re.findall(r"(?<![\w/])[a-z][a-z'\-]{2,}(?![\w/])", gen.lower()) if not is_word(w) and v[w] < 3)
    return toks, drs, leaked, rare


def two_by_two(pred, label):
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    tp, fp = int((pred & label).sum()), int((pred & ~label).sum())
    fn, tn = int((~pred & label).sum()), int((~pred & ~label).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=round((tp + tn) / len(pred), 3),
                sensitivity=round(tp / max(1, tp + fn), 3), specificity=round(tn / max(1, tn + fp), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = a.out or os.path.dirname(os.path.abspath(a.jsonl))
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(l) for l in open(a.jsonl)]
    for r in rows:
        r["id"] = r["id"] if r["id"].endswith(".npz") else r["id"] + ".npz"

    notes = pd.read_csv(os.path.join(FV, "data", "hf", "ReadMe", "data_summary.csv"), usecols=["filename", "note", "use"])
    notes = notes[notes.use.isin(["training", "validation"])].set_index("filename")
    tg = pd.concat([pd.read_csv(os.path.join(FV, "outputs", f)).set_index("filename")[["label", "cd"]]
                    for f in ("val_targets.csv", "train_data_all.csv")])
    tg = tg[~tg.index.duplicated()]
    missing = [r["id"] for r in rows if r["id"] not in notes.index]
    if missing:
        raise SystemExit(f"{len(missing)} ids are not Training/Validation notes")

    has_tgt = all(r.get("target") for r in rows)
    per = []
    for r in rows:
        gen, raw = str(r["generated"]), str(notes.loc[r["id"], "note"])
        d = {"id": r["id"], "gen_words": len(gen.split())}
        toks = tokens(gen)
        d["distinct_4gram_share"] = round(len(set(zip(*[toks[i:] for i in range(4)]))) / max(1, len(toks) - 3), 3)
        d["hit_max_tokens"] = int(r.get("hit_max_tokens", 0))
        gcd = numbers_near(gen, CD_TERM)
        note_cd = tg["cd"].get(r["id"], np.nan)
        d["gen_cd_values"] = ";".join(f"{x:g}" for x in gcd)
        d["note_cd"] = note_cd
        d["cd_agree_note"] = (int(any(abs(x - note_cd) <= 0.1 for x in gcd)) if gcd and pd.notna(note_cd) else np.nan)
        m = re.search(r"about (\d?\.\d+)", str(r.get("cd_line", "")))
        line_cd = float(m.group(1)) if m else np.nan
        d["cd_agree_line"] = int(any(abs(x - line_cd) <= 0.05 for x in gcd)) if gcd and m else np.nan
        src_note = all_numbers(raw) | all_numbers(r.get("cd_line", ""))
        src_in = all_numbers(r.get("model_input", "")) | all_numbers(r.get("cd_line", ""))
        giop = numbers_near(gen, IOP_TERM, window=20, lo=5, hi=60)
        gnum = [round(x, 3) for x in giop + gcd]
        d["iop_cd_numbers"] = len(gnum)
        d["invented_vs_note"] = sum(x not in src_note for x in gnum)
        d["not_in_model_input"] = sum(x not in src_in for x in gnum) if "model_input" in r else np.nan
        d["deid_tokens"], d["dr_names"], d["note_names_leaked"], d["rare_words"] = name_check(gen, raw)
        d["label"] = int(tg["label"].get(r["id"], -1))
        d["gen_states_glaucoma"], d["gen_any_glaucoma_term"] = int(states_glaucoma(gen)), int(bool(GL_ANY.search(gen)))
        if has_tgt:
            tgt = str(r["target"])
            d["tgt_states_glaucoma"], d["tgt_any_glaucoma_term"] = int(states_glaucoma(tgt)), int(bool(GL_ANY.search(tgt)))
            d["tgt_words"] = len(tgt.split())
        per.append(d)
    df = pd.DataFrame(per)

    s = {"tag": a.tag, "n": len(df), "input": os.path.abspath(a.jsonl)}
    if has_tgt:
        from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu
        from nltk.translate.meteor_score import meteor_score
        from rouge_score import rouge_scorer
        refs = [tokens(r["target"]) for r in rows]
        hyps = [tokens(r["generated"]) for r in rows]
        sm = SmoothingFunction().method1
        df["bleu4"] = [round(sentence_bleu([rf], h, smoothing_function=sm), 4) for rf, h in zip(refs, hyps)]
        sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        df["rougeL_f"] = [round(sc.score(r["target"], r["generated"])["rougeL"].fmeasure, 4) for r in rows]
        df["meteor"] = [round(meteor_score([rf], h), 4) for rf, h in zip(refs, hyps)]
        s["bleu4_corpus"] = round(corpus_bleu([[rf] for rf in refs], hyps, smoothing_function=sm), 4)
        s["bleu4_sentence_mean"] = round(df.bleu4.mean(), 4)
        s["rougeL_f_mean"] = round(df.rougeL_f.mean(), 4)
        s["meteor_mean"] = round(df.meteor.mean(), 4)
        s["words_generated_median"], s["words_target_median"] = int(df.gen_words.median()), int(df.tgt_words.median())
    else:
        s["words_generated_median"] = int(df.gen_words.median())
    s["hit_max_tokens"] = int(df.hit_max_tokens.sum())
    s["looping_outputs_distinct4gram_below_0.5"] = int((df.distinct_4gram_share < 0.5).sum())
    s["cd"] = dict(notes_with_note_cd=int(df.note_cd.notna().sum()),
                   generated_with_cd=int((df.gen_cd_values != "").sum()),
                   both=int(df.cd_agree_note.notna().sum()),
                   agree_within_0_1=int(np.nansum(df.cd_agree_note)),
                   generated_cd_matches_automated_line=f"{int(np.nansum(df.cd_agree_line))}/{int(df.cd_agree_line.notna().sum())}")
    s["invented_numbers"] = dict(iop_cd_numbers_generated=int(df.iop_cd_numbers.sum()),
                                 not_in_raw_note=int(df.invented_vs_note.sum()),
                                 outputs_with_any_not_in_note=int((df.invented_vs_note > 0).sum()),
                                 not_in_model_input=(int(df.not_in_model_input.sum()) if df.not_in_model_input.notna().any() else None))
    s["names"] = dict(deid_tokens=int(df.deid_tokens.sum()), dr_names=int(df.dr_names.sum()),
                      note_names_leaked=int(df.note_names_leaked.sum()),
                      outputs_with_any_name=int(((df.deid_tokens + df.dr_names + df.note_names_leaked) > 0).sum()),
                      rare_nondictionary_words=int(df.rare_words.sum()))
    lab = df.label.to_numpy()
    s["glaucoma_check_only"] = dict(label_glaucoma=int((lab == 1).sum()), label_normal=int((lab == 0).sum()),
                                    generated_states_glaucoma=two_by_two(df.gen_states_glaucoma, lab == 1),
                                    generated_any_glaucoma_term=two_by_two(df.gen_any_glaucoma_term, lab == 1))
    if has_tgt:
        s["glaucoma_check_only"]["target_states_glaucoma"] = two_by_two(df.tgt_states_glaucoma, lab == 1)
        s["glaucoma_check_only"]["target_any_glaucoma_term"] = two_by_two(df.tgt_any_glaucoma_term, lab == 1)
    df.to_csv(os.path.join(out, "eval_per_note.csv"), index=False)
    json.dump(s, open(os.path.join(out, "eval_summary.json"), "w"), indent=1, default=str)
    open(os.path.join(out, "eval_summary.md"), "w").write(to_md(s))
    print(to_md(s))


def to_md(s):
    L = [f"# Evaluation {s['tag']} (n = {s['n']})", "", "| Measure | Value |", "|---|---|"]
    for k in ("bleu4_corpus", "bleu4_sentence_mean", "rougeL_f_mean", "meteor_mean", "words_generated_median",
              "words_target_median", "hit_max_tokens", "looping_outputs_distinct4gram_below_0.5"):
        if k in s:
            L.append(f"| {k} | {s[k]} |")
    for grp in ("cd", "invented_numbers", "names"):
        for k, v in s[grp].items():
            L.append(f"| {grp}: {k} | {v} |")
    g = s["glaucoma_check_only"]
    L.append(f"| glaucoma label (check only): glaucoma / normal | {g['label_glaucoma']} / {g['label_normal']} |")
    for k in ("generated_states_glaucoma", "generated_any_glaucoma_term", "target_states_glaucoma", "target_any_glaucoma_term"):
        if k in g:
            v = g[k]
            L.append(f"| {k}: acc / sens / spec (tp fp fn tn) | {v['accuracy']} / {v['sensitivity']} / {v['specificity']} "
                     f"({v['tp']} {v['fp']} {v['fn']} {v['tn']}) |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
