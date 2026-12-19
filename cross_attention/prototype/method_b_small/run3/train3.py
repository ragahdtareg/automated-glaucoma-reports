import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import Flamingo

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
W = os.path.join(HERE, "..", "..", "weights", "Qwen2.5-0.5B-Instruct")
DEV = "mps"
EPOCHS, ACCUM, LR, WD, WARMUP, CLIP, MAX_NEW = 2, 1, 5e-3, 0.1, 30, 1.0, 250
MAX_TRAIN_MIN = 180
SYSTEM = "You are an ophthalmologist. You write the assessment and plan section of a clinic note."


def log(*a):
    print(*a, flush=True)


def mem():
    return dict(mps_allocated_gb=round(torch.mps.current_allocated_memory() / 1e9, 2),
                mps_driver_gb=round(torch.mps.driver_allocated_memory() / 1e9, 2),
                process_peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))


def load_split(split):
    rows = [json.loads(l) for l in open(os.path.join(DATA, f"{split}.jsonl"))]
    f = np.load(os.path.join(DATA, f"patch_feats_{split}.npz"))
    assert list(f["filename"]) == [r["filename"] for r in rows]
    return rows, f["feats"]


def prompt_ids(tok, r):
    user = (f"Clinic note before the assessment:\n{r['input'] or '(none)'}\n\n"
            f"Image finding (automated, from the fundus image): {r['cd_line']}\n\nWrite the assessment section.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)).input_ids


def example(tok, r):
    p = prompt_ids(tok, r)
    t = tok(r["target"] + "<|im_end|>").input_ids
    return torch.tensor(p + t), len(p), torch.tensor(t)


PAD_TO, PAD_ID = 64, 151643


def loss_of(model, ids, n_prompt, tgt, feats):
    model.set_media(feats)
    pad = (-len(ids)) % PAD_TO
    if pad:
        ids = torch.cat([ids, torch.full((pad,), PAD_ID, dtype=ids.dtype)])
    h = model.lm.model(input_ids=ids[None].to(DEV), use_cache=False).last_hidden_state[0]
    labels = torch.full((len(ids),), -100, dtype=torch.long)
    labels[n_prompt - 1: n_prompt - 1 + len(tgt)] = tgt
    return F.cross_entropy(model.lm.lm_head(h).float(), labels.to(DEV), ignore_index=-100)


def feat_t(x):
    return torch.from_numpy(x.astype(np.float32))[None].to(DEV)


def build():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(W)
    lm = AutoModelForCausalLM.from_pretrained(W, torch_dtype=torch.float16, low_cpu_mem_usage=True).eval()
    torch.manual_seed(0)
    model = Flamingo(lm, use_ff=False).to(DEV)
    for p in model.trainable():
        p.data = p.data.float()
    return tok, model


@torch.no_grad()
def val_loss(model, data, feats, mode="image"):
    model.eval()
    tot, n = 0.0, 0
    for i, (ids, n_p, tgt) in enumerate(data):
        f = None if mode == "none" else feat_t(feats[(i + 1) % len(feats)] if mode == "shuffled" else feats[i])
        l = loss_of(model, ids, n_p, tgt, f)
        tot += float(l) * len(tgt); n += len(tgt)
    model.set_media(None)
    return tot / n


def main(mode):
    tok, model = build()
    n_tr = sum(p.numel() for p in model.trainable())
    log(f"trainable parameters {n_tr / 1e6:.1f} M; frozen LM {sum(p.numel() for p in model.lm.parameters()) / 1e6:.0f} M; "
        f"cross-attention before layers {[i for i, _ in model.xlayers]} (0-based)")
    tr_rows, tr_f = load_split("training")
    va_rows, va_f = load_split("validation")
    tr = [example(tok, r) for r in tr_rows]
    va = [example(tok, r) for r in va_rows]
    log(f"train {len(tr)} examples, sequence tokens median {int(np.median([len(x[0]) for x in tr]))} max {max(len(x[0]) for x in tr)}")
    decay = [p for p in model.trainable() if p.ndim >= 2 and p is not model.resampler.latents and p is not model.resampler.pos]
    other = [p for p in model.trainable() if not any(p is q for q in decay)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD}, {"params": other, "weight_decay": 0.0}], lr=LR)
    report = {"trainable_params_m": round(n_tr / 1e6, 2), "gates_start": model.gates()}

    model.train()
    times = []
    for i in range(11):
        t0 = time.time()
        ids, n_p, tgt = tr[i]
        (loss_of(model, ids, n_p, tgt, feat_t(tr_f[i])) * 1024).backward()
        torch.mps.synchronize()
        times.append(time.time() - t0)
    opt.zero_grad(set_to_none=True)
    s_step = float(np.mean(times[1:]))
    t_gen = time.time()
    model.eval(); model.set_media(feat_t(va_f[0]))
    with torch.no_grad():
        ii = torch.tensor([prompt_ids(tok, va_rows[0])]).to(DEV)
        g = model.lm.generate(input_ids=ii, attention_mask=torch.ones_like(ii), max_new_tokens=64,
                              do_sample=False, pad_token_id=tok.eos_token_id)
    tok_s = (g.shape[1] - len(prompt_ids(tok, va_rows[0]))) / (time.time() - t_gen)
    model.set_media(None)
    est = dict(s_per_train_step=round(s_step, 3), train_min=round(s_step * len(tr) * EPOCHS / 60, 1),
               val_loss_min=round(s_step / 3 * len(va) * 6 / 60, 1), gen_tokens_per_s=round(tok_s, 1),
               generation_min_worst_case=round(len(va) * MAX_NEW / tok_s / 60, 1), memory_after_10_steps=mem())
    est["total_estimate_min"] = round(est["train_min"] + est["val_loss_min"] + est["generation_min_worst_case"], 1)
    report["step1_timing"] = est
    log("STEP 1", json.dumps(est))
    json.dump(report, open(os.path.join(DATA, "report.json"), "w"), indent=1)
    if est["train_min"] > MAX_TRAIN_MIN:
        keep = np.sort(np.random.default_rng(0).choice(len(tr), 1000, replace=False))
        tr, tr_f = [tr[i] for i in keep], tr_f[keep]
        log(f"training estimate {est['train_min']} min > {MAX_TRAIN_MIN}: using 1,000 notes (seed 0)")
        est["train_min_after_subsample"] = round(s_step * len(tr) * EPOCHS / 60, 1)
        est["total_estimate_min"] = round(est["train_min_after_subsample"] + est["val_loss_min"] + est["generation_min_worst_case"], 1)
    est["n_train_used"] = len(tr)
    report["step1_timing"] = est
    log("STEP 1 (final)", json.dumps(est))
    json.dump(report, open(os.path.join(DATA, "report.json"), "w"), indent=1)
    if est["total_estimate_min"] > 240:
        log("estimate over 4 hours: stopping"); return
    total_opt = math.ceil(len(tr) * EPOCHS / ACCUM)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / WARMUP if s < WARMUP else
                                              0.5 * (1 + math.cos(math.pi * (s - WARMUP) / max(1, total_opt - WARMUP))))
    if mode == "time":
        return

    t_train = time.time()
    rng = np.random.default_rng(0)
    scale, good, skipped, step, curve, vcurve, gate_hist = 2.0 ** 12, 0, 0, 0, [], [], []
    vcurve.append({"epoch": 0, "val_loss": round(val_loss(model, va, va_f), 4)})
    log("val loss before training", vcurve[-1])
    model.train()
    for ep in range(EPOCHS):
        order = rng.permutation(len(tr))
        for k, i in enumerate(order):
            ids, n_p, tgt = tr[i]
            l = loss_of(model, ids, n_p, tgt, feat_t(tr_f[i]))
            (l * scale / ACCUM).backward()
            curve.append({"epoch": ep + 1, "micro_step": len(curve) + 1, "loss": round(float(l), 4)})
            if (k + 1) % ACCUM == 0 or k + 1 == len(order):
                grads = [p.grad for p in model.trainable() if p.grad is not None]
                if all(torch.isfinite(g).all() for g in grads):
                    for g_ in grads:
                        g_.div_(scale)
                    torch.nn.utils.clip_grad_norm_(model.trainable(), CLIP)
                    opt.step(); sched.step(); step += 1; good += 1
                    if good % 50 == 0 and scale < 2 ** 16:
                        scale *= 2
                else:
                    skipped += 1; scale /= 2; good = 0
                opt.zero_grad(set_to_none=True)
            if len(curve) % 100 == 0:
                torch.mps.empty_cache()
                xg = {i: g[0] for i, g in model.gates().items()}
                gate_hist.append({"step": len(curve), "loss_last_100": round(float(np.mean([c['loss'] for c in curve[-100:]])), 4), "xattn_gates": xg})
                log(f"epoch {ep + 1} step {len(curve)}: mean loss last 100 {gate_hist[-1]['loss_last_100']:.3f}; "
                    f"cross-attention gates {xg}; scale {scale:g}; {mem()}")
        vcurve.append({"epoch": ep + 1, "val_loss": round(val_loss(model, va, va_f), 4)})
        log("val loss", vcurve[-1])
        model.train()
    model.eval()
    report["step2_training"] = dict(
        minutes=round((time.time() - t_train) / 60, 1), optimizer_steps=step, skipped_overflow_steps=skipped,
        final_loss_scale=scale, train_loss_first_50=round(float(np.mean([c["loss"] for c in curve[:50]])), 4),
        train_loss_last_50=round(float(np.mean([c["loss"] for c in curve[-50:]])), 4), val_loss=vcurve,
        val_loss_controls_end=dict(image=vcurve[-1]["val_loss"], image_shuffled=round(val_loss(model, va, va_f, "shuffled"), 4),
                                   no_image=round(val_loss(model, va, va_f, "none"), 4)),
        gates_end=model.gates(), xattn_gate_history=gate_hist, memory=mem())
    log("STEP 2", json.dumps(report["step2_training"]))
    torch.save({"resampler": model.resampler.state_dict(), "xattn": model.xattn.state_dict()},
               os.path.join(DATA, "adapter.pt"))
    json.dump(curve, open(os.path.join(DATA, "loss_curve.json"), "w"))
    plot(curve, vcurve)
    json.dump(report, open(os.path.join(DATA, "report.json"), "w"), indent=1)

    t_gen = time.time()
    with open(os.path.join(DATA, "generated_validation.jsonl"), "w") as fo:
        for i, r in enumerate(va_rows):
            model.set_media(feat_t(va_f[i]))
            p = prompt_ids(tok, r)
            with torch.no_grad():
                ii = torch.tensor([p]).to(DEV)
                g = model.lm.generate(input_ids=ii, attention_mask=torch.ones_like(ii), max_new_tokens=MAX_NEW, do_sample=False,
                                      pad_token_id=tok.eos_token_id)
            out = tok.decode(g[0, len(p):], skip_special_tokens=True).strip()
            hit_max = int(g.shape[1] - len(p) >= MAX_NEW)
            fo.write(json.dumps(dict(id=r["filename"], split="validation", generated=out, target=r["target"],
                                     model_input=r["input"], cd_line=r["cd_line"], hit_max_tokens=hit_max)) + "\n")
            log(f"generated {i + 1}/{len(va_rows)} ({len(g[0]) - len(p)} tokens{', hit max' if hit_max else ''})")
    model.set_media(None)
    report["step3_generation"] = dict(minutes=round((time.time() - t_gen) / 60, 1), memory=mem())
    json.dump(report, open(os.path.join(DATA, "report.json"), "w"), indent=1)
    log("STEP 3", json.dumps(report["step3_generation"]))


def plot(curve, vcurve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, ink2 = "#257de0", "#f47230", "#191919", "#666666"
    y = np.array([c["loss"] for c in curve]); x = np.arange(1, len(y) + 1)
    k = 100
    sm = np.convolve(y, np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(x, y, color=blue, alpha=0.25, lw=1, label="training loss (each note)")
    ax.plot(x[k - 1:], sm, color=blue, lw=2, label=f"training loss, moving mean of {k}")
    per_ep = len(y) / EPOCHS
    ax.plot([v["epoch"] * per_ep for v in vcurve], [v["val_loss"] for v in vcurve], "o-", color=orange, lw=2, ms=8,
            markeredgecolor="white", markeredgewidth=2, label="validation loss (50 notes)")
    for e in range(1, EPOCHS):
        ax.axvline(e * per_ep, color="#e6e6e6", lw=1, zorder=0)
    ax.set_xlabel("training step (one note each)", color=ink); ax.set_ylabel("cross-entropy on target tokens", color=ink)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=ink2); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Method B (small), run 3: loss", loc="left", color=ink, fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(DATA, "loss_curve.png"), dpi=110)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
