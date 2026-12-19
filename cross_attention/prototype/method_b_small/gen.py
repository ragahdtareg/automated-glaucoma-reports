import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train
from model import Flamingo

GEN = dict(do_sample=False, repetition_penalty=1.15, no_repeat_ngram_size=3, max_new_tokens=250)


def main(run):
    d = os.path.join(HERE, "data") if run == "run2" else os.path.join(HERE, "run3", "data")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(train.W)
    lm = AutoModelForCausalLM.from_pretrained(train.W, torch_dtype=torch.float16, low_cpu_mem_usage=True).eval()
    model = Flamingo(lm, use_ff=(run == "run2")).to(train.DEV)
    sd = torch.load(os.path.join(d, "adapter.pt"), map_location=train.DEV)
    model.resampler.load_state_dict(sd["resampler"]); model.xattn.load_state_dict(sd["xattn"])
    for p in model.trainable():
        p.data = p.data.float()
    model.eval()
    print(run, "gates", model.gates(), flush=True)
    rows = [json.loads(l) for l in open(os.path.join(d, "validation.jsonl" if run == "run3" else "validation.jsonl"))]
    import numpy as np
    f = np.load(os.path.join(d, "patch_feats_validation.npz"))
    assert list(f["filename"]) == [r["filename"] for r in rows]
    t0 = time.time()
    with open(os.path.join(d, "generated_validation_rp.jsonl"), "w") as fo:
        for i, r in enumerate(rows):
            model.set_media(train.feat_t(f["feats"][i]))
            p = train.prompt_ids(tok, r)
            ii = torch.tensor([p]).to(train.DEV)
            with torch.no_grad():
                g = model.lm.generate(input_ids=ii, attention_mask=torch.ones_like(ii), pad_token_id=tok.eos_token_id, **GEN)
            n = g.shape[1] - len(p)
            fo.write(json.dumps(dict(id=r["filename"], split="validation",
                                     generated=tok.decode(g[0, len(p):], skip_special_tokens=True).strip(),
                                     target=r["target"], model_input=r["input"], cd_line=r["cd_line"],
                                     hit_max_tokens=int(n >= GEN["max_new_tokens"]), generation=GEN)) + "\n")
            if (i + 1) % 10 == 0:
                print(f"{run}: generated {i + 1}/50 ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"{run}: generation done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
