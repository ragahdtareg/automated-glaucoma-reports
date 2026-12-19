# automated-glaucoma-reports

Code only: a FundusExpert reproduction on Fundus-MMBench, and a Flamingo-style cross-attention model (frozen LM + Perceiver resampler + tanh-gated cross-attention) that reads fundus-image features alongside the clinical note.

## Contents
- `fundusexpert_repro/`: `eval_simple.py` (multiple-choice evaluation), `sanity_check.py` (one-row check), `vlmevalkit_local.patch` (adds a `FundusExpert` entry to VLMEvalKit and runs without CUDA).
- `cross_attention/prototype/`: an **early runnable version**. It covers the C/D head (`finding_heads/`), image features and note targets (`fairvlmed_finetune/`), note cleaning helpers (`harvard_reports/`), and the cross-attention model, training, generation and evaluation (`method_b_small/`).
- `cross_attention/approved/`: the **model definition** (`d2_xattn_model_v1.py`, built on the prototype's `model.py`) and the **A–E decision rules** (`d2_twofield_rules_v1.py`) used for the reported results. It does not include the training and scoring pipeline.

**The prototype is not the code that produced the reported results.** Checked against the approved code, it lacks:
- **Standardised image features:** the approved model normalises features with the Training mean and scale. The prototype uses the raw features.
- **Mean-anchored readout:** the approved arms start from checkpoints first trained with a readout anchored at the Training-mean C/D. The same mean is the constant baseline and the score for an invalid answer.
- **Blank-image training (matched arm):** 15% of cases per pass get all-zero image features and the Training-mean C/D target.
- **Note-only arm and swap controls:** the approved runs train a separate note-only arm (all-zero image) and score image swap, note swap, blank image and a constant. The prototype checks only no-image and shifted-image validation loss.
- **Batch size and learning rate:** batch 8, rate 1e-4, warm-up 80, 825 steps on 2,200 Training cases, 3 seeds. The prototype uses batch 1 and rate 5e-4 (run 2) or 5e-3 (run 3).
- **LayerNorm:** `manual_ln=True` always, because of a LayerNorm gradient bug on MPS. The cross-attention-only blocks (`use_ff=False`) are used in run 3 only.
- **Two-field output:** C/D as text, plus the note's CCT per eye, scored by the A–E rules. The prototype instead writes the assessment section, with the C/D line also given as text, and is scored with text metrics.

## Run
FundusExpert reproduction (clone [FundusExpert](https://github.com/MeteorElf/FundusExpert) into `fundusexpert_repro/FundusExpert`; the scripts import its `src/quick_start.py`):
```bash
cd fundusexpert_repro
python eval_simple.py --model PATH/TO/FundusExpert --tsv PATH/TO/Fundus_mm_bench_VAL.tsv --out results.csv
git clone https://github.com/open-compass/VLMEvalKit && (cd VLMEvalKit && git checkout 6a49a8e2 && git apply ../vlmevalkit_local.patch)
cd VLMEvalKit && LMUData=PATH/TO/LMUData FUNDUSEXPERT_PATH=PATH/TO/FundusExpert python run.py --data Fundus_mm_bench_VAL --model FundusExpert --judge exact_matching
```
Prototype. In `cross_attention/prototype/`, put the model folders in `weights/`, the FairVLMed data in `fairvlmed_finetune/data/`, and a FundusExpert clone in `FundusExpert/`. `/usr/share/dict/words` is needed.
```bash
cd cross_attention/prototype
python finding_heads/download.py && python finding_heads/measure.py && python finding_heads/extract.py run && python fairvlmed_finetune/probe.py extract
python fairvlmed_finetune/build_train_data.py && python finding_heads/recalib.py
python method_b_small/prep.py && python method_b_small/run3/prep3.py && python method_b_small/run3/train3.py all && python method_b_small/gen.py run3
```

## Models
| Model | Role in this code | Source |
|---|---|---|
| FundusExpert | answers Fundus-MMBench questions (`fundusexpert_repro/`) | https://huggingface.co/MeteorElf/FundusExpert |
| FundusExpert-mini | frozen image encoder: features for the C/D head and the cross-attention model | see original paper |
| Qwen2.5-0.5B-Instruct | frozen language model inside the cross-attention model | see original paper |

No model weights or trained checkpoints are included. The Perceiver resampler, the cross-attention blocks and the C/D head are trained by the scripts in this repository.

## Data and third-party code
Fundus-MMBench, Harvard-FairVLMed and Harvard-FairSeg are not included. Obtain them from their original sources and use them under their own licences.
- `vlmevalkit_local.patch` modifies [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) (Apache-2.0) and contains a few of its lines as patch context.
- `prototype/method_b_small/model.py` follows the design of [OpenFlamingo](https://github.com/mlfoundations/open_flamingo) (resampler and gated cross-attention).
- No FundusExpert code is included. The scripts import it from your own clone (Apache-2.0).
