# FAME

Code for the paper **FAME: Multi-Level Focus-Aware Mixture-of-Experts with Auxiliary Correctness
Supervision for Audio Reasoning**.

The repository contains the training pipeline, the evaluation harness, the manifest builders for
every corpus and benchmark used, and the analysis code behind the tables and figures.

A full reproduction is a training run per arm followed by one evaluation call per benchmark. Every
step can be run on its own, and `scripts/` chains them per table for convenience.

## Setup

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD
```

A single GPU is enough — the paper's runs used one RTX A6000. The Stage 2 evaluator peaks at
about 26 GB.

Five of the models compared in Table 1 ship their own `transformers` fork or their own model code
and cannot share this environment. They have separate entry points, listed under
[Reference models](#reference-models).

## Data

Each step writes into `data/`, which is git-ignored.

```bash
python data_prep/download_datasets.py       --inventory configs/dataset_inventory.yaml
python data_prep/build_aspect_manifests.py  --inventory configs/dataset_inventory.yaml
python data_prep/build_structure_manifest.py
python data_prep/build_relation_manifest.py
python data_prep/combine_aspect_manifests.py                 # data/aspect,  18,138 rows

python data_prep/build_musicbench_manifest.py
python data_prep/build_router_manifest.py \
  --train data/aspect/aspect_train_manifest.jsonl \
          data/musicbench/musicbench_structure_train_manifest.jsonl \
  --val   data/aspect/aspect_val_manifest.jsonl \
          data/musicbench/musicbench_structure_val_manifest.jsonl \
  --out-dir data/router                                      # data/router,  31,042 rows

DEEPSEEK_API_KEY=... python data_prep/generate_router_questions.py --mode full
```

Benchmarks, and the four corpora used in Table 5:

```bash
python data_prep/build_mmau_manifest.py     # MMAU-Pro,     3,336
python data_prep/build_benchmarks.py        # MuCho Music,  1,187 · Clotho AQA, 620
python data_prep/build_adqa_manifest.py     # ADQA,         2,872

python data_prep/ood_probe/fetch_datasets.py
python data_prep/ood_probe/build_manifests.py
python data_prep/ood_probe/build_mcq.py
```

The four benchmark manifests are referred to below as:

```
data/benchmarks/mmau_pro/manifest.jsonl        MMAU-Pro
data/benchmarks/mucho_music/manifest.jsonl     MuCho Music
data/benchmarks/clotho_aqa/manifest.jsonl      Clotho AQA
data/benchmarks/adqa/manifest.jsonl            ADQA
```

## Training

Three runs, in order. `configs/stage1_<backbone>.yaml` and `configs/stage2_<backbone>.yaml` exist
for each backbone in the paper: `qwen2audio`, `omni`, `af3`, `voxtral`, `ultravox`, `gemma3n`,
`glm4voice`. The commands below use `qwen2audio`; `scripts/train_fame.sh qwen2audio` chains the
same three runs together.

**Stage 1 — aspect experts and the projector**, each expert routed by its row's aspect label.

```bash
python -m fame.training.train_stage1 --config configs/stage1_qwen2audio.yaml
```

**Stage 2 — soft-MoE routing, projector, LLM LoRA, expert-level focus augmentation.**

```bash
python -m fame.training.train_stage2_moe \
  --config configs/stage2_qwen2audio.yaml --out runs/fame/qwen2audio/moe --lora \
  --router-questions data/router/router_questions.jsonl \
  --steps 2000 --grad-accum 8 --router-lr 3e-4 --proj-lr 1e-5 --lora-lr 5e-6 \
  --focus-aug 1.0 --save-every 500
```

The auxiliary correctness objective needs the model's own answers on the training data, so take a
sample of the training manifest and score it with the checkpoint just produced. A `Yes` target
means the earlier answer was wrong.

```bash
python data_prep/sample_manifest.py \
  --manifest data/router/router_train_manifest.jsonl --n 4000 \
  --out data/router/correctness_pool.jsonl

python -m fame.eval.eval_fame --config configs/stage2_qwen2audio.yaml \
  --ckpt runs/fame/qwen2audio/moe/step_002000.ckpt \
  --manifest data/router/correctness_pool.jsonl --max-seconds 30 \
  --dump data/router/correctness_labels.jsonl
```

**Stage 2 — auxiliary correctness prediction and notion-level focus augmentation.**

```bash
python -m fame.training.train_stage2_correctness \
  --config configs/stage2_qwen2audio.yaml \
  --init-ckpt runs/fame/qwen2audio/moe/step_002000.ckpt \
  --out runs/fame/qwen2audio/high \
  --labels data/router/correctness_labels.jsonl \
  --manifest data/router/router_train_manifest.jsonl \
  --focus-file configs/focus/mmar13.json --focus-aug 1.0 \
  --steps 2000 --grad-accum 8 --router-lr 3e-4 --proj-lr 1e-5 --lora-lr 5e-6 --save-every 500
```

Hyperparameters are Table 12 of the paper and are already set in the configs and the flags above:
seed 1234, 5,000 Stage 1 steps at lr 1e-4, 2,000 Stage 2 steps, router lr 3e-4, projector lr 1e-5,
LoRA lr 5e-6, LoRA rank 16 on `{q,k,v,o}_proj`, batch size 1 with gradient accumulation 8, and
checkpoints every 1,000 / 500 steps. The router LM is a frozen Llama-3.2-3B-Instruct.

## Evaluation

Forced choice: the prompt and its options go through the language model in one forward pass, and
the highest-scoring answer token at the final position is the prediction. One call per benchmark.

```bash
python -m fame.eval.eval_fame --config configs/stage2_qwen2audio.yaml \
  --ckpt runs/fame/qwen2audio/high/step_002000.ckpt \
  --manifest data/benchmarks/mmau_pro/manifest.jsonl \
  --benchmark MMAU --max-seconds 30 --dump preds/fame/qwen2audio__MMAU.jsonl
```

Repeat with `--manifest .../mucho_music/... --benchmark MuCho`,
`--manifest .../clotho_aqa/... --benchmark Clotho` and `--manifest .../adqa/... --benchmark ADQA`.
The benchmark name selects the reported metric, so it has to be right.

The same for a model with no FAME checkpoint:

```bash
python -m fame.eval.eval_native --model qwen --path Qwen/Qwen2-Audio-7B-Instruct \
  --manifest data/benchmarks/mmau_pro/manifest.jsonl \
  --benchmark MMAU --max-seconds 30 --dump preds/native/qwen2audio__MMAU.jsonl
```

`--native-only` on `eval_fame` scores the backbone with the expert tokens removed.
`--force-expert <aspect>` replaces the router output with a one-hot vector.

MMAU-Pro, MuCho Music and ADQA are four-choice and reported as raw accuracy; Clotho AQA is binary
and reported as balanced accuracy, the macro-average of per-class recall, so that a constant
answer scores 50.00. `fame/eval/metrics.py` applies this per benchmark and prints raw, balanced,
per-class recall and the prediction histogram together.

Dumps are named `<row>__<benchmark>.jsonl` in one directory, which is what the table builder
reads:

```bash
python -m fame.analysis.results_table --preds preds/fame --rows qwen2audio
```

## Reproducing the tables

`scripts/` has a runner per table and figure, with the shared paths and the two evaluation helpers
in `scripts/common.sh`:

| | runner |
|---|---|
| Table 1, FAME rows | `scripts/table1_fame_backbones.sh` |
| Table 1, reference rows | `scripts/table1_native_models.sh` |
| Table 2, step-by-step ladder | `scripts/table2_ladder.sh` |
| Table 3, MoE strategy comparison | `scripts/table3_moe_comparison.sh` |
| Table 4, focus lists | `scripts/table4_focus_lists.sh` |
| Table 5, per-expert competence | `scripts/table5_expert_expertise.sh` |
| Figure 2, attention allocation | `scripts/figure2_attention.sh` |
| Tables 13-14, question families | `scripts/appendix_question_families.sh` |

Three things worth saying before you use them.

**Read the script first.** They are short, and each one hard-codes paths, checkpoint steps and
which GPU things land on. If any of that does not match your setup you usually will not find out
until something fails hours in, and the error at that point rarely points at what actually went
wrong. Opening the file takes a minute and saves most of that.

**Know what you are starting.** These are not quick. `table1_fame_backbones.sh` and
`table3_moe_comparison.sh` are each well over 100 GPU-hours, and the full set is on the order of
ten days on a single card. Nothing resumes mid-run, so a training run that dies at step 1,900
starts over. Check you have the GPU time, the disk and the datasets in place before launching one.

**Treat them as a convenience, not as the interface.** The Python commands above are what actually
run the experiments; the scripts only chain them together with one set of paths and device
assumptions. They have not been tested outside the setup they were written on, so we cannot
promise they behave the same on yours, and they are not guaranteed to work as expected every time.
If a script does something you did not expect, stop it and run the underlying `python -m ...` steps
one at a time. That is where the real error surfaces, and it is what we would do ourselves.

What each runner does is spelled out below: it is the commands from the previous sections with the
flags listed per row, and nothing else changes between rows.

### Table 1 — seven backbones, native and after FAME training

For each of `qwen2audio`, `omni`, `af3`, `voxtral`, `ultravox`, `gemma3n`, `glm4voice`: run
`eval_native` on the four benchmarks for the native row, then the three training runs and four
`eval_fame` calls for the FAME row. `fame.eval.eval_native --model` takes the same backbone keys
as the configs, and `--path` the checkpoint:

```
qwen      Qwen/Qwen2-Audio-7B-Instruct
omni      Qwen/Qwen2.5-Omni-3B
af3       nvidia/audio-flamingo-3-hf
voxtral   mistralai/Voxtral-Mini-3B-2507
ultravox  fixie-ai/ultravox-v0_5-llama-3_1-8b
gemma3n   google/gemma-3n-E2B-it
glm4voice THUDM/glm-4-voice-9b
```

### Table 2 — step-by-step ladder on Qwen2-Audio

Six rows. Each differs from the one above it in a single flag, so they are not interchangeable and
the order matters: rows 5 and 6 both continue from row 4's checkpoint.

| row | command |
|---|---|
| 1 base model | `eval_native --model qwen` |
| 2 + low level training | `train_stage2_moe --focus-aug 0` |
| 3 + LLM-LoRA | `train_stage2_moe --focus-aug 0 --lora` |
| 4 + focus augmentation | `train_stage2_moe --focus-aug 1.0 --lora` |
| 5 + auxiliary correctness | `train_stage2_correctness --init-ckpt <row 4> --focus expert --focus-aug 1.0` |
| 6 + high-level training | `train_stage2_correctness --init-ckpt <row 4> --focus-file configs/focus/mmar13.json --focus-aug 1.0` |

The correctness labels for rows 5 and 6 come from row 4's checkpoint, not from the Stage 2 run of
a different arm.

### Table 3 — comparison with MoE and modality-adaptation methods

Every row is the full pipeline with one component replaced, so each is a Stage 2 run and a
correctness run with the flags below, then four evaluation calls. Everything else — backbone,
experts, data, LoRA — is held fixed.

| row | added to `train_stage2_moe` |
|---|---|
| PaM | `--route-mix top1_shared` |
| MoE-Adapter | `--route-mix token_topk` |
| U-SAM | `--route-mix plain` |
| GShard | `--lambda-lb 0.01` |
| MoWE constant gate | `--route-signal constant` |
| MoWE audio gate | `--route-signal audio` |
| MoST | `--route-mix most --lambda-lb 0.001` |
| UniMoE | `--route-mix topp --lambda-lb 0.01 --lb-anneal` |
| FAME | none (`--route-signal text --route-mix conc`) |

The correctness run takes no routing flags: it reads the rule back off `--init-ckpt`, so a
checkpoint cannot be continued under a different rule than it was trained with.

### Table 4 — notion-level focus vocabularies

Four correctness runs from the same Table 2 row-4 checkpoint, differing only in `--focus-file`
(`configs/focus/{mmar13,broader18,compact6,acoustic12}.json`), each evaluated on MMAU-Pro.

### Table 5 — per-expert competence on matched corpora

No training. Seven evaluation calls per corpus, over the four manifests in
`data/ood_probe/manifests_mcq/`:

```bash
python -m fame.eval.eval_fame --config configs/stage2_qwen2audio.yaml \
  --ckpt runs/fame/qwen2audio/high/step_002000.ckpt \
  --manifest data/ood_probe/manifests_mcq/event_urbansound8k_mcq.jsonl \
  --benchmark event_urbansound8k --max-seconds 30 \
  --force-expert event --dump preds/expert_expertise/event_urbansound8k__event.jsonl
```

Repeat `--force-expert` over `event, entity, structure, modifier, relation`, then once with no
flag for the router row and once with `--native-only` for the base row.

### Figure 2 — attention allocation

One `fame.analysis.attention` call per training stage over the same MMAU-Pro subset, then the
summary:

```bash
python -m fame.analysis.attention --config configs/stage2_qwen2audio.yaml \
  --ckpt runs/ladder/4_focus_aug/step_002000.ckpt \
  --manifest data/benchmarks/mmau_pro/manifest.jsonl --limit 542 \
  --out preds/attention/4_focus_aug.jsonl

python -m fame.analysis.attention_table \
  "focus aug=preds/attention/4_focus_aug.jsonl" \
  "correctness=preds/attention/5_correctness.jsonl" \
  --out-md preds/attention/attention.md --out-png preds/attention/arm_weights.png
```

Add `--native-only` for the base-model row.

### Tables 13–14 — MMAU-Pro question families

```bash
python -m fame.analysis.question_families \
  --native preds/native/qwen2audio__MMAU.jsonl \
  --fame   preds/fame/qwen2audio__MMAU.jsonl \
  --manifest data/benchmarks/mmau_pro/manifest.jsonl \
  --out preds/question_families.md
```

## Reference models

These are scored natively and never trained. Run each in the environment it needs.

| model | entry point | note |
|---|---|---|
| Kimi-Audio, MERaLiON, Baichuan-Omni, Qwen-Audio-Chat, Granite-Speech, SALMONN | `fame.eval.eval_native` | SALMONN takes its four component paths in `configs/salmonn_{7b,13b}.json` |
| MiniCPM-o 2.6 | `fame.eval.native_minicpmo` | transformers 4.48; load with `init_audio=True` |
| LTU, LTU-AS, GAMA | `fame.eval.native_ltu` | one transformers fork each, selected with `KEEP_FORK`; LTU-AS also needs `scikit-image` and `WHISPER_V1`; GAMA must run in fp32 |
| MU-LLaMA | `fame.eval.native_mullama` | its own LLaMA implementation, run from inside its repository |

SALMONN, Kimi-Audio and GLM-4-Voice need their upstream repositories on `PYTHONPATH`; set
`SALMONN_REPO`, `KIMI_REPO` and `GLM4V_REPO`.

## Layout

```
fame/
  data/          manifests, audio loading, collation
  models/        aspect experts, MoE encoder, projector, router, backbone wrappers
  training/      the three training entry points
  eval/          forced-choice scoring, metrics, evaluators
  analysis/      attention, question families, result tables
data_prep/       manifest builders for every corpus and benchmark, and a few example rows
configs/         one config per backbone per stage, plus the focus vocabularies
scripts/         a runner per table and figure
```
