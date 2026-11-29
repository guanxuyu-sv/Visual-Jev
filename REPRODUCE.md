# Reproducing the experiments

The experiment code lives in `code/`. Two sets of scored results are committed:

- [`data/v3/`](data/v3) holds the results behind the **current paper
  ([arXiv v2](https://arxiv.org/abs/2609.25845))**. Every table and every
  number quoted in its text is generated from these files by
  `code/reports/make_tables_v3.py`; nothing is transcribed by hand.
- [`data/`](data) (top level) holds the results behind the first paper version.

Regenerating the tables needs neither a GPU nor a model download. Regenerating
the predictions requires the source corpora, the backbone weights and a GPU.

## Check the paper's numbers without a GPU

```bash
pip install matplotlib                           # only the figure needs it
python code/reports/make_tables_v3.py            # -> paper-output/v3/*.tex
python code/reports/v3_serving_figure.py         # -> paper-output/v3/v3_fig3_serving.pdf
```

The first command writes `macros_v3.tex`, which defines every number the paper
quotes, plus one `.tex` file per table. Its output is identical to the tables
in the arXiv v2 source. `data/v3/manifest.json` records the hash of every
checkpoint and prediction file the summaries were computed from.

## What is not here

- **Images.** GQA, SNLI-VE (over Flickr30k), TextVQA and TallyQA are obtained
  from their own distributions under their own terms; the build steps below
  turn them into the question records this study uses. The paper's example
  image is the only image included.
- **Per-question predictions** for the v2 systems and the raw responses of the
  hosted decision APIs. The scored summaries of both are in `data/v3`.
- **The manuscript.**

## Environment

The study ran on one machine with one NVIDIA RTX 5090 (32 GB) per job:
Python 3.10.12, PyTorch 2.14 with CUDA 13.0 and Transformers 5.17.

```bash
python3.10 -m venv .venv && . .venv/bin/activate
pip install torch==2.14.0 torchvision==0.29.0 \
    --index-url https://download.pytorch.org/whl/cu130
pip install -r code/requirements.txt
```

The serving comparison also needs vLLM 0.30 in a separate environment
(`pip install vllm==0.30.0`); below, `$VLLM_PY` is that environment's
`python`. The native decision endpoint (path S4) used a development build of
vLLM that serves `/v1/systemone`; it is not needed for anything else.

Two environment variables decide where everything lives and which backbone is
used. Nothing else is hard-coded:

```bash
export VDM_ROOT=/somewhere/with/space     # data, work, runs, preds, reports
export VDM_MODEL=Qwen/Qwen3-VL-4B-Instruct
export VDM_MODEL_8B=Qwen/Qwen3-VL-8B-Instruct   # only for the scale check
```

`$VDM_ROOT` is laid out as `data/` (corpora as downloaded), `work/` (derived
question records), `runs/` (training outputs), `preds/` and `preds_perm/`
(per-example predictions on the original and reordered options) and
`reports/` (scored results). Paths inside `data/v3` are written relative to
`$VDM_ROOT`.

All commands below run from `code/`:

```bash
cd code
```

## 1. Build the question records

Place the downloaded corpora under `$VDM_ROOT/data` as `gqa/` (scene graphs),
`gqa_hf/`, `snli_ve/`, `flickr30k/flickr30k-images/`, `textvqa/`,
`tallyqa/tallyQA_short.parquet` and the full TallyQA test release as
`tallyqa_test/data/*.parquet`, then:

```bash
# GQA with a fixed option count -- K in {2,4}
python vdm/data/build_gqa.py --out $VDM_ROOT/work/gqa_full

# GQA with the option count varied per item -- K in {2,3,4,5,6,8}
python vdm/data/build_gqa.py --out $VDM_ROOT/work/gqa_k --k_choices 2,3,4,5,6,8

# SNLI-VE and TextVQA; the second build widens TextVQA to eight options
python vdm/data/build_other.py --out $VDM_ROOT/work/other
python vdm/data/build_other.py --out $VDM_ROOT/work/other_k8 --textvqa_k 8

# the count-balanced short TallyQA subset (498 questions)
python vdm/data/build_tallyqa.py --out $VDM_ROOT/work/tallyqa

# the main counting benchmark: the full TallyQA test release, with every image
# that matches a GQA training image (size + 64-bit difference hash) removed
python vdm/data/build_tallyqa_full.py \
    --exclude_dirs $VDM_ROOT/work/gqa_full/images/train $VDM_ROOT/work/gqa_k/images/train

# three option reorderings per evaluation item (all images)
python vdm/data/build_permutations.py --items $VDM_ROOT/work/gqa_k/gqa_items.jsonl --split val \
    --out $VDM_ROOT/work/perm/gqa_val.jsonl
python vdm/data/build_permutations.py --items $VDM_ROOT/work/other/snli_ve_test.jsonl \
    --out $VDM_ROOT/work/perm/snli_ve.jsonl
python vdm/data/build_permutations.py --items $VDM_ROOT/work/other_k8/textvqa_taskood.jsonl \
    --out $VDM_ROOT/work/perm/textvqa_k8.jsonl
python vdm/data/build_permutations.py --items $VDM_ROOT/work/tallyqa/tallyqa.jsonl \
    --out $VDM_ROOT/work/perm/tallyqa.jsonl

# original items only (work/v3eval) and test-image reorderings (work/perm_test)
python vdm/data/build_v3_eval.py
```

The calibration/test split is not stored in these files: a fixed hash of the
parent image assigns 30% of each evaluation pool to calibration and the rest to
test, identically for every system (`vdm.eval.report.calib_mask`).

The serving comparison uses 60 GQA validation images with at least 36 natural
questions each, so no question is duplicated to fill a group. Its exact
questions are listed in [`data/v3/serving_questions.tsv`](data/v3/serving_questions.tsv);
below, `$SWEEP` is a GQA item file built from those IDs with `build_gqa.py`'s
record format.

## 2. Train

One run per GPU. `--variant` selects the objective: `a2` is answer supervision
read through the backbone's own LM head (the system the paper recommends and
the one whose adapters are published), `b2` is decision cross-entropy on the
typed head, `m` adds the auxiliary terms, `b4` and `b5` are the remaining
ablations.

Which of the two GQA builds a run trains on is part of what it is. The
released system `a2` trains on the fixed build; the matched readout control
(`a2k` against `b2k`) trains both readouts on the varied build:

```bash
# a2  -- the released adapter (paper: M1), fixed build, K in {2,4}
python vdm/training/train.py --variant a2 --seed 0 \
    --train_items "$VDM_ROOT/work/gqa_full/gqa_items.jsonl" \
                  "$VDM_ROOT/work/other/snli_ve_train.jsonl" \
    --out $VDM_ROOT/runs/a2_s0 --steps 3000 --batch_size 8 --grad_ckpt

# a2k -- the same recipe on the varied build, K from 2 to 8 (paper: A2k)
python vdm/training/train.py --variant a2 --seed 0 \
    --train_items "$VDM_ROOT/work/gqa_k/gqa_items.jsonl" \
                  "$VDM_ROOT/work/other/snli_ve_train.jsonl" \
    --out $VDM_ROOT/runs/a2k_s0 --steps 3000 --batch_size 8 --grad_ckpt \
    --tag answer_sft_varied_K

# b2k -- the typed decision head on the varied build (paper: H2k)
python vdm/training/train.py --variant b2 --seed 0 \
    --train_items "$VDM_ROOT/work/gqa_k/gqa_items.jsonl" \
                  "$VDM_ROOT/work/other/snli_ve_train.jsonl" \
    --out $VDM_ROOT/runs/b2k_s0 --steps 3000 --batch_size 8 --grad_ckpt
```

Three seeds per system (`--seed 0/1/2`, runs `*_s0`, `*_s1`, `*_s2`). The 8B
runs (`a2_8b_s*`) add `--model $VDM_MODEL_8B`. On one RTX 5090 a 4B run takes
about 45 minutes and an 8B run about 65.

**Probability-targeted continuations** (paper appendix). Each released seed is
continued for 1,000 updates with the same data, LoRA, batch and schedule
shape; the four arms differ only in the objective: `c_full` (the original
full-vocabulary loss, the "it just trained longer" control), `c_ce` (candidate
cross-entropy), `c_brier` (candidate Brier) and `c_ce_perm` (candidate
cross-entropy with a fresh option order per example).

```bash
for v in c_full c_ce c_brier c_ce_perm; do for s in 0 1 2; do
  python vdm/training/train.py --variant $v --seed $s --init_ckpt $VDM_ROOT/runs/a2_s$s \
      --train_items $VDM_ROOT/work/gqa_full/gqa_items.jsonl $VDM_ROOT/work/other/snli_ve_train.jsonl \
      --out $VDM_ROOT/runs/d2_${v}_s$s --steps 1000 --batch_size 8 --lr 2e-5 --warmup 50 \
      --grad_ckpt --tag v3_d2_$v
done; done
```

About 15 minutes per continuation.

## 3. Predict

Every system is scored on the same four evaluation sets. The untrained
backbone (paper: M0) is the same command with `--ckpt` omitted and its
predictions written to `preds/B1_k`.

```bash
NAME=a2_s0
for pair in "gqa_val:$VDM_ROOT/work/gqa_k/gqa_items.jsonl:--filter_split val" \
            "snli_ve:$VDM_ROOT/work/other/snli_ve_test.jsonl:" \
            "textvqa_k8:$VDM_ROOT/work/other_k8/textvqa_taskood.jsonl:" \
            "tallyqa:$VDM_ROOT/work/tallyqa/tallyqa.jsonl:" \
            "tallyqa_l:$VDM_ROOT/work/tallyqa_l/tallyqa_l.jsonl:"; do
  IFS=":" read -r tag file extra <<< "$pair"
  python vdm/eval/predict.py --items "$file" $extra \
      --ckpt "$VDM_ROOT/runs/$NAME" --out "$VDM_ROOT/preds/$NAME/$tag.jsonl"
done

# the same systems on the reordered options
for stem in gqa_val snli_ve textvqa_k8 tallyqa; do
  python vdm/eval/predict.py --items $VDM_ROOT/work/perm/$stem.jsonl \
      --ckpt "$VDM_ROOT/runs/$NAME" --out "$VDM_ROOT/preds_perm/$NAME/$stem.jsonl"
done
```

Repeat for `B1_k`, `a2_s{0,1,2}`, `a2k_s*`, `b2k_s*`, `B1_8b` and `a2_8b_s*`.
The continuations `d2_*` predict on `work/v3eval/<stem>.jsonl` and
`work/perm_test/<stem>.jsonl` with the same command. Prediction over the GQA
evaluation split takes about 8 minutes per system.

## 4. Calibration and decision stability (paper Sec. 5-6)

`calibration_study.py` fits temperatures and thresholds on calibration images
and scores every system whose predictions exist under `preds/`, so its output
files differ only in which systems were present when it ran. The paper reads
`stage_c.json` (base systems, after step 3), `stage_c_d2.json` (after the
continuations) and `stage_c_all*.json` (everything except the APIs).

```bash
R=$VDM_ROOT/reports/v3; mkdir -p $R/data

# after step 3: base systems
python vdm/eval/calibration_study.py --out $R/stage_c.json
python vdm/eval/perm_ensemble.py --stage_c $R/stage_c.json --out $R/perm_ensemble.json

# after the d2_* predictions exist
python vdm/eval/calibration_study.py --out $R/stage_c_d2.json
python vdm/eval/permutation_study.py --stage_c $R/stage_c_d2.json --out $R/permutation_d2.json

# all non-API systems; _tl uses the full TallyQA build as the counting task
python vdm/eval/calibration_study.py --out $R/stage_c_all.json
python vdm/eval/calibration_study.py --stems gqa_val snli_ve textvqa_k8 tallyqa_l \
    --out $R/stage_c_all_tl.json
python reports/ranking_metrics.py --stage_c $R/stage_c_all_tl.json --out $R/ranking_metrics.json
python reports/tallyqa_overlap_acc.py --out $R/data/tallyqa_overlap_acc.json

# after step 6: do frozen accept/review decisions change between execution paths?
python vdm/eval/drift_decisions.py --stage_c $R/stage_c.json --v3 $R --out $R/drift_decisions.json
```

Accuracy is reported per benchmark with the four weighted equally, and
confidence intervals come from a bootstrap clustered on the parent image, so
several questions about one image cannot count as independent evidence.

## 5. Hosted decision APIs

The two APIs were queried in November 2026 with pinned model versions
(OpenAI Decisions through OpenRouter, and TypeSafe Jev). Keys are read from a
`.env` file at the repository root, which is git-ignored:

```text
open_router_key=...
type_safe_key=...
```

The item files store image paths under the `$VDM_ROOT` of the machine that
built them; `--image_root` points at a local copy of that tree.

```bash
A=$VDM_ROOT/api_runs/full
for prov in openrouter typesafe; do
  for stem in gqa_val snli_ve textvqa_k8 tallyqa; do
    python vdm/bench/decision_api_eval.py --provider $prov --image_root $VDM_ROOT \
        --items $VDM_ROOT/work/v3eval/$stem.jsonl --out $A/$prov/$stem.jsonl
    python vdm/bench/decision_api_eval.py --provider $prov --image_root $VDM_ROOT \
        --items $VDM_ROOT/work/perm_test/$stem.jsonl --out $A/$prov/perm_$stem.jsonl
  done
  python vdm/bench/decision_api_eval.py --provider $prov --image_root $VDM_ROOT \
      --items $VDM_ROOT/work/tallyqa_l/tallyqa_l.jsonl --out $A/$prov/tallyqa_l.jsonl
done

python vdm/bench/api_to_preds.py --runs $A --out $VDM_ROOT     # -> preds/API_*, preds_perm/API_*
python vdm/eval/calibration_study.py --out $R/stage_c_api.json
python vdm/eval/calibration_study.py --stems gqa_val snli_ve textvqa_k8 tallyqa_l \
    --out $R/stage_c_api_tl.json
python vdm/eval/permutation_study.py --stage_c $R/stage_c_api.json \
    --perm_items $VDM_ROOT/work/perm_test --out $R/permutation_api.json
python reports/ranking_metrics.py --stage_c $R/stage_c_api_tl.json --systems API_luna API_jev \
    --out $R/ranking_metrics_api.json
```

The repeat check re-sends the first 1,500 original GQA and SNLI-VE questions
and all short-TallyQA questions unchanged into `api_runs/repeat/`, then:

```bash
python reports/api_repeat.py --runs $A --repeat $VDM_ROOT/api_runs/repeat \
    --perm_items $VDM_ROOT/work/perm_test --out $R/api_repeat.json
```

## 6. Serving (paper Sec. 7)

Four paths on the same merged weights: **S0** HF full sequences, **S1** HF
shared prefix, **S2** vLLM without and **S3** with prefix caching.

```bash
M=$VDM_ROOT/models/merged/a2_s0
mkdir -p $R/stage_b $R/stage_b_matrix $R/stage_b_load
python vdm/training/merge_lora.py --ckpt $VDM_ROOT/runs/a2_s0 --out $M

# one group at a time: time per question and KV memory
python vdm/bench/matrix_hf.py --model $M --items $SWEEP --out $R/stage_b_matrix/hf.json
$VLLM_PY -m vdm.bench.matrix_vllm --model $M --items $SWEEP --prefix_caching 0 --out $R/stage_b_matrix/s2.json
$VLLM_PY -m vdm.bench.matrix_vllm --model $M --items $SWEEP --prefix_caching 1 --out $R/stage_b_matrix/s3.json
python vdm/bench/matrix_report.py --hf $R/stage_b_matrix/hf.json --s2 $R/stage_b_matrix/s2.json \
    --s3 $R/stage_b_matrix/s3.json --out $R/stage_b_matrix/matrix.json

# sustained load: one Poisson arrival schedule replayed against each path
for n in 8 32; do
  [ $n = 8 ] && RATES="2 4 6 8 10 12 14 16" || RATES="1 2 3 4 5 6 7 8"
  python vdm/bench/load_hf.py --model $M --items $SWEEP --n $n --rates $RATES \
      --out $R/stage_b_load/s1_n$n.json
  $VLLM_PY -m vdm.bench.load_vllm --model $M --items $SWEEP --prefix_caching 0 --n $n \
      --rates $RATES --out $R/stage_b_load/s2_n$n.json
  $VLLM_PY -m vdm.bench.load_vllm --model $M --items $SWEEP --prefix_caching 1 --n $n \
      --rates $RATES --out $R/stage_b_load/s3_n$n.json
done

# numerical parity of the engine against HF predictions
for apc in 0 1; do
  $VLLM_PY -m vdm.bench.vllm_parity --model $M --hf_preds $VDM_ROOT/preds/a2_s0 \
      --prefix_caching $apc --out $R/stage_b/parity_a2_s0_apc$apc.json
done
```

The parity run for the untrained backbone (`B1_k`) uses the backbone path in
place of `$M`. For the native decision endpoint (S4), serve a model with the
development vLLM build (`vllm serve $M --served-model-name visual-jev-a2s0
--port 8100 --enable-prefix-caching`) and run
`python -m vdm.bench.systemone_eval --model visual-jev-a2s0 --out_dir $VDM_ROOT/preds/S4_a2_s0`.

## 7. Manifest, tables and figures

```bash
python vdm/eval/manifest.py --code_commit $(git rev-parse HEAD) --out $R/manifest.json
python reports/make_tables_v3.py --results $R
python reports/v3_figures.py --stage_c $R/stage_c_all_tl.json --tally tallyqa_l --out_dir $R/figures_tl
python reports/v3_figures.py --stage_c $R/stage_c.json --out_dir $R/figures
python reports/v3_serving_figure.py --results $R
```

## First paper version

The first version's results are in the top-level `data/` directory. After
steps 1-3, its comparison is scored and its tables regenerated with:

```bash
python vdm/eval/benchmarks.py --out "$VDM_ROOT/reports/benchmarks.json" \
  --variants B1=B1 a2_s0=a2_s0 a2_s1=a2_s1 a2_s2=a2_s2 \
             b2_s0=b2_s0 b2_s1=b2_s1 b2_s2=b2_s2 \
             b2k_s0=b2k_s0 b2k_s1=b2k_s1 b2k_s2=b2k_s2 \
             m_s0=m_s0 mk_s0=mk_s0 \
             B1_8b=B1_8b a2_8b_s0=a2_8b_s0 a2_8b_s1=a2_8b_s1 a2_8b_s2=a2_8b_s2

cd ..
mkdir -p paper-output/tables paper-output/figures
python code/reports/make_tables.py --out_dir paper-output/tables \
    --benchmarks data/benchmarks.json --bench data/bench.json \
    --bench_8b data/bench_8b.json --precision data/precision.json \
    --triples_all data/triples_all.json --triples_b1 data/triples_B1.json \
    --report data/report_gqa.json --deploy data/deploy_gqa.json \
    --leak data/leak.json
python code/reports/figures.py --out_dir paper-output/figures \
    --bench data/bench.json --benchmarks data/benchmarks.json \
    --bench_8b data/bench_8b.json --figures sweep frontier
```

Each `NAME=DIR` pair names a system and the directory holding its predictions.
The name decides which output the system is read through -- the answer-SFT and
untrained baselines are read from the LM head, the typed variants from the
decision head -- so scoring a run under the wrong name measures a head it never
trained. `vdm/eval/benchmarks.py` keys that choice on the variant prefix, so a
new run name has to be registered in its `READOUT` map. Adding `a2k` without
registering it scored 0.247 instead of 0.760, which looks like a failed training
run and is really an answer-SFT system read through an untrained decision head.

The first version's image-resolution statement and TallyQA overlap are
corrected in v2; see the README.
