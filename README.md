<p align="center">
  <img src="assets/brand/visual-jev.svg?v=2" width="72" height="72" alt="Visual Jev blue and teal Victory V logo">
</p>

<h1 align="center">Visual Jev</h1>

<p align="center">
  <strong>Accurate and Efficient Decisions from Shared Visual Context</strong><br>
  <sub>Guanxu Yu · Yuhang Yao</sub>
</p>

<p align="center">
  <a href="https://guanxuyu-sv.github.io/Visual-Jev/"><b>🌐 Website</b></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2609.25845"><b>📄 Paper</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/guanxuyu/visual-jev-4b-answer-sft"><b>🤗 visual-jev-4b</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/guanxuyu/visual-jev-8b-answer-sft"><b>🤗 visual-jev-8b</b></a>
</p>

<p align="center"><b>One image. Independent questions. Shared compute.</b></p>

Visual Jev extends the Jev decision interface to vision: encode an image and shared context once, run independent question branches together, and return probabilities over the choices in each request. The recommended system is **answer-supervised Qwen3-VL-4B LoRA with the existing LM head**.

## Small model. Strong decisions.

**88.5% macro accuracy** · **+2.77 pp vs. TypeSafe Jev** · **+5.06 pp vs. OpenAI Decisions**

[![Visual Jev 4B compared with TypeSafe Jev and OpenAI Decisions on accuracy, AUROC, and NLL](assets/figures/api_comparison.svg)](https://guanxuyu-sv.github.io/Visual-Jev/#apis)

<sub><a href="https://arxiv.org/abs/2609.25845">Paper, Table 4</a> · <a href="https://guanxuyu-sv.github.io/Visual-Jev/#apis">Full results &amp; protocol</a>. Four benchmarks, November 2026. Visual Jev uses task SFT; API training data are unknown. Jev leads on ECE and TextVQA.</sub>

## One image, six questions

<p align="center">
  <a href="https://guanxuyu-sv.github.io/Visual-Jev/#demo"><img src="assets/figures/multi_question_inference.gif" alt="One image and shared context are cached, then six independent questions return probability distributions" width="900"></a>
</p>

<p align="center"><sub>One visual encoding, six independent probability distributions. <a href="https://guanxuyu-sv.github.io/Visual-Jev/#demo">Explore real model outputs ↗</a></sub></p>

## Try the released model

**CUDA or Apple Silicon MPS · Inference only · No training dataset required**

From the repository root, create an environment and install dependencies. On a Mac, use a regular macOS PyTorch build, as below; the CUDA wheel command in the reproduction guide is for NVIDIA systems.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision
pip install -r code/requirements.txt
```

Run the included image and six-question request:

```bash
python code/examples/quickstart.py \
    --image assets/figures/demo_bottle.jpg \
    --request-file code/examples/bottle_questions.json --device auto
```

The runner downloads the 4B backbone and adapter on first use, caches the image and shared `state`, and returns choices and probabilities. `--device auto` selects CUDA first, then Apple MPS. It supports `choice` questions with **2–16 options**; the demo includes `incorrect_question` for false premises.

**Can a question contain an image?** Not currently. The image is the single shared input encoded once into the cached prefix; each question and its candidates are text only (`--question`, or `instructions` in the request file). To ask about several images, run one request per image.

<details>
<summary><b>Use your own image or the 8B adapter</b></summary>

Classify your own image among choices you supply:

```bash
python code/examples/quickstart.py --image /path/to/image.jpg \
    --question "What animal is in the image?" \
    --choices cat dog bird other --device auto
```

For multiple questions, use the named `questions` and shared `state` format in [`bottle_questions.json`](code/examples/bottle_questions.json). The included example covers presence, count, objects, spatial relations, and color; it catches the dog/person mismatch with 0.966 probability.

To use **visual-jev-8b**, append:

```bash
--model Qwen/Qwen3-VL-8B-Instruct \
--adapter guanxuyu/visual-jev-8b-answer-sft
```

The 8B adapter needs about twice the memory. On the paper's held-out test images it reaches **89.3%** four-benchmark macro accuracy, against **88.5%** for 4B.

</details>

<details>
<summary><b>Calibrate probabilities before making accept-or-review decisions</b></summary>

The raw probabilities are overconfident, so do not threshold them directly. Collect the option logits on a few hundred labelled questions from your own task (`--save-logits calib.jsonl`, then add a `"label"` with the index of the correct option to each line), and fit a temperature and a risk threshold on them:

```bash
python code/examples/calibrate.py fit   --scores calib.jsonl --risk 0.05 0.1 --out calibration.json
python code/examples/calibrate.py apply --scores new.jsonl --calibration calibration.json --risk 0.05
```

`apply` accepts the answers whose calibrated top probability clears the threshold and marks the rest for review. Fit on data from the task you deploy on: a temperature carried over from another task calibrates clearly worse. The thresholds are empirical, not guarantees: in the paper, a frozen 5% cutoff realized **5.3%** risk on held-out TallyQA images, and **10.8%** when fitted on only 160 calibration questions. Keep the option order fixed between fitting and deployment, because reordering the same options changes **17%** of SNLI-VE accept-or-review decisions even after calibration. The 8B model card lists the temperatures we fitted per benchmark (`temperatures.json`).

</details>

## Research at a glance

| Finding | Evidence from the paper |
| --- | --- |
| **Fine-tune for the target task.** | Answer SFT raises the 4B model's macro accuracy from **83.4% → 88.5%** and error-discrimination AUROC from **0.834 → 0.890**. Gains concentrate on the trained task families; TextVQA is near ceiling and 4B counting accuracy declines. |
| **Use the existing LM head.** | With matched training, the LM-head readout reaches **0.889** macro accuracy (NLL 0.304) against **0.884** (NLL 0.332) for a typed decision head. |
| **Calibrate per task, but test the thresholds.** | Temperature scaling lowers NLL and ECE, yet frozen confidence cutoffs still exceed their nominal error targets on held-out images. |
| **Decisions are less stable than accuracy.** | Reordering the options keeps mean accuracy within about a point but changes **17%** of SNLI-VE accept-or-review decisions. Hosted APIs are also sensitive to order, and the Jev API changes its top answer on some identical repeated requests. |
| **Share work across questions.** | At **32 questions per image**, the shared prefix cuts time per question from **20.5 → 5.6 ms** (**3.7×**) on identical weights. vLLM prefix caching uses **24.3%** of the KV memory and wins under load at 8 questions per image. |

<sub>Held-out test images from GQA, SNLI-VE, TextVQA and TallyQA; Qwen3-VL-4B; one RTX 5090, bfloat16. Every number comes from [`data/v3`](data/v3) through `code/reports/make_tables_v3.py`.</sub>

<details>
<summary><b>Architecture · shared context, isolated decisions</b></summary>

![Visual Jev architecture: a shared visual prefix, isolated question branches, and LM-head readout](assets/figures/architecture.png)

The image and shared text form a cached prefix. Each branch reads only its own question and candidates; branches cannot see one another’s answers. Candidate-token logits at each `Answer:` position are normalized over the valid choices. The typed heads in the diagram are experimental controls.

[Architecture walkthrough on the website ↗](https://guanxuyu-sv.github.io/Visual-Jev/#method)

</details>

<details>
<summary><b>Efficiency · four execution paths on the same weights</b></summary>

![Time per question, KV memory and p95 latency under load for HF full sequences, HF shared prefix, vLLM without and with prefix caching](assets/figures/serving.png)

The paper compares four paths on the same merged weights and images: **S0** HF full sequences, **S1** HF shared prefix (Visual Jev), **S2** vLLM without prefix caching and **S3** vLLM with prefix caching.

- **One group at a time (a).** At `N = 32`, S1 takes **5.6 ms** per question against **20.5 ms** for S0; S3 takes **7.0 ms** and S2 **19.0 ms**. At `N = 1`, prefix sharing adds overhead. The shared figure is the batch time divided by `N`, a throughput measure, not the latency of one independently arriving request.
- **Memory (b).** S1 copies the prefix state into every question branch; S3 stores shared blocks once, so a group needs **24.3%** of S1's KV memory and about **6×** as many groups fit in a fixed budget.
- **Sustained load (c, d).** Replaying one Poisson arrival schedule, S3 still keeps up at 16.2 groups/s with 8 questions per image, while S1 saturates at 10.9. With 32 questions per image S1 saturates later (5.6 against 4.9 groups/s).
- **Same decisions.** Over 1,920 questions, S1, S2 and S3 change 3, 1 and 0 argmax decisions relative to S0.

Timings include image processing and prefill on one RTX 5090 in bfloat16, on a shared machine. See the [paper](https://arxiv.org/abs/2609.25845) for the full protocol and limitations.

</details>

[Interactive latency explorer](https://guanxuyu-sv.github.io/Visual-Jev/#explorer) · [Controls, limitations & negative results](https://guanxuyu-sv.github.io/Visual-Jev/#research)

## Corrections & evaluation notes

The [current paper version (v2)](https://arxiv.org/abs/2609.25845) corrects two statements in v1 and documents a fixed threshold bug. The numbers on this page are from v2.

<details>
<summary><b>What changed since v1 and its measured impact</b></summary>

- **Image resolution.** v1 stated a budget of 196 visual tokens (`max_pixels = 200,704`). The code set that through an image-processor attribute which the Transformers release we used ignores, so every training, evaluation and timing run used the processor's default, which keeps native resolution: a 500×500 GQA image becomes 256 visual tokens. All execution paths still agree with each other, and v2 states the actual resolution. The quickstart's `--max-pixels` has no effect for the same reason.
- **TallyQA overlap.** In v1's 498-question TallyQA subset, 46 images (9.2%) are copies of GQA training images. Accuracy on them is not higher (0.341 against 0.366 on the others for the 4B adapter). v2's main counting benchmark is rebuilt from the full TallyQA test release with every image matching a GQA training image removed; the short subset is reported separately.

The risk-threshold code also had a bug, now fixed: when several questions tied at the threshold confidence, it could pick a cut inside the tie, and the resulting threshold then admitted the whole tied group, exceeding the target on the calibration data. Thresholds now fall only between distinct confidence values (`code/tests/test_threshold.py`). Ties are rare in the adapters' continuous probabilities: re-running the 4B and 8B threshold analysis with the fix moved 4 of 48 thresholds, changing coverage by at most 0.4 points and realized risk by at most 0.001. Rounded or discretized probabilities tie far more often and are affected much more.

</details>

## Reproduce the paper

Follow [REPRODUCE.md](REPRODUCE.md) for datasets, training, evaluation, and the exact environment. The scored outputs in [`data/`](data/) can be inspected without a GPU.

<details>
<summary><b>Workflow, repository layout & scope</b></summary>

Follow the [end-to-end reproduction guide](REPRODUCE.md) for the exact environment, dataset layout, commands, and evaluation settings. The workflow is:

1. Obtain the source datasets and build the question records for GQA, SNLI-VE, TextVQA, and TallyQA (full test release, de-duplicated against GQA training images).
2. Train the answer-supervised LoRA system, the matched head controls and the probability-targeted continuations. The published [4B](https://huggingface.co/guanxuyu/visual-jev-4b-answer-sft) and [8B](https://huggingface.co/guanxuyu/visual-jev-8b-answer-sft) adapters contain the recommended system's LoRA weights.
3. Predict on the four evaluation sets and their option reorderings, run the calibration, stability and serving studies, and regenerate every table with `code/reports/make_tables_v3.py`.

`python code/reports/make_tables_v3.py` regenerates all of the paper's tables and quoted numbers from [`data/v3`](data/v3) without a GPU; the output matches the arXiv v2 source byte for byte. Reproducing the predictions requires the source datasets, backbone weights, and a GPU. Per-question predictions are not yet published.

```text
code/vdm/               data building, training, evaluation and serving benchmarks
code/examples/          minimal inference and calibration examples
code/reports/           tables and figure generation
data/v3/                scored results behind the current paper (v2)
data/                   scored results behind v1
site/                   website source and build scripts
docs/index.html         generated GitHub Pages site
assets/figures/         README figures and the bottle demo image
REPRODUCE.md           end-to-end reproduction guide
```

The paper covers one backbone family at two sizes, four forced-choice benchmark conversions, and a single-machine timing setup. Its scope and statistical limitations are described in the [manuscript](https://arxiv.org/abs/2609.25845).

</details>

## Citation

```bibtex
@misc{yu2026visualjev,
  title        = {Visual Jev: Accurate and Efficient Decisions from Shared Visual Context},
  author       = {Guanxu Yu and Yuhang Yao},
  year         = {2026},
  eprint       = {2609.25845},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url          = {https://arxiv.org/abs/2609.25845}
}
```

## License

The repository's code and documentation are released under [Apache-2.0](LICENSE). The [LoRA adapter](https://huggingface.co/guanxuyu/visual-jev-4b-answer-sft) is also listed as Apache-2.0 on its model card. The Qwen backbone, source datasets, and paper are distributed under their respective upstream terms.

<details>
<summary><b>Website development</b></summary>

The [project website](https://guanxuyu-sv.github.io/Visual-Jev/) presents examples, a latency explorer, and negative results. Its figures are generated from the scored outputs in `data/`. Regenerate the API comparison figure after changing its source data, then rebuild the page:

```bash
uv run --with matplotlib python site/make_api_comparison.py
python3 site/build_site.py --reports data --demos data/demos.json
```

`docs/index.html` is generated output; edit `site/template.html` to change the website. `site/make_demos.py` builds `data/demos.json` from raw per-example predictions and model input images, which are not stored in this repository.

</details>
