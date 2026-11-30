# Visual Anchoring for Scenario-Guided Forecasting (Visan)

> [[Paper](https://openreview.net/forum?id=cINiv4G0rX)] [[Project Page](https://deepauto-ai.github.io/visan/)] [[Poster](static/pdfs/poster.pdf)] [[Slides](static/pdfs/slides.pdf)]

Code, data, and saved outputs of the NeurIPS 2026 paper *Visual Anchoring for Scenario-Guided
Forecasting* (Patara Trirat, Jay Heo, Heejun Lee, Sung Ju Hwang).

A multimodal large language model (MLLM) forecaster takes a forward-looking scenario as a soft
constraint whose influence across the horizon is uncharacterized and untunable. The paper proves
a closed-form Lipschitz upper envelope on the scenario drift, the gap between paired-seed
forecasts that differ only in the scenario, and shows that periodic re-injection of the scenario
as text does not stabilize it. It proposes **Visan**, a multimodal prompt that renders the
lookback, the scenario, and the historical context as one chart.

## Repository

```
visan/                the package
  config.py           paths and the configs in configs/
  data.py             the WIT and MacroLens samples (Section 5.1)
  prompts.py          every prompt of the paper (Appendix C)
  charts.py           the Visan chart, the Chart of Section 5.6, and the CSV image
  forecaster.py       sends a prompt to an MLLM (vLLM or OpenRouter) and parses the forecast
  parsing.py          the forecast parser
  runs.py             where each saved run lives, and the run logs
  metrics.py          MAE, SMAPE, and bootstrap confidence intervals
  attention/          the attention capture of the diagnostic (Appendix D)
experiments/          drift.py (Section 5.2), attention.py (5.3), reinjection.py (5.4),
                      decomposition.py (5.6)
paper/                the scripts behind Tables 2, 3, and 5 and Figures 1 to 5
preprocessing/        wit.py, random_text_pool.py, and macrolens.py, which build data/
configs/              dataset/ (WIT, MacroLens) and model/ (the five MLLMs)
data/wit/             the processed WIT data (wit_v1.jsonl, splits.json) and the held-out
                      random-text pool (random_text_pool.json)
data/macrolens/       a MacroLens subset in the format of the evaluated one but not identical to it
                      (macrolens_v1.jsonl, 1,000 samples)
outputs/              the saved runs behind Tables 2, 3, and 5 and Figures 2 and 4 (four archives)
scripts/              run_open_weight.sh, which runs every experiment of one open-weight MLLM, and
                      serve_exaone.py, which serves EXAONE-4.5 with vLLM
index.html, static/   the project page (deepauto-ai.github.io/visan), with the poster and slides in
                      static/pdfs/
```

`python -m preprocessing.wit --raw-dir <WIT data folder>` writes `wit_v1.jsonl` and `splits.json`
from the raw WIT files, `python -m preprocessing.random_text_pool` writes `random_text_pool.json`
from them, and `python -m preprocessing.macrolens --benchmark-dir <folder>` writes
`macrolens_v1.jsonl` from the files of the MacroLens benchmark, which this release does not
include. The released subset was built on 2026-05-24; run on later versions of the benchmark
files, the script draws a different subset.

## Setup

Python 3.11, with CUDA 12.8 for the experiments (four 80 GB GPUs for the open-weight MLLMs):

```bash
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 torchvision==0.26.0+cu128
pip install "vllm @ git+https://github.com/vllm-project/vllm.git@ec7aafc02ae86c41edf2f245df793a37bd097fc4"
pip install "transformers @ git+https://github.com/nuxlear/transformers.git@31991e758f53bebaed91a066ed9ceb476a3c7777"
pip install -r requirements.txt
```

The scripts in `paper/` need only numpy, scipy, omegaconf, matplotlib, pillow, and fonttools. The
figures use the URW Nimbus Sans fonts (`fonts-urw-base35` on Debian and Ubuntu) and fall back to
DejaVu Sans without them. Run every command from the repository root.

## Tables and Figures

Unpack the saved runs, then run the scripts. Each writes into `results/`, and all but `figure1` and
`figure3` also print the numbers they tabulate or plot.

```bash
for f in outputs/*.tar.gz; do tar -xzf "$f"; done
python -m paper.figure1         # Figure 1
python -m paper.table2_figure2  # Table 2 and Figure 2
python -m paper.table3          # Table 3
python -m paper.table5          # Table 5
python -m paper.figure4         # Figure 4
python -m paper.figure3         # Figure 3
python -m paper.figure5         # Figure 5
```

| Paper | Experiment | Script | Saved runs |
|---|---|---|---|
| Figure 1 | | `paper/figure1.py` | WIT sample `Economy_long_term_0146` |
| Table 2, Figure 2 (Section 5.2) | `experiments/drift.py` | `paper/table2_figure2.py` | `outputs/drift.tar.gz` |
| Table 3 (Section 5.3) | `experiments/attention.py` | `paper/table3.py` | `outputs/attention.tar.gz`, `outputs/drift.tar.gz` |
| Table 5 (Section 5.4) | `experiments/reinjection.py` | `paper/table5.py` | `outputs/reinjection.tar.gz` |
| Figure 4 (Section 5.6) | `experiments/decomposition.py` | `paper/figure4.py` | `outputs/decomposition.tar.gz` |
| Figure 3, Figure 5 (Section 5.5) | | `paper/figure3.py`, `paper/figure5.py` | not included (see below) |

The runs behind Table 4, Figure 3, Table 6, and Figure 5 predate this release, and their saved
outputs are not included. `paper/figure3.py` and `paper/figure5.py` redraw Figures 3 and 5 from the
values in the submitted version of the paper (Figure 5 from the vector data of its figure,
`paper/submitted_figure3.pdf`). `visan/prompts.py` builds the prompts of these runs as Appendix C
prints them.

## Experiments

The open-weight MLLMs are served with vLLM in FP8 (the command is in the header of each file in
`configs/model/`), and GPT-5.1 and Gemini-3-Flash run through OpenRouter (`OPENROUTER_API_KEY`).
Every config decodes greedily (temperature 0). Through OpenRouter, GPT-5.1 still returns different
forecasts for different seeds (Appendix C).

```bash
bash scripts/run_open_weight.sh llama4_scout          # also qwen3_5_122b_a10b, exaone4_5_33b
python -m experiments.decomposition gpt5_1            # also gemini3_flash_preview
```

`run_open_weight.sh` serves the model and runs `drift`, `reinjection` (with the scenario and with
`--random-text`), and `decomposition` (for EXAONE-4.5 also `--temperature 0.3`, the robustness
check of Section 5.6), then stops vLLM and runs `attention`, which loads the model with Hugging
Face Transformers and replays the saved scenario runs of seed 0. A driver reads a run that already
exists in `outputs/` instead of generating it again, so with the archives unpacked it regenerates
nothing.

## Visan

The Visan prompt of a sample (Section 4, Appendix C) is the 1024 × 768 chart followed by the
directive, in one multimodal call:

```python
import asyncio
from visan.config import model_config
from visan.data import visan_samples
from visan.forecaster import Forecaster
from visan.prompts import visan_prompt

sample = visan_samples("wit")[0]
forecaster = Forecaster(model_config("gpt5_1"))
result = asyncio.run(forecaster.forecast(visan_prompt(sample), int(sample["horizon"]), seed=0))
print(result.values())
```

## Saved Runs

Each archive unpacks under `outputs/`. A run is one JSON file with the forecast values
(`trajectory`, with `null` where a value did not parse), the model's reply (`raw_output`, kept for
the single-call runs of `drift`), and its token counts; `visan.forecaster.ForecastResult.load`
reads it.

| Archive | Contents |
|---|---|
| `drift.tar.gz` | `outputs/drift/runs/<model>/`: 7,200 runs (3,600 pairs) of the three open-weight MLLMs |
| `attention.tar.gz` | `outputs/attention/captures/<model>/`: 1,200 attention captures |
| `reinjection.tar.gz` | `outputs/reinjection/runs/<model>/`: 14,400 runs of re-injection with the scenario and with random text |
| `decomposition.tar.gz` | `outputs/decomposition/runs/<model>/`: 21,600 runs of the five MLLMs, and `outputs/decomposition/logs/`: the six run logs that Figure 4 reads |

Model folders use the config names `llama4_scout`, `qwen3_5_122b_a10b`, `exaone4_5_33b`, `gpt5_1`,
and `gemini3_flash_preview`. A run file is `<sample>_seed<seed>_<name>.json`, where the name is
the one the run was saved under; `visan/runs.py` maps each name to the prompt of the paper:

| Name in the file | Prompt |
|---|---|
| `text_S`, `text_N` | The paired-run prompt (Appendix C) with the scenario and with the neutral placeholder |
| `text_reinj_S`, `text_reinj_N` | Re-injection (Appendix C), k = 20 |
| `text_rand_S`, `text_rand_N` | Re-injection of random text from a fixed list of common English words (Section 5.4) |
| `no_fix` | Text-only (Section 5.6) |
| `text_bare`, `text_lowprec`, `csv_image` | Bare Directive, Reduced Precision, CSV as Image |
| `visan_k20`, `chart_tail20` | Chart and Chart + Tail |
| `no_fix_regen`, `visan_regen` | Text-only and Chart at temperature 0.3 (folder `exaone4_5_33b_t0.3`) |

- The runs behind Tables 2, 3, and 5 and Figures 2 and 4 replace, by the next samples of the
  same domain, the WIT samples on which some model emitted values above 100 times the largest
  history value (50 of the 400 samples of Tables 2, 3, and 5, and 4 of the 200 samples of
  Figure 4). The list is in `configs/dataset/wit.yaml`. Set `excluded_sample_ids: []` to load the
  samples without replacement.
- Table 2 and Figure 2 use the paired runs in which both forecasts are complete, so every horizon
  is summarized over the same runs. Table 3 correlates each attention capture with the drift of
  the same paired run (seed 0) at each probed horizon, over the samples whose two runs reach that
  horizon. Ties take average ranks.
- Table 5 uses random text from a fixed list of common English words, length-matched in
  characters (`experiments/reinjection.py --random-text`). `data/wit/random_text_pool.json` is a
  pool of held-out WIT economy news built as Appendix C describes (2,505 items, shuffled with
  seed 42).
- The paired runs use seeds 0, 1, and 2, the attention captures replay seed 0, and the bootstrap
  CIs use B = 1,000.
- `visan.charts.csv_image` renders CSV as Image as the reported runs did. It does not wrap lines
  and allows about 14 pixels for each line, so lines longer than the image width are cut at its
  right edge, and on the 200 WIT samples of Figure 4 the last one to five history rows fall below
  its bottom.
- The CIs in the decomposition logs come from bootstrap seeds that the runs did not record;
  `experiments/decomposition.py` fixes its seeds, so on the saved runs it reproduces the means and
  counts of the logs and draws new CIs.

## License

The code is MIT (see `LICENSE`). The MacroLens subset is derived from the MacroLens curated panel
(Trirat et al., arXiv:2606.24950v1), which is CC BY 4.0. The upstream assets keep their own terms:

| Asset | Source | License or terms |
|---|---|---|
| WIT (What If TSF, arXiv:2601.08509v1) | github.com/jinkwan1115/WhatIfTSF | The repository states no license (checked 2026-10-15) |
| MacroLens inputs | Yahoo Finance prices (via yfinance), SEC EDGAR filings and XBRL facts, FRED and EIA series | The terms of each source |
| Llama-4-Scout-17B-16E-Instruct | huggingface.co/meta-llama | Llama 4 Community License Agreement |
| Qwen3.5-122B-A10B-FP8 | huggingface.co/Qwen | Apache-2.0 |
| EXAONE-4.5-33B-FP8 | huggingface.co/LGAI-EXAONE | EXAONE AI Model License Agreement 1.2 - NC |
| GPT-5.1, Gemini-3-Flash-Preview | OpenRouter API | The OpenAI and Google terms of service |

## Citation

```bibtex
@inproceedings{trirat2026visan,
  title     = {Visual Anchoring for Scenario-Guided Forecasting},
  author    = {Trirat, Patara and Heo, Jay and Lee, Heejun and Hwang, Sung Ju},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
