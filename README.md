# HCPD: Hierarchical Text Classification via Class Profiling and Disambiguation

LLM-based hierarchical text classification without any parameter update.
From a few labeled documents per class, the LLM writes a **profile** for every class
and a **disambiguation rule** for every pair of classes it actually confuses. At
inference it classifies **top-down** with the profiles, then re-decides the
prediction among the most confusable classes with their rules.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env     # OPENAI_API_KEY, or VLLM_BASE_URL for a self-hosted model
```

- **Datasets:** `wos`, `dbpedia`, `amazon`. The taxonomies and the evaluation splits of
  Xia et al. (2025) are in `dataset/{dataset}/`.
- **Models:** an OpenAI model id (e.g. `gpt-5.4-mini`), or `vllm/<served-name>` for a
  vLLM OpenAI-compatible server (e.g. `vllm/Qwen/Qwen2.5-32B-Instruct`).
- **Released artifacts:** the profiles and rules used in the paper, for both backbones
  and the three reference samples (`n10_seed0`, `n10_seed1`, `n10_seed42`, m = 10), are in
  `dataset/{dataset}/generated/`. Inference runs on them directly.

## Inference

```bash
# HCPD (TD + Prof. + Dis.): the profile run first, then the disambiguation on top of it
python main.py --dataset wos --model gpt-5.4-mini --use_desc --exp_tag n10_seed42
python main.py --dataset wos --model gpt-5.4-mini --use_desc --use_criteria --exp_tag n10_seed42

# Ablations of Tables 1-2
python main.py --dataset wos --model gpt-5.4-mini                                  # TD, class names only
python main.py --dataset wos --model gpt-5.4-mini --method all_in_one              # w/o TD, class names only
python main.py --dataset wos --model gpt-5.4-mini --method all_in_one --use_desc --exp_tag n10_seed42
python main.py --dataset wos --model gpt-5.4-mini --method all_in_one --use_desc --use_criteria --exp_tag n10_seed42

# Mean ± std over the three reference samples
python compare.py --seeds
```

| Argument | Default | Description |
|---|---|---|
| `--method` | `topdown_beamsearch` | `topdown_beamsearch` (TD) or `all_in_one` (w/o TD: one flat prompt) |
| `--use_desc` | off | class profiles in the prompts (Prof.) |
| `--use_criteria` | off | disambiguation (Dis.) on top of the `--use_desc` run |
| `--exp_tag` | | which profiles and rules to use, `n{m}_seed{s}` |
| `--beam_size` | `5` | beam width B of top-down |
| `--topk_confusion` | `5` | confusion-prone alternatives K per candidate |
| `--seed` | `42` | decoding seed forwarded to the API |
| `--max_workers` | `25` | concurrent requests |

Predictions, per-document details and scores (Micro / Macro / Example-F1) are written to
`results/{exp_tag}/{dataset}/{profile|profile+disambiguation|only_class_name}/{method}/{model}/`.
A finished run is re-scored instead of re-run.

## Building profiles and rules

Building needs the labeled documents the sample is drawn from: the **Available** split
of each dataset (the corpus minus the evaluation split, see the paper's appendix), placed at

| Dataset | File | Columns |
|---|---|---|
| WOS | `dataset/wos/WOS_train.csv` | no header: level 1, level 2, text |
| DBpedia | `dataset/dbpedia/DBPEDIA_train.csv` | no header: level 1, level 2, level 3, text |
| Amazon | `dataset/amazon/AMAZON_train.csv` | header with `Cat1`, `Cat2`, `Cat3`, `Text` |

```bash
# Step 1     sample up to m documents per leaf class and write the profiles, bottom-up
python build.py desc     --dataset wos --model gpt-5.4-mini --sample_n 10 --seed 42
# Steps 2+3  classify the sample with the profiles, record the directional confusions,
#            and write one rule per confused pair
python build.py criteria --dataset wos --model gpt-5.4-mini --method topdown_beamsearch --sample_n 10 --seed 42
# or both at once
python build.py all      --dataset wos --model gpt-5.4-mini --method topdown_beamsearch --sample_n 10 --seed 42
```

Build `--method all_in_one` as well to run the w/o TD + Dis. ablation. Artifacts go to
`dataset/{dataset}/generated/n{m}_seed{s}/`:

```
class_profile/{model}/class_profile.json                  profiles, per level
criteria/{model}/{method}/pair_confusion.csv              directional confusion rates on the sample
criteria/{model}/{method}/criteria.json                   one rule per confused pair
```

## Layout

```
main.py               inference and evaluation
build.py              offline pipeline: profiles, confusions, rules
compare.py            results table (mean ± std over seeds)
config.py             dataset files and artifact paths
src/build/            short_profile.py (Step 1), criteria.py (Steps 2+3), common.py
src/method/ours/      topdown.py (TD), all_in_one.py (w/o TD)
src/prompts/          every prompt (Jinja2)
src/evaluation.py     Micro / Macro / Example-F1
src/llm_client.py     OpenAI / vLLM client
dataset/              taxonomies, evaluation splits, released profiles and rules
```
