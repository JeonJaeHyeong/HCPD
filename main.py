"""
Inference and evaluation.

    # TD + Prof.          top-down beam search with class profiles
    python main.py --dataset wos --model gpt-5.4-mini --use_desc --exp_tag n10_seed42
    # TD + Prof. + Dis.   HCPD: disambiguation on top of the run above
    python main.py --dataset wos --model gpt-5.4-mini --use_desc --use_criteria --exp_tag n10_seed42
    # TD                  class names only
    python main.py --dataset wos --model gpt-5.4-mini
    # w/o TD              the same settings in a single flat prompt
    python main.py --dataset wos --model gpt-5.4-mini --method all_in_one [--use_desc [--use_criteria]] --exp_tag n10_seed42
"""

import argparse
import json
import os
import re

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from config import (NUM_LAYERS, DEFAULT_BEAM_SIZE, get_model_tag, get_criteria_path,
                    load_dataset_config, load_label2profile, load_pair2criteria)

DEFAULT_TOPK_CONFUSION = 5


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",        default="wos", choices=["amazon", "dbpedia", "wos"])
    p.add_argument("--model",          default="gpt-5.4-mini",
                   help="OpenAI model id, or vllm/<model> for a vLLM server (VLLM_BASE_URL)")
    p.add_argument("--method",         default="topdown_beamsearch",
                   choices=["topdown_beamsearch", "all_in_one"],
                   help="topdown_beamsearch (TD) or all_in_one (w/o TD, one flat prompt)")
    p.add_argument("--beam_size",      type=int, default=DEFAULT_BEAM_SIZE)
    p.add_argument("--use_desc",       action="store_true", help="Use class profiles in the prompts")
    p.add_argument("--use_criteria",   action="store_true",
                   help="Confusion-aware disambiguation on top of a prior --use_desc run")
    p.add_argument("--topk_confusion", type=int, default=DEFAULT_TOPK_CONFUSION,
                   help="Confusion-prone alternatives kept per candidate (K)")
    p.add_argument("--exp_tag",        default=None,
                   help="Build tag of the profiles and rules, e.g. n10_seed42")
    p.add_argument("--seed",           type=int, default=42, help="Decoding seed forwarded to the API")
    p.add_argument("--max_workers",    type=int, default=25)
    args = p.parse_args()
    if args.use_criteria and not args.use_desc:
        p.error("--use_criteria builds on the --use_desc run; pass both")
    if args.use_desc and args.exp_tag is None:
        p.error("--exp_tag (e.g. n10_seed42) is required with --use_desc")
    return args


def _run_folder(args, base_folder):
    method = (f"topdown_beamsearch/b{args.beam_size}" if args.method == "topdown_beamsearch"
              else args.method)
    root = f"results/{args.exp_tag}/{args.dataset}" if args.exp_tag else f"results/{args.dataset}"
    return f"{root}/{base_folder}/{method}/{get_model_tag(args.model)}"


def _load_cache(details_path, method):
    """The --use_desc run's predictions, which the disambiguation pass refines."""
    if not os.path.exists(details_path):
        raise FileNotFoundError(f"--use_criteria needs the --use_desc run first; not found:\n  {details_path}")
    rows = [json.loads(line) for line in open(details_path, encoding="utf-8")]
    if method == "topdown_beamsearch":
        return [(d.get("last_beam_paths", []), d.get("final_node_path", [])) for d in rows]
    out = []
    for d in rows:
        pred = d.get("stage1_prediction") or d.get("final_prediction", "")
        out.append([l.strip() for l in pred.split(", ")] if pred else None)
    return out


def main(args=None):
    if args is None:
        args = parse_args()
    from src.llm_client import LLMClient
    from src.method.run import run_ours
    from src.evaluation import evaluate_and_save

    dataset, method, model = args.dataset, args.method, args.model
    model_tag  = get_model_tag(model)
    num_layers = NUM_LAYERS[dataset]
    prefix     = dataset.upper()
    raw        = load_dataset_config(dataset)
    exp_tag    = args.exp_tag

    # build.py criteria classifies the reference sample through this function
    eval_csv  = getattr(args, "eval_csv", None) or f"dataset/{dataset}/eval5k.csv"
    eval_base = os.path.splitext(os.path.basename(eval_csv))[0]
    df        = pd.read_csv(eval_csv, header=None)
    label2id  = raw[f"{prefix}_label2id"]
    strip     = lambda s: re.sub(r'^\d+-', '', s) if isinstance(s, str) else s
    true_labels = [[label2id.get(strip(v), -1) for v in df[l].tolist()] for l in range(num_layers)]
    texts       = df[num_layers].tolist()

    label2desc = {}
    if args.use_desc:
        label2desc = load_label2profile(dataset, model_tag=model_tag, gen_tag=exp_tag)
        if not label2desc:
            raise SystemExit(f"[ERROR] No class profiles for {model_tag} / {exp_tag}. Build them first:\n"
                             f"  python build.py desc --dataset {dataset} --model {model} --sample_n <N> --seed <S>")

    pair2criteria = {}
    if args.use_criteria:
        method_tag = f"topdown_beamsearch/b{args.beam_size}" if method == "topdown_beamsearch" else method
        pair2criteria = load_pair2criteria(dataset, model_tag, method_tag, exp_tag)
        if not pair2criteria:
            raise FileNotFoundError(
                f"[ERROR] Disambiguation rules not found: {get_criteria_path(dataset, model_tag, method_tag, exp_tag)}\n"
                f"  Run: python build.py criteria --dataset {dataset} --model {model} --method {method}")

    cfg = {
        "dataset":            dataset,
        "model":              model,
        "method":             method,
        "num_layers":         num_layers,
        "id2label":           raw[f"{prefix}_id2label"],
        "label2id":           label2id,
        "layer2ids":          raw[f"{prefix}_layer2ids"],
        "id2info":            raw[f"{prefix}_id2info"],
        "hierarchy_simplify": raw[f"{prefix}_hierarchy_simplify"],
        "id2paths":           raw.get(f"{prefix}_id2paths"),
        "id2path":            raw.get(f"{prefix}_id2path"),
        "label2desc":         label2desc,
        "pair2criteria":      pair2criteria,
        "topk_confusion":     args.topk_confusion if args.use_criteria else None,
        "true_labels_seg":    true_labels,
        "llm":                LLMClient(model=model, seed=args.seed),
    }

    base_folder = "profile" if args.use_desc else "only_class_name"
    out_dir = getattr(args, "output_dir", None) or _run_folder(
        args, base_folder + ("+disambiguation" if args.use_criteria else ""))
    if args.use_criteria:
        cache = _load_cache(f"{_run_folder(args, base_folder)}/{eval_base}_details.jsonl", method)
        cfg["last_beam_cache" if method == "topdown_beamsearch" else "stage1_cache"] = cache

    txt_path = f"{out_dir}/{eval_base}.txt"
    details_path = f"{out_dir}/{eval_base}_details.jsonl"

    # A finished run is re-scored instead of re-run.
    results = None
    if os.path.exists(txt_path):
        preds = [line.strip() for line in open(txt_path, errors="replace")]
        if len(preds) == len(texts):
            print(f"[*] Found {len(preds)} predictions in {txt_path}; re-scoring without LLM calls.")
            details = ([json.loads(l) for l in open(details_path, encoding="utf-8")]
                       if os.path.exists(details_path) else [])
            results = [(i, p, details[i] if i < len(details) else {}) for i, p in enumerate(preds)]
    if results is None:
        results = run_ours(method, texts, 0, len(texts), cfg, args, checkpoint_path=txt_path)

    evaluate_and_save(results, cfg, out_dir, eval_base=eval_base)


if __name__ == "__main__":
    main()
