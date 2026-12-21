"""
Steps 2+3: confusion measurement and disambiguation rules for one (model, method).

Step 2  classify the reference sample with the class profiles (main.py) and count,
        for every ordered leaf pair, how often a document of gt was predicted as pred:
        rate(gt -> pred) = count(gt -> pred) / total(gt).
Step 3  for every pair with rate > 0, the LLM writes one rule that tells gt from pred,
        from the two profiles and the sampled documents of both classes.

Output: dataset/{dataset}/generated/{gen_tag}/criteria/{model_tag}/{method_tag}/
        {SAMPLE}.txt (step 2 predictions), pair_confusion.csv, criteria.json
"""

import asyncio
import json
import os
import types
from collections import Counter, defaultdict

import pandas as pd
from dotenv import load_dotenv

from config import load_dataset_config, get_criteria_path, get_profile_path, get_model_tag
from src.build.common import load_dataset_docs, run_with_progress, save_json, make_client
from src.prompts import PromptManager

load_dotenv()


async def _call_plain(client, model, prompt, max_retries=5):
    kwargs = dict(model=model, messages=[{"role": "user", "content": prompt}])
    if "qwen" in model.lower():
        kwargs["max_tokens"] = 2048
    for attempt in range(max_retries):
        try:
            resp = await client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"  FAILED after {max_retries} attempts: {e}")
                return ""
            await asyncio.sleep(0.5 * (attempt + 1))


def compute_confusion_pairs(pred_txt, sample_csv, num_layers, id2label, layer2ids):
    """Directional leaf-level confusions of one classified sample, highest rate first.

    Keys are full path strings, so pairs reached through different parents (Amazon
    is a DAG) stay separate; the classifiers fold them back into class pairs.
    """
    gt_raw = pd.read_csv(sample_csv, header=None)
    gt_raw.columns = [f'layer{i}' for i in range(num_layers)] + ['text']
    preds = open(pred_txt).read().strip().splitlines()
    assert len(preds) == len(gt_raw), f"Length mismatch: {pred_txt} vs {sample_csv}"

    leaf = num_layers - 1
    leaf_labels = {id2label[lid].lower() for lid in layer2ids[leaf]}
    total, dir_count = Counter(), defaultdict(int)
    for i, pred_str in enumerate(preds):
        pred = [p.strip().lower() for p in pred_str.split(',')]
        gt = [gt_raw.iloc[i][f'layer{l}'].strip().lower() for l in range(num_layers)]
        gt_key, pred_key = ', '.join(gt), ', '.join(pred[:num_layers]) if pred else ''
        total[gt_key] += 1
        pred_leaf = pred[leaf] if leaf < len(pred) else ''
        if gt[leaf] != pred_leaf and gt[leaf] in leaf_labels and pred_leaf in leaf_labels:
            dir_count[(gt_key, pred_key)] += 1

    records = [{'layer': leaf, 'gt': gt, 'pred': pred, 'class_a': gt, 'class_b': pred,
                'count': count, 'rate': round(count / total[gt], 4) if total[gt] else 0.0}
               for (gt, pred), count in dir_count.items()]
    records.sort(key=lambda x: -x['rate'])
    print(f"  Layer {leaf}: {len(records)} directional pairs (> 0)")
    return records


async def generate_criteria(client, model, pair, docs_df, descs, n_per_class=10, seed=42):
    """One rule for the leaf-level confusion gt -> pred."""
    gt_leaf, pred_leaf = pair['gt'].split(', ')[-1], pair['pred'].split(', ')[-1]

    def lookup_desc(label):
        for classes in descs.values():
            if label in classes:
                return classes[label] if isinstance(classes[label], str) else "(no description available)"
        return "(no description available)"

    def sample_docs(label):
        lab = (label or '').strip().lower()
        subset = docs_df[docs_df['leaf_label'].astype(str).str.strip().str.lower() == lab]
        if len(subset) == 0:
            return "(no documents available)"
        sampled = subset.sample(n=min(n_per_class, len(subset)), random_state=seed)
        return '\n\n'.join(f"[Doc {i}]\n{row['text']}" for i, (_, row) in enumerate(sampled.iterrows(), 1))

    prompt = PromptManager(dataset='').criteria_leaf(
        gt_label=gt_leaf, pred_label=pred_leaf,
        desc_gt=lookup_desc(gt_leaf), desc_pred=lookup_desc(pred_leaf),
        docs_gt=sample_docs(gt_leaf), docs_pred=sample_docs(pred_leaf),
    )
    text = await _call_plain(client, model, prompt)
    return {'criteria': text.replace('Category A', gt_leaf).replace('Category B', pred_leaf)}


async def main(args):
    """args: dataset, model, method, beam_size, sample_n, gen_tag, concurrency, seed."""
    gen_tag, prefix = args.gen_tag, args.dataset.upper()
    raw = load_dataset_config(args.dataset)
    layer2ids, id2label = raw[f'{prefix}_layer2ids'], raw[f'{prefix}_id2label']
    num_layers = len(layer2ids)

    model_tag  = get_model_tag(args.model)
    method_tag = f"topdown_beamsearch/b{args.beam_size}" if args.method == "topdown_beamsearch" else args.method
    sample_csv    = f"dataset/{args.dataset}/generated/{gen_tag}/{prefix}_train_sample.csv"
    criteria_path = get_criteria_path(args.dataset, model_tag, method_tag, gen_tag)
    criteria_dir  = os.path.dirname(criteria_path)
    print(f"Dataset: {args.dataset} | Model: {args.model} | Method: {method_tag} | Gen tag: {gen_tag}")
    print(f"Output : {criteria_path}")

    # ── Step 2: classify the reference sample with the profiles ──────────────
    if not os.path.exists(sample_csv):
        raise FileNotFoundError(f"Reference sample not found: {sample_csv}. Run: python build.py desc "
                                f"--dataset {args.dataset} --model {args.model} --sample_n {args.sample_n}")
    os.makedirs(criteria_dir, exist_ok=True)
    pred_txt = f"{criteria_dir}/{os.path.splitext(os.path.basename(sample_csv))[0]}.txt"
    n_total = len(pd.read_csv(sample_csv, header=None))
    n_done = len(open(pred_txt).read().strip().splitlines()) if os.path.exists(pred_txt) else 0
    print(f"\n=== Step 2: classify {sample_csv} ===")
    if n_done >= n_total:
        print(f"[*] Already classified ({n_done}/{n_total}). Skipping.")
    else:
        from main import main as run_main
        run_main(types.SimpleNamespace(
            dataset=args.dataset, model=args.model, method=args.method, beam_size=args.beam_size,
            use_desc=True, use_criteria=False, topk_confusion=None, exp_tag=gen_tag,
            seed=None, max_workers=args.concurrency, eval_csv=sample_csv, output_dir=criteria_dir,
        ))

    pairs = compute_confusion_pairs(pred_txt, sample_csv, num_layers, id2label, layer2ids)
    pd.DataFrame(pairs).to_csv(f"{criteria_dir}/pair_confusion.csv", index=False)
    pairs = [p for p in pairs if p['rate'] > 0]
    if not pairs:
        print("  No confused pairs found.")
        return

    # ── Step 3: one rule per confused pair ────────────────────────────────────
    print(f"\n=== Step 3: rules for {len(pairs)} confused pairs ===")
    profile_path = get_profile_path(args.dataset, model_tag, gen_tag)
    descs = json.load(open(profile_path)).get(args.dataset, {}) if os.path.exists(profile_path) else {}
    docs_df = load_dataset_docs(args.dataset, gen_tag=gen_tag)

    result = json.load(open(criteria_path)).get(args.dataset, {}) if os.path.exists(criteria_path) else {}
    result = {k: dict(v) for k, v in result.items()}
    todo = [p for p in pairs if f"{p['gt']}||{p['pred']}" not in result.get(f"layer {p['layer']}", {})]
    print(f"  Pairs to process: {len(todo)} / {len(pairs)}")

    client, model_name = make_client(args.model)
    count = [0]

    async def _on_result(res):
        pair, crit = res
        count[0] += 1
        result.setdefault(f"layer {pair['layer']}", {})[f"{pair['gt']}||{pair['pred']}"] = \
            {**pair, 'criteria': crit.get('criteria', '')}
        if count[0] % 10 == 0 or count[0] == len(todo):
            save_json(criteria_path, {args.dataset: result})

    async def _task(pair):
        return pair, await generate_criteria(client, model_name, pair, docs_df, descs, seed=args.seed)

    await run_with_progress([lambda p=p: _task(p) for p in todo], args.concurrency, "Rules", _on_result)
    save_json(criteria_path, {args.dataset: result})
    print(f"\n  Rules done -> {criteria_path}")
