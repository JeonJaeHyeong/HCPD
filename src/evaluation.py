"""
Evaluation: Micro-F1, Macro-F1 and Example-F1 over all levels, plus per-level
Macro-F1 and accuracy. Every node a document belongs to is one label; a
prediction is the set of nodes on its predicted path.
"""

import json
import os
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score

from src.utils import get_result, read_pickle

# Amazon repeats these names at levels 1 and 2 (a level-1 class with a single child
# of the same name); the two nodes are merged into one label for the overall metrics.
_AMAZON_SAME_NAME = ['action toy figures', 'beverages', 'cooking baking supplies', 'games',
                     'health care', 'herbs', 'hobbies', 'novelty gag toys', 'personal care',
                     'puzzles', 'skin care']


def _f4(x):
    return float(f"{x:.4f}")


def score(pred_labels, true_labels, dataset):
    """pred_labels / true_labels: per level, one node id per document (-1 = none)."""
    prefix = dataset.upper()
    label2id = read_pickle(f'dataset/{dataset}/{prefix}_label2id.pkl')
    layer2id = read_pickle(f'dataset/{dataset}/{prefix}_layer2ids.pkl')
    num_samples, num_nodes = len(pred_labels[0]), len(label2id)

    layer_metrics = {}
    y_true_all = np.zeros((num_samples, num_nodes))
    y_pred_all = np.zeros((num_samples, num_nodes))
    for layer in range(len(pred_labels)):
        y_true = np.zeros((num_samples, num_nodes))
        y_pred = np.zeros((num_samples, num_nodes))
        for i in range(num_samples):
            if true_labels[layer][i] != -1:
                y_true[i, true_labels[layer][i]] = 1
            if pred_labels[layer][i] != -1:
                y_pred[i, pred_labels[layer][i]] = 1
        y_true_all += y_true
        y_pred_all += y_pred
        f1_macro = f1_score(y_true[:, layer2id[layer]], y_pred[:, layer2id[layer]],
                            average='macro', zero_division=0.0)
        valid = np.array(true_labels[layer]) != -1
        correct = int((np.array(pred_labels[layer])[valid] == np.array(true_labels[layer])[valid]).sum())
        total = int(valid.sum())
        layer_metrics[f"layer_{layer}"] = {'macro_f1': _f4(f1_macro),
                                           'accuracy': _f4(correct / total if total else 0.0),
                                           'correct': correct, 'total': total}
    y_true_all, y_pred_all = y_true_all > 0, y_pred_all > 0

    if dataset == 'amazon':
        y_true_all, y_pred_all = y_true_all.astype(float), y_pred_all.astype(float)
        drop = []
        for name in _AMAZON_SAME_NAME:
            l1, l2 = label2id[f'1-{name}'], label2id[f'2-{name}']
            drop.append(l2)
            y_true_all[:, l1] += y_true_all[:, l2]
            y_pred_all[:, l1] += y_pred_all[:, l2]
        y_true_all = np.delete(y_true_all, drop, axis=1) > 0
        y_pred_all = np.delete(y_pred_all, drop, axis=1) > 0

    y_true_all, y_pred_all = y_true_all.astype(float), y_pred_all.astype(float)
    overall = {
        'example_f1': _f4(f1_score(y_true_all, y_pred_all, average='samples', zero_division=0.0)),
        'micro_f1':   _f4(f1_score(y_true_all, y_pred_all, average='micro', zero_division=0.0)),
        'macro_f1':   _f4(f1_score(y_true_all, y_pred_all, average='macro', zero_division=0.0)),
    }
    return {'dataset': dataset, 'num_samples': num_samples,
            'layer_metrics': layer_metrics, 'overall_metrics': overall}


def outputs_to_pred_labels(outputs, cfg):
    """Prediction strings ('l0, l1, l2') -> per-level node-id lists."""
    num_layers, id2label, label2id, layer2ids = (cfg["num_layers"], cfg["id2label"],
                                                 cfg["label2id"], cfg["layer2ids"])
    name2idx = {k.lower(): v for k, v in label2id.items()}
    cands = [[id2label[nid] for nid in layer2ids[l]] for l in range(num_layers)]
    pred_labels = [[] for _ in range(num_layers)]
    for pred_str in outputs:
        if pred_str == "ERROR":
            for l in range(num_layers):
                pred_labels[l].append(-1)
            continue
        processed = pred_str.replace("||", ", ").split("answer:")[-1]
        parts = [p.strip() for p in processed.split(", ")]
        for l in range(num_layers):
            target = parts[l] if len(parts) == num_layers else processed
            pred_labels[l].append(name2idx.get(get_result(target, cands[l]), -1))
    return pred_labels


def _per_class(pred_labels, true_labels, id2label, num_layers):
    per_class = defaultdict(lambda: {"correct": 0, "total": 0})
    for l in range(num_layers):
        for tid, pid in zip(true_labels[l], pred_labels[l]):
            if tid == -1:
                continue
            lbl = id2label.get(tid, str(tid))
            per_class[lbl]["total"] += 1
            per_class[lbl]["correct"] += int(tid == pid)
    return {lbl: {**v, "accuracy": round(v["correct"] / v["total"], 4) if v["total"] else 0.0}
            for lbl, v in sorted(per_class.items(), key=lambda x: -x[1]["total"])}


def evaluate_and_save(results, cfg, out_dir, eval_base="eval5k"):
    """results: [(index, prediction string, details dict)]. Writes {eval_base}.txt,
    {eval_base}_details.jsonl and {eval_base}_scores.json to out_dir."""
    pred_labels = outputs_to_pred_labels([o for _, o, _ in results], cfg)
    res = score(pred_labels, cfg["true_labels_seg"], cfg["dataset"])
    res["per_class_accuracy"] = _per_class(pred_labels, cfg["true_labels_seg"],
                                           cfg["id2label"], cfg["num_layers"])

    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/{eval_base}.txt", "w", errors="replace") as f:
        for _, o, _ in results:
            f.write(o + "\n")
    with open(f"{out_dir}/{eval_base}_details.jsonl", "w", encoding="utf-8") as f:
        for _, _, d in results:
            f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
    with open(f"{out_dir}/{eval_base}_scores.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    o = res["overall_metrics"]
    print(f"\n{cfg['dataset']}  ({res['num_samples']} documents)")
    for lk, m in res["layer_metrics"].items():
        print(f"  {lk}: Macro-F1 {m['macro_f1']:.4f}  Acc {m['accuracy']:.4f} ({m['correct']}/{m['total']})")
    print(f"  Micro-F1 {o['micro_f1']:.4f}  Macro-F1 {o['macro_f1']:.4f}  Example-F1 {o['example_f1']:.4f}")
    print(f"Saved to {out_dir}")
    return res
