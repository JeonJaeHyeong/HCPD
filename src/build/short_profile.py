"""
Step 1: class profiles, built bottom-up.

Two prompts, one per level kind (src/prompts/build_short/):
  leaf   - one flowing text of at most 70 words, written from the sampled documents:
           the kind of thing the members are, the concrete scope in the sample's own
           vocabulary, and the boundary against the closest confusable categories.
  parent - two slot-format bullets (general kind + sub-groups), written from the
           profiles of its children. Free-prose parent prompts collapse onto a single
           child once a parent has many children; the slot format avoids that.

Output: dataset/{dataset}/generated/{gen_tag}/class_profile/{model_tag}/class_profile.json
"""
import asyncio
import json
import os
import random

from jinja2 import Environment, FileSystemLoader

from config import load_dataset_config, get_profile_path, get_model_tag
from src.build.common import (load_dataset_docs, create_train_sample, save_json,
                              run_with_progress, clean_for_save, make_client)

_TPL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "prompts", "build_short")
_env = Environment(loader=FileSystemLoader(_TPL_DIR),
                   trim_blocks=True, lstrip_blocks=True, autoescape=False)

_MAX_BULLETS = 4   # parents are two slot bullets; cap generously


async def _call(client, model, prompt, max_retries=5):
    kwargs = dict(model=model, messages=[{"role": "user", "content": prompt}])
    if "qwen" in model.lower():
        kwargs["max_tokens"] = 512
    for attempt in range(max_retries):
        try:
            resp = await client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"  ERROR after {max_retries} tries: {e}")
                return None
            await asyncio.sleep(2 ** attempt)


def _enforce_bullets(text, cap=_MAX_BULLETS):
    """Drop any preamble and keep only the first `cap` bullets."""
    if text is None:
        return None, False
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    bullets = [l for l in lines if l.lstrip().startswith(("●", "-", "*", "•"))]
    if not bullets:                      # model ignored the format: keep as-is
        return text, True
    return "\n".join(bullets[:cap]), len(bullets) > cap or len(lines) != len(bullets)


async def main(args):
    """args: dataset, model, sample_n, gen_tag, concurrency, seed."""
    random.seed(args.seed)
    gen_tag, prefix = args.gen_tag, args.dataset.upper()
    raw = load_dataset_config(args.dataset)
    layer2ids, id2label, id2info = (raw[f"{prefix}_layer2ids"], raw[f"{prefix}_id2label"],
                                    raw[f"{prefix}_id2info"])
    leaf_layer = len(layer2ids) - 1
    desc_path = get_profile_path(args.dataset, get_model_tag(args.model), gen_tag)
    os.makedirs(os.path.dirname(desc_path), exist_ok=True)
    print(f"Dataset: {args.dataset}   Model: {args.model}   Gen tag: {gen_tag}\nOUT: {desc_path}")

    sample_csv = f"dataset/{args.dataset}/generated/{gen_tag}/{prefix}_train_sample.csv"
    if not os.path.exists(sample_csv):
        print(f"[*] Reference sample missing, creating: {sample_csv}")
        create_train_sample(args.dataset, sample_n=args.sample_n, seed=args.seed, gen_tag=gen_tag)
    docs_df = load_dataset_docs(args.dataset, gen_tag=gen_tag)

    # Resume: profiles already written are kept
    result = {f"layer {i}": {} for i in range(len(layer2ids))}
    if os.path.exists(desc_path):
        for k, v in json.load(open(desc_path)).get(args.dataset, {}).items():
            result.setdefault(k, {}).update(v)
        print(f"[*] Resuming: {sum(len(v) for v in result.values())} profiles already present.")

    client, model_name = make_client(args.model)
    save = lambda: save_json(desc_path, {args.dataset: clean_for_save(result)})

    # ── Leaves ────────────────────────────────────────────────────────────────
    leaf_key = f"layer {leaf_layer}"
    todo = [lid for lid in layer2ids[leaf_layer] if id2label[lid] not in result[leaf_key]]
    print(f"\n=== Leaf profiles: {len(todo)} to build ===")
    done = [0]

    async def _on_leaf(res):
        lid, desc = res
        done[0] += 1
        if desc is not None:
            result[leaf_key][id2label[lid]] = desc
        if done[0] % 10 == 0 or done[0] == len(todo):
            save()

    async def _leaf_task(lid):
        rows = docs_df[docs_df["leaf_label"] == id2label[lid]]
        texts = (rows.sample(n=min(args.sample_n, len(rows)), replace=False,
                             random_state=args.seed)["text"].tolist() if len(rows) else [])
        doc_section = ("\n\n".join(f"[Document {i}]\n{t}" for i, t in enumerate(texts, 1)) + "\n"
                       if texts else "No documents are available.\n")
        prompt = _env.get_template("leaf_short.j2").render(doc_section=doc_section, dataset=args.dataset)
        resp = await _call(client, model_name, prompt)
        return lid, (resp.strip() if resp else None)

    await run_with_progress([lambda l=lid: _leaf_task(l) for lid in todo],
                            args.concurrency, "Leaf nodes", _on_leaf)
    save()

    # ── Parents, bottom-up ────────────────────────────────────────────────────
    for layer_idx in range(leaf_layer - 1, -1, -1):
        lk, clk = f"layer {layer_idx}", f"layer {layer_idx + 1}"
        todo_p = [pid for pid in layer2ids[layer_idx] if id2label[pid] not in result[lk]]
        print(f"\n=== Layer {layer_idx} parents: {len(todo_p)} to build ===")
        cnt = [0]

        async def _on_parent(res, _lk=lk, _total=len(todo_p)):
            pid, desc = res
            cnt[0] += 1
            if desc is not None:
                result[_lk][id2label[pid]] = desc
            if cnt[0] % 5 == 0 or cnt[0] == _total:
                save()

        async def _parent_task(pid, _clk=clk):
            children = {id2label[c]: result.get(_clk, {}).get(id2label[c])
                        for c in id2info[pid].get("children", [])
                        if result.get(_clk, {}).get(id2label[c])}
            if not children:
                print(f"  WARNING: no child profiles for '{id2label[pid]}', skipping.")
                return pid, None
            info = "\n\n".join(f"[{l}]\n{d}" for l, d in children.items())
            prompt = _env.get_template("parent_short.j2").render(children_info=info, dataset=args.dataset)
            desc, _ = _enforce_bullets(await _call(client, model_name, prompt))
            return pid, desc

        await run_with_progress([lambda p=pid: _parent_task(p) for pid in todo_p],
                                args.concurrency, f"Layer {layer_idx}", _on_parent)
        save()
    print(f"\nDone -> {desc_path}")
