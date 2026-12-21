"""
Helpers shared by the build steps: the API client, the reference-document sample,
JSON saving, and the async progress runner.
"""

import asyncio
import json
import os
import re

import pandas as pd
from openai import AsyncOpenAI
from tqdm import tqdm


def make_client(model):
    """(AsyncOpenAI client, model name to send) for an OpenAI id or vllm/<model>."""
    if model.startswith("vllm/"):
        return (AsyncOpenAI(base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
                            api_key=os.getenv("VLLM_API_KEY", "EMPTY")),
                model[len("vllm/"):])
    return AsyncOpenAI(), model


def clean_for_save(result):
    cleaned = {}
    for layer_key, classes in result.items():
        cleaned[layer_key] = {}
        for label, desc in classes.items():
            if isinstance(desc, dict):
                cleaned[layer_key][label] = {k: v for k, v in desc.items() if not k.startswith('_')}
            elif desc is not None:
                cleaned[layer_key][label] = desc
    return cleaned


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


async def run_with_progress(tasks, concurrency, desc, on_result):
    """Run async tasks with a semaphore, progress bar, and per-result callback."""
    if not tasks:
        return
    sem      = asyncio.Semaphore(concurrency)
    lock     = asyncio.Lock()
    pbar     = tqdm(total=len(tasks), desc=desc)
    in_flight = [0]

    async def _run(task_fn):
        in_flight[0] += 1
        async with sem:
            res = await task_fn()
        in_flight[0] -= 1
        async with lock:
            await on_result(res)
        pbar.update(1)

    async def _heartbeat():
        t = 0
        while True:
            await asyncio.sleep(30)
            t += 30
            done = pbar.n
            if done >= len(tasks):
                break
            print(f"  [+{t}s] {done}/{len(tasks)} done, {in_flight[0]} in-flight ...")

    await asyncio.gather(*[_run(t) for t in tasks], _heartbeat())
    pbar.close()


# ── Data loading ──────────────────────────────────────────────────────────────

def camel_to_lower(s):
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', s)
    s = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', s)
    return s.lower()


def create_train_sample(dataset, sample_n=10, seed=42, gen_tag=None):
    """Sample up to sample_n docs per leaf class from {DATASET}_train.csv."""
    prefix = dataset.upper()
    gen_dir = f"dataset/{dataset}/generated/{gen_tag}" if gen_tag else f"dataset/{dataset}/generated"

    if dataset == 'wos':
        src_path    = 'dataset/wos/WOS_train.csv'
        df          = pd.read_csv(src_path, header=None, names=['Domain', 'area', 'Abstract'])
        df['_leaf'] = df['area'].str.strip().str.lower()
        out_cols    = ['Domain', 'area', 'Abstract']
    elif dataset == 'amazon':
        src_path    = 'dataset/amazon/AMAZON_train.csv'
        df          = pd.read_csv(src_path)
        df          = df[df['Cat3'] != 'unknown']
        df['_leaf'] = df['Cat3']
        out_cols    = ['Cat1', 'Cat2', 'Cat3', 'Text']
    elif dataset == 'dbpedia':
        src_path    = 'dataset/dbpedia/DBPEDIA_train.csv'
        df          = pd.read_csv(src_path, header=None, names=['l1', 'l2', 'l3', 'text'])
        df['_leaf'] = df['l3']
        df['_leaf'] = df['_leaf'].replace('ncaa team season', 'ncaateam season')
        out_cols    = ['l1', 'l2', 'l3', 'text']
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    def sample_group(g, n, seed):
        return g.sample(n=min(n, len(g)), replace=False, random_state=seed)

    out_path = f"{gen_dir}/{prefix}_train_sample.csv"
    sampled = (
        df.groupby('_leaf', group_keys=False)
          .apply(lambda g: sample_group(g, sample_n, seed))
    )
    sampled = sampled[out_cols].reset_index(drop=True)
    os.makedirs(gen_dir, exist_ok=True)
    sampled.to_csv(out_path, index=False, header=False)
    print(f"Saved train sample: {out_path} ({len(sampled)} rows, up to {sample_n} per class)")
    return out_path


def load_dataset_docs(dataset, gen_tag=None):
    """Load documents with leaf-level labels from {DATASET}_train_sample.csv."""
    gen_dir = f"dataset/{dataset}/generated/{gen_tag}" if gen_tag else f"dataset/{dataset}/generated"

    if dataset == 'wos':
        sample_path = f"{gen_dir}/WOS_train_sample.csv"
        df = pd.read_csv(sample_path, header=None, usecols=[1, 2], names=['leaf_label', 'text'])
        df['leaf_label'] = df['leaf_label'].str.strip().str.lower()
        return df[['text', 'leaf_label']]
    elif dataset == 'amazon':
        sample_path = f"{gen_dir}/AMAZON_train_sample.csv"
        df = pd.read_csv(sample_path, header=None, usecols=[2, 3], names=['leaf_label', 'text'])
        df = df[df['leaf_label'] != 'unknown']
        return df[['text', 'leaf_label']]
    elif dataset == 'dbpedia':
        sample_path = f"{gen_dir}/DBPEDIA_train_sample.csv"
        df = pd.read_csv(sample_path, header=None, usecols=[2, 3], names=['leaf_label', 'text'])
        df['leaf_label'] = df['leaf_label'].apply(camel_to_lower)
        df['leaf_label'] = df['leaf_label'].replace('ncaa team season', 'ncaateam season')
        return df[['text', 'leaf_label']]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
