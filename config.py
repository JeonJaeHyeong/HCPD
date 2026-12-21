"""Dataset files and artifact paths."""
import json
import os
import re

from src.utils import read_pickle

DATA_ROOT = 'dataset'
NUM_LAYERS = {"wos": 2, "amazon": 3, "dbpedia": 3}
DEFAULT_BEAM_SIZE = 5


def load_dataset_config(dataset_name):
    """Taxonomy pickles of one dataset, keyed '{PREFIX}_{name}'."""
    dataset_name = dataset_name.lower()
    prefix = dataset_name.upper()
    path = f'{DATA_ROOT}/{dataset_name}/{prefix}'

    keys = ['hierarchy', 'hierarchy_simplify', 'id2info', 'layer2ids', 'label2id', 'id2label']
    keys.append('id2paths' if dataset_name == 'amazon' else 'id2path')

    config = {}
    for key in keys:
        try:
            config[f'{prefix}_{key}'] = read_pickle(f'{path}_{key}.pkl')
        except Exception:
            config[f'{prefix}_{key}'] = {}

    # Amazon labels have numeric layer prefixes (e.g. "0-pet supplies"); strip them
    if dataset_name == 'amazon':
        strip = lambda s: re.sub(r'^\d+-', '', s) if isinstance(s, str) else s
        config[f'{prefix}_label2id'] = {strip(k): v for k, v in config[f'{prefix}_label2id'].items()}
        config[f'{prefix}_id2label'] = {k: strip(v) for k, v in config[f'{prefix}_id2label'].items()}
    return config


def get_model_tag(model: str) -> str:
    """Folder-safe model name: 'vllm/Qwen/Qwen2.5-32B-Instruct' -> 'Qwen2.5-32B-Instruct'."""
    if model.startswith("vllm/"):
        return model[len("vllm/"):].split("/")[-1]
    return model


def get_profile_path(dataset, model_tag, gen_tag):
    """dataset/{dataset}/generated/{gen_tag}/class_profile/{model_tag}/class_profile.json"""
    return f"dataset/{dataset}/generated/{gen_tag}/class_profile/{model_tag}/class_profile.json"


def get_criteria_path(dataset, model_tag, method_tag, gen_tag):
    """dataset/{dataset}/generated/{gen_tag}/criteria/{model_tag}/{method_tag}/criteria.json"""
    return f"dataset/{dataset}/generated/{gen_tag}/criteria/{model_tag}/{method_tag}/criteria.json"


_KEY_NORM = {"mental_health": "mental health"}


def load_label2profile(dataset, model_tag, gen_tag) -> dict:
    """label (lowercase) -> class profile, for every level."""
    path = get_profile_path(dataset, model_tag, gen_tag)
    if not os.path.exists(path):
        print(f"[WARNING] Class profile not found: {path}")
        return {}
    data = json.load(open(path, encoding="utf-8")).get(dataset, {})
    label2profile = {}
    for layer in range(NUM_LAYERS[dataset]):
        for raw_key, profile in data.get(f"layer {layer}", {}).items():
            stripped = re.sub(r'^\d+-', '', raw_key)
            label2profile[_KEY_NORM.get(stripped, stripped)] = str(profile)
    return label2profile


def load_pair2criteria(dataset, model_tag, method_tag, gen_tag) -> dict:
    """{(gt, pred): rule entry} for every recorded directional confusion, highest rate first."""
    path = get_criteria_path(dataset, model_tag, method_tag, gen_tag)
    if not os.path.exists(path):
        print(f"[WARNING] Disambiguation rules not found: {path}")
        return {}
    data = json.load(open(path, encoding="utf-8")).get(dataset, {})
    entries = [c for layer in data.values() for c in layer.values()]
    return {(c['gt'], c['pred']): c for c in sorted(entries, key=lambda c: c['rate'], reverse=True)}
