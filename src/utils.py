"""Taxonomy helpers, response matching and pickle loading."""

import pickle

import numpy as np


def get_node_label(node_id, id2label, dataset='amazon'):
    """Label of a node, without the Amazon level prefix."""
    label = id2label[node_id]
    if dataset == 'amazon':
        if len(label) > 1 and label[1] == '-': return label[2:]
        if len(label) > 1 and label[1] == '_': return label[2:]
        if len(label) > 2 and label[2] == '_': return label[3:]
        if len(label) > 3 and label[3] == '_': return label[4:]
    return label


def get_node_path(node_id, id2info):
    """Node ids from the root to node_id (first parent where there are several)."""
    path = []
    current = node_id
    while current is not None:
        path.insert(0, current)
        parent = id2info[current].get('parent')
        if parent is None or parent == -1: break
        if isinstance(parent, list):
            if len(parent) == 0: break
            parent = parent[0]
        current = parent
    return path


def post_process(output):
    """Clean an LLM output string."""
    if not output: return ''
    output = output.strip().replace('\n', ' ')
    if output.endswith(('.', ',')): output = output[:-1]
    return output.strip().lower()


def get_result(text: str, class_names: list):
    """The class name that occurs most often in text ('none_class' if none does).
    On a tie between two names where one contains the other, the longer one wins."""
    t_lst = [text.lower().count(cn.lower()) for cn in class_names]
    if sum(t_lst) == 0:
        return 'none_class'
    if len(t_lst) == 1:
        return class_names[0].lower()
    idx0, idx1 = np.argsort(t_lst)[-2:]
    if t_lst[idx0] == t_lst[idx1] and (class_names[idx0] in class_names[idx1] or class_names[idx1] in class_names[idx0]):
        res = class_names[idx0] if len(class_names[idx0]) > len(class_names[idx1]) else class_names[idx1]
        return res.lower()
    return class_names[np.argmax(t_lst)].lower()


def read_pickle(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)
