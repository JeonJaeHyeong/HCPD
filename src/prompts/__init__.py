import os
from jinja2 import Environment, FileSystemLoader

_TEMPLATE_DIR = os.path.dirname(os.path.abspath(__file__))

_env = Environment(
    loader=FileSystemLoader(_TEMPLATE_DIR),
    trim_blocks=True,
    lstrip_blocks=True,
    autoescape=False,
)

def _render(template_path, **kwargs):
    return _env.get_template(template_path).render(**kwargs)


class PromptManager:
    def __init__(self, dataset):
        self.dataset = dataset

    def _r(self, path, **kwargs):
        return _render(path, dataset=self.dataset, **kwargs)

    # ── Ours ──────────────────────────────────────────────────────────────────

    def topdown_main(self, candidates_str, k, text, desc_block=''):
        return self._r('ours/topdown/main.j2', candidates_str=candidates_str, k=k,
                       text=text, desc_block=desc_block)

    # ── Build ──────────────────────────────────────────────────────────────────

    def criteria_leaf(self, gt_label, pred_label, desc_gt, desc_pred, docs_gt, docs_pred):
        return self._r('build/criteria_leaf.j2',
                       gt_label=gt_label, pred_label=pred_label,
                       desc_gt=desc_gt, desc_pred=desc_pred,
                       docs_gt=docs_gt, docs_pred=docs_pred)

    def all_in_one_main(self, candidates_str, desc_block='', disambiguation_rules='',
                        stage1_prediction=''):
        """The flat decision prompt: the w/o TD classifier, the final pick of top-down,
        and the disambiguation call (with rules and the first-pass answer)."""
        return self._r('ours/all_in_one/main.j2',
                       candidates_str=candidates_str,
                       desc_block=desc_block,
                       disambiguation_rules=disambiguation_rules,
                       stage1_prediction=stage1_prediction)

