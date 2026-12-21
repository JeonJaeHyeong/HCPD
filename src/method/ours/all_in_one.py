"""
All-In-One Classifier
=====================
Single LLM call baseline: present all taxonomy paths in a single prompt
and ask the LLM to pick one.

When pair2criteria is provided (--use_criteria):
  Stage 1: normal single classification → 1 prediction (leaf = a)
  Stage 2: collect confusion opponents of a, re-classify among {a, opponents}
           with relevant criteria
"""

from src.utils import get_node_label, get_node_path
from src.prompts import PromptManager


class AllInOneClassifier:
    """
    All-in-one classifier: list every root→leaf path, LLM picks one.
    """

    def __init__(
        self,
        cfg,
        llm_model,
        label2desc=None,
        pair2criteria=None,
        stage1_cache=None,
    ):
        self.cfg           = cfg
        self.llm_model     = llm_model
        self.llm           = cfg["llm"]
        self.id2label      = cfg["id2label"]
        self.layer2ids     = cfg["layer2ids"]
        self.id2info       = cfg["id2info"]
        self.dataset       = cfg["dataset"]
        self.num_layers    = cfg["num_layers"]
        self.id2paths      = cfg.get("id2paths")
        self.label2desc     = label2desc or {}
        self.pair2criteria  = pair2criteria or {}
        self.use_criteria   = bool(self.pair2criteria)
        self.stage1_cache   = stage1_cache
        self.topk_confusion      = cfg.get("topk_confusion")

        self._pm = PromptManager(self.dataset)

        leaf_layer = self.num_layers - 1
        self.leaf_ids = self.layer2ids[leaf_layer]
        self.path_strings = self._build_path_strings()

    def _build_path_strings(self):
        """Build path strings per leaf."""
        if self.id2paths is not None:
            path_strings = []
            self.leaf_id_per_path = []
            for lid in self.leaf_ids:
                paths = self.id2paths.get(lid, [])
                if not paths:
                    p = ", ".join(get_node_label(nid, self.id2label, self.dataset)
                                  for nid in get_node_path(lid, self.id2info))
                    path_strings.append(p)
                    self.leaf_id_per_path.append(lid)
                else:
                    for p in paths:
                        path_strings.append(p)
                        self.leaf_id_per_path.append(lid)
            return path_strings
        else:
            self.leaf_id_per_path = list(self.leaf_ids)
            path_strings = []
            for lid in self.leaf_ids:
                path_ids = get_node_path(lid, self.id2info)
                labels = [get_node_label(nid, self.id2label, self.dataset) for nid in path_ids]
                path_strings.append(", ".join(labels))
            return path_strings

    def _desc_block_for_paths(self, path_strings):
        """Description dict keyed by the FULL taxonomy path prefix.

        Each profile line is rendered "l0, l1, leaf: profile" (and "l0: ...",
        "l0, l1: ..." for the ancestors) instead of the bare class name. The
        full-path key keeps the model's output vocabulary aligned with the
        candidate paths; with name keys the desc block dominates the prompt and
        pulls answers into bare class names or partial paths.
        Classes whose name repeats under several parents get one line per path,
        with identical text.
        """
        seen = {}
        for path_str in path_strings:
            parts = [p.strip() for p in path_str.split(", ")]
            for i, part in enumerate(parts):
                prefix = ", ".join(parts[: i + 1])
                key = prefix.lower()
                if key in seen:
                    continue
                desc = self.label2desc.get(part.lower(), "")
                if desc:
                    seen[key] = (prefix, desc)
        return {prefix: desc for prefix, desc in seen.values()}

    def _get_confuse_paths(self, leaf_label, stage1_path=None):
        """Return (anchor_paths, opponent_paths, pair_scores) for the confusion set of leaf_label.
        anchor_paths: the path stage 1 predicted (all paths of leaf_label if unknown).
        opponent_paths: path strings for confused opponents (anchor excluded).
        pair_scores: list of {opponent, score, selected} sorted by score desc.

        Returns (anchor_paths, opponent_paths, pair_scores).
        """
        leaf_lower = leaf_label.lower()

        # A confusion is a class pair. When the taxonomy lets a class be reached by
        # several paths the stored keys split that pair over the paths, so the counts
        # are added back up here rather than taking the largest of the parts (amazon
        # 'fresh baked cookies -> cookies': 3/10 and 1/10 stored, 4/10 in truth).
        # Entries sharing a ground-truth path share its denominator; distinct paths
        # have distinct ones, hence the two steps.
        per_gt_path = {}
        for (gt_key, pred_key), c in self.pair2criteria.items():
            # Support both path-based ("l0, l1, leaf") and leaf-only keys
            pred_leaf = pred_key.split(', ')[-1].lower() if ', ' in pred_key else pred_key.lower()
            if pred_leaf != leaf_lower:
                continue
            gt_leaf = gt_key.split(', ')[-1].lower() if ', ' in gt_key else gt_key.lower()
            rate  = c.get('rate', c.get('confusion', 0))
            count = c.get('count', 0)
            slot = per_gt_path.setdefault((gt_key, gt_leaf), {'count': 0, 'denom': 0, 'rate': 0})
            slot['count'] += count
            slot['rate'] = max(slot['rate'], rate)
            if rate > 0:
                slot['denom'] = max(slot['denom'], round(count / rate))

        all_opponent_scores = {}
        for (_gt_key, gt_leaf), slot in per_gt_path.items():
            agg = all_opponent_scores.setdefault(gt_leaf, {'count': 0, 'denom': 0, 'rate': 0})
            agg['count'] += slot['count']
            agg['denom'] += slot['denom']
            agg['rate'] = max(agg['rate'], slot['rate'])
        all_opponent_scores = {
            lbl: (a['count'] / a['denom'] if a['denom'] else a['rate'])
            for lbl, a in all_opponent_scores.items()
        }

        sorted_opponents = sorted(all_opponent_scores.items(), key=lambda x: x[1], reverse=True)
        if self.topk_confusion is not None:
            sorted_opponents = sorted_opponents[:self.topk_confusion]
        top_opponents = {lbl for lbl, _ in sorted_opponents}

        pair_scores = sorted(
            [{'opponent': lbl, 'score': round(s, 4), 'selected': lbl in top_opponents}
             for lbl, s in all_opponent_scores.items()],
            key=lambda x: x['score'], reverse=True
        )

        # Stage 1 answered with a full path, so that branch is what stands for this
        # class here — it was chosen with the document in hand. Taking the first path
        # of the same leaf instead dropped the chosen branch whenever the class has
        # several parents, leaving stage 2 unable to keep the first-pass answer.
        # Confusion partners are the opposite case: they are retrieved by leaf class
        # with no branch attached, so every one of their paths is offered.
        own_paths = [p for p in self.path_strings
                     if p.split(", ")[-1].strip().lower() == leaf_lower]
        anchor_paths = own_paths
        if stage1_path:
            match = [p for p in own_paths if p.strip().lower() == stage1_path.strip().lower()]
            if match:
                anchor_paths = match[:1]
        opponent_paths = [
            p for p in self.path_strings
            if p.split(", ")[-1].strip().lower() in top_opponents
        ]
        return anchor_paths, opponent_paths, pair_scores

    def _parse_response_to_labels(self, response, path_strings=None):
        """Parse LLM response into per-layer labels."""
        from src.utils import post_process, get_result

        if path_strings is None:
            path_strings = self.path_strings

        cleaned = post_process(response.strip())
        cleaned = cleaned.replace('[', '').replace(']', '').replace('"', '').strip()
        parts = [p.strip() for p in cleaned.split(', ')]

        candidates_per_layer = [
            [get_node_label(nid, self.id2label, self.dataset)
             for nid in self.layer2ids[l]]
            for l in range(self.num_layers)
        ]

        selected_labels = []
        for layer in range(self.num_layers):
            if len(parts) == self.num_layers:
                matched = get_result(parts[layer], candidates_per_layer[layer])
            else:
                matched = get_result(", ".join(parts), candidates_per_layer[layer])
            selected_labels.append(matched if matched != 'none_class' else 'none_class')

        # Levels are kept as parsed even when they do not form a real taxonomy path.
        # all_in_one deliberately predicts levels rather than a validated path — that is
        # top-down's job — so it scores whatever levels it got right. Discarding every
        # level on an invalid combination also punished it harder than a short answer
        # like "work, single", which already keeps its level-0 and leaf credit.
        return selected_labels

    async def _run_stage(self, text, path_strings, stage, verbose, max_retries,
                         stage1_prediction=None, desc_block="", disambiguation_rules=""):
        """Run one classification stage and return (labels, response, attempts)."""
        candidates_str = "; ".join(path_strings)
        if stage == 1:
            if self.label2desc:
                desc_map = self._desc_block_for_paths(path_strings)
                desc_block = "\n".join(f"{name}: {desc}" for name, desc in desc_map.items())
        # Stage 2 sees the first-pass choice and is asked to move off it only on
        # rule evidence; re-deciding from scratch overturned correct answers as
        # readily as wrong ones.
        prompt = self._pm.all_in_one_main(
            candidates_str, desc_block=desc_block, disambiguation_rules=disambiguation_rules,
            stage1_prediction=stage1_prediction or '')

        labels = ['none_class'] * self.num_layers
        response = ""
        attempts = []
        for attempt in range(max_retries):
            response = await self.llm.acall(prompt=prompt, input_text=text,
                                            verbose=(verbose and attempt == 0))
            labels = self._parse_response_to_labels(response, path_strings=path_strings)
            attempts.append({'stage': stage, 'attempt': attempt + 1,
                             'llm_response': response, 'matched': ", ".join(labels)})
            if 'none_class' not in labels:
                break
        return labels, response, attempts

    async def classify(self, text, sample_idx=None, verbose=False, max_retries=3):
        text = text.replace("\n", " ").replace('"', '\\"')
        attempts = []

        # ── Stage 1 ──────────────────────────────────────────────────────────
        cached = (
            self.stage1_cache[sample_idx]
            if self.stage1_cache is not None
            and sample_idx is not None
            and sample_idx < len(self.stage1_cache)
            and self.stage1_cache[sample_idx] is not None
            else None
        )
        if cached is not None:
            s1_labels = cached
            s1_response = "(stage1 loaded from cache)"
            s1_attempts = [{'stage': 1, 'attempt': 0, 'llm_response': '(cached)', 'matched': ", ".join(s1_labels)}]
        else:
            s1_labels, s1_response, s1_attempts = await self._run_stage(
                text, self.path_strings, stage=1, verbose=verbose, max_retries=max_retries
            )
        attempts.extend(s1_attempts)

        if not self.use_criteria:
            details = {
                'method': 'all_in_one',
                'llm_model': self.llm_model,
                'llm_response': s1_response,
                'final_prediction': ", ".join(s1_labels),
                'attempts': attempts,
            }
            return s1_labels, details

        # ── Stage 2: narrow to confusion opponents and re-classify ────────────
        leaf_label = s1_labels[-1]
        anchor_paths, opponent_paths, pair_scores = self._get_confuse_paths(
            leaf_label, stage1_path=", ".join(s1_labels))

        if not opponent_paths:
            details = {
                'method': 'all_in_one',
                'llm_model': self.llm_model,
                'llm_response': s1_response,
                'final_prediction': ", ".join(s1_labels),
                'stage1_prediction': ", ".join(s1_labels),
                'stage1_leaf': leaf_label,
                'stage2_skipped': True,
                'stage2_skip_reason': 'no_opponents',
                'stage2_pair_scores': pair_scores,
                'attempts': attempts,
            }
            return s1_labels, details

        # re-classify among the stage-1 answer and its confusion-prone alternatives
        candidate_paths = anchor_paths + opponent_paths
        all_leaf_labels = [p.split(", ")[-1].strip() for p in candidate_paths]

        desc_block = "\n".join(
            f"{leaf}: {self.label2desc[leaf.lower()]}"
            for leaf in all_leaf_labels if leaf.lower() in self.label2desc
        )
        label_set = {l.lower() for l in all_leaf_labels}
        # One line per class pair. The rule text is written from leaf names, profiles
        # and documents alone, so path-split entries of the same pair are alternative
        # samples of the same rule, not per-path guidance — keep the one whose
        # confusion was seen most often.
        best_line = {}
        for (gt_key, pred_key), c in self.pair2criteria.items():
            gt_leaf   = gt_key.split(', ')[-1].lower()   if ', ' in gt_key   else gt_key.lower()
            pred_leaf = pred_key.split(', ')[-1].lower() if ', ' in pred_key else pred_key.lower()
            if gt_leaf not in label_set or pred_leaf not in label_set:
                continue
            line = (f"{c.get('pred', pred_key.split(', ')[-1] if ', ' in pred_key else pred_key)} "
                    f"vs {c.get('gt', gt_key.split(', ')[-1] if ', ' in gt_key else gt_key)}: "
                    f"{c.get('criteria', '')}")
            count = c.get('count', 0)
            if (pred_leaf, gt_leaf) not in best_line or count > best_line[(pred_leaf, gt_leaf)][0]:
                best_line[(pred_leaf, gt_leaf)] = (count, line)
        disambiguation_rules = "\n".join(line for _, line in best_line.values())

        s2_labels, s2_response, s2_attempts = await self._run_stage(
            text, candidate_paths, stage=2, verbose=verbose, max_retries=max_retries,
            stage1_prediction=", ".join(s1_labels),
            desc_block=desc_block, disambiguation_rules=disambiguation_rules,
        )
        attempts.extend(s2_attempts)

        final_labels = s2_labels if 'none_class' not in s2_labels else s1_labels
        details = {
            'method': 'all_in_one',
            'llm_model': self.llm_model,
            'llm_response': s2_response,
            'final_prediction': ", ".join(final_labels),
            'stage1_prediction': ", ".join(s1_labels),
            'stage1_leaf': leaf_label,
            'stage2_candidates': candidate_paths,
            'stage2_pair_scores': pair_scores,
            'attempts': attempts,
        }
        return final_labels, details
