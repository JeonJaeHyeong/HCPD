"""
Top-Down Beam Search Classifier
================================
Layer-by-layer beam search: at each layer, pool the children of the current
beam and ask the LLM to select the top-K candidates by class name (+ profile).
A final call picks one of the surviving leaves (the tentative prediction).

Confusion-aware disambiguation runs on top of a finished profile run:
classify_from_cache() reuses that run's last_beam_paths and tentative
prediction, adds the confusion-prone alternatives of each surviving leaf, and
makes one call with their disambiguation rules.

Entry points
------------
  classify(text)                      – full beam search + final pick
  classify_from_cache(text,
    last_beam_paths, cached_final_path) – disambiguation over the cached beam
"""

from collections import namedtuple

from config import DEFAULT_BEAM_SIZE
from src.utils import get_node_label
from src.prompts import PromptManager

# Represents one class node as a beam candidate.
# node_id   – taxonomy node id
# parent_id – id of the parent node that produced this candidate (None for roots/opponents)
# label     – display label string for the node
Candidate = namedtuple('Candidate', ['node_id', 'parent_id', 'label'])


class TopDownLLMBeamSearch:

    def __init__(
        self,
        cfg,
        llm_model,
        beam_size=DEFAULT_BEAM_SIZE,
        label2desc=None,
        pair2criteria=None,
        topk_confusion=None,
        **kwargs,
    ):
        self.cfg               = cfg
        self.llm_model         = llm_model
        self.id2label          = cfg["id2label"]
        self.layer2ids         = cfg["layer2ids"]
        self.id2info           = cfg["id2info"]
        self.dataset           = cfg["dataset"]
        self.num_layers        = cfg["num_layers"]
        self.beam_size         = beam_size
        self.label2desc        = label2desc or {}
        self.pair2criteria     = pair2criteria or {}
        self.use_criteria      = bool(self.pair2criteria)
        self.topk_confusion    = topk_confusion
        self.llm               = cfg["llm"]
        self._pm               = PromptManager(self.dataset)
        self.max_retries       = 3

    # ── Basic helpers ─────────────────────────────────────────────────────────

    def _label(self, node_id):
        return get_node_label(node_id, self.id2label, self.dataset)

    def _path_string(self, node_path):
        return ", ".join(self._label(node_id) for node_id in node_path)

    def _leaf_label(self, key):
        """Extract the leaf-level label from a possibly path-qualified key ('A, B, C' → 'c')."""
        return key.split(', ')[-1].lower() if ', ' in key else key.lower()

    def _path_to_labels(self, path):
        """Convert a node-id path to a label list padded with 'none' to num_layers length."""
        labels = [self._label(node_id) for node_id in path]
        labels += ["none"] * (self.num_layers - len(labels))
        return labels

    def _label2id_for_layer(self, layer):
        return {self._label(node_id).lower(): node_id
                for node_id in (self.layer2ids[layer] if layer < len(self.layer2ids) else [])}

    def _all_taxonomy_paths(self, node_id):
        """All root→node paths (handles DAG with multiple parents)."""
        results = []
        stack = [(node_id, [node_id])]
        while stack:
            current_id, path_so_far = stack.pop()
            parent_ids = self.id2info.get(current_id, {}).get('parent', [])
            if isinstance(parent_ids, (int, str)):
                parent_ids = [parent_ids]
            if not parent_ids:
                results.append(list(reversed(path_so_far)))
            else:
                for parent_id in parent_ids:
                    if parent_id is not None and parent_id not in path_so_far:
                        stack.append((parent_id, path_so_far + [parent_id]))
        return results or [[node_id]]

    def _children_at(self, parent_node_ids, layer):
        """Pool children of parent_node_ids that belong to the given layer.

        Returns [Candidate(child_id, parent_id, label), ...] deduplicated by child_id.
        DAG: if the same child is reachable from multiple parents, the first
        occurrence (by parent_node_ids order) is kept.
        """
        child_candidates, seen_child_ids = [], set()
        for parent_id in parent_node_ids:
            for child_id in self.id2info[parent_id].get('children', []):
                if child_id in self.layer2ids[layer] and child_id not in seen_child_ids:
                    seen_child_ids.add(child_id)
                    child_candidates.append(Candidate(child_id, parent_id, self._label(child_id)))
        return child_candidates

    # ── Prompt building & parsing ─────────────────────────────────────────────

    def _build_select_prompt(self, text, candidates, k):
        """Level selection prompt: class names + optional profiles."""
        candidates_str = ", ".join(f'"{c.label}"' for c in candidates)
        desc_block = ""
        if self.label2desc:
            desc_lines = [
                f'"{c.label}": {self.label2desc[self._label(c.node_id).lower()]}'
                for c in candidates
                if self._label(c.node_id).lower() in self.label2desc
            ]
            desc_block = "\n".join(desc_lines)
        return self._pm.topdown_main(
            candidates_str=candidates_str, k=k, text=text, desc_block=desc_block,
        )

    def _parse_response(self, response, candidates, k):
        """Parse LLM response → selected [Candidate, ...]."""
        label_to_candidate = {c.label.lower(): c for c in candidates}
        cleaned = response.strip().strip('[]"\'')
        response_parts = [part.strip().strip('"\'') for part in cleaned.split(',')]

        matched, seen_ids = [], set()
        for part_label in response_parts:
            c = label_to_candidate.get(part_label.lower())
            if c is not None and c.node_id not in seen_ids:
                matched.append(c)
                seen_ids.add(c.node_id)
        if matched:
            return matched[:k]

        # Fallback: substring match
        matched, seen_ids = [], set()
        for c in candidates:
            if c.label.lower() in response.lower() and c.node_id not in seen_ids:
                matched.append(c)
                seen_ids.add(c.node_id)
        return matched[:k]

    # ── Layer-level K selection ───────────────────────────────────────────────

    async def _select_k(self, text, candidates, k, verbose=False):
        """Ask LLM to select k candidates; returns selected list (fallback: first k)."""
        if len(candidates) <= k:
            return candidates

        prompt = self._build_select_prompt(text, candidates, k)
        for _ in range(self.max_retries):
            response = await self.llm.acall(prompt=prompt, input_text=text, verbose=verbose)
            selected_candidates = self._parse_response(response, candidates, k)
            if selected_candidates:
                return selected_candidates
        return candidates[:k]

    def _criteria_info(self, selected_candidates, layer, all_candidates):
        """Return (disambiguation_rules, opponent_candidates) for the disambiguation call.

        Finds all opponent classes i where rate(i→a/b/c) exists (pred ∈ selected K).
        topk_confusion (optional): per pred class, keep only top-K opponents by rate.
        disambiguation_rules:      text for the prompt.
        opponent_candidates: [Candidate(opponent_id, None, label), ...] for opponent classes
                             not already in all_candidates — added to the pool.
        """
        selected_leaf_labels   = {c.label.lower() for c in selected_candidates}
        existing_candidate_ids = {c.node_id for c in all_candidates}
        label_to_id            = self._label2id_for_layer(layer)

        # Rules are generated from leaf names, leaf profiles and leaf documents only
        # (src/build/criteria.py), so the path pair in a stored key says nothing about
        # the rule's content — it only records where the confusion was observed. A class
        # pair split over several predicted paths is therefore one confusion with one
        # rule, and folding that axis away restores its rate (amazon 'fresh baked
        # cookies -> cookies': 0.3 and 0.1 stored, 0.4 in truth) and stops one opponent
        # from taking several top-K slots.
        #   step 1: (gt path, pred class) — entries sharing a gt path share its denominator
        #   step 2: (gt class, pred class) — distinct gt paths have distinct denominators
        per_gt_path = {}
        for (gt_key, pred_key), criteria_entry in self.pair2criteria.items():
            if criteria_entry.get('layer') != layer:
                continue
            pred_leaf = self._leaf_label(pred_key)
            if pred_leaf not in selected_leaf_labels:
                continue
            rate = criteria_entry.get('rate', 0)
            count = criteria_entry.get('count', 0)
            gt_leaf   = self._leaf_label(gt_key)
            pred_name = pred_key.split(', ')[-1] if ', ' in pred_key else pred_key
            gt_name   = gt_key.split(', ')[-1]   if ', ' in gt_key   else gt_key
            slot = per_gt_path.setdefault(
                (gt_key, pred_leaf),
                {'gt_leaf': gt_leaf, 'gt_name': gt_name, 'pred_name': pred_name,
                 'count': 0, 'denom': 0, 'best_count': -1, 'text': ''},
            )
            slot['count'] += count
            if rate > 0:
                slot['denom'] = max(slot['denom'], round(count / rate))
            if count > slot['best_count']:      # representative rule text
                slot['best_count'] = count
                slot['text'] = criteria_entry.get('criteria', '')

        merged = {}
        for (_gt_key, pred_leaf), slot in per_gt_path.items():
            m = merged.setdefault(
                (pred_leaf, slot['gt_leaf']),
                {'gt_name': slot['gt_name'], 'pred_name': slot['pred_name'],
                 'count': 0, 'denom': 0, 'best_count': -1, 'text': ''},
            )
            m['count'] += slot['count']
            m['denom'] += slot['denom']
            if slot['best_count'] > m['best_count']:
                m['best_count'] = slot['best_count']
                m['text'] = slot['text']

        # pred_leaf → [(gt_leaf, rate, criteria_line), ...]
        pred_to_opponents = {}
        for (pred_leaf, gt_leaf), m in merged.items():
            rate = m['count'] / m['denom'] if m['denom'] else 0.0
            pred_to_opponents.setdefault(pred_leaf, []).append(
                (gt_leaf, rate, f"{m['pred_name']} vs {m['gt_name']}: {m['text']}")
            )

        # Keep the top-K opponents per pred class (by rate).
        opponent_leaf_labels = set()
        criteria_lines = []
        for opponents in pred_to_opponents.values():
            if self.topk_confusion is not None:
                opponents = sorted(opponents, key=lambda x: x[1], reverse=True)[:self.topk_confusion]
            for gt_leaf, _, line in opponents:
                opponent_leaf_labels.add(gt_leaf)
                criteria_lines.append(line)

        opponent_candidates = []
        for opponent_label in opponent_leaf_labels:
            opponent_id = label_to_id.get(opponent_label)
            if opponent_id and opponent_id not in existing_candidate_ids:
                opponent_candidates.append(Candidate(opponent_id, None, self._label(opponent_id)))

        return "\n".join(criteria_lines), opponent_candidates

    def _sorted_taxonomy_paths(self, node_id, layer_beam_ranks):
        """Return all root→node paths sorted by parent beam rank (lowest rank index first).

        For DAG nodes with multiple parents, the path whose ancestors were
        ranked highest (lowest index) in the beam is placed first.
        """
        paths = self._all_taxonomy_paths(node_id)
        if len(paths) <= 1:
            return paths
        def path_sort_key(path):
            score = 0
            for depth, nid in enumerate(reversed(path[:-1])):
                layer = len(path) - 2 - depth
                rank = layer_beam_ranks.get(layer, {}).get(nid, 999)
                score += rank * (10 ** depth)
            return score
        return sorted(paths, key=path_sort_key)

    async def _decide_one(self, text, candidates, disambiguation_rules="", anchor="",
                          verbose=False):
        """Pick one candidate via the path-selection prompt.

        Top-down's job is narrowing the candidates (all paths -> the surviving
        beam); the decision is then a small flat call over full-path candidates
        with the same path-keyed profile block. Bare leaf names lost the branch
        being decided; with paths the pick sees what the flat prompt always sees.
        """
        candidates_str = "; ".join(c.label for c in candidates)
        desc_block = ""
        if self.label2desc:
            seen = {}
            for c in candidates:
                parts = [p.strip() for p in c.label.split(", ")]
                for i, part in enumerate(parts):
                    prefix = ", ".join(parts[: i + 1])
                    if prefix.lower() in seen:
                        continue
                    d = self.label2desc.get(part.lower(), "")
                    if d:
                        seen[prefix.lower()] = (prefix, d)
            desc_block = "\n".join(f"{p}: {d}" for p, d in seen.values())
        prompt = self._pm.all_in_one_main(candidates_str, desc_block=desc_block,
                                          disambiguation_rules=disambiguation_rules,
                                          stage1_prediction=anchor)
        for attempt in range(self.max_retries):
            response = await self.llm.acall(prompt=prompt, input_text=text,
                                            verbose=(verbose and attempt == 0))
            matched = self._parse_response(response, candidates, 1)
            if matched:
                return matched
        return candidates[:1]

    async def _pick_one(self, text, early_leaf_ids, beam_node_ids, layer_beam_ranks, verbose=False):
        """Build leaf paths and return (final_path, leaf_paths, pick_info).

        Paths for DAG nodes are sorted by parent beam rank so leaf_paths[0]
        goes through the highest-ranked parent.
        If more than one leaf survived, one k=1 call decides among them.

        pick_info: dict with candidates/winner, logged only when the call runs.
        """
        all_leaf_node_ids = early_leaf_ids + beam_node_ids

        leaf_paths = []
        for nid in all_leaf_node_ids:
            leaf_paths.extend(self._sorted_taxonomy_paths(nid, layer_beam_ranks))

        if not leaf_paths:
            return [], [], {}

        if len(all_leaf_node_ids) <= 1:
            return leaf_paths[0], leaf_paths, {}
        # The beam finds the right leaf far more often than it ranks it first,
        # because the ranking is only the order of _select_k's k-way answer. One
        # dedicated k=1 call over the surviving leaves converts that recall into
        # accuracy.
        leaf_candidates = [
            Candidate(nid, None,
                      self._path_string(self._sorted_taxonomy_paths(nid, layer_beam_ranks)[0]))
            for nid in all_leaf_node_ids
        ]
        selected = await self._decide_one(text, leaf_candidates, verbose=verbose)
        winner_id = selected[0].node_id if selected else all_leaf_node_ids[0]
        pick_info = {
            'candidates': [c.label for c in leaf_candidates],
            'winner':     self._label(winner_id),
        }
        return self._sorted_taxonomy_paths(winner_id, layer_beam_ranks)[0], leaf_paths, pick_info

    # ── Main classify ─────────────────────────────────────────────────────────

    async def classify(self, text, sample_idx=None, verbose=False):
        original_text = text.replace("\n", " ").replace('"', '\\"')

        details = {
            'method': 'topdown_beamsearch',
            'llm_model': self.llm_model,
            'beam_size': self.beam_size,
            'layers': [],
        }

        early_leaf_ids = []  # node_ids that reached their leaf before max depth
        beam_node_ids  = []
        layer_beam_ranks = {}  # layer → {node_id: rank} for DAG path sorting

        for layer in range(self.num_layers):
            if layer == 0:
                layer_candidates = [Candidate(node_id, None, self._label(node_id))
                                    for node_id in self.layer2ids[0]]
            else:
                layer_candidates = self._children_at(beam_node_ids, layer)
                # beam nodes that contributed no children have reached their leaf
                beam_parents_with_children = {c.parent_id for c in layer_candidates}
                for node_id in beam_node_ids:
                    if node_id not in beam_parents_with_children:
                        early_leaf_ids.append(node_id)
                if not layer_candidates:
                    break

            selected_candidates = await self._select_k(original_text, layer_candidates, self.beam_size, verbose=verbose)
            details['layers'].append({
                'layer': layer,
                'after_profile': [c.label for c in selected_candidates],
            })
            beam_node_ids = [c.node_id for c in selected_candidates]
            layer_beam_ranks[layer] = {nid: rank for rank, nid in enumerate(beam_node_ids)}

        final_path, leaf_paths, pick_info = await self._pick_one(original_text, early_leaf_ids, beam_node_ids, layer_beam_ranks, verbose)
        details['last_beam_paths'] = [list(path) for path in leaf_paths]
        details['last_beam_labels'] = [self._label(path[-1]) for path in leaf_paths]
        if pick_info:
            details['pick_one'] = pick_info
        details['final_prediction'] = ", ".join(self._path_to_labels(final_path))
        details['final_node_path']  = final_path
        return self._path_to_labels(final_path), details

    # ── Disambiguation over a cached profile run ──────────────────────────────

    async def classify_from_cache(self, text, last_beam_paths, cached_final_path=None,
                                  sample_idx=None, verbose=False):
        """Confusion-aware disambiguation on a prior profile run's beam.

        last_beam_paths:   the K full node-id paths from details['last_beam_paths'].
        cached_final_path: that run's tentative prediction (details['final_node_path']).
        """
        original_text = text.replace("\n", " ").replace('"', '\\"')
        leaf_layer = self.num_layers - 1

        leaf_candidates = []
        seen_ids = set()
        for path in last_beam_paths:
            leaf_id = path[-1] if path else None
            if leaf_id is not None and leaf_id not in seen_ids:
                seen_ids.add(leaf_id)
                leaf_candidates.append(Candidate(leaf_id, None, self._label(leaf_id)))

        selected = leaf_candidates
        path_by_label = {}   # path string -> node path, for opponents offered on several paths
        if self.use_criteria and leaf_candidates:
            disambiguation_rules, opponent_candidates = self._criteria_info(
                leaf_candidates, leaf_layer, leaf_candidates
            )
            if disambiguation_rules:
                # The call knows what the first pass (the final pick) chose and moves
                # off it only on rule evidence. Without it the re-pick overturned
                # correct answers as readily as wrong ones.
                anchor = ""
                if cached_final_path:
                    anchor = ", ".join(self._path_to_labels(cached_final_path))
                # The same decision call as the final pick: full-path candidates,
                # path-keyed profiles. Rule lookup above used the bare names; only
                # the labels change.
                path_of = {}
                for path in last_beam_paths:
                    if path and path[-1] not in path_of:
                        path_of[path[-1]] = path
                a_cands = []
                for c in leaf_candidates + opponent_candidates:
                    # Beam survivors keep the path the beam actually took — that
                    # parent was chosen with the document in hand. Opponents were
                    # retrieved by leaf class, so there is no ground for picking one
                    # of their parents here: every valid root-to-leaf path is offered
                    # and the model decides the branch (amazon 'collars': 4 paths).
                    if c.node_id in path_of:
                        paths = [path_of[c.node_id]]
                    else:
                        paths = self._all_taxonomy_paths(c.node_id)
                    for p in paths:
                        label = self._path_string(p)
                        if label in path_by_label:
                            continue
                        path_by_label[label] = list(p)
                        a_cands.append(Candidate(c.node_id, None, label))
                selected = await self._decide_one(
                    original_text, a_cands,
                    disambiguation_rules=disambiguation_rules, anchor=anchor,
                    verbose=verbose,
                )

        winner    = selected[0] if selected else None
        winner_id = winner.node_id if winner else (leaf_candidates[0].node_id if leaf_candidates else None)
        # The candidate label is the path the model actually chose (opponents may have
        # been offered on several); otherwise fall back to the cached profile run's path
        # (already parent-rank sorted).
        final_path = path_by_label.get(winner.label) if winner else None
        if final_path is None:
            final_path = next(
                (p for p in last_beam_paths if p and p[-1] == winner_id),
                self._all_taxonomy_paths(winner_id)[0] if winner_id is not None else []
            )

        details = {
            'method': 'topdown_beamsearch_criteria_last',
            'llm_model': self.llm_model,
            'beam_size': self.beam_size,
            'beam_candidates': [self._path_string(path) for path in last_beam_paths],
            'final_prediction': ", ".join(self._path_to_labels(final_path)),
            'final_node_path':  final_path,
        }
        return self._path_to_labels(final_path), details
