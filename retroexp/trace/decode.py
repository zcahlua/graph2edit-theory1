"""Graph2Edits b12e973 free search. Only decode_product imports upstream code.

Steps, candidate ranks and returned ranks are one-based. Flat indices are
zero-based. Path zero is the implicit root. A retained STOP may be pruned
in a later round. 'legal' means the upstream transition returned a child,
including any attachment fallback. It is not a chemistry assessment.
"""
import hashlib
import json
import sys
from types import FunctionType, SimpleNamespace


_SENTINEL = "final_smi_unmapped"
_WIDTH = 10
_STEPS = 9


def history_key(product: str, edits, edits_atom) -> str:
    """Digest of the ordered prefix *before* the action, not a hidden-state digest."""
    data = json.dumps([product, edits, edits_atom], separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _components(smi):
    if not isinstance(smi, str):
        raise ValueError("missing or corrupt final_smi")
    if smi == _SENTINEL or not smi:
        return None
    return frozenset(smi.split("."))


def evaluate_paths(paths, gold_set: set[str]) -> dict:
    """Score only completed search results, in returned order (eval.py 96–121).

    Repeated valid sets after their first appearance count as duplicates.
    The rate divides by all returned slots, including invalid slots.
    """
    if not isinstance(paths, list) or len(paths) > _WIDTH:
        raise ValueError("expected completed search output with at most ten paths")
    if not isinstance(gold_set, (set, frozenset)) or not gold_set or any(
            not isinstance(x, str) or not x or x == _SENTINEL or "." in x for x in gold_set):
        raise ValueError("expected a nonempty reference component set")
    seen = set()
    first = None
    invalid = duplicates = 0
    for rank, path in enumerate(paths, 1):
        if not isinstance(path, dict):
            raise ValueError("corrupt path record")
        components = _components(path.get("final_smi"))
        if components is None:
            invalid += 1
            continue
        duplicates += int(components in seen)
        seen.add(components)
        if first is None and components == gold_set:
            first = rank
    reason = "no_finished_path" if not paths else "all_invalid" if not seen else None
    return {**{f"top{k}": int(first is not None and first <= k) for k in (1, 3, 5, 10)},
            "first_correct_rank": first, "invalid": invalid, "returned": len(paths),
            "duplicates": duplicates, "duplicate_rate": duplicates / len(paths) if paths else 0.0,
            "failure_reason": reason}


def _output(paths, events, unfinished, **stats):
    keys = ("steps", "final_smi", "prob", "edits", "edits_atom", "edits_prob")
    copies = [{key: path[key] for key in keys} for path in paths]
    for path in copies:
        _components(path["final_smi"])
    stats.update(returned=len(paths), unfinished=unfinished)
    # Convert vocabulary tuples to lists without touching the originals.
    result = dict(paths=copies, events=events, truncated=bool(unfinished), stats=stats)
    return json.loads(json.dumps(result, allow_nan=False))


def _transition_error(exc):
    """Only known molecule/site errors may be absorbed by upstream catch-alls."""
    if isinstance(exc, (ValueError, KeyError, IndexError)):
        return True
    if type(exc) is RuntimeError:
        return str(exc).lstrip().startswith(("Pre-condition Violation", "Post-condition Violation",
                                             "Range Error", "Invariant Violation"))
    # Invalid intermediary molecule during reconstruction or final conversion.
    return (type(exc).__name__ in ("ArgumentError", "AttributeError")
            and "NoneType" in str(exc))


class _Trace:
    """Record sibling order before validation and use identity across pruning.

    Identical edits, sites, and probabilities need not be the same path.
    Keep ids only for live paths. Never retain molecules or CUDA tensors.
    """

    def __init__(self, product):
        self.product = product
        self.events = []
        self.live = {}
        self.expanded = 0
        self.fatal = None
        self.replaying = None

    def check(self):
        if self.fatal is not None:
            raise self.fatal

    def begin(self, path):
        self.check()
        self.expanded += 1
        self.start = len(self.events)
        self.step = path["steps"] + 1
        self.parent = self.live[id(path)]["path_id"] if path["steps"] else 0
        self.prob = path["prob"]
        self.key = history_key(self.product, path["edits"], path["edits_atom"])

    def propose(self, idx, probability, edit, site):
        self.check()
        step_prob = round(probability, 4)
        self.events.append(dict(
            step=self.step, path_id=len(self.events) + 1, parent_id=self.parent,
            parent_order=self.expanded, topk_rank=len(self.events) - self.start + 1,
            history_key=self.key, flat_idx=idx, action=edit, edit_atom=site,
            raw_prob=probability, step_prob=step_prob, score=self.prob * step_prob,
            selected_before_validation=True, legal=True, finished=edit == "Terminate",
            retained=False, retained_rank=None, pruned_at_step=None,
            failure_reason=None, exception_type=None, attachment_fallback=False,
            replay_attachment_fallbacks=0, final_rank=None, final_set_key=None))

    def error(self, stage, exc):
        # The upstream code catches even timeout/interrupt at process_path:91.
        # Re-raise technical failures outside its catch, before another score.
        if stage == "batch" or not _transition_error(exc):
            if self.fatal is None:
                self.fatal = exc
            return
        event = self.replaying or self.events[-1]
        event["exception_type"] = type(exc).__name__
        if stage == "attach_lg" and self.replaying is not None:
            event["replay_attachment_fallbacks"] += 1
        elif stage == "attach_lg":
            event["attachment_fallback"] = True
        elif stage != "replay":
            event.update(legal=False, failure_reason=stage)

    def bind(self, children):
        self.check()
        accepted = [e for e in self.events[self.start:] if e["legal"]]
        if len(accepted) != len(children):
            raise RuntimeError("unaccounted candidate loss in upstream transition")
        for event, path in zip(accepted, children):
            if (event["action"] != path["edits"][-1] or event["score"] != path["prob"]
                    or event["finished"] != path["finished"]
                    or (not path["finished"] and event["edit_atom"] != path["edits_atom"][-1])):
                raise RuntimeError("observed action differs from upstream child")
            self.live[id(path)] = event

    def select(self, paths, selected):
        ranks = {id(path): i for i, path in enumerate(selected, 1)}
        for path in paths:
            event = self.live[id(path)]
            rank = ranks.get(id(path))
            if rank is None:
                event.update(pruned_at_step=self.step, failure_reason="pruned")
            elif event["step"] == self.step:
                event.update(retained=True, retained_rank=rank)
        self.live = {id(p): self.live[id(p)] for p in selected}
        self.stops = {id(p["edits"]): self.live[id(p)] for p in selected if p["finished"]}

    def replay(self, edits):
        # run_search:191 enumerates the finished path's own edit list.
        self.check()
        self.replaying = self.stops[id(edits)]
        return enumerate(edits)

    def replay_message(self, *args, **kwargs):
        exc = sys.exc_info()[1]
        if exc is None or self.replaying is None:
            raise RuntimeError("upstream replay ended without final_smi")
        self.error("replay", exc)

    def result(self, paths):
        self.check()
        completed = [key for key, e in self.live.items() if e["finished"]]
        if completed != [id(p) for p in paths]:
            raise RuntimeError("returned search paths differ from retained STOP order")
        for rank, path in enumerate(paths, 1):
            event = self.live[id(path)]
            event["final_rank"] = rank
            components = _components(path["final_smi"])
            if components is None:
                event["failure_reason"] = path["final_smi"] or "empty_final_smi"
            else:
                event["final_set_key"] = ".".join(sorted(components))
        for event in self.live.values():
            if not event["finished"]:
                event["failure_reason"] = "max_steps"
        return _output(paths, self.events, len(self.live) - len(paths), expanded=self.expanded,
                       candidates=len(self.events), rejected=sum(not e["legal"] for e in self.events),
                       pruned=sum(e["pruned_at_step"] is not None for e in self.events),
                       attachment_fallbacks=sum(e["attachment_fallback"] for e in self.events),
                       replay_attachment_fallbacks=sum(e["replay_attachment_fallbacks"]
                                                       for e in self.events))


def _local(fn, **bindings):
    """Use the pinned function's code with private bindings. No module patches."""
    return FunctionType(fn.__code__, dict(fn.__globals__, **bindings), fn.__name__,
                        fn.__defaults__, fn.__closure__)


def _checked_atoms(path, previous):
    """Validate the native positional history before pruning, without realignment."""
    from retroexp.adapters.g2e import history_indices
    from retroexp.runtime import Refusal
    current = [atom.GetAtomMapNum() for atom in path["prod_mol"].GetAtoms()]
    try:
        history_indices(previous, current)
    except ValueError as exc:
        raise Refusal(f"beam atom map history mismatch at step {path['steps']}") from exc
    return current


def _observed_class(base, trace):
    """Observe upstream calls inside its catch blocks. Never implement search here."""
    def watch(stage, fn):
        def checked(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except BaseException as exc:
                trace.error(stage, exc)
                raise
        return checked

    source = base.process_path.__globals__
    add = source["AddGroupAction"]

    class ObservedAdd(add):
        apply = _local(add.apply, attach_lg=watch("attach_lg", add.apply.__globals__["attach_lg"]))

    apply = _local(source["apply_edit_to_mol"], AddGroupAction=ObservedAdd)
    process = _local(base.process_path, apply_edit_to_mol=watch("edit", apply),
                     Chem=SimpleNamespace(Mol=watch("copy", source["Chem"].Mol)),
                     MolGraph=watch("graph", source["MolGraph"]),
                     get_batch_graphs=watch("batch", source["get_batch_graphs"]))

    class Observed(base):
        run_search = _local(base.run_search, AddGroupAction=ObservedAdd,
                            enumerate=trace.replay, print=trace.replay_message)

        def process_path(self, path, rxn_class):
            trace.begin(path)
            parent_atoms = _checked_atoms(path, ())
            children = process(self, path, rxn_class)
            trace.bind(children)
            for child in children:
                _checked_atoms(child, parent_atoms)
            return children

        def get_edit_from_logits(self, mol, edit_logits, idx, val):
            action = super().get_edit_from_logits(mol, edit_logits, idx, val)
            trace.propose(idx.item(), val.item(), *action)
            return action

        def get_top_k_paths(self, paths):
            selected = super().get_top_k_paths(paths)
            trace.select(paths, selected)
            return selected

    return Observed


def _original_class(base, actions_sink):
    class Original(base):
        # run_search discards active paths. Count them without changing the order.
        unfinished = 0

        if actions_sink is not None:
            def get_edit_from_logits(self, mol, edit_logits, idx, val):
                action = super().get_edit_from_logits(mol, edit_logits, idx, val)
                edit, site = json.loads(json.dumps(action, allow_nan=False))
                actions_sink.append((idx.item(), edit, site))
                return action

        def get_top_k_paths(self, paths):
            selected = super().get_top_k_paths(paths)
            self.unfinished = sum(not p["finished"] for p in selected)
            return selected

    return Original


def _rounds_class(base, sink):
    """Snapshot each method's actual return independently of the event observer.

    Origin = (global expansion order, accepted sibling order), both one-based.
    Distinct tied siblings retain distinct origins across later beam rounds.
    """
    class WithRounds(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._origins = {}
            self._order = 0
            self._step = 0

        def _snapshot(self, path):
            origin = self._origins[id(path)] if path["steps"] else (0, 0)
            keys = ("steps", "edits", "edits_atom", "edits_prob", "prob", "finished")
            return dict(origin=origin, **{k: path[k] for k in keys})

        def _record(self, kind, paths, **fields):
            row = dict(kind=kind, step=self._step, paths=[self._snapshot(p) for p in paths], **fields)
            sink.append(json.loads(json.dumps(row, allow_nan=False)))

        def process_path(self, path, rxn_class):
            children = super().process_path(path, rxn_class)
            self._step = path["steps"] + 1
            self._order += 1
            for rank, child in enumerate(children, 1):
                self._origins[id(child)] = (self._order, rank)
            self._record("expand", children, parent_order=self._order, parent=self._snapshot(path))
            return children

        def get_top_k_paths(self, paths):
            selected = super().get_top_k_paths(paths)
            self._record("retain", selected)
            self._origins = {id(p): self._origins[id(p)] for p in selected}
            return selected

    return WithRounds


def decode_product(model, product: str, *, observe: bool, actions_sink=None, rounds_sink=None) -> dict:
    """Both branches optionally export expansion and retention rows for parity.

    Only the original branch appends (flat_idx, edit, site) to actions_sink.
    """
    from retroexp.runtime import require_gpu
    require_gpu()
    if not isinstance(product, str) or not product.strip() or ">" in product.replace("->", ""):
        raise ValueError("expected only the mapped product")
    from models.beam_search import BeamSearch

    trace = _Trace(product) if observe else None
    search_type = (_observed_class(BeamSearch, trace) if observe
                   else _original_class(BeamSearch, actions_sink))
    if rounds_sink is not None:
        search_type = _rounds_class(search_type, rounds_sink)
    search = search_type(model=model, step_beam_size=_WIDTH, beam_size=_WIDTH, use_rxn_class=False)
    paths = search.run_search(prod_smi=product, max_steps=_STEPS, rxn_class=None)
    require_gpu()
    return trace.result(paths) if observe else _output(paths, [], search.unfinished)
