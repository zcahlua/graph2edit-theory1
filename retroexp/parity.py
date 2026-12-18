"""P1 gate. No ML dependency is imported before the server/GPU boundary."""
import math
import time

from .adapters.g2e import Layout, NativeNoBonds, ScoreView, encode, history_indices, score, tuples
from .runtime import need, require_gpu, require_server


TOL = 1e-5


def path_differences(original, observed, raw_actions, raw_rounds=None, observed_rounds=None):
    issues = [k for k in ("paths", "truncated") if original[k] != observed[k]]
    selected = [(e["flat_idx"], e["action"], e["edit_atom"]) for e in observed["events"]]
    if selected != raw_actions:
        issues.append("actions")
    if raw_rounds != observed_rounds:
        issues.append("rounds")
    return issues


def assess(rows, panel_ids, hand_ok):
    if (len(panel_ids) != 32 or len(set(panel_ids)) != 32 or
            [r["reaction_id"] for r in rows] != list(panel_ids)):
        raise ValueError("exactly the fixed ordered panel of 32 is required")
    failed = []
    maxima = []
    for r in rows:
        expected = [(k, i + 1) for k, n in (("reference", r["expected_steps"]), ("beam", r["beam_calls"]))
                    for i in range(n)]
        seen = [(q["kind"], q["index"]) for q in r["checks"]]
        if (r["issues"] or seen != expected or r["reference_steps"] != r["expected_steps"]
                or min(r["expected_steps"], r["beam_calls"]) < 1
                or any(q["ok"] is not True or not math.isfinite(q["max_abs"]) for q in r["checks"])):
            failed.append(r["reaction_id"])
        maxima.extend(q["max_abs"] for q in r["checks"] if q.get("max_abs") is not None)
    return dict(passed=hand_ok is True and not failed, failed_ids=failed,
                hand_passed=hand_ok, count=len(rows), max_abs=max(maxima, default=None),
                atol=TOL, rtol=TOL, fp32=True)


def _compare(x, y, kind, index, *, include_rank=True):
    require_gpu()
    import torch
    check = dict(kind=kind, index=index, shapes=[list(x.shape), list(y.shape)])
    if (x.shape != y.shape or x.device != y.device or str(x.device) != "cuda:0"
            or x.dtype != torch.float32 or y.dtype != torch.float32):
        return dict(check, ok=False, max_abs=None, reason="layout_or_device")
    if not (torch.isfinite(x).all().item() and torch.isfinite(y).all().item()):
        return dict(check, ok=False, max_abs=None, reason="nonfinite")
    diff = (x.double() - y.double()).abs()
    check.update(max_abs=diff.max().item(), max_rel=(diff / x.double().abs().clamp_min(1e-30)).max().item(),
                 ok=bool(torch.allclose(y, x, rtol=TOL, atol=TOL)))
    if include_rank:
        ranks = []
        for z in (x, y):
            prob = torch.softmax(z, dim=0)
            idx = z.argmax().item()
            ranks.append(dict(argmax=idx, softmax_top1=prob.argmax().item(),
                              tie_count=int((z == z[idx]).sum().item())))
            need(torch.isclose(prob.sum(), prob.new_tensor(1.), rtol=TOL, atol=TOL).item(),
                 "joint normalization failed")
        check.update(original=ranks[0], observed=ranks[1])
        if ranks[0] != ranks[1]:
            check.update(ok=False, reason="discrete_change")
    return check


def _hand_sequence(model, before, after, checks):
    """Compare raw, observer off and observer on, plus single versus batched history."""
    require_gpu()
    hx = previous = None
    single = [(None, None) for _ in before]
    for t, mols in enumerate((before, after), 1):
        _, tensors, scopes = encode(mols)
        raw, h, _ = model.compute_edit_scores(tensors, scopes, hx, previous)
        off = score(model, tensors, scopes, hx, previous)[0]
        seen = []
        on, hx, previous = score(model, tensors, scopes, hx, previous,
                                 lambda _, x, hidden: seen.append(x))
        checks.append(_compare(h, hx, "hand_history", t, include_rank=False))
        for i, mol in enumerate(mols):
            _, one, one_scope = encode([mol])
            predictions, one_h, one_prev = score(model, one, one_scope, *single[i])
            single[i] = (one_h, one_prev)
            for name, candidate in (("off", off[i]), ("on", on[i]), ("hook", seen[i]),
                                    ("single", predictions[0])):
                checks.append(_compare(raw[i], candidate, f"hand_{i}_{name}", t))


def hand_checks(model):
    """Real model checks on hand-written states; only run on an allocated GPU."""
    ctx = require_gpu()
    import torch
    from rdkit import Chem
    from prepare_data import apply_edit_to_mol
    from models.beam_search import BeamSearch

    def mol(s):
        value = Chem.MolFromSmiles(s)
        Chem.Kekulize(value)
        return value

    def ids(m):
        return [a.GetAtomMapNum() for a in m.GetAtoms()]

    a = mol("[CH3:3][CH2:1][CH3:2]")
    b = mol("[CH2:8]=[CH2:5]")
    broken = apply_edit_to_mol(Chem.Mol(a), ("Delete Bond", (None, None)), [1, 2])
    changed = apply_edit_to_mol(Chem.Mol(b), ("Change Bond", (1, 0)), [5, 8])
    grown = apply_edit_to_mol(Chem.Mol(a), ("Attaching LG", "*Cl"), 1)
    need(broken.GetNumBonds() == 1 and broken.GetAtomWithIdx(2).GetDegree() == 0,
         "deletion or isolated atom check failed")
    need(changed.GetBondWithIdx(0).GetBondTypeAsDouble() == 1., "bond order check failed")
    need(history_indices(ids(a), ids(grown)) == [0, 1, 2, None], "attachment history failed")
    for x, y in ((a, broken), (b, changed)):
        need(ids(x) == ids(y), "existing atom identity changed")
    checks = []
    _hand_sequence(model, [a, b], [grown, changed], checks)
    _hand_sequence(model, [a], [broken], checks)
    # Upstream greedy predict takes a special branch on an entirely edgeless graph.
    lone = "[CH4:9]"
    need(model.predict(lone, rxn_class=None) == (["Terminate"], []), "no-neighbor STOP failed")
    _, empty, scope = encode([mol(lone)])
    need(tuple(empty[-1].shape) == (1, 0), "unexpected edgeless layout")
    for raw in (True, False):
        try:
            ScoreView(model, raw=raw).compute_edit_scores(empty, scope)
        except NativeNoBonds:
            continue
        raise RuntimeError("native edgeless limitation changed; recheck the upstream version")
    _, batch, scopes = encode([mol(lone), a])
    checked = score(model, batch, scopes, observer=lambda *_: None)
    need(len(checked[0][0]) == model.atom_outdim + 1, "unexpected atom-only score width")
    search = BeamSearch(model, step_beam_size=10, beam_size=10, use_rxn_class=False)
    layout = Layout(a.GetNumBonds(), a.GetNumAtoms(), model.bond_outdim, model.atom_outdim)
    ties = []
    for head, sites, expected in (("bond", [0, 1], [1, 2]), ("atom", [0, 2], 2)):
        logits = torch.zeros(layout.size, device=ctx.device, dtype=torch.float32)
        positions = [layout.pack(head, i, 0) for i in sites]
        logits[positions] = 1
        prob = torch.softmax(logits, dim=0)
        edit, site = search.get_edit_from_logits(a, prob, logits.argmax(), prob[positions[0]])
        vocab = model.bond_vocab if head == "bond" else model.atom_vocab
        need(site == expected and edit == vocab.get_elem(0), "upstream last-equal action changed")
        ties.append(dict(head=head, first=positions[0], executed=positions[-1]))
    logits = torch.zeros(layout.size, device=ctx.device)
    logits[-1] = 1
    prob = torch.softmax(logits, dim=0)
    need(search.get_edit_from_logits(a, prob, logits.argmax(), prob[-1]) == ("Terminate", []),
         "STOP decoding mismatch")
    return dict(passed=all(c["ok"] for c in checks), device=ctx.device, checks=checks, ties=ties,
                edgeless_native_score="both raised the expected index error; greedy STOP only",
                states=["delete", "change", "attach", "stop", "ties", "padding", "isolated", "batch"])


def _top(paths):
    if not paths:
        return None
    first = paths[0]
    return {k: first[k] for k in ("final_smi", "prob", "edits", "edits_atom")}


def native_reference(record, count):
    """Independent reconstruction following prepare_data.py:115–135, without batch filters."""
    require_gpu()
    from rdkit import Chem
    from prepare_data import apply_edit_to_mol
    from utils.collate_fn import get_batch_graphs
    from utils.rxn_graphs import RxnGraph
    current = Chem.MolFromSmiles(record["product"])
    Chem.Kekulize(current)
    inputs = []
    for i, item in enumerate(record["edits"][:count]):
        edit = tuples(item)
        site = [] if edit == "Terminate" else record["edits_atom"][i]
        graph = RxnGraph(prod_mol=Chem.Mol(current), edit_to_apply=edit, edit_atom=site,
                         rxn_class=None, use_rxn_class=False)
        inputs.append(get_batch_graphs([graph.prod_graph], use_rxn_class=False))
        if i + 1 < count:
            current = apply_edit_to_mol(Chem.Mol(current), edit, site)
    return inputs


def zero_bond_failure(rid, steps, expected, original_call, observed_call):
    return dict(reaction_id=rid, reference_steps=steps, expected_steps=expected, checks=[],
                beam_calls=0, issues=["native_no_bond_state"],
                raw_failed_expansion=original_call, observed_failed_expansion=observed_call)


def compare_case(model, record):
    """One paired reaction. Compare actual score calls, not just endpoint accuracy."""
    require_gpu()
    require_server("parity")
    return _paired_search(model, record)


def smoke_search(model):
    """Exercise ties and pruning on a server-only synthetic, untrained fixture."""
    require_gpu()
    require_server("smoke")
    # Only in synthetic smoke. The STOP and ten equal atom proposals intentionally
    # force multiple parents on the second step, without introducing new atoms.
    need(model.bond_outdim == 2 and model.atom_outdim == 2, "expected the tiny smoke vocabulary")
    for head in (model.atom_linear, model.bond_linear, model.graph_linear):
        head[-1].weight.zero_()
        head[-1].bias.fill_(-20.0)
    model.atom_linear[-1].bias[0] = 0.0
    model.graph_linear[-1].bias[0] = 2.0
    chain = "[CH3:1]" + "".join(f"[CH2:{i}]" for i in range(2, 10)) + "[CH3:10]"
    record = dict(product=chain, reactants=chain, edits=[["Change Atom", [3, 0]], "Terminate"],
                  edits_atom=[10], n_edits=2, oov=False, reaction_id="synthetic-chain")
    result = _paired_search(model, record)
    result["passed"] = (not result["issues"] and result["reference_steps"] == 2
                        and result["beam_calls"] == 10
                        and all(x["ok"] for x in result["checks"]))
    return result


def _paired_search(model, record):
    require_gpu()
    require_server("smoke", "parity")
    import torch
    from .trace.reference import replay_gold
    from .trace.decode import decode_product
    checks, issues = [], []
    product = record["product"]
    torch.cuda.synchronize()
    start = time.monotonic()
    ref = replay_gold(model, record, capture=True)
    raw_inputs = native_reference(record, len(ref["inputs"]))
    for i, ((a, sa), (b, sb)) in enumerate(zip(raw_inputs, ref["inputs"]), 1):
        if sa != sb or len(a) != len(b) or any(x.dtype != y.dtype or not torch.equal(x, y)
                                                for x, y in zip(a, b)):
            issues.append(f"input_tensors_or_scopes_step_{i}")
    native = model(raw_inputs) if raw_inputs else []
    if len(native) != len(ref["calls"]) or not ref["replayable"]:
        issues.append("reference_missing_or_unreplayable")
    for j, (raw, (seen, _)) in enumerate(zip(native, ref["calls"]), 1):
        checks.append(_compare(raw[0], seen, "reference", j))
    torch.cuda.synchronize()
    ref_done = time.monotonic()

    raw_actions, raw_rounds, observed_rounds = [], [], []
    raw_failure = observed_failure = None
    raw_view = ScoreView(model, raw=True, retain=True)
    try:
        original = decode_product(raw_view, product, observe=False, actions_sink=raw_actions,
                                  rounds_sink=raw_rounds)
    except NativeNoBonds as error:
        raw_failure = error.call_index
    torch.cuda.synchronize()
    raw_done = time.monotonic()
    wrapped = ScoreView(model, retain=True)
    try:
        observed = decode_product(wrapped, product, observe=True, rounds_sink=observed_rounds)
    except NativeNoBonds as error:
        observed_failure = error.call_index
    torch.cuda.synchronize()
    observed_done = time.monotonic()
    if raw_failure is not None or observed_failure is not None:
        failed = zero_bond_failure(record["reaction_id"], len(ref["calls"]), record["n_edits"],
                                   raw_failure, observed_failure)
        failed["issues"].extend(issues)
        failed["checks"] = checks
        failed["partial_rounds"] = [raw_rounds, observed_rounds]
        return failed
    issues.extend(path_differences(original, observed, raw_actions, raw_rounds, observed_rounds))
    if not (len(raw_view.calls) == len(wrapped.calls) == observed["stats"]["expanded"]
            and len(raw_actions) == 10 * len(raw_view.calls)):
        issues.append("beam_call_count")
    for j, ((raw, old), (seen, new)) in enumerate(zip(raw_view.calls, wrapped.calls), 1):
        check = _compare(raw, seen, "beam", j)
        check["history"] = _compare(old, new, "history", j, include_rank=False)
        check["ok"] = check["ok"] and check["history"]["ok"]
        checks.append(check)
    row = dict(reaction_id=record["reaction_id"], checks=checks, issues=issues,
               reference_steps=len(ref["calls"]), expected_steps=record["n_edits"],
               replay_failure=ref["failure_reason"], oov=record["oov"],
               reference_set_match=ref["final_matches_reference"],
               beam_calls=len(raw_view.calls), expanded=observed["stats"],
               top_original=_top(original["paths"]), top_observed=_top(observed["paths"]),
               original_sets=[p["final_smi"] for p in original["paths"]],
               observed_sets=[p["final_smi"] for p in observed["paths"]],
               truncated=observed["truncated"], reference_seconds=ref_done-start,
               native_search_seconds=raw_done-ref_done, observed_search_seconds=observed_done-raw_done)
    if "actions" in issues:
        row["action_differences"] = dict(original=raw_actions, observed=observed["events"])
    if "paths" in issues:
        row["path_differences"] = dict(original=original["paths"], observed=observed["paths"])
    if "rounds" in issues:
        row["round_differences"] = dict(original=raw_rounds, observed=observed_rounds)
    return row
