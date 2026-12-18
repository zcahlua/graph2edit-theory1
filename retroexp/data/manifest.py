"""Graph2Edits b12e973, USPTO-50K. The entry point verifies pinned CSVs first.

The alignment key is the 1-based record number in the published files. Row
digests cover JSON [id, class, reaction text] after CSV decoding, in that order.
Only the server preparation entry imports chemistry or the upstream extractor.
"""
import csv
import hashlib
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path


DATASET = "uspto_50k@b12e97391c378e46e79e617d80017e95b21bba65"
SOURCE_ROWS = {"train": 40008, "valid": 5001}
TEXT = "reactants>reagents>production"
STOP = "Terminate"
BONDS = ("Delete Bond", "Change Bond")
ATOMS = ("Change Atom", "Attaching LG")
FILES = ("data_flow.csv", "eligibility.jsonl", "valid.jsonl", "vocab.json")
STAGES = {
    "product_invalid": "product", "product_atoms": "product", "product_bonds": "product",
    "reactants_invalid": "reactants", "reactants_atoms": "reactants",
    "extract_failed": "extract", "add_bond": "edit_filter",
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def reaction_id(split, source_row):
    if split not in SOURCE_ROWS or type(source_row) is not int or source_row < 1:
        raise ValueError("invalid P1 source identity")
    return f"{DATASET}:{split}:{source_row}"


def _source(stream):
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    if len(header) != 3 or set(header) != {"id", "class", TEXT}:
        raise ValueError("unexpected USPTO-50K header")
    order = [header.index(name) for name in ("id", "class", TEXT)]
    for fields in reader:
        if len(fields) != 3:
            raise ValueError("malformed source record")
        source_id, cls, smi = (fields[i] for i in order)
        if not source_id.strip() or not cls.isdecimal() or int(cls) < 1 or smi.count(">>") != 1:
            raise ValueError("malformed source identity, class or reaction delimiter")
        yield source_id, cls, smi


def _paired(split, raw, canonicalized):
    if split not in SOURCE_ROWS:
        raise ValueError("P1 alignment only accepts train and valid")
    pairs = zip_longest(_source(raw), _source(canonicalized))
    for index, (a, b) in enumerate(pairs, 1):
        if a is None or b is None or a[:2] != b[:2]:
            raise ValueError(f"{split} source alignment failed at record {index}")
        row = dict(split=split, source_row=index, reaction_id=reaction_id(split, index),
                   source_id=a[0], raw_row_sha256=_digest(_json(a)),
                   canonicalized_row_sha256=_digest(_json(b)), product_key=None,
                   cluster_id=None, reaction_key=None, mapping_issues=None,
                   extraction_error=None, replayable=None, scaffold_id=None, train_similarity=None)
        yield row, int(b[1]) - 1, b[2]


def _product_reason(product):
    if product is None:
        return "product_invalid"
    if product.GetNumAtoms() <= 1:
        return "product_atoms"
    if product.GetNumBonds() <= 1:
        return "product_bonds"
    return None


def _precheck(product, reactants):
    # preprocess.py:37,46 checks the *product* bond count in both conditions.
    reason = _product_reason(product)
    if reason:
        return reason
    if reactants is None:
        return "reactants_invalid"
    if reactants.GetNumAtoms() <= 1:
        return "reactants_atoms"
    return None


def _mapping_issues(product, reactants):
    product_ids = [atom.GetAtomMapNum() for atom in product.GetAtoms()]
    reactant_ids = [atom.GetAtomMapNum() for atom in reactants.GetAtoms()]
    problems = []
    if sorted(product_ids) != list(range(1, len(product_ids) + 1)):
        problems.append("product_map_not_1_to_n")
    if 0 in reactant_ids or len(reactant_ids) != len(set(reactant_ids)):
        problems.append("reactant_map_missing_or_repeated")
    if set(product_ids) - set(reactant_ids):
        problems.append("product_map_absent_in_reactants")
    return problems


def _unmapped(mol, chem):
    copy = chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    return chem.MolToSmiles(copy, canonical=True, isomericSmiles=True)


def _extract(row, cls, smi, chem, generate):
    left, right = smi.split(">>")
    product = chem.MolFromSmiles(right)
    reactants = None if _product_reason(product) else chem.MolFromSmiles(left)
    reason = _precheck(product, reactants)
    if reason:
        return None, reason
    # Audit only. Neither the map flags nor overlap keys affect filtering.
    row["mapping_issues"] = _mapping_issues(product, reactants)
    row["product_key"] = _unmapped(product, chem)
    row["cluster_id"] = _digest(row["product_key"])
    components = sorted(set(_unmapped(reactants, chem).split(".")))
    row["reaction_key"] = _digest(_json([row["product_key"], components]))
    return _generate(row, cls, smi, generate)


def _generate(row, cls, smi, generate):
    from retroexp.runtime import Refusal
    try:
        data = generate(smi, kekulize=True, rxn_class=cls, rxn_id=row["source_id"])
    except (RecursionError, Refusal):
        raise
    except (ValueError, LookupError, RuntimeError, AttributeError, TypeError, AssertionError,
            OverflowError) as error:
        # Preserve the upstream row exclusion for extraction errors. Resource,
        # I/O, timeout and process failures must still abort the whole attempt.
        row["extraction_error"] = type(error).__name__
        return None, "extract_failed"
    if data is None or data.rxn_id != row["source_id"] or data.rxn_class != cls:
        raise ValueError(f"invalid extractor output for {row['reaction_id']}")
    return data, None


def _validate_edits(edits, sites):
    if not edits or edits[-1] != STOP or len(sites) != len(edits) - 1:
        raise ValueError("expected one final Terminate without a site")
    for edit, site in zip(edits[:-1], sites):
        if not isinstance(edit, (list, tuple)) or len(edit) != 2:
            raise ValueError("malformed reference edit")
        family, value = edit
        if family not in BONDS + ATOMS:
            raise ValueError("unexpected reference edit family")
        if family == "Attaching LG":
            if not isinstance(value, str) or not value:
                raise ValueError("missing leaving group")
        elif not isinstance(value, (list, tuple)) or len(value) != 2 or not all(
                v is None if family == "Delete Bond" else type(v) is int for v in value):
            raise ValueError("malformed edit attributes")
        if family in BONDS:
            if not isinstance(site, list) or len(site) != 2 or any(type(i) is not int for i in site):
                raise ValueError("missing bond endpoints")
        elif type(site) is not int:
            raise ValueError("missing atom site")


def _finish(row, data, reason, train_labels):
    """Annotate every source row. Return a reference only for eligible valid."""
    if data is not None and any(e[0] == "Add Bond" for e in data.edits):
        reason = "add_bond"
    row.update(include_official=reason is None, reason=reason, exclusion_stage=STAGES.get(reason),
               n_edits=None, overlong=None, oov=None, reference_sha256=None)
    if reason is not None:
        return None
    edits, sites = data.edits, data.edits_atom
    _validate_edits(edits, sites)
    if row["split"] == "train":
        for edit in edits[:-1]:
            train_labels.setdefault(_json(edit), edit)
    elif row["split"] != "valid":
        raise ValueError("unsupported P1 split")
    # prepare_data.py:109 is a training-batch cut, never a validation cut.
    row.update(n_edits=len(edits), overlong=len(edits) > 9,
               oov=any(_json(e) not in train_labels for e in edits[:-1]))
    if row["split"] == "train":
        return None
    reactants, product = data.rxn_smi.split(">>")
    ref = {k: row[k] for k in ("split", "reaction_id", "source_row", "cluster_id",
                               "oov", "overlong", "n_edits")}
    ref.update(reactants=reactants, product=product, edits=edits, edits_atom=sites)
    row["reference_sha256"] = _digest(_json(ref))
    return ref


def _vocabulary(labels):
    # First occurrence within each family. LGs follow all atom changes.
    edits = labels.values()
    return {"atom": [edit for family in ATOMS for edit in edits if edit[0] == family],
            "bond": [edit for edit in edits if edit[0] in BONDS]}


def _flow(rows):
    source_rows = len(rows)
    official = [r for r in rows if r["include_official"]]
    counts = Counter(r["reason"] for r in rows)
    if not official or source_rows != len(official) + sum(counts[k] for k in STAGES):
        raise ValueError("empty or inconsistent denominator")
    flow = dict(split=rows[0]["split"], source_rows=source_rows, official_eligible=len(official),
                retained_fraction=len(official) / source_rows,
                oov=sum(r["oov"] for r in official), overlong=sum(r["overlong"] for r in official),
                oov_and_overlong=sum(r["oov"] and r["overlong"] for r in official),
                eligible_map_warnings=sum(bool(r["mapping_issues"]) for r in official))
    for reason in STAGES:
        flow[reason] = counts[reason]
        flow[reason + "_fraction_of_source"] = counts[reason] / source_rows
    return flow


def audit_leakage(rows):
    """Report overlap flags, without excluding duplicate patents or products."""
    result = {}
    for key in ("source_id", "cluster_id", "reaction_key"):
        subset = rows if key == "source_id" else [r for r in rows if r["include_official"]]
        train, valid = (Counter(r[key] for r in subset if r["split"] == split)
                        for split in ("train", "valid"))
        shared = train.keys() & valid.keys()
        result[key] = dict(scope="source_rows" if key == "source_id" else "official_eligible",
                           distinct_train=len(train), distinct_valid=len(valid),
                           repeated_train_rows=sum(n for n in train.values() if n > 1),
                           repeated_valid_rows=sum(n for n in valid.values() if n > 1),
                           shared_values=len(shared), shared_valid_rows=sum(valid[k] for k in shared))
    return result


def compare_ids(expected, observed):
    left, right = Counter(expected), Counter(observed)
    if any(n != 1 for n in left.values()) or any(n != 1 for n in right.values()):
        raise ValueError("duplicate reaction IDs")
    if left != right:
        raise ValueError(f"reaction IDs differ, missing {len(left-right)}, extra {len(right-left)}")


def stable_panel(records):
    """Select the first 32 eligible valid records by SHA-256 of the UTF-8 ID."""
    records = list(records)
    ids = [r["reaction_id"] for r in records]
    if len(ids) < 32 or len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError("need at least 32 distinct validation reaction IDs")
    if any(r.get("split", "valid") != "valid" or r.get("include_official", True) is not True
           for r in records):
        raise ValueError("expected only eligible valid rows")
    return sorted(records, key=lambda r: (_digest(r["reaction_id"]), r["reaction_id"]))[:32]


def _check_valid(rows, refs, vocab, source_counts):
    labels = {_json(e): e for head in ("atom", "bond") for e in vocab[head]}
    if not vocab["atom"] or not vocab["bond"] or _vocabulary(labels) != vocab:
        raise ValueError("empty, duplicate or misclassified vocabulary entries")
    counts, eligible = Counter(), {}
    for row in rows:
        split = row["split"]
        counts[split] += 1
        if (type(row["source_row"]) is not int or row["source_row"] != counts[split]
                or row["reaction_id"] != reaction_id(split, counts[split])):
            raise ValueError("source row or stable ID mismatch")
        if (row["include_official"] is not (row["reason"] is None)
                or row["exclusion_stage"] != STAGES.get(row["reason"])):
            raise ValueError("inconsistent exclusion")
        if row["include_official"]:
            if not row["product_key"] or _digest(row["product_key"]) != row["cluster_id"]:
                raise ValueError("product cluster mismatch")
            if split == "valid":
                eligible[row["reaction_id"]] = row
    if counts != source_counts or not eligible:
        raise ValueError("incomplete eligibility manifest")
    compare_ids(eligible.keys(), (r["reaction_id"] for r in refs))
    for ref in refs:
        row = eligible[ref["reaction_id"]]
        if row["reference_sha256"] != _digest(_json(ref)) or any(
                row[k] != ref[k] for k in ("split", "source_row", "cluster_id", "n_edits",
                                           "oov", "overlong")):
            raise ValueError("reference and eligibility disagree")
        edits = ref["edits"]
        _validate_edits(edits, ref["edits_atom"])
        if (not all(isinstance(ref[k], str) and ref[k] for k in ("product", "reactants"))
                or ref["n_edits"] != len(edits) or ref["overlong"] is not (len(edits) > 9)
                or ref["oov"] is not any(_json(e) not in labels for e in edits[:-1])):
            raise ValueError("invalid reference data or vocabulary coverage")


def _run_dir(ctx, out_dir):
    from retroexp.runtime import validate_dir
    validate_dir(str(out_dir))
    if ctx.runs not in out_dir.parents or out_dir.resolve() != out_dir or not out_dir.is_dir():
        raise ValueError("expected a physical server run directory")


def _file(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError("missing or indirect P1 input")
    return path


def _hashes(out_dir):
    from retroexp.runtime import require_server
    _run_dir(require_server(), out_dir)
    result = {}
    for name in FILES:
        digest = hashlib.sha256()
        with _file(out_dir / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        result[name] = digest.hexdigest()
    return result


def build_manifest(out_dir: Path) -> dict:
    """Prepare the two pinned splits once, with no model or checkpoint access."""
    from retroexp.runtime import require_server, input_filename
    ctx = require_server("prepare")
    _run_dir(ctx, out_dir)
    from rdkit import Chem, rdBase
    from utils.generate_edits import generate_reaction_edits

    rows, refs, labels, flows = [], [], {}, {}
    for split, expected in SOURCE_ROWS.items():
        start = len(rows)
        raw, canonical = (_file(ctx.inputs / input_filename(split, form))
                          for form in ("raw", "canonicalized"))
        with raw.open(encoding="utf-8-sig", newline="") as a, canonical.open(
                encoding="utf-8-sig", newline="") as b:
            for row, cls, smi in _paired(split, a, b):
                data, reason = _extract(row, cls, smi, Chem, generate_reaction_edits)
                ref = _finish(row, data, reason, labels)
                rows.append(row)
                if ref is not None:
                    refs.append(ref)
        if len(rows) - start != expected:
            raise ValueError(f"unexpected {split} source row count")
        flows[split] = _flow(rows[start:])
    vocab = _vocabulary(labels)
    _check_valid(rows, refs, vocab, SOURCE_ROWS)
    require_server("prepare")
    with (out_dir / "data_flow.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flows["train"]))
        writer.writeheader()
        writer.writerows(flows.values())
    for name, values in (("eligibility.jsonl", rows), ("valid.jsonl", refs), ("vocab.json", [vocab])):
        with (out_dir / name).open("x", encoding="utf-8") as stream:
            for value in values:
                stream.write(_json(value) + "\n")
    summary = dict(schema_version=1, dataset=DATASET, rdkit=rdBase.rdkitVersion,
                   alignment="Pinned CSV order, one-based data rows, id and class checked. "
                             "Repeated id/class pairs do not establish molecular correspondence.",
                   reaction_class_known=False, kekulize=True, vocab_split="train",
                   vocab_size={k: len(v) for k, v in vocab.items()},
                   max_steps_including_terminate=9, data_flow=flows,
                   leakage=audit_leakage(rows), sha256=_hashes(out_dir))
    with (out_dir / "data_manifest.json").open("x", encoding="utf-8") as stream:
        stream.write(_json(summary) + "\n")
    return summary


def load_valid(out_dir: Path, *, with_vocab=False):
    """Return checked records, optionally paired with the verified JSON vocabulary."""
    from retroexp.runtime import require_gpu
    ctx = require_gpu()
    _run_dir(ctx, out_dir)
    summary = json.loads(_file(out_dir / "data_manifest.json").read_text(encoding="utf-8"))
    if (summary["schema_version"] != 1 or summary["dataset"] != DATASET
            or summary["reaction_class_known"] is not False or summary["vocab_split"] != "train"
            or summary["kekulize"] is not True or summary["max_steps_including_terminate"] != 9
            or summary["sha256"] != _hashes(out_dir)):
        raise ValueError("incompatible or damaged P1 preparation")
    vocab_bytes = _file(out_dir / "vocab.json").read_bytes()
    if hashlib.sha256(vocab_bytes).hexdigest() != summary["sha256"]["vocab.json"]:
        raise ValueError("vocabulary changed during verification")
    vocab = json.loads(vocab_bytes)
    with _file(out_dir / "eligibility.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    with _file(out_dir / "valid.jsonl").open(encoding="utf-8") as stream:
        refs = [json.loads(line) for line in stream]
    _check_valid(rows, refs, vocab, SOURCE_ROWS)
    if (summary["vocab_size"] != {k: len(v) for k, v in vocab.items()}
            or summary["data_flow"] != {k: _flow([r for r in rows if r["split"] == k])
                                        for k in SOURCE_ROWS}):
        raise ValueError("data flow or vocabulary summary mismatch")
    require_gpu()
    return (refs, vocab) if with_vocab else refs
