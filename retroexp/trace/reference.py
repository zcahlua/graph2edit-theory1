"""Teacher-forced trace. Its labels are unavailable to free search."""
import base64
import hashlib
import json
import zlib

from retroexp.adapters.g2e import Layout, tuples, history_indices, encode, score
from retroexp.runtime import Refusal, need, require_gpu


def gold_index(edit, site, atom_ids, bond_maps, bonds, atoms):
    """Match original label order; an OOV site may exist without a gold logit."""
    layout = Layout(len(bond_maps), len(atom_ids), len(bonds), len(atoms))
    edit = tuples(edit)
    if edit == "Terminate":
        if site is not None:
            raise ValueError("STOP cannot have a site")
        return ("stop", None, None, layout.size - 1)
    if edit[0] in ("Change Atom", "Attaching LG"):
        head, target, vocab = "atom", atom_ids.index(site), atoms
    elif edit[0] in ("Delete Bond", "Change Bond"):
        head = "bond"
        target = [sorted(x) for x in bond_maps].index(sorted(site))
        vocab = bonds
    else:
        raise ValueError("unsupported reference edit")
    if edit not in vocab:
        return (head, target, None, None)
    label = vocab.index(edit)
    return (head, target, label, layout.pack(head, target, label))


def canonical_set(smi):
    require_gpu()
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smi)
    need(mol is not None, "invalid reference molecule")
    for atom in mol.GetAtoms():
        atom.ClearProp("molAtomMapNumber")
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    need(mol is not None, "reference canonicalization failed")
    return set(Chem.MolToSmiles(mol, isomericSmiles=True).split("."))


def _pack_logits(x):
    # This is a serialization copy after CUDA inference, not a second scoring path.
    raw = x.detach().cpu().numpy().astype("<f4", copy=False).tobytes()
    return base64.b64encode(zlib.compress(raw, 1)).decode("ascii")


def _mapped_atoms(mol):
    return [a.GetAtomMapNum() for a in mol.GetAtoms()]


def replay_error(error):
    from .decode import _transition_error
    return not isinstance(error, Refusal) and _transition_error(error)


def replay_gold(model, record, *, capture=False):
    """Trace the longest replayable prefix. Missing logits never become valid labels."""
    require_gpu()
    from rdkit import Chem
    from prepare_data import apply_edit_to_mol
    from utils.collate_fn import prepare_edit_labels
    from utils.reaction_actions import Termination
    from .decode import history_key
    product, edits, sites = record["product"], record["edits"], record["edits_atom"]
    need(len(edits) == len(sites) + 1 and edits[-1] == "Terminate" and
         "Terminate" not in edits[:-1], "unexpected reference action sequence")
    out = dict(steps=[], replayable=False, failure_reason=None, oov=bool(record["oov"]),
               final_matches_reference=None, reference_length=len(edits), over_budget=len(edits) > 9)
    if capture:
        out.update(inputs=[], calls=[])
    mol = Chem.MolFromSmiles(product)
    need(mol is not None, "cannot parse preprocessed product")
    Chem.Kekulize(mol)
    old = []
    h = scope = None

    def observe(_index, logits, hidden):
        if capture:
            out["calls"].append((logits, hidden))

    for idx, raw in enumerate(edits):
        edit = tuples(raw)
        site = sites[idx] if idx < len(sites) else None
        row = {"reaction_id": record["reaction_id"], "step": idx + 1, "gold_edit": raw,
               "edit_atom": site, "prefix_hash": history_key(product, edits[:idx], sites[:idx]),
               "reason": None, "scored": False}
        out["steps"].append(row)
        phase = "mapping"
        try:
            atoms = _mapped_atoms(mol)
            mapping = history_indices(old, atoms)
            pairs = [[atoms[i] for i in sorted([b.GetBeginAtomIdx(), b.GetEndAtomIdx()])]
                     for b in mol.GetBonds()]
            state = [Chem.MolToSmiles(mol), atoms, pairs, row["prefix_hash"]]
            key = hashlib.sha256(json.dumps(state, separators=(",", ":")).encode()).hexdigest()
            row.update(atom_maps=atoms, bond_maps=pairs, history_indices=mapping, state_key=key)
            phase = "gold_site"
            head, target, label, flat = gold_index(edit, site, atoms, pairs,
                                                  model.bond_vocab.elem_list, model.atom_vocab.elem_list)
            row.update(gold_head=head, gold_site=target, gold_label=label, gold_flat_idx=flat,
                       representable=flat is not None)
            if not pairs:
                # Pinned compute_edit_scores indexes two absent endpoint columns here.
                row["reason"] = out["failure_reason"] = "no_bonds_native_score_unsupported"
                break
            phase = "features"
            graphs, tensors, scopes = encode([Chem.Mol(mol)])
            if flat is not None:
                phase = "label_check"
                native = prepare_edit_labels(graphs, [edit], [site], model.bond_vocab, model.atom_vocab)[0]
                need(int(native.argmax().item()) == flat and native.sum().item() == 1,
                     "gold index does not agree with upstream labels")
        except Exception as error:
            if phase == "label_check" or not replay_error(error):
                raise
            row["reason"] = out["failure_reason"] = phase + ":" + type(error).__name__
            break
        if capture:
            out["inputs"].append((tensors, scopes))
        logits, h, scope = score(model, tensors, scopes, h, scope, observe)
        x = logits[0]
        row.update(scored=True, joint_argmax=int(x.argmax().item()), width=x.numel(),
                   logits_f32le_zlib_b64=_pack_logits(x))
        if flat is None:
            row["reason"] = "oov"
        try:
            if edit == "Terminate":
                final = Termination(action_vocab="Terminate").apply(Chem.Mol(mol))
                if final is None:
                    raise ValueError("no final molecule")
                for a in final.GetAtoms():
                    a.ClearProp("molAtomMapNumber")
                rebuilt = Chem.MolFromSmiles(Chem.MolToSmiles(final))
                if rebuilt is None:
                    raise ValueError("invalid replay terminal molecule")
                predicted = set(Chem.MolToSmiles(rebuilt).split("."))
                out["final_matches_reference"] = predicted == canonical_set(record["reactants"])
                out["replayable"] = True
                break
            old = atoms
            mol = apply_edit_to_mol(Chem.Mol(mol), edit, site)
            if mol is None or (edit[0] == "Attaching LG" and mol.GetNumAtoms() <= len(old)):
                raise ValueError("no molecule or no growth on attachment")
        except Exception as error:
            if not replay_error(error):
                raise
            row["reason"] = out["failure_reason"] = "transition:" + type(error).__name__
            break
    return out
