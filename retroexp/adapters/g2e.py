"""Only call the pinned Graph2Edits implementation from a verified P1 GPU session."""
from dataclasses import dataclass

from retroexp.runtime import need, require_gpu, require_server


def tuples(value):
    if isinstance(value, (list, tuple)):
        return tuple(tuples(x) for x in value)
    return value


@dataclass(frozen=True)
class Layout:
    bonds: int
    atoms: int
    lb: int
    la: int

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in (self.bonds, self.atoms, self.lb, self.la)):
            raise ValueError("invalid head dimensions")
        if min(self.lb, self.la, self.atoms) == 0:
            raise ValueError("empty vocabulary or atom list")

    @property
    def size(self):
        return self.bonds * self.lb + self.atoms * self.la + 1

    def pack(self, head, site, label):
        if head == "stop" and site is None and label is None:
            return self.size - 1
        if type(site) is not int or type(label) is not int:
            raise ValueError("invalid site or label")
        if head == "bond" and 0 <= site < self.bonds and 0 <= label < self.lb:
            return site * self.lb + label
        if head == "atom" and 0 <= site < self.atoms and 0 <= label < self.la:
            return self.bonds * self.lb + site * self.la + label
        raise ValueError("site or label outside head")

    def unpack(self, index):
        if type(index) is not int or not 0 <= index < self.size:
            raise ValueError("flat index outside graph")
        if index == self.size - 1:
            return ("stop", None, None)
        if index < self.bonds * self.lb:
            return ("bond", *divmod(index, self.lb))
        return ("atom", *divmod(index - self.bonds * self.lb, self.la))


def history_indices(old, current):
    """The original model copies a positional prefix. Do not silently reorder it."""
    if (any(type(i) is not int or i < 1 for i in current) or
            len(set(current)) != len(current) or list(current[:len(old)]) != list(old)):
        raise ValueError("atom map order is not a unique, positive, preserved prefix")
    return list(range(len(old))) + [None] * (len(current) - len(old))


def _instantiate(config, atom, bond, state):
    ctx = require_gpu()
    import torch
    from models import Graph2Edits
    need(not config["atom_message"] and not config["use_attn"] and
         config["n_atom_feat"] == 85 and config["n_bond_feat"] == 97 and
         config["depth"] == 10 and not config.get("use_rxn_class", False),
         "expected the class-unknown directed checkpoint")
    with torch.device(ctx.device):
        model = Graph2Edits(config, atom, bond, device=ctx.device)
    if state is not None:
        model.load_state_dict(state, strict=True)
    model.eval()
    need(all(str(t.device) == ctx.device and t.dtype == torch.float32
             for t in model.parameters()), "all model parameters must be CUDA FP32")
    return model


def load_fixture(train_vocab):
    require_gpu()
    require_server("parity", "valid")
    from .weights import load_weights
    state, config, atom, bond = load_weights(train_vocab)
    return _instantiate(config, atom, bond, state)


def synthetic_fixture():
    """For the server-only engineering smoke command. Never used for performance."""
    require_gpu()
    require_server("smoke")
    import torch
    from utils.rxn_graphs import Vocab
    torch.manual_seed(0)
    config = dict(mpn_size=256, mlp_size=512, n_atom_feat=85, n_bond_feat=97, depth=10,
                  dropout_mpn=0.15, dropout_mlp=0.2, use_attn=False, atom_message=False, n_heads=8)
    return _instantiate(config, Vocab([("Change Atom", (3, 0)), ("Attaching LG", "*Cl")]),
                        Vocab([("Delete Bond", (None, None)), ("Change Bond", (1, 0))]), None)


def encode(mols):
    """Return native CPU staging tensors. The released model transfers them to CUDA."""
    require_gpu()
    from utils.collate_fn import get_batch_graphs
    from utils.rxn_graphs import MolGraph
    graphs = [MolGraph(mol=m, rxn_class=None, use_rxn_class=False) for m in mols]
    tensors, scopes = get_batch_graphs(graphs, use_rxn_class=False)
    need(tensors[0].size(1) == 85 and tensors[1].size(1) == 97, "unexpected features")
    a, b = 1, 1
    endpoints = []
    for graph, atom_scope, bond_scope in zip(graphs, *scopes):
        need(atom_scope == (a, graph.num_atoms) and bond_scope == (b, graph.num_bonds),
             "invalid per-graph scopes")
        for i, edge in enumerate(graph.mol.GetBonds()):
            need(edge.GetIdx() == i, "nonconsecutive RDKit bond order")
            endpoints.append(sorted([a + edge.GetBeginAtomIdx(), a + edge.GetEndAtomIdx()]))
        a += graph.num_atoms
        b += graph.num_bonds
    need(tensors[-1][1:].tolist() == endpoints, "ordered endpoint mismatch")
    need(all(not t[0].any().item() for t in tensors), "nonzero padding")
    return graphs, tensors, scopes


def check_result(model, result, scopes):
    ctx = require_gpu()
    import torch
    scores, hidden, atom_scope = result
    need(atom_scope == scopes[0] and len(scores) == len(scopes[0]) == len(scopes[1]),
         "inconsistent model scopes")
    need(str(hidden.device) == ctx.device and hidden.dtype == torch.float32, "bad history device")
    for x, (_, n), (_, e) in zip(scores, *scopes):
        need(str(x.device) == ctx.device and x.dtype == torch.float32, "logits are not CUDA FP32")
        need(tuple(x.shape) == (Layout(e, n, model.bond_outdim, model.atom_outdim).size,),
             "head span mismatch")
        need(torch.isfinite(x).all().item(), "nonfinite joint logits")
    return result


def score(model, tensors, scopes, previous=None, previous_scope=None, observer=None):
    """Capture head spans and incoming history without modifying the native return."""
    require_gpu()
    import torch
    if observer is None:
        return check_result(model, model.compute_edit_scores(
            tensors, scopes, previous, previous_scope), scopes)
    views = {}
    hooks = []

    def capture(name):
        def hook(_module, args, output):
            views[name] = (args[0].detach(), output.detach())
        return hook

    try:
        for name in ("W_vv", "bond_linear", "atom_linear", "graph_linear"):
            hooks.append(getattr(model, name).register_forward_hook(capture(name)))
        result = check_result(model, model.compute_edit_scores(
            tensors, scopes, previous, previous_scope), scopes)
    finally:
        for h in hooks:
            h.remove()
    scores, hidden, _ = result
    history = views["W_vv"][0]
    expected = torch.zeros_like(history)
    if previous is not None:
        need(len(scopes[0]) == len(previous_scope), "history batch mismatch")
        for (a, n), (old, length) in zip(scopes[0], previous_scope):
            need(length <= n, "history shrank")
            expected[a:a+length] = previous[old:old+length]
    need(torch.equal(expected, history), "incorrect history or nonzero new-atom rows")
    for i, ((a, n), (b, e)) in enumerate(zip(*scopes)):
        parts = (views["bond_linear"][1][b:b+e].reshape(-1),
                 views["atom_linear"][1][a:a+n].reshape(-1), views["graph_linear"][1][i])
        need(torch.equal(torch.cat(parts), scores[i]), "unexpected pre-softmax concatenation")
        observer(i, scores[i].detach().clone(), hidden[a:a+n].detach().clone())
    return result


class NativeNoBonds(RuntimeError):
    """Pinned scorer cannot index an empty (1, 0) endpoint matrix."""

    def __init__(self, call_index):
        self.call_index = call_index
        super().__init__("native beam encountered an entirely edgeless state")


class ScoreView:
    """Use in the native BeamSearch. A raw tap and an instrumented path are distinct."""
    def __init__(self, model, *, raw=False, retain=False):
        require_gpu()
        self.model = model
        self.raw = raw
        self.retain = retain
        self.calls = []
        self.expansions = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _observe(self, index, logits, hidden):
        need(index == 0, "beam expects a single graph")
        if self.retain:
            self.calls.append((logits, hidden))

    def compute_edit_scores(self, tensors, scopes, prev=None, prev_scope=None):
        require_gpu()
        self.expansions += 1
        try:
            if self.raw:
                result = self.model.compute_edit_scores(tensors, scopes, prev, prev_scope)
                if self.retain:
                    a, n = scopes[0][0]
                    self.calls.append((result[0][0].detach().clone(), result[1][a:a+n].detach().clone()))
                return result
            return score(self.model, tensors, scopes, prev, prev_scope, self._observe)
        except IndexError as exc:
            if tuple(tensors[-1].shape) == (1, 0) and all(n == 0 for _, n in scopes[1]):
                raise NativeNoBonds(self.expansions) from exc
            raise
