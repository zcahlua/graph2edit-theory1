"""Server-only loading of the single reviewed Graph2Edits Bpub checkpoint."""
import hashlib
import io
import os
import re
import stat
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

from retroexp.runtime import ROOT, Refusal, need, require_gpu


# records/P0/evidence/upstream_manifest.csv and static_audit.json
_SIZE = 4_994_217
_SHA256 = "e82cdff19ac1285755d4667ba6bc78e802053add8de6661eee0ba5323e44bcbe"
_VOCAB_SOURCE = ROOT / "records/P0/snapshot/Graph2Edits-b12e973/utils/rxn_graphs.py"
_VOCAB_SHA256 = "39694cfb93c718045d3817b7207c96bd34149129208d51c23dcd8667d1704ba9"
_CONFIG = dict(n_atom_feat=85, n_bond_feat=97, mpn_size=256, mlp_size=512, depth=10,
               dropout_mlp=0.2, dropout_mpn=0.15, atom_message=False, use_attn=False, n_heads=8)


def _check_permission(action, config):
    need(action in ("parity", "valid") and config.get("trust_pinned_checkpoint") is True,
         "explicit Bpub approval for this GPU action required")


def _check_version(version):
    release = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+[\w.-]+)?", version)
    need(release and tuple(map(int, release.groups())) >= (2, 6, 0),
         "P1 requires a stable CUDA PyTorch >= 2.6.0 with restricted legacy loading")


@contextmanager
def _vocab_only(registry, vocab):
    """P1 loads once, synchronously in an isolated job. PyTorch's registry is process-wide."""
    methods = ("get_safe_globals", "clear_safe_globals", "add_safe_globals", "safe_globals")
    need(all(callable(getattr(registry, key, None)) for key in methods),
         "cannot isolate custom checkpoint globals")
    original = list(registry.get_safe_globals())
    try:
        registry.clear_safe_globals()
        with registry.safe_globals([vocab]):
            need(list(registry.get_safe_globals()) == [vocab], "unexpected checkpoint allowlist")
            yield
    finally:
        registry.clear_safe_globals()
        registry.add_safe_globals(original)


def _label(head, label, container):
    """Normalize only the JSON list versus native tuple distinction."""
    need(type(label) is container and len(label) == 2, f"malformed {head} label")
    family, args = label
    if head == "atom" and family == "Attaching LG":
        need(type(args) is str and args, "invalid leaving group")
        return family, args
    need(type(args) is container and len(args) == 2, f"invalid {head} action arguments")
    if head == "bond" and family == "Delete Bond":
        need(args[0] is None and args[1] is None, "invalid bond deletion")
    else:
        need((head, family) in (("atom", "Change Atom"), ("bond", "Change Bond"))
             and all(type(x) is int for x in args), f"unexpected {head} action")
    return family, tuple(args)


def _check_vocab(head, labels, saved):
    need(type(labels) is list and labels, f"missing {head} training labels")
    expected = [_label(head, label, list) for label in labels]
    n = len(expected)
    need(len(set(expected)) == n, f"duplicate {head} training labels")
    need(set(vars(saved)) == {"elem_list", "elem_to_idx", "idx_to_elem"}
         and type(saved.elem_list) is list and type(saved.elem_to_idx) is dict
         and type(saved.idx_to_elem) is dict
         and len(saved.elem_list) == len(saved.elem_to_idx) == len(saved.idx_to_elem) == n,
         f"invalid {head} checkpoint vocabulary structure or length")
    for i, label in enumerate(saved.elem_list):
        need(_label(head, label, tuple) == expected[i], f"{head} training label mismatch at {i}")
    for label, i in saved.elem_to_idx.items():
        need(type(i) is int and 0 <= i < n and _label(head, label, tuple) == expected[i],
             f"invalid {head} label-to-index mapping")
    for i, label in saved.idx_to_elem.items():
        need(type(i) is int and 0 <= i < n and _label(head, label, tuple) == expected[i],
             f"invalid {head} index-to-label mapping")


def _check_config(config):
    need(type(config) is dict and config == _CONFIG
         and all(type(config[k]) is type(v) for k, v in _CONFIG.items()),
         "expected the pinned class-unknown Graph2Edits configuration")


def _check_shapes(shapes, atom_count, bond_count):
    # The caller also performs strict state_dict loading against the pinned model.
    need((atom_count, bond_count) == (152, 6), "unexpected Bpub vocabulary sizes")
    need(shapes.get("encoder.w_i.weight") == (256, 97), "incorrect directed encoder input")
    for head, width in (("atom", atom_count), ("bond", bond_count), ("graph", 1)):
        prefix = head + "_linear.3."
        need(shapes.get(prefix + "weight") == (width, 512) and shapes.get(prefix + "bias") == (width,),
             f"incorrect {head} output dimensions")


def _check_device(device):
    need(device == "cuda:0", "checkpoint storage or tensor outside the allocated CUDA device")


def _check_precision(dtype, finite):
    need(dtype == "torch.float32" and finite is True, "expected finite FP32 weights")


def _restore(storage, location):
    _check_device(location)
    result = storage.cuda(0)
    _check_device(str(result.device))
    return result


def legacy_probe():
    """Test restricted non-ZIP support with a newly generated one-value tensor only."""
    ctx = require_gpu()
    need(ctx.action == "check", "legacy probe is a check action only")
    import torch
    _check_version(str(torch.__version__))
    probe = torch.ones(1, device=ctx.device, dtype=torch.float32)
    buf = io.BytesIO()
    try:
        torch.save({"probe": probe}, buf, _use_new_zipfile_serialization=False)
        buf.seek(0)
        value = torch.load(buf, weights_only=True, map_location=_restore)["probe"]
    except Exception as error:
        raise Refusal("legacy weights-only check failed; do not disable restricted loading") from error
    need(str(value.device) == ctx.device and torch.equal(value, probe), "legacy CUDA restore failed")
    return True


def load_weights(train_vocab: dict):
    """Return (state, config, atom_vocab, bond_vocab) after independent train-order checks."""
    ctx = require_gpu()
    _check_permission(ctx.action, ctx.config)
    _check_device(ctx.device)
    need(type(train_vocab) is dict and set(train_vocab) == {"atom", "bond"},
         "expected ordered train-only atom and bond vocabularies")
    path = ctx.inputs / "epoch_123.pt"
    try:
        need(ctx.inputs.resolve(strict=True) == ctx.inputs, "checkpoint directory must be physical")
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            need(stat.S_ISREG(info.st_mode) and info.st_size == _SIZE, "unexpected checkpoint file")
            data = stream.read(_SIZE + 1)
    except OSError as error:
        raise Refusal("physical Bpub checkpoint unavailable") from error
    need(len(data) == _SIZE and hashlib.sha256(data).hexdigest() == _SHA256,
         "Bpub checkpoint SHA-256 mismatch")

    import torch
    _check_version(str(torch.__version__))
    need(torch.version.cuda and torch.cuda.is_available() and torch.cuda.device_count() == 1
         and torch.cuda.current_device() == 0, "expected the allocated CUDA GPU")
    need(_VOCAB_SOURCE.resolve() == _VOCAB_SOURCE
         and hashlib.sha256(_VOCAB_SOURCE.read_bytes()).hexdigest() == _VOCAB_SHA256,
         "unverified Vocab source")
    from utils import rxn_graphs
    vocab = rxn_graphs.Vocab
    need(Path(rxn_graphs.__file__) == _VOCAB_SOURCE and vocab.__module__ == "utils.rxn_graphs"
         and vocab.__qualname__ == "Vocab" and "__setstate__" not in vars(vocab),
         "unexpected Vocab class")

    # Use exactly the authenticated bytes. An incompatible legacy format must stop this run.
    require_gpu()
    with _vocab_only(torch.serialization, vocab):
        payload = torch.load(io.BytesIO(data), map_location=_restore, weights_only=True)
    need(type(payload) is dict and set(payload) == {"state", "saveables"}, "invalid Bpub payload")
    state, saved = payload["state"], payload["saveables"]
    need(type(saved) is dict and set(saved) == {"config", "atom_vocab", "bond_vocab"},
         "unexpected checkpoint metadata")
    _check_config(saved["config"])
    for head in ("atom", "bond"):
        obj = saved[head + "_vocab"]
        need(type(obj) is vocab, "expected pinned Vocab objects")
        _check_vocab(head, train_vocab[head], obj)
    need(type(state) in (dict, OrderedDict) and len(state) == 21, "unexpected model state")
    for key, value in state.items():
        need(type(key) is str and type(value) is torch.Tensor, "unexpected state entry")
        _check_device(str(value.device))
        _check_precision(str(value.dtype), torch.isfinite(value).all().item())
    atom, bond = saved["atom_vocab"], saved["bond_vocab"]
    _check_shapes({k: tuple(t.shape) for k, t in state.items()}, len(atom), len(bond))
    return state, saved["config"], atom, bond
