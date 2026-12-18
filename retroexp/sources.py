"""The only permitted upstream modules and input blobs for this P1 package."""
import csv
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile

from .artifacts import verified_file
from .runtime import ROOT, input_filename, need, require_server


COMMIT = "b12e97391c378e46e79e617d80017e95b21bba65"
MANIFEST = ROOT / "records/P0/evidence/upstream_manifest.csv"
MANIFEST_SHA256 = "aef60fa2fa53878e76c1b1357ef8d7b7472477577779fcc564531da101af22c1"
PROTOCOL = ROOT / "configs/protocol.draft.json"
PROTOCOL_SHA256 = "935a08f4420be2098cf201b8db0bda78b5337b297b6bda579d18f1f67d125d27"
SOURCE = ROOT / "records/P0/snapshot/Graph2Edits-b12e973"
SOURCE_FILES = (
    "LICENSE", "prepare_data.py", "models/__init__.py", "models/encoder.py",
    "models/graph2edits.py", "models/model_utils.py", "models/beam_search.py",
    "utils/__init__.py", "utils/chem.py", "utils/generate_edits.py", "utils/collate_fn.py",
    "utils/mol_features.py", "utils/reaction_actions.py", "utils/rxn_graphs.py",
)
WEIGHT_PATH = "experiments/uspto_50k/without_rxn_class/27-06-2022--10-27-22/epoch_123.pt"


def _pins():
    need(MANIFEST.resolve() == MANIFEST, "unexpected upstream index path")
    raw = MANIFEST.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == MANIFEST_SHA256, "upstream index changed")
    return {row["relative_path"]: row for row in csv.DictReader(io.StringIO(raw.decode("utf8")))}


def input_plan():
    pins = _pins()
    names = ["data/uspto_50k/" + input_filename(split, form)
             for split in ("train", "valid") for form in ("raw", "canonicalized")]
    return {Path(rel).name: pins[rel] for rel in names + [WEIGHT_PATH]}


def verify_sources():
    verified_file(PROTOCOL, PROTOCOL_SHA256)
    pins = _pins()
    for rel in SOURCE_FILES:
        verified_file(SOURCE / rel, pins[rel]["sha256"])
    return {k: pins[k]["sha256"] for k in SOURCE_FILES}


def bind_sources():
    require_server("smoke", "prepare", "parity", "valid")
    verify_sources()
    need(not any(k.split(".")[0] in ("models", "prepare_data", "utils") for k in sys.modules),
         "upstream module namespace already in use")
    for folder in (SOURCE, SOURCE / "models", SOURCE / "utils"):
        need(not (folder / "__pycache__").exists(), "use a clean source-only bundle")
        need(not any(folder.glob("*.so")) and not any(folder.glob("*.pyc")),
             "unrecognized compiled upstream files")
    sys.path.insert(0, str(SOURCE))


def verify_inputs():
    ctx = require_server("prepare", "parity", "valid", "fetch-inputs")
    result = {}
    for name, row in input_plan().items():
        if name == "epoch_123.pt" and ctx.action == "prepare":
            continue
        verified_file(ctx.inputs / name, row["sha256"])
        result[name] = row["sha256"]
    return result


def fetch_inputs():
    """Optional and separately authorized. Never follow redirects, overwrite or fetch an archive."""
    ctx = require_server("fetch-inputs")
    import urllib.request

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    client = urllib.request.build_opener(NoRedirect)
    base = "https://raw.githubusercontent.com/Jamson-Zhong/Graph2Edits/" + COMMIT + "/"
    for name, row in input_plan().items():
        require_server("fetch-inputs")
        path = ctx.inputs / name
        if path.exists() or path.is_symlink():
            verified_file(path, row["sha256"])
            continue
        with client.open(base + row["relative_path"], timeout=60) as response:
            expected = int(row["bytes"])
            data = response.read(expected + 1)
            need(response.status == 200 and len(data) == expected and
                 hashlib.sha256(data).hexdigest() == row["sha256"], "bad download " + name)
        with tempfile.NamedTemporaryFile(dir=ctx.inputs, prefix=".p1-", delete=False) as temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    return verify_inputs()
