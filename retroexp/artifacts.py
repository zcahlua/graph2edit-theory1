"""Bounded, restartable P1 runs. A missing completion marker is never a miss."""
from datetime import datetime, timezone
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .runtime import need


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def serialized(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(serialized(value)).hexdigest()


def file_hash(path):
    path = Path(path)
    need(path.is_file() and path.resolve() == path.absolute(), "not a physical regular file: " + path.name)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def verified_file(path, expected):
    need(file_hash(path) == expected, "wrong SHA-256: " + Path(path).name)


@contextmanager
def publish(path, *, new=False, binary=True):
    """Replace the directory entry only. Never truncate a previous file or its target."""
    path = Path(path)
    kwargs = {} if binary else {"mode": "w", "encoding": "utf8", "newline": ""}
    out = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, prefix=".tmp-", **kwargs)
    temp = Path(out.name)
    try:
        with out:
            yield out
            out.flush()
            os.fsync(out.fileno())
        if new:
            os.link(temp, path)
        else:
            os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic(path, value, *, new=False):
    with publish(path, new=new) as out:
        out.write(serialized(value) + b"\n")


def read_json(path):
    need(path.is_file() and path.resolve() == path.absolute(), "missing or unsafe record: " + path.name)
    return json.loads(path.read_bytes())


class Journal:
    """All mutations are serialized by the project lock in runtime.session."""

    def __init__(self, runs, action, identity, attempt):
        need(action in ("prepare", "smoke", "parity", "valid"), "unsupported run")
        need(type(attempt) is int and 1 <= attempt <= 999999, "invalid attempt")
        self.identity = identity
        self.action = action
        self.key = action + "-" + digest(identity)[:16]
        self.run_id = f"{self.key}-{attempt:03d}"
        self.path = Path(runs) / self.run_id
        self.manifest = self.path / "manifest.json"
        self.marker = self.path / "COMPLETE"
        self.parts = self.path / "parts"

    def _read(self):
        receipt = read_json(self.manifest)
        need(receipt["stage"] == "P1" and receipt["backbone"] == "Graph2Edits" and
             receipt["action"] == self.action and receipt["run_id"] == self.run_id and
             receipt["identity"] == self.identity, "receipt is for another configuration")
        return receipt

    def start(self, resources, *, resume=False):
        for sibling in self.path.parent.glob(self.key + "-*"):
            need(not sibling.is_symlink() and not (sibling / "COMPLETE").exists(),
                 "completed or unsafe run already exists for this configuration")
            if sibling != self.path:
                prior = read_json(sibling / "manifest.json")
                need(prior.get("state") in ("FAILED", "BLOCKED"),
                     "an unfinished run exists; inspect its job and checkpoint first")
        if resume:
            need(self.action in ("parity", "valid"), "only sharded runs can resume")
            receipt = self._read()
            need(receipt["state"] in ("RUNNING", "FAILED") and self.parts.is_dir()
                 and self.parts.resolve() == self.parts, "invalid resume point")
            receipt.setdefault("previous_launches", []).append(
                {key: receipt.get(key) for key in ("launch", "state", "error", "ended_utc")})
            for k in ("error", "ended_utc"):
                receipt.pop(k, None)
        else:
            need(not self.path.exists(), "run already exists; never overwrite an attempt")
            self.path.mkdir(mode=0o700)
            if self.action in ("parity", "valid"):
                self.parts.mkdir()
            receipt = dict(schema_version=1, stage="P1", backbone="Graph2Edits", action=self.action,
                           run_id=self.run_id, identity=self.identity, started_utc=utc())
        receipt.update(state="RUNNING", launch=dict(resources=resources, pid=os.getpid(), utc=utc()))
        atomic(self.manifest, receipt)

    def fail(self, reason):
        if not self.marker.exists():
            receipt = self._read()
            receipt.update(state="FAILED", error=reason, ended_utc=utc())
            atomic(self.manifest, receipt)

    def _case(self, i):
        return self.parts / f"{i:06d}.json"

    def save_case(self, i, rid, payload):
        path = self._case(i)
        need(not self.marker.exists() and not path.exists(), "cannot replace committed shard")
        row = {"reaction_id": rid, "run_id": self.run_id, "index": i, "payload": payload}
        atomic(path, {"sha256": digest(row), "case": row}, new=True)

    def read_case(self, i, rid):
        path = self._case(i)
        if not path.exists():
            return None
        obj = read_json(path)
        row = obj["case"]
        need(row["index"] == i and row["reaction_id"] == rid and row["run_id"] == self.run_id
             and obj["sha256"] == digest(row) and isinstance(row["payload"], dict),
             "corrupt or misaligned result shard")
        return row["payload"]

    def check_coverage(self, ids):
        need(len(ids) == len(set(ids)) and len(ids) > 0, "empty or duplicate reaction list")
        need(set(self.parts.glob("*.json")) == {self._case(i) for i in range(len(ids))},
             "unrun or extraneous reaction shards")
        for i, rid in enumerate(ids):
            need(self.read_case(i, rid) is not None, "incomplete reaction")

    def finish(self, summary, names, *, passed=True):
        receipt = self._read()
        need(receipt["state"] == "RUNNING" and not self.marker.exists(), "not an active run")
        need(names and len(names) == len(set(names)), "missing or duplicate output files")
        outputs = {}
        for name in sorted(names):
            need(not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe output")
            outputs[name] = file_hash(self.path / name)
        receipt.update(state="COMPLETE" if passed else "BLOCKED", summary=summary,
                       outputs=outputs, ended_utc=utc())
        atomic(self.manifest, receipt)
        if passed:
            atomic(self.marker, {"manifest_sha256": file_hash(self.manifest)}, new=True)

    def _verify_files(self, receipt):
        need(receipt["state"] == "COMPLETE" and receipt["outputs"], "incomplete run")
        for name, checksum in receipt["outputs"].items():
            need(not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe output")
            verified_file(self.path / name, checksum)

    def recover(self):
        """Explicit repair with the server lock held, only after verifying the job is gone."""
        need(self.path.is_dir() and self.path.resolve() == self.path and not self.marker.exists(),
             "expected an existing interrupted attempt")
        receipt = self._read()
        if receipt["state"] == "COMPLETE":
            self._verify_files(receipt)
            atomic(self.marker, {"manifest_sha256": file_hash(self.manifest)}, new=True)
            self.verify()
        else:
            need(receipt["state"] == "RUNNING" and self.action in ("prepare", "smoke"),
                 "use --resume for interrupted shards; never repair a failed gate")
            self.fail("operator_confirmed_interruption")
        return {"run_id": self.run_id, "state": self._read()["state"], "recovery_only": True}

    def verify(self):
        marker = read_json(self.marker)
        verified_file(self.manifest, marker["manifest_sha256"])
        receipt = self._read()
        self._verify_files(receipt)
        return receipt
