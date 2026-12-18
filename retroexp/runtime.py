"""P1 execution boundary. Startup and all refusal paths require only the stdlib."""
import contextlib
import contextvars
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
GPU_ACTIONS = frozenset({"check", "smoke", "parity", "valid"})
ACTIONS = GPU_ACTIONS | {"prepare", "fetch-inputs"}
_CURRENT = contextvars.ContextVar("p1_server", default=None)
POLICY_FIELDS = frozenset("""
    approved actions host project_root python_prefix inputs_dir scheduler allocation_id
    cuda_visible_devices cpu_threads min_available_ram_mib min_free_vram_mib
    min_free_disk_mib wall_seconds expires_utc prior_jobs_checked cost_limit_acknowledged
    trust_pinned_checkpoint network_inputs_approved
""".split())


class Refusal(RuntimeError):
    """A prerequisite has not been met. Do not retry using another device."""


def need(condition, message):
    if not condition:
        raise Refusal(message)


def read_policy(text):
    def unique(items):
        obj = dict(items)
        need(len(items) == len(obj), "duplicate authorization field")
        return obj
    return json.loads(text, object_pairs_hook=unique)


def validate_action_fields(cfg):
    need(isinstance(cfg, dict) and set(cfg) <= POLICY_FIELDS, "unknown server policy field")
    for key in ("network_inputs_approved", "trust_pinned_checkpoint"):
        need(type(cfg.get(key, False)) is bool, "invalid approval flag " + key)
    need(isinstance(cfg.get("actions"), list), "actions must be an explicit list")
    if "fetch-inputs" in cfg["actions"]:
        need(cfg.get("network_inputs_approved") is True, "separate public download approval required")


def draft_config(template, facts):
    validate_action_fields(template)
    need(not template["actions"] and all(template.get(k) is False for k in
         ("approved", "prior_jobs_checked", "cost_limit_acknowledged",
          "network_inputs_approved", "trust_pinned_checkpoint")),
         "expected an inert template")
    return dict(template, host=facts["host"], project_root=facts["root"],
                python_prefix=facts["prefix"], inputs_dir=str(Path(facts["root"]) / "inputs"),
                scheduler="slurm" if facts["job_id"] else "direct",
                allocation_id=facts["job_id"] or None, cuda_visible_devices=facts["visible"] or None,
                expires_utc=None)


def init_config():
    """Record local facts on a Linux node, without authorizing any operation."""
    facts = _facts()
    need(facts["cwd"] == facts["root"], "start in the unpacked project")
    template = ROOT / "configs/p1.server.example.json"
    need(template.resolve() == template, "unexpected template path")
    cfg = draft_config(read_policy(template.read_text(encoding="utf-8")), facts)
    path = ROOT / "configs/p1.server.json"
    need(not path.exists() and not path.is_symlink(), "config already exists; review it instead")
    inputs = validate_dir(cfg["inputs_dir"])
    need(inputs.resolve() == inputs, "use a physical inputs directory")
    inputs.mkdir(mode=0o700, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print("Created configs/p1.server.json with no approvals. Review scope, paths, device and budget.")


def validate_request(action, backbone, split, limit):
    need(action in ACTIONS and backbone == "Graph2Edits", "P1 Graph2Edits only")
    need(split == "valid", "P1 permits valid only for evaluation; test is sealed")
    need(limit == (32 if action == "parity" else None), "parity must specify --limit 32 only")


def input_filename(split, form):
    need(split in ("train", "valid") and form in ("raw", "canonicalized"),
         "only train/valid inputs are accessible during P1")
    return f"{form}_{split}.csv"


def validate_dir(value):
    need(isinstance(value, str) and value.startswith("/") and value != "/",
         "expected an absolute physical directory")
    parts = Path(value).parts
    need(".." not in parts and not any(re.search(r"(^|[._-])test($|[._-])", x, re.I) for x in parts),
         "ambiguous or sealed path")
    return Path(value)


def validate_host(cfg, action, facts):
    need(facts["system"] == "Linux", "authorized Linux compute node required; local execution disabled")
    validate_action_fields(cfg)
    need(cfg.get("approved") is True and cfg.get("prior_jobs_checked") is True
         and cfg.get("cost_limit_acknowledged") is True, "approval, budget and prior-job check required")
    actions = cfg.get("actions")
    need(isinstance(actions, list) and all(isinstance(a, str) and a in ACTIONS for a in actions)
         and action in actions, "action outside authorization")
    need(cfg.get("host") == facts["host"] and facts["host"] not in ("", "localhost", "localhost.localdomain"),
         "compute host mismatch")
    for key in ("project_root", "python_prefix", "inputs_dir"):
        validate_dir(cfg.get(key))
    need(facts["root"] == cfg["project_root"] == facts["cwd"], "project or working directory mismatch")
    need(facts["prefix"] == cfg["python_prefix"], "Python environment mismatch")
    job = cfg.get("allocation_id")
    if cfg.get("scheduler") == "slurm":
        need(isinstance(job, str) and job.isdecimal() and job == facts["job_id"],
             "wrong or missing Slurm allocation")
    else:
        need(cfg.get("scheduler") == "direct" and job is None and not facts["job_id"],
             "unapproved direct execution or conflicting allocation")
    for k in ("cpu_threads", "min_available_ram_mib", "min_free_disk_mib", "wall_seconds"):
        need(type(cfg.get(k)) is int and cfg[k] > 0, "invalid resource setting " + k)
    need(facts["cpus"] >= cfg["cpu_threads"], "CPU allocation insufficient")
    need(facts["ram_mib"] >= cfg["min_available_ram_mib"], "insufficient available RAM")
    need(facts["disk_mib"] >= cfg["min_free_disk_mib"], "insufficient free disk")
    try:
        expiry = datetime.strptime(cfg["expires_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (KeyError, ValueError, TypeError) as error:
        raise Refusal("set expires_utc as YYYY-MM-DDTHH:MM:SSZ") from error
    seconds = min(cfg["wall_seconds"], int((expiry - facts["now"]).total_seconds()))
    need(seconds > 0, "authorization expired")
    if action in GPU_ACTIONS:
        selected = cfg.get("cuda_visible_devices")
        need(isinstance(selected, str) and re.fullmatch(r"(?:[0-9]+|(?:GPU|MIG)-[0-9A-Fa-f-]+)", selected)
             and selected == facts["visible"], "one explicitly allocated CUDA_VISIBLE_DEVICES value required")
        need(type(cfg.get("min_free_vram_mib")) is int and cfg["min_free_vram_mib"] > 0,
             "missing GPU memory requirement")
    if action in ("parity", "valid"):
        need(cfg.get("trust_pinned_checkpoint") is True, "public checkpoint must be reviewed and approved")
    return seconds


def validate_gpu(cfg, info):
    need(info["available"] and info["count"] == 1, "exactly one visible CUDA device required")
    need(info["current"] == 0 and info["device"] == "cuda:0", "CUDA tensor/device mismatch")
    need(info["free_mib"] >= cfg["min_free_vram_mib"], "insufficient free VRAM")


def probe_gpu(cfg, torch):
    cuda = torch.cuda
    need(cuda.is_available() and cuda.device_count() == 1, "one available server CUDA GPU required")
    cuda.set_device(0)
    probe = torch.empty(1, dtype=torch.float32, device="cuda:0")
    cuda.synchronize(0)
    info = dict(available=True, count=cuda.device_count(), current=cuda.current_device(),
                device=str(probe.device), free_mib=cuda.mem_get_info(0)[0] // (1 << 20),
                name=cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda)
    validate_gpu(cfg, info)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    return info


def bounded_ram(host_mib, quotas, env):
    limits = [host_mib]
    for limit, used in quotas:
        if limit != "max":
            limits.append(max(0, int(limit) - int(used)) // (1 << 20))
    if env.get("SLURM_MEM_PER_NODE", "").isdecimal() and int(env["SLURM_MEM_PER_NODE"]):
        limits.append(int(env["SLURM_MEM_PER_NODE"]))
    return min(limits)


def _quotas():
    # Use visible cgroup v2 limits (including parent scopes), or the v1 memory controller.
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        base = root / "memory" if controllers else root
        names = (("memory.limit_in_bytes", "memory.usage_in_bytes") if controllers else
                 ("memory.max", "memory.current"))
        directory = base / relative.lstrip("/")
        if ".." in directory.parts or not directory.is_dir():
            directory = base
        while True:
            limit, used = (directory / name for name in names)
            if limit.is_file() and used.is_file():
                yield limit.read_text().strip(), used.read_text().strip()
            if directory == base:
                break
            directory = directory.parent


def _facts():
    need(platform.system() == "Linux", "authorized Linux compute node required; local execution disabled")
    ram = next(int(x.split()[1]) // 1024 for x in Path("/proc/meminfo").read_text().splitlines()
               if x.startswith("MemAvailable:"))
    ram = bounded_ram(ram, _quotas(), os.environ)
    cpus = len(os.sched_getaffinity(0))
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        cpus = min(cpus, int(os.environ["SLURM_CPUS_PER_TASK"]))
    return dict(system="Linux", host=socket.gethostname(), root=str(ROOT), cwd=str(Path.cwd()),
                prefix=str(Path(sys.prefix).resolve()), job_id=os.environ.get("SLURM_JOB_ID", ""),
                visible=os.environ.get("CUDA_VISIBLE_DEVICES", ""), ram_mib=ram, cpus=cpus,
                disk_mib=shutil.disk_usage(ROOT).free // (1 << 20), now=datetime.now(timezone.utc))


@dataclass(frozen=True)
class Runtime:
    action: str
    config: dict
    inputs: Path
    runs: Path
    device: str
    resources: dict
    deadline: float
    pid: int


def require_server(*actions):
    ctx = _CURRENT.get()
    need(ctx is not None and ctx.pid == os.getpid() and time.monotonic() < ctx.deadline,
         "no active server grant or budget expired")
    need(not actions or ctx.action in actions, "wrong server action")
    return ctx


def require_gpu():
    ctx = require_server(*GPU_ACTIONS)
    need(ctx.device == "cuda:0" and os.environ.get("CUDA_VISIBLE_DEVICES") ==
         ctx.config["cuda_visible_devices"], "CUDA authorization changed")
    return ctx


def _timeout(*_):
    raise TimeoutError("approved time exhausted")


@contextlib.contextmanager
def session(action):
    """External authorization is required. This file records it, it cannot confer it."""
    facts = _facts()
    policy = ROOT / "configs/p1.server.json"
    need(policy.resolve() == policy and policy.is_file(), "missing physical configs/p1.server.json")
    cfg = read_policy(policy.read_text(encoding="utf-8"))
    need(isinstance(cfg, dict), "invalid authorization document")
    seconds = validate_host(cfg, action, facts)
    inputs = Path(cfg["inputs_dir"])
    runs = ROOT / "runs"
    need(inputs.resolve() == inputs and inputs.is_dir() and runs.resolve() == runs,
         "input and run paths must be physical server directories")
    need(inputs != ROOT and inputs != runs and runs not in inputs.parents, "separate input and run directories")
    import fcntl
    runs.mkdir(mode=0o700, exist_ok=True)
    with _project_lock(runs, fcntl):
        wall = time.monotonic() + seconds
        previous = signal.signal(signal.SIGALRM, _timeout)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                os.environ[name] = str(cfg["cpu_threads"])
            facts["now"] = facts["now"].isoformat()
            device = None
            if action in GPU_ACTIONS:
                import torch
                facts["gpu"] = probe_gpu(cfg, torch)
                device = "cuda:0"
            token = _CURRENT.set(Runtime(action, cfg, inputs, runs, device, facts, wall, os.getpid()))
            try:
                yield require_server(action)
            finally:
                _CURRENT.reset(token)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


@contextlib.contextmanager
def _project_lock(runs, fcntl):
    fd = os.open(str(runs / ".p1.lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise Refusal("another P1 process holds the project lock") from error
        yield
    finally:
        os.close(fd)
