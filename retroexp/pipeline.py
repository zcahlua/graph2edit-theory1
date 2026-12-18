"""P1 orchestration. Synchronous, one explicit action per invocation."""
import csv
import json
import platform
import sys
import time

from . import sources
from .artifacts import Journal, atomic, file_hash, read_json, serialized, publish
from .data.manifest import build_manifest, compare_ids, load_valid, stable_panel
from .parity import assess, compare_case, hand_checks, smoke_search
from .runtime import ROOT, need, require_gpu, require_server, validate_request


def require_pass(receipt, report, panel_ids):
    need(receipt["stage"] == "P1" and receipt["action"] == "parity"
         and receipt["backbone"] == "Graph2Edits" and receipt["state"] == "COMPLETE"
         and receipt["summary"]["passed"] is True and report["verified_trained_weights"] is True
         and receipt["run_id"] == report["run_id"], "verified public-weight parity required")
    gate = assess(report["cases"], panel_ids, report["hand"]["passed"])
    need(gate == report["gate"] and gate["passed"] is True, "failed or inconsistent parity report")


def hit_counts(ids, outcomes):
    compare_ids(ids, (x["reaction_id"] for x in outcomes))
    need(ids, "empty denominator")
    hits = {f"top{k}": 0 for k in (1, 3, 5, 10)}
    for row in outcomes:
        rank = row["first_correct_rank"]
        need(row["done"] is True and (rank is None or type(rank) is int and 1 <= rank <= 10),
             "unrun reaction or invalid rank")
        for k in (1, 3, 5, 10):
            key = f"top{k}"
            need(type(row[key]) is int and row[key] == int(rank is not None and rank <= k),
                 "inconsistent top-k outcome")
            hits[key] += row[key]
    return hits


def _build():
    files = sorted((ROOT / "retroexp").rglob("*.py")) + [ROOT / "p1_entry.py", ROOT / "p1.sh"]
    return {"code": {str(f.relative_to(ROOT)): file_hash(f) for f in files},
            "upstream_commit": sources.COMMIT, "source_files": sources.verify_sources(),
            "upstream_index_sha256": sources.MANIFEST_SHA256,
            "protocol_sha256": sources.PROTOCOL_SHA256,
            "settings": dict(backbone="Graph2Edits", class_known=False, beam=10,
                             step_beam=10, max_steps=9, deduplicate_before_k=False,
                             split="valid", limit_parity=32, dtype="float32")}


def _model_env(ctx):
    require_gpu()
    import torch
    import numpy
    import joblib
    from rdkit import rdBase
    return dict(device_type=ctx.resources["gpu"]["name"], torch=str(torch.__version__),
                cuda=str(torch.version.cuda), numpy=numpy.__version__, joblib=joblib.__version__,
                rdkit=rdBase.rdkitVersion, python=platform.python_version())


def _launch(ctx, args):
    return dict(environment=ctx.resources, executable=sys.executable, arguments=vars(args),
                authorization={k: ctx.config.get(k) for k in (
                    "scheduler", "allocation_id", "host", "cpu_threads", "actions",
                    "prior_jobs_checked", "cost_limit_acknowledged", "wall_seconds", "expires_utc")})


def _original_ids(records):
    return [r["reaction_id"] for r in records]


def _valid_case(model, record):
    require_gpu()
    import torch
    from .adapters.g2e import ScoreView
    from .trace.reference import canonical_set, replay_gold
    from .trace.decode import decode_product, evaluate_paths
    torch.cuda.synchronize()
    start = time.monotonic()
    free = decode_product(ScoreView(model), record["product"], observe=True)
    torch.cuda.synchronize()
    end = time.monotonic()
    labels = canonical_set(record["reactants"])
    outcome = evaluate_paths(free["paths"], labels)
    ref = replay_gold(model, record)
    torch.cuda.synchronize()
    outcome.update(reaction_id=record["reaction_id"], cluster_id=record["cluster_id"],
                   model="Bpub", seed=None, done=True, truncated=free["truncated"],
                   oov=ref["oov"], overlong=ref["over_budget"], replayable=ref["replayable"],
                   replay_failure=ref["failure_reason"], reference_set_match=ref["final_matches_reference"],
                   latency_ms=(end-start)*1000, reference_ms=(time.monotonic()-end)*1000,
                   search_stats=free["stats"], paths=free["paths"])
    return {"outcome": outcome, "reference": ref["steps"], "beam": free["events"]}


def _case_pass(journal, model, records, compare):
    require_gpu()
    import torch
    ids = _original_ids(records)
    started = time.monotonic()
    new = 0
    for index, record in enumerate(records):
        require_gpu()
        rid = ids[index]
        if journal.read_case(index, rid) is None:
            try:
                row = compare(model, record)
            except BaseException as error:
                atomic(journal.path / f"incident-{time.time_ns()}.json", {
                    "reaction_id": rid, "index": index, "action": journal.action,
                    "error_type": type(error).__name__, "run_id": journal.run_id,
                    "expansion": getattr(error, "call_index", None), "done": False,
                }, new=True)
                raise
            require_gpu()
            journal.save_case(index, rid, row)
            new += 1
        if (index + 1) % (4 if journal.action == "parity" else 50) == 0:
            print(f"{journal.run_id} {index+1}/{len(records)} complete", flush=True)
    torch.cuda.synchronize()
    journal.check_coverage(ids)
    return dict(scope="current launch only", new_cases=new, reused_cases=len(ids)-new,
                elapsed_seconds_including_shard_io=time.monotonic()-started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(0))


def _failures(path, rows):
    with publish(path, binary=False) as stream:
        out = csv.writer(stream)
        out.writerow(["reaction_id", "reason"])
        out.writerows(rows)


def _validate_panel(journal, model, panel, hand, setup):
    require_server("parity")
    ids = _original_ids(panel)
    costs = _case_pass(journal, model, panel, compare_case)
    cases = [journal.read_case(i, rid) for i, rid in enumerate(ids)]
    gate = assess(cases, ids, hand["passed"])
    result = dict(run_id=journal.run_id, cases=cases, gate=gate, hand=hand,
                  verified_trained_weights=True, costs=costs, setup=setup)
    atomic(journal.path/"parity.json", result)
    failures = []
    for row in cases:
        rid = row["reaction_id"]
        for reason in row["issues"]:
            failures.append((rid, reason))
        for check in row["checks"]:
            if not check["ok"]:
                failures.append((rid, f"{check['kind']}_{check['index']}_change"))
    _failures(journal.path / "failure_index.csv", failures)
    return gate, ["parity.json", "failure_index.csv", "hand_checks.json"]


def _full_validation(journal, model, records, setup):
    require_server("valid")
    cost = _case_pass(journal, model, records, _valid_case)
    trace = journal.path / "trace"
    need(trace.resolve() == trace, "unsafe output directory")
    trace.mkdir(exist_ok=True)
    ids = _original_ids(records)
    flags = []
    outcomes = []
    # Rebuild summaries from complete, ID-checked shards only, never from partial JSONL.
    with publish(trace / "reference.jsonl") as ref, publish(trace / "beam.jsonl") as beam, \
            publish(trace / "outcomes.jsonl") as out:
        for i, rid in enumerate(ids):
            part = journal.read_case(i, rid)
            row = part["outcome"]
            need(row["reaction_id"] == rid and row["cluster_id"] == records[i]["cluster_id"],
                 "outcome identity changed")
            need(part["reference"] and part["beam"], "missing traces")
            for item in part["reference"]:
                need(item["reaction_id"] == rid, "reference identity changed")
                ref.write(serialized(dict(item, run_id=journal.run_id)) + b"\n")
            for event in part["beam"]:
                beam.write(serialized(dict(event, run_id=journal.run_id, reaction_id=rid)) + b"\n")
            out.write(serialized(dict(row, run_id=journal.run_id)) + b"\n")
            outcomes.append({k: v for k, v in row.items() if k != "paths"})
            for field in ("failure_reason", "replay_failure", "oov", "overlong", "truncated",
                          "invalid", "duplicates"):
                if row[field]:
                    flags.append((rid, str(row[field]) if field.endswith(("reason","failure")) else field))
            if row["reference_set_match"] is False:
                flags.append((rid, "reference_set_mismatch"))
            if not row["top1"]:
                flags.append((rid, "top1_miss"))
    hits = hit_counts(ids, outcomes)
    failures = journal.path / "failure_index.csv"
    _failures(failures, flags)
    counts = {k: sum(bool(o[k]) for o in outcomes)
              for k in ("oov", "overlong", "truncated", "replayable", "failure_reason",
                        "invalid", "duplicates")}
    summary = dict(count=len(ids), hits=hits, reactions_with=counts, setup=setup, costs=cost)
    atomic(journal.path / "valid_summary.json", summary)
    lines = ["# P1 Graph2Edits Bpub · valid", "", f"完成 {len(ids)} 条，关闭反应类别。",
             "采用原版返回顺序与组分集合。OOV、超长、无完成路径仍保留在分母内。",
             "公开训练种子未知。这里没有内部重训基线或测试集结果。", "",
             "| 指标 | 命中数 | 比例 |", "| --- | ---: | ---: |"]
    lines.extend(f"| {k} | {n} | {n / len(ids):.4%} |" for k, n in hits.items())
    lines.extend(["", "详细覆盖、失败与计时见 valid_summary.json、failure_index.csv 及 trace/。"])
    with publish(journal.path / "baseline_valid.md", binary=False) as report:
        report.write("\n".join(lines) + "\n")
    return summary, ["trace/reference.jsonl", "trace/beam.jsonl", "trace/outcomes.jsonl",
                     "failure_index.csv", "valid_summary.json", "baseline_valid.md"]

def _scoring_run(args, ctx, build, resources):
    require_gpu()
    import torch
    from .adapters.g2e import load_fixture, synthetic_fixture

    env = _model_env(ctx)
    uses_checkpoint = args.action in ("parity", "valid")  # requires a trained checkpoint; no fitting
    settings = dict(build, environment=env, model="Bpub" if uses_checkpoint else "synthetic_untrained")
    prepared = None
    if uses_checkpoint:
        start = time.monotonic()
        files = sources.verify_inputs()
        prepared = Journal(ctx.runs, "prepare", _prepare_identity(build, files, env["rdkit"]),
                           args.prepared_attempt)
        prep = prepared.verify()
        records, vocabulary = load_valid(prepared.path, with_vocab=True)
        panel = stable_panel(records)
        settings.update(inputs=files, prepare_run=prepared.run_id, prepared=prep["outputs"],
                        panel_ids=_original_ids(panel))
        if args.action == "valid":
            previous = Journal(ctx.runs, "parity", settings, args.parity_attempt)
            receipt = previous.verify()
            report = read_json(previous.path / "parity.json")
            require_pass(receipt, report, settings["panel_ids"])
            settings = dict(settings, parity_run=previous.run_id, parity_sha256=receipt["outputs"]["parity.json"])
        verification_time = time.monotonic() - start

    journal = Journal(ctx.runs, args.action, settings, args.attempt)
    if args.recover:
        return journal.recover()
    journal.start(resources, resume=args.resume)
    print("run_id=" + journal.run_id, flush=True)
    try:
        torch.cuda.reset_peak_memory_stats(0)
        start = time.monotonic()
        model = load_fixture(vocabulary) if uses_checkpoint else synthetic_fixture()
        torch.cuda.synchronize()
        load_seconds = time.monotonic() - start
        setup = {"model_load_seconds": load_seconds}
        if uses_checkpoint:
            setup["input_check_seconds"] = verification_time
        if args.action in ("smoke", "parity"):
            start = time.monotonic()
            hand = hand_checks(model)
            torch.cuda.synchronize()
            setup["hand_seconds"] = time.monotonic() - start
            atomic(journal.path / "hand_checks.json", hand)
            if not hand["passed"] or args.action == "smoke":
                names = ["hand_checks.json"]
                passed = hand["passed"]
                if args.action == "smoke" and passed:
                    smoke = smoke_search(model)
                    passed = smoke["passed"]
                    atomic(journal.path / "smoke_search.json", smoke)
                    names.append("smoke_search.json")
                result = dict(passed=passed, engineering_only=True, trained_weights=uses_checkpoint, setup=setup)
                journal.finish(result, names, passed=passed)
                return dict(result, run_id=journal.run_id)
            summary, outputs = _validate_panel(journal, model, panel, hand, setup)
        else:
            summary, outputs = _full_validation(journal, model, records, setup)
        require_gpu()
        journal.finish(summary, outputs, passed=summary.get("passed", True))
        return dict(summary, run_id=journal.run_id)
    except BaseException as exc:
        journal.fail(type(exc).__name__)
        raise


def _prepare_identity(build, files, rdkit):
    return dict(build, rdkit=rdkit, inputs={k:v for k,v in files.items() if k.endswith(".csv")})


def run(args):
    validate_request(args.action, args.backbone, args.split, args.limit)
    ctx = require_server(args.action)
    build = _build()
    if args.action == "fetch-inputs":
        return {"files": sources.fetch_inputs(), "stage": "P1", "no_model": True}
    if args.action == "check":
        from .adapters.weights import legacy_probe
        env = _model_env(ctx)
        return dict(environment=env, resources=ctx.resources, synthetic_legacy_probe=legacy_probe(),
                    scope="CUDA, source and synthetic format check only; no external weights or model")
    sources.bind_sources()
    resources = _launch(ctx, args)
    if args.action == "prepare":
        files = sources.verify_inputs()
        from rdkit import rdBase
        journal = Journal(ctx.runs, "prepare", _prepare_identity(build, files, rdBase.rdkitVersion),
                          args.attempt)
        if args.recover:
            return journal.recover()
        journal.start(resources)
        print("run_id=" + journal.run_id, flush=True)
        try:
            summary = build_manifest(journal.path)
            need(sources.verify_inputs() == files, "input changed during preparation")
            journal.finish(summary, list(summary["sha256"]) + ["data_manifest.json"])
            return dict(run_id=journal.run_id, data_flow=summary["data_flow"], vocab_size=summary["vocab_size"])
        except BaseException as exc:
            journal.fail(type(exc).__name__)
            raise
    return _scoring_run(args, ctx, build, resources)
