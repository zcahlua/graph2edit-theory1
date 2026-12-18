"""Entry point. No script fallback, no CPU model option and no evaluation of test."""
import argparse
import json
import os
import sys

from . import runtime as rt


def parse(argv):
    parser = argparse.ArgumentParser(prog="p1", allow_abbrev=False,
        description="First use 'bash p1.sh init' on the authorized Linux server for a disabled config.")
    parser.add_argument("action", choices=sorted(rt.ACTIONS))
    parser.add_argument("--backbone", default="Graph2Edits")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--prepared-attempt", type=int, default=1)
    parser.add_argument("--parity-attempt", type=int, default=1)
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument("--resume", action="store_true")
    restart.add_argument("--recover", action="store_true",
                         help="repair completion or mark a dead non-sharded attempt, without scoring")
    args = parser.parse_args(argv)
    rt.validate_request(args.action, args.backbone, args.split, args.limit)
    for i in (args.attempt, args.prepared_attempt, args.parity_attempt):
        rt.need(1 <= i <= 999999, "attempt must be a positive integer <= 999999")
    rt.need(not args.resume or args.action in ("parity", "valid"), "only sharded runs resume")
    rt.need(not args.recover or args.action in ("prepare", "smoke", "parity", "valid"),
            "this action has no receipts")
    rt.need(args.parity_attempt == 1 or args.action == "valid", "no parity dependency here")
    rt.need(args.prepared_attempt == 1 or args.action in ("parity", "valid"), "no prepared input here")
    return args


def main(argv=None):
    sys.dont_write_bytecode = True
    os.umask(0o077)
    try:
        argv = sys.argv[1:] if argv is None else argv
        if argv == ["init"]:
            rt.init_config()
            return 0
        args = parse(argv)
        with rt.session(args.action):
            from .pipeline import run
            result = run(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return 3 if result.get("passed") is False else 0
    except rt.Refusal as exc:
        print("P1 STOP:", exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
