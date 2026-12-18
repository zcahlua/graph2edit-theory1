"""Isolated launcher. Use bash p1.sh from an approved Linux allocation."""
from pathlib import Path
import sys


if __name__ == "__main__":
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise SystemExit("Use bash p1.sh or python -I -B p1_entry.py")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from retroexp.__main__ import main
    sys.exit(main())
