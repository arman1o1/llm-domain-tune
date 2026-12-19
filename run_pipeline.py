"""Backwards-compatible root entrypoint forwarding to llm-domain-tune run."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from llm_domain_tune.cli import main as cli_main


def main(argv: Sequence[str] | None = None) -> int:
    """Forward legacy `python run_pipeline.py ...` arguments to `llm-domain-tune run`."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args == ["--version"]:
        return cli_main(["--version"])
    return cli_main(["run", *raw_args])


if __name__ == "__main__":
    raise SystemExit(main())
