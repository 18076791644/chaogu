"""One isolated reconstruction. Refuse to reuse outputs from an earlier run."""

import sys
from pathlib import Path
from .source import extract, extra_bar
from .prepare import prepare
from .features import prepare_panels
from .fit import monthly, quarterly, pool_rows
from .account import run


def rebuild(out, qq_only=False):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty output directory")
    extract(out)
    extra_bar(out)
    prepare(out)
    prepare_panels(out)
    quarterly(out)
    monthly(out, None)
    run(out, "qq")
    run(out, "qq", scope=True)
    if qq_only:
        return
    monthly(out, pool_rows())
    run(out, "em")
    run(out, "em", scope=True)
    prepare_panels(out, True)
    quarterly(out, "_neutral")
    run(out, "em", True)
    for key in ("qq", "em"):
        run(out, key, alternative=True)


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]), "--qq-only" in sys.argv)
