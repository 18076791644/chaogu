"""Reproduce into a fresh sibling of the original audit, never its live directory."""

import sys
from pathlib import Path
import low_coverage
import low_extract
import low_panel
import low_engine
import low_book
import low_accept
import low_finish


def reproduce(dest):
    dest = dest.resolve()
    assert dest.parent == low_coverage.OUT.resolve().parent
    dest.mkdir(exist_ok=False)
    for mod in [
        low_coverage,
        low_extract,
        low_panel,
        low_engine,
        low_book,
        low_accept,
        low_finish,
    ]:
        mod.OUT = dest
    low_coverage.audit()
    low_extract.extract("dev")
    low_panel.prepare("dev")
    low_book.dev()
    low_book.lock()
    low_extract.extract("test")
    low_panel.prepare("test")
    low_finish.run()


if __name__ == "__main__":
    reproduce(Path(sys.argv[1]))
