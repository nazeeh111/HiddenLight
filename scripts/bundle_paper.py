"""Bundle just the article inputs, with a single TeX driver and no build artifacts."""

from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
SOURCES = (
    "main.tex",
    "numbers.tex",
    "online.tex",
    "implementation.tex",
    "transfer.tex",
    "prediction.tex",
    "episodes.tex",
    "transport.tex",
    "families.tex",
    "interference.tex",
    "renewal.tex",
    "pulses.tex",
    "onset.tex",
    "joint.tex",
    "offline.tex",
    "visits.tex",
    "limits.tex",
    "refs.tex",
)
FIGURES = (
    "replay.pdf",
    "holds.pdf",
    "columns.pdf",
    "shifts.pdf",
    "paths.pdf",
    "selection.pdf",
    "onset.pdf",
)


def collect():
    files = {k: (PAPER / k).read_bytes() for k in (*SOURCES, *FIGURES)}
    whole = "\n".join(files[k].decode() for k in SOURCES)
    if whole.count(r"\documentclass") != 1 or r"\begin{abstract}" not in whole:
        raise ValueError("need a single complete article")
    if re.search(r"/(?:Users|home|private)/", whole) or any(
        v in whole for v in ("HiddenLight", "file://", r"\write18", "TODO", "Pending")
    ):
        raise ValueError("source contains branding, local paths or incomplete material")
    if set(re.findall(r"\\input\{([a-z]+)\}", whole)) != {k[:-4] for k in SOURCES[1:]}:
        raise ValueError("unexpected source dependencies")
    if set(re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", whole)) != set(FIGURES):
        raise ValueError("figure dependency mismatch")
    if not all(files[k].startswith(b"%PDF-") for k in FIGURES):
        raise ValueError("expected vector PDF figures")
    refs = re.findall(r"\\bibitem\{([^}]+)\}", whole)
    cited = {v for q in re.findall(r"\\cite\{([^}]+)\}", whole) for v in q.split(",")}
    if len(set(refs)) != len(refs) or set(refs) != cited:
        raise ValueError("unmatched or duplicate citations")
    return files


def bundle(path):
    files = collect()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in files.items():
                info = zipfile.ZipInfo(name)
                info.external_attr = 0o100644 << 16
                archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != list(files) or any(archive.read(k) != v for k, v in files.items()):
            raise ValueError("existing archive differs from the article. Select a new path.")
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    bundle(p.parse_args().out)
