"""Build a server-free, self-contained demo with no access to user recordings."""

from __future__ import annotations

import base64
from pathlib import Path

from .analysis import analyze
from .app import WEB, confirmation, payload
from .catalog import DEMOS, demo, studies
from .challenge import exhibit
from .offline import reconstruct
from .recording import canonical


def _encode(data):
    return base64.b64encode(data).decode("ascii")


def examples():
    runs = {}
    for key in DEMOS:
        rec = demo(key)
        run = analyze(rec)
        offline = reconstruct(rec, 124, 172)
        projected = reconstruct(rec, 124, 172, estimator="projected")
        runs[key] = dict(
            projected=dict(
                **projected.summary(),
                grid_m=projected.grid.tolist(),
                image=projected.image.tolist(),
            ),
            run=payload(run),
            confirmation=confirmation(run),
            offline=dict(
                **offline.summary(), grid_m=offline.grid.tolist(), image=offline.image.tolist()
            ),
            downloads=dict(
                hlz=_encode(rec.dumps()), csv=_encode(run.csv().encode()), zip=_encode(run.bundle())
            ),
        )
    return (
        canonical(dict(names=DEMOS, runs=runs, challenge=exhibit(), studies=studies()))
        .decode("utf8")
        .replace("<", "\\u003c")
    )


def html(data):
    template = (WEB / "index.html").read_text()
    css = (WEB / "app.css").read_text()
    for file in WEB.glob("*.woff2"):
        css = css.replace(
            f"url({file.name})", f"url(data:font/woff2;base64,{_encode(file.read_bytes())})"
        )
    template = template.replace('<link rel="stylesheet" href="app.css">', f"<style>{css}</style>")
    template = template.replace(
        "mark.svg", "data:image/svg+xml;base64," + _encode((WEB / "mark.svg").read_bytes())
    )
    template = template.replace("LOCAL_TOKEN", "standalone")
    template = template.replace(
        "<!--DATA-->", f'<script type="application/json" id="embedded">{data}</script>'
    )
    for name in ("plots.js", "app.js"):
        template = template.replace(
            f'<script src="{name}"></script>', "<script>" + (WEB / name).read_text() + "</script>"
        )
    texts = [(WEB / k).read_text() for k in ("OFL.txt", "PublicSans-LICENSE.md")]
    license_data = canonical(texts).decode().replace("<", "\\u003c")
    software = (WEB / "MIT.txt").read_text()
    template = template.replace("<!doctype html>", "<!doctype html>\n<!--\n" + software + "-->")
    return template.replace(
        "</body>",
        f'<script type="application/json" id="font-licenses">{license_data}</script></body>',
    )


def standalone(path):
    path = Path(path)
    document = html(examples())
    with path.open("x", encoding="utf-8") as out:
        out.write(document)
    return path
