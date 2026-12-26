"""Read-only comparison of nested published reports with floating point tolerance."""

import math


def same(a, b, where="result"):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for key, x in a.items():
            same(x, b[key], f"{where}.{key}")
        return
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and len(a) == len(b):
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, f"{where}[{j}]")
        return
    if (
        isinstance(a, float)
        and isinstance(b, float)
        and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-9)
    ):
        return
    if type(a) is not type(b) or a != b:
        raise ValueError(f"{where} differs from the published evidence")
