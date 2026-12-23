"""Comparison of computed values with the numbers printed in the article.

Printed numbers are given as strings: the tolerance is 0.51 units of the last printed digit
unless `tol` is given explicitly (then the reason is stated in the script)."""
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Report:
    def __init__(self, script, title):
        self.name = os.path.splitext(os.path.basename(script))[0]
        self.rows, self.t0 = [], time.time()
        print("=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)

    def _add(self, ok, label, text):
        self.rows.append(dict(ok=bool(ok), label=label, text=text))
        print(f"  {'OK    ' if ok else 'FAILED'} {label}: {text}", flush=True)

    def num(self, label, value, printed, tol=None):
        m = re.fullmatch(r"([+-]?\d+(?:\.(\d*))?)(?:e([+-]?\d+))?", printed)
        ref = float(printed)
        unit = 10.0 ** (-len(m.group(2) or "") + int(m.group(3) or 0))
        t = 0.51 * unit if tol is None else tol
        self._add(abs(float(value) - ref) <= t, label, f"{float(value):.8g}   article {printed}" + (f"  (tol {tol:g})" if tol else ""))

    def true(self, label, test, text=""):
        self._add(test, label, text)

    def info(self, text):
        print("         " + text, flush=True)

    def done(self):
        bad = [r for r in self.rows if not r["ok"]]
        out = dict(script=self.name, passed=len(self.rows) - len(bad), failed=len(bad), seconds=round(time.time() - self.t0), checks=self.rows)
        os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
        with open(os.path.join(ROOT, "results", self.name + ".json"), "w") as f:
            json.dump(out, f, indent=1)
        print(f"  --> {out['passed']} passed, {out['failed']} failed, {out['seconds']} s", flush=True)
        sys.exit(1 if bad else 0)
