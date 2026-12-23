"""Run the scripts and write their output to results/.
    python run_all.py          everything (about 30 min on two cores)
    python run_all.py quick    without the long scripts (about 5 min)
    python run_all.py test     fast tests only (under 2 min), used by the continuous integration"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FAST = ["identities", "s06_s07_flows", "s08_table8_t3", "s02_weyl_law"]
MID = ["s08_frg", "appD_checks", "s05_table4_double_commutator"]
LONG = ["s04_planar_equation", "s05_table3_table11"]
VERY = ["s05_finite_omega"]
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
todo = {"test": FAST, "quick": FAST + MID, "all": FAST + MID + LONG + VERY}[mode]
fail = 0
for s in todo:
    r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "scripts", s + ".py")], capture_output=True, text=True, cwd=HERE)
    open(os.path.join(HERE, "results", s + ".txt"), "w").write(r.stdout + r.stderr)
    fail += r.returncode != 0
    print("\n".join(l for l in r.stdout.splitlines() if "FAILED" in l))
    print(f"{s:32s}", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:], flush=True)
if mode == "all":
    subprocess.run([sys.executable, os.path.join(HERE, "scripts", "figures.py")], check=True, cwd=HERE)
tot = [json.load(open(os.path.join(HERE, "results", s + ".json"))) for s in todo if os.path.exists(os.path.join(HERE, "results", s + ".json"))]
print(f"\nTOTAL: {sum(t['passed'] for t in tot)} checks passed, {sum(t['failed'] for t in tot)} failed")
sys.exit(bool(fail))
