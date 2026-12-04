"""Summarise phase 2 against the declared rules. usage: python scripts/23_summarize_shaped.py <prefix e.g. zshaped_s0>"""
import sys, glob, pandas as pd, numpy as np
d = pd.concat([pd.read_csv(f, dtype={"control": str}) for f in glob.glob(f"out/{sys.argv[1]}_?.csv")]); ns = sorted(int(c.split("_n")[1]) for c in d.columns if c.startswith("s_n"))
t = d[d.control == "true"].set_index("family"); s = d[d.control == "shuffled"].set_index("family"); FLAT5 = ["pick-place-v3", "pick-place-wall-v3", "shelf-place-v3", "stick-pull-v3", "stick-push-v3"]
def show(m, lab, fmt):
    tab = pd.DataFrame({f"{c}": t[f"{m}_n{c}"] for c in ns}); tab2 = pd.DataFrame({f"{c}": s[f"{m}_n{c}"] for c in ns}) if len(s) else None
    print(f"\n{lab} (true | shuffled)"); 
    for f in t.index: print(f"  {f:20s} " + " ".join(fmt % tab.loc[f, str(c)] for c in ns) + ("   |   " + " ".join(fmt % tab2.loc[f, str(c)] for c in ns) if tab2 is not None and f in tab2.index else ""))
print("n:", ns); show("s", "success", "%.2f"); show("moved", "fraction of episodes with obj1 moved > 2 cm", "%.2f"); show("minho", "mean min hand-object distance (m)", "%.2f")
N = max(ns); unl = []; prog = []
for f in t.index:
    g = t.loc[f, f"s_n{N}"] - t.loc[f, "s_n0"]; gs = (t.loc[f, f"s_n{N}"] - s.loc[f, f"s_n{N}"]) if f in s.index else np.nan
    un = g >= 0.20 and gs >= 0.15; unl.append((f, un))
    dm = t.loc[f, f"moved_n{N}"] - t.loc[f, "moved_n0"]; dd = t.loc[f, "minho_n0"] - t.loc[f, f"minho_n{N}"]; dms = (s.loc[f, f"moved_n{N}"] - s.loc[f, "moved_n0"]) if f in s.index else 0; dds = (s.loc[f, "minho_n0"] - s.loc[f, f"minho_n{N}"]) if f in s.index else 0
    pg = (dm >= 0.30 or dd >= 0.05) and not (dms >= 0.30 or dds >= 0.05); prog.append((f, pg))
print(f"\nPer family at n={N}: UNLOCKED (gain>=0.20 and true-shuffled>=0.15): " + ", ".join(f for f, u in unl if u) + " | milestone progress in true but not shuffled: " + ", ".join(f for f, p in prog if p))
nf = sum(u for f, u in unl if f in FLAT5); pf = [f for f, p in prog if p and f in FLAT5]
print(f"FLAT-5 unlocked: {nf}; FLAT-5 with milestone progress: {len(pf)} -> VERDICT: " + ("GO" if nf >= 2 else "PARTIAL" if pf else "NO-GO"))
