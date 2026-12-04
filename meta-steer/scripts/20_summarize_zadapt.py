"""Summarise phase-1 results against the declared rules P1a/P1b. usage: python scripts/20_summarize_zadapt.py <glob-prefix e.g. zadapt_s0 | zadapt512_s0>"""
import sys, glob, pandas as pd, numpy as np
d = pd.concat([pd.read_csv(f, dtype={"control": str}) for f in glob.glob(f"out/{sys.argv[1]}_?.csv")]); cks = sorted(int(c.split("_n")[1]) for c in d.columns if c.startswith("s20_n"))
t = d[d.control == "true"].set_index("family"); s = d[d.control == "shuffled"].set_index("family"); n = len(t)
print(f"families with both controls: {len(set(t.index) & set(s.index))} (true {len(t)}, shuffled {len(s)})")
tab = pd.DataFrame({"base": t.s20_n0}); 
for c in cks[1:]: tab[f"true_n{c}"] = t[f"s20_n{c}"]; tab[f"shuf_n{c}"] = s[f"s20_n{c}"]
print(tab.round(2).to_string())
for c in cks[1:]:
    g = (t[f"s20_n{c}"] - t.s20_n0).mean(); gs = (s[f"s20_n{c}"] - s.s20_n0).mean(); both = t.index.intersection(s.index)
    print(f"n={c:4d}: mean gain true {g:+.3f} shuffled {gs:+.3f} | true-shuffled {(t.loc[both, f's20_n{c}'] - s.loc[both, f's20_n{c}']).mean():+.3f} | true>shuffled on {int((t.loc[both, f's20_n{c}'] > s.loc[both, f's20_n{c}']).sum())}/{len(both)}")
c = cks[-1]; both = t.index.intersection(s.index); g = (t[f"s20_n{c}"] - t.s20_n0).mean(); ds = (t.loc[both, f"s20_n{c}"] - s.loc[both, f"s20_n{c}"]).mean(); w = int((t.loc[both, f"s20_n{c}"] > s.loc[both, f"s20_n{c}"]).sum())
print(f"\nDECLARED RULES at n={c}: P1a mean true gain >= 0.25: {g:+.3f} -> {'PASS' if g >= 0.25 else 'FAIL'} | P1b true-shuffled >= 0.15: {ds:+.3f} and true>shuffled on >= 5/7: {w}/{len(both)} -> {'PASS' if (ds >= 0.15 and w >= 5) else 'FAIL'} | strong (>= 0.544): {'YES' if g >= 0.544 else 'no'}")
t14 = (t[f"s14_n{c}"] - t.s14_n0).mean(); print(f"same on the 14 held-out instances used by the bandit (ev[6:]): mean true gain {t14:+.3f}  (bandit retrieval B=32 +0.500, B=64 +0.544, old-bank, same 7 families)")
