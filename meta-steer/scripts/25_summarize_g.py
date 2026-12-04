"""Summarise section G (out/g/*.csv): per-arm mean success curve, per-family table at n=512, declared contrasts with paired bootstrap CIs over (family, seed)."""
import sys, os, glob, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tag = sys.argv[1] if len(sys.argv) > 1 else ""
df = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(ROOT, "out", "g", "*.csv"))]); df["tag"] = df["tag"].astype(str)
df = df[df.tag == (tag or "256")]
N = [c for c in ["s_n0", "s_n64", "s_n128", "s_n256", "s_n512"] if c in df]
print("mean success over (family, seed) pairs; count = number of pairs")
print(df.groupby("cond")[N].mean().round(3).assign(count=df.groupby("cond").size()).to_string(), "\n")
print("per family at n=512 (mean over seeds):")
print(df.pivot_table(index="family", columns="cond", values="s_n512").round(2).to_string(), "\n")
if "s_n64" in df: print("warm arms at n=64 (= retrieval only):"); print(df[df.cond.str.startswith("warm")].pivot_table(index="family", columns="cond", values="s_n64").round(2).to_string(), "\n")
def contrast(a, ca, b, cb, label, thr):
    A = df[df.cond == a].set_index(["family", "seed"])[ca]; B = df[df.cond == b].set_index(["family", "seed"])[cb]; d = (A - B).dropna().values
    if len(d) == 0: print(f"{label}: no data"); return
    rng = np.random.default_rng(0); bs = rng.choice(d, (10000, len(d))).mean(1)
    m = d.mean(); print(f"{label:48s} {m:+.3f}  CI [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]  pairs {len(d):2d}  wins/ties/losses {int((d>0).sum())}/{int((d==0).sum())}/{int((d<0).sum())}  -> {'MET' if m >= thr else 'not met'} (thr {thr:+.2f})")
contrast("es", "s_n512", "es_shuf", "s_n512", "es vs es_shuf (n=512) [reference]", 0.15)
contrast("warm", "s_n512", "es", "s_n512", "H1 warm - es (n=512)", 0.10)
contrast("warm_snes", "s_n512", "warm_snes_shuf", "s_n512", "H2a warm_snes - warm_snes_shuf (n=512)", 0.10)
contrast("warm_snes", "s_n512", "warm_snes", "s_n64", "H2b warm_snes n=512 - n=64 (retrieval only)", 0.10)
contrast("snes", "s_n256", "es", "s_n256", "H3 snes - es (n=256)", 0.05)
contrast("snes", "s_n512", "es", "s_n512", "H3 snes - es (n=512)", 0.05)
contrast("es_g2", "s_n512", "es", "s_n512", "H4 es_g2 - es (n=512)", 0.05)
contrast("es_g2", "s_n0", "es", "s_n0", "     es_g2 - es at n=0 (both = base; sanity)", 0.0)
contrast("warm", "s_n64", "es", "s_n512", "     retrieval only (64 eps) - es (512 eps)", 0.0)
print("\nG2:")
contrast("warm_g2", "s_n512", "warm", "s_n512", "G2 warm_g2 - warm (n=512)", 0.05)
contrast("warm_g2", "s_n128", "warm", "s_n128", "   warm_g2 - warm (n=128)", 0.05)
contrast("snes_fix", "s_n256", "es", "s_n256", "G2 snes_fix - es (n=256)", 0.05)
contrast("snes_fix", "s_n512", "es", "s_n512", "G2 snes_fix - es (n=512)", 0.05)
contrast("warm_sonly", "s_n512", "warm", "s_n512", "G2 warm_sonly - warm (n=512, button-press)", 0.15)
contrast("es_sonly", "s_n512", "es", "s_n512", "   es_sonly - es (n=512, button-press)", 0.0)
if "snes_fix" in set(df.cond): print(df[df.cond == "snes_fix"][["family", "seed", "sig"]].to_string())
print("\nG3:")
contrast("warm_g2_mix", "s_n512", "warm_g2", "s_n512", "G3 warm_g2_mix - warm_g2 (n=512)", 0.05)
contrast("warm_g2_sonly", "s_n512", "warm_g2", "s_n512", "   warm_g2_sonly - warm_g2 (n=512)", 0.05)
contrast("warm_g2_mix", "s_n512", "warm_g2_sonly", "s_n512", "   warm_g2_mix - warm_g2_sonly (n=512)", 0.0)
print("\nG4:")
contrast("warm_g2", "s_n512", "warm_g2_shuf", "s_n512", "G4 warm_g2 - warm_g2_shuf (n=512)", 0.10)
contrast("warm_g3", "s_n512", "warm_g2", "s_n512", "G4 warm_g3 - warm_g2 (n=512)", 0.05)
contrast("warm_g3", "s_n64", "warm_g2", "s_n64", "   warm_g3 - warm_g2 (n=64, retrieval only)", 0.0)
