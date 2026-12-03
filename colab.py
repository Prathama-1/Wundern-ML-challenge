# =============================================================================
# Wunder Fund "Alpha Connectome" — Colab notebook, step 1: SETUP + EXPLORATION
# =============================================================================
# How to use:
#   * Open a new Colab notebook (Runtime > Change runtime type > A100 or L4,
#     and turn ON "High-RAM" if offered).
#   * Each block starting with "# %% CELL N" is ONE Colab cell. Copy-paste them
#     one at a time, in order, and run.
#   * Everything lives on Colab's local disk (/content), NOT on your PC.
#     No Google Drive needed.
#   * Run the cells in order and record each cell's findings in notes/.
#
# Starterpack size: ~33.7 GB (tar.gz). The download streams straight into tar,
# so the archive itself is never stored — you need ~40-45 GB free on /content.
# =============================================================================


# %% CELL 1 — Check the machine (GPU, RAM, disk)
# What it does: shows what Colab gave you. You need >= 45 GB free disk on /content.
import shutil, subprocess, os, time

def sh(cmd):
    """Run a shell command and stream its output live (works in Colab)."""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    p.wait()
    if p.returncode != 0:
        print(f"\n[command exited with code {p.returncode}]")
    return p.returncode

sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("free -g")
sh("nproc")
total, used, free = shutil.disk_usage("/content")
print(f"\n/content disk: total {total/1e9:.0f} GB, free {free/1e9:.0f} GB")
print("OK to download" if free > 45e9 else "!!! NOT ENOUGH DISK — free up space before continuing")


# %% CELL 2 — Download + extract the starterpack (streaming, ~34 GB)
# What it does: downloads and unpacks in one go. Takes a few minutes to ~30 min
# depending on Colab's bandwidth. Re-run this cell in every NEW Colab session
# (Colab's local disk is wiped when the runtime is recycled).
DATA_ROOT = "/content"
PACK = f"{DATA_ROOT}/wnn_connectome_starterpack"
URL = "https://files.wundernn.io/wnn_connectome_starterpack.tar.gz"

if os.path.exists(f"{PACK}/datasets/train.parquet"):
    print("Starterpack already present, skipping download.")
else:
    t0 = time.time()
    # get_ipython().system shows curl's live progress bar in Colab
    get_ipython().system(f"cd {DATA_ROOT} && curl -L --fail --retry 5 -# '{URL}' | tar -xz")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min")
    print("train.parquet present:", os.path.exists(f"{PACK}/datasets/train.parquet"))
sh(f"du -sh {PACK}/* {PACK}/datasets/* {PACK}/baseline/*")


# %% CELL 3 — Print the starterpack's text files
# What it does: prints README / METRIC / utils / baseline code so you can read
# them in one place. Also lists the docs/ folder (prints any text files in it).
for rel in ["README.md", "METRIC.md", "requirements.txt", "utils.py",
            "baseline/README.md", "baseline/solution.py"]:
    path = f"{PACK}/{rel}"
    print("=" * 30, rel, "=" * 30)
    if os.path.exists(path):
        print(open(path, encoding="utf-8", errors="replace").read())
    else:
        print("missing")
print("=" * 30, "docs/ listing", "=" * 30)
sh(f"ls -laR {PACK}/docs")
for root, _, files in os.walk(f"{PACK}/docs"):
    for fn in files:
        if fn.endswith((".md", ".txt", ".py")):
            print("=" * 30, os.path.join(root, fn), "=" * 30)
            print(open(os.path.join(root, fn), encoding="utf-8", errors="replace").read())


# %% CELL 4 — Install packages
# What it does: installs only what we need right now. We do NOT blindly install the
# full requirements.txt in Colab (it could downgrade Colab's torch/CUDA build).
sh("pip install -q pyarrow onnxruntime polars")
import pyarrow, onnxruntime, polars, numpy as np
print("pyarrow", pyarrow.__version__, "| onnxruntime", onnxruntime.__version__,
      "| polars", polars.__version__, "| numpy", np.__version__)


# %% CELL 5 — Parquet structure: schema, row groups, column order
# What it does: confirms 1 row group = 1 sequence and the 112-feature order.
import pyarrow.parquet as pq
TRAIN = f"{PACK}/datasets/train.parquet"
VALID = f"{PACK}/datasets/valid.parquet"
MASK = f"{PACK}/datasets/valid_mask.parquet"

for name, path in [("train", TRAIN), ("valid", VALID), ("mask", MASK)]:
    pf = pq.ParquetFile(path)
    md = pf.metadata
    print(f"{name}: {md.num_row_groups} row groups, {md.num_rows:,} rows, "
          f"{md.num_columns} cols, rows/group={md.row_group(0).num_rows}, "
          f"file {os.path.getsize(path)/1e9:.1f} GB")

cols = pq.ParquetFile(TRAIN).schema_arrow.names
META = ["seq_ix", "step_in_seq", "need_prediction", "is_scored"]
FEATS = [c for c in cols if c not in META + ["t0", "t1"]]
print("\nn features:", len(FEATS))
print("first 12:", FEATS[:12])
print("last 10:", FEATS[-10:])

# expected order from the Data overview page
exp = []
for inst in ["i0", "i1"]:
    exp += [f"{inst}_p{k}" for k in range(22)] + [f"{inst}_v{k}" for k in range(22)]
    exp += [f"{inst}_dp{k}" for k in range(4)] + [f"{inst}_dv{k}" for k in range(4)]
exp += [f"a{k}" for k in range(8)]
print("Feature order matches docs:", FEATS == exp)
print(pq.ParquetFile(TRAIN).schema_arrow)


# =============================================================================
# From here on, every cell is SELF-CONTAINED: it re-imports what it needs, so it
# still works if Colab restarts the runtime (which wipes all variables).
# =============================================================================


# %% CELL 6 — Targets + mask stats (memory-light: only reads target/mask columns)
# What it does: target distribution, clipping, how much |y|-weight is in big moves,
# t0/t1 relationship, and how the validation scoring mask is laid out.
# Peak RAM ~6 GB.
import os, sys, gc, numpy as np, pyarrow.parquet as pq
PACK = "/content/wnn_connectome_starterpack"; sys.path.insert(0, PACK)
from utils import weighted_pearson
TRAIN, VALID = f"{PACK}/datasets/train.parquet", f"{PACK}/datasets/valid.parquet"
L, WARM = 20_000, 99

def ram():
    return os.popen("free -g | awk '/Mem/{print $3\"/\"$2\" GB used\"}'").read().strip()

def describe(name, y):
    """y: 1-D float32 array of targets on need_prediction rows."""
    n = len(y)
    w = np.abs(np.clip(y, -2, 2))
    total = w.sum(dtype=np.float64)
    k1, k10 = int(0.01 * n), int(0.10 * n)
    part = np.partition(w, [n - k10, n - k1])
    top1 = part[n - k1:].sum(dtype=np.float64) / total
    top10 = part[n - k10:].sum(dtype=np.float64) / total
    del part, w
    print(f"{name}: mean {y.mean(dtype=np.float64):+.5f}  std {y.std(dtype=np.float64):.5f}  "
          f"min {y.min():.3f}  max {y.max():.3f}  NaN {int(np.isnan(y).sum())}")
    print(f"     |y|>2 (gets clipped): {(np.abs(y) > 2).mean()*100:.3f}%   "
          f"exactly 0: {(y == 0).mean()*100:.2f}%")
    print(f"     percentiles 0.1/1/5/25/50/75/95/99/99.9: "
          f"{np.round(np.percentile(y, [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]), 4).tolist()}")
    print(f"     share of total |y| weight in top 1% rows: {top1*100:.1f}%   top 10%: {top10*100:.1f}%")

# ---- train targets ----
n_seq = pq.ParquetFile(TRAIN).metadata.num_row_groups
tt = pq.read_table(TRAIN, columns=["t0", "t1"])
print("loaded train targets |", ram())
ys = {}
for k in ["t0", "t1"]:
    y = tt[k].to_numpy().reshape(n_seq, L)[:, WARM:].ravel()   # need_prediction rows only
    describe(k, y)
    ys[k] = y[::5].copy()                                      # 20% subsample for t0-vs-t1
    del y; gc.collect()
del tt; gc.collect()
print("corr(t0, t1) plain Pearson:", np.corrcoef(ys["t0"], ys["t1"])[0, 1].round(4))
print("WP if t1 were used as a prediction of t0:", round(weighted_pearson(ys["t0"], ys["t1"]), 4))
print("WP if t0 were used as a prediction of t1:", round(weighted_pearson(ys["t1"], ys["t0"]), 4))
del ys; gc.collect()

# ---- valid scoring mask ----
va = pq.read_table(VALID, columns=["is_scored", "t0", "t1"])
nv = pq.ParquetFile(VALID).metadata.num_row_groups
sc = va["is_scored"].to_numpy().reshape(nv, L)
vt = np.stack([va["t0"].to_numpy(), va["t1"].to_numpy()], -1).reshape(nv, L, 2)
del va
print(f"\nvalid: scored rows {sc.sum():,} = {sc.mean()*100:.2f}% of all rows, "
      f"{sc[:, WARM:].mean()*100:.2f}% of need_prediction rows")
print("any scored warm-up rows?", bool(sc[:, :WARM].any()))
print("scored rows per 1000-step bucket:", sc.reshape(nv, 20, 1000).sum((0, 2)).tolist())
per_seq = sc.sum(1)
print(f"scored rows per sequence: min {per_seq.min()}, median {np.median(per_seq):.0f}, "
      f"max {per_seq.max()}, sequences with 0 scored: {(per_seq == 0).sum()}")
runs = (np.diff(sc.astype(np.int8), axis=1) == 1).sum(1) + sc[:, 0]
print(f"contiguous scored blocks per sequence: median {np.median(runs):.0f}, max {runs.max()}"
      f"  (avg block length {per_seq.sum() / max(runs.sum(), 1):.1f} rows)")
# Are scored rows special? (FAQ: mask is 'a selected subset of moments')
need = np.zeros((nv, L), bool); need[:, WARM:] = True
for j, k in enumerate(["t0", "t1"]):
    a = np.abs(np.clip(vt[..., j], -2, 2))
    print(f"{k}: mean |y| scored {a[sc].mean():.4f} vs unscored {a[need & ~sc].mean():.4f}")
del sc, vt, need; gc.collect()
print(ram())


# %% CELL 6b — Are targets discrete? How persistent? What decides is_scored?
# What it does: (1) value counts of t0/t1 on a 300-sequence train sample,
# (2) how often the target repeats / autocorrelation, (3) joint t0-t1 table,
# (4) tests whether valid's is_scored lines up with market events.
# Peak RAM ~4 GB, a few minutes.
import sys, gc, numpy as np, pandas as pd, pyarrow.parquet as pq
PACK = "/content/wnn_connectome_starterpack"; sys.path.insert(0, PACK)
from utils import FEATURE_COLUMNS as FEATS
TRAIN, VALID = f"{PACK}/datasets/train.parquet", f"{PACK}/datasets/valid.parquet"
L, WARM = 20_000, 99

pf = pq.ParquetFile(TRAIN)
rg = list(range(0, pf.metadata.num_row_groups, 35))[:300]          # spread-out sample
t = pf.read_row_groups(rg, columns=["t0", "t1"])
T = np.stack([t["t0"].to_numpy(), t["t1"].to_numpy()], -1).reshape(len(rg), L, 2)[:, WARM:]
del t
for j, k in enumerate(["t0", "t1"]):
    v, c = np.unique(T[..., j], return_counts=True)
    o = np.argsort(-c)
    print(f"\n{k}: {len(v):,} unique values in {T[..., j].size:,} rows; "
          f"top 25 values cover {c[o[:25]].sum() / c.sum() * 100:.1f}% of rows")
    print(pd.DataFrame({"value": v[o[:25]], "share_%": (c[o[:25]] / c.sum() * 100).round(2)})
          .to_string(index=False))
    print(f"{k}: equals previous row's value {(T[:, 1:, j] == T[:, :-1, j]).mean() * 100:.1f}% of the time")
    y = np.clip(T[..., j], -2, 2)
    print("   autocorrelation (clipped) at lag 1/5/20/100/1000:",
          [round(np.corrcoef(y[:, l:].ravel(), y[:, :-l].ravel())[0, 1], 3) for l in [1, 5, 20, 100, 1000]])

df = pd.DataFrame({"t0": T[..., 0].ravel().round(3), "t1": T[..., 1].ravel().round(3)})
top0, top1 = df.t0.value_counts().index[:8], df.t1.value_counts().index[:8]
sub = df[df.t0.isin(top0) & df.t1.isin(top1)]
print(f"\njoint table of the 8 most common values (% of all rows; covers {len(sub)/len(df)*100:.1f}% of rows):")
print((pd.crosstab(sub.t0, sub.t1) / len(df) * 100).round(2).to_string())
del T, df, sub; gc.collect()

# ---- is_scored vs market events (every 10th valid sequence) ----
pv = pq.ParquetFile(VALID)
G = {"i0_price": slice(0, 22), "i0_vol": slice(22, 44), "i0_trade": slice(44, 52),
     "i1_all": slice(52, 104), "a_all": slice(104, 112)}
cnt = {}
col_scored = np.zeros(112); col_unscored = np.zeros(112); n_s = n_u = 0
per_seq = []
for g in range(0, pv.metadata.num_row_groups, 10):
    tb = pv.read_row_group(g, columns=["is_scored", *FEATS, "t0"])
    X = np.column_stack([tb[c].to_numpy() for c in FEATS])
    sc = tb["is_scored"].to_numpy()[WARM:]
    ch = np.zeros_like(X, dtype=bool); ch[1:] = X[1:] != X[:-1]
    ch = ch[WARM:]; Xw = X[WARM:]
    ev = {f"{k} changed": ch[:, s].any(1) for k, s in G.items()}
    ev["i0 trade-volume nonzero"] = (Xw[:, 48:52] != 0).any(1)
    ev["nothing changed"] = ~ch.any(1)
    ev["t0 == 0"] = tb["t0"].to_numpy()[WARM:] == 0
    for k, e in ev.items():
        a = cnt.setdefault(k, np.zeros(4))
        a += [e.sum(), (e & sc).sum(), sc.sum(), len(sc)]
    col_scored += ch[sc].sum(0); col_unscored += ch[~sc].sum(0)
    n_s += sc.sum(); n_u += (~sc).sum()
    per_seq.append((sc.sum(), ch[:, 0:22].any(1).sum(), ch[:, 44:52].any(1).sum()))
print("\nP(scored | event) vs P(scored | no event), and P(event | scored):")
for k, (ne, nes, ns, n) in cnt.items():
    print(f"  {k:26s} P(s|e)={nes/ne*100:6.2f}%  P(s|~e)={(ns-nes)/(n-ne)*100:6.2f}%  "
          f"P(e|s)={nes/ns*100:6.2f}%  P(e)={ne/n*100:6.2f}%")
lift = (col_scored / n_s) / np.maximum(col_unscored / n_u, 1e-9)
top = np.argsort(-lift)[:12]
print("\ncolumns whose change is most over-represented on scored rows (lift = P(change|scored)/P(change|unscored)):")
for i in top:
    print(f"  {FEATS[i]:8s} lift {lift[i]:6.2f}   changes on {col_scored[i]/n_s*100:5.1f}% of scored rows")
ps = np.array(per_seq, float)
print("\nacross sequences: corr(#scored, #i0 price changes) =", np.corrcoef(ps[:, 0], ps[:, 1])[0, 1].round(3),
      " corr(#scored, #i0 trade changes) =", np.corrcoef(ps[:, 0], ps[:, 2])[0, 1].round(3))


# %% CELL 6c — Decode the targets + what drives is_scored
# Hypothesis A: each sequence has a unit u; t = integer * u.
# Hypothesis B: t0+t1 ~ -(cost, known now), D=(t0-t1)/2 ~ future move at horizon H.
#   NOTE (cell 7): price-like features are rank-gaussianised, not real prices, so we
#   can't build bid/ask/mid. Instead we correlate with every feature / feature change.
# Hypothesis C: is_scored is linked to i1 moves or to (future) target changes.
# ~100 train + ~100 valid sequences, peak RAM ~3 GB, a few minutes.
import sys, gc, numpy as np, pandas as pd, pyarrow.parquet as pq
from collections import Counter
PACK = "/content/wnn_connectome_starterpack"; sys.path.insert(0, PACK)
from utils import FEATURE_COLUMNS as FEATS
TRAIN, VALID = f"{PACK}/datasets/train.parquet", f"{PACK}/datasets/valid.parquet"
L, WARM = 20_000, 99
H_LIST = [1, 5, 20, 50, 100, 200, 300, 500, 1000, 2000]
NF = len(FEATS)

def colcorr(A, b):
    """Pearson corr of each column of A with vector b (nan-safe for constant columns)."""
    A = A - A.mean(0); b = b - b.mean()
    den = np.sqrt((A ** 2).sum(0) * (b ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (A * b[:, None]).sum(0) / den, np.nan)

pf = pq.ParquetFile(TRAIN)
rows, pair_cnt, sum_cnt = [], Counter(), Counter()
c_sum_lvl, c_D_lvl = [], []                 # corr of S / D with current feature levels
c_D_fut = {h: [] for h in H_LIST}           # corr of D with future change of each feature
for g in list(range(0, pf.metadata.num_row_groups, 106))[:100]:
    tb = pf.read_row_group(g, columns=[*FEATS, "t0", "t1"])
    X = np.column_stack([tb[c].to_numpy() for c in FEATS]).astype(np.float64)[WARM:]
    t0 = tb["t0"].to_numpy().astype(np.float64)[WARM:]
    t1 = tb["t1"].to_numpy().astype(np.float64)[WARM:]
    a = np.abs(np.concatenate([t0, t1])); a = a[a > 1e-6]
    u = a.min()
    kk = np.concatenate([t0, t1]) / u
    fit = np.mean(np.abs(kk - np.round(kk)) < 1e-3)
    k0, k1 = np.round(t0 / u).astype(int), np.round(t1 / u).astype(int)
    rows.append(dict(seq=g, unit=u, int_fit=fit, max_abs_k=int(np.abs(np.concatenate([k0, k1])).max()),
                     share_zero_t0=np.mean(t0 == 0)))
    pair_cnt.update(zip(k0[::3], k1[::3]))
    sum_cnt.update((k0 + k1)[::3])
    S, D = t0 + t1, (t0 - t1) / 2
    c_sum_lvl.append(colcorr(X, S)); c_D_lvl.append(colcorr(X, D))
    for h in H_LIST:
        c_D_fut[h].append(colcorr(X[h:] - X[:-h], D[:-h]))
    del X, tb

df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("per-sequence summary (first 15):")
print(df.head(15).round(6).to_string(index=False))
print("\nacross 100 sequences:")
print(df.drop(columns="seq").describe().T[["mean", "min", "50%", "max"]].round(4).to_string())
print(f"\n{df.unit.round(6).nunique()} distinct units; most common:",
      df.unit.round(6).value_counts().head(15).to_dict())
tot = sum(pair_cnt.values())
print("\nmost common (t0, t1) pairs in integer units:",
      [(p, round(c / tot * 100, 2)) for p, c in pair_cnt.most_common(15)])
tot = sum(sum_cnt.values())
print("t0+t1 in units:", [(k, round(c / tot * 100, 2)) for k, c in sorted(sum_cnt.items()) if c / tot > 0.001])

def top(c, n=8):
    m = np.nanmedian(np.array(c), 0)
    o = np.argsort(-np.abs(np.nan_to_num(m)))[:n]
    return [(FEATS[i], round(float(m[i]), 3)) for i in o]
print("\nS=t0+t1 vs CURRENT feature level, top |median corr|:", top(c_sum_lvl))
print("D=(t0-t1)/2 vs CURRENT feature level, top |median corr|:", top(c_D_lvl))
print("\nD vs FUTURE change X[t+H]-X[t], best feature per horizon (median corr over seqs):")
for h in H_LIST:
    print(f"  H={h:5d}:", top(c_D_fut[h], 4))

# ---- what drives is_scored? (valid) ----
def recent(e, k):          # event in the last k rows (incl. current)
    r = e.copy()
    for j in range(1, k + 1): r[j:] |= e[:-j]
    return r
def upcoming(e, k):        # event in the next k rows (incl. current)
    r = e.copy()
    for j in range(1, k + 1): r[:-j] |= e[j:]
    return r

pv = pq.ParquetFile(VALID)
stats = {}
for g in list(range(0, pv.metadata.num_row_groups, 19))[:100]:
    tb = pv.read_row_group(g, columns=["is_scored", *FEATS[0:22], *FEATS[52:74], "t0", "t1"])
    P0 = np.column_stack([tb[c].to_numpy() for c in FEATS[0:22]])
    P1 = np.column_stack([tb[c].to_numpy() for c in FEATS[52:74]])
    sc = tb["is_scored"].to_numpy()
    t0 = tb["t0"].to_numpy()
    def changed(P):
        c = np.zeros(len(P), bool); c[1:] = (P[1:] != P[:-1]).any(1); return c
    c0, c1 = changed(P0), changed(P1)
    tc = np.zeros(L, bool); tc[1:] = t0[1:] != t0[:-1]
    ev = {
        "i0 price-like changed": c0,
        "i1 price-like changed": c1,
        "i1 changed AND i0 not": c1 & ~c0,
        "i1 price changed in last 5 rows": recent(c1, 5),
        "i1 price changed in last 20 rows": recent(c1, 20),
        "i1 price changes in next 5 rows": upcoming(c1, 5),
        "i0 price changed in last 5 rows": recent(c0, 5),
        "i0 price changes in next 5 rows": upcoming(c0, 5),
        "t0 value changes at this row": tc,
        "t0 changes in next 5 rows": upcoming(tc, 5),
        "t0 changed in last 5 rows": recent(tc, 5),
    }
    s = sc[WARM:]
    for k, e in ev.items():
        e = e[WARM:]
        st = stats.setdefault(k, np.zeros(4))
        st += [e.sum(), (e & s).sum(), s.sum(), len(s)]
print("\nP(scored|event)  P(scored|no event)  lift  P(event|scored)  P(event):")
for k, (ne, nes, ns, n) in stats.items():
    pe = nes / ne if ne else np.nan
    pn = (ns - nes) / (n - ne) if n - ne else np.nan
    print(f"  {k:33s} {pe*100:6.2f}%  {pn*100:6.2f}%  {pe/pn if pn else np.nan:5.2f}  "
          f"{nes/ns*100:6.2f}%  {ne/n*100:6.2f}%")


# %% CELL 7 — Look at one sequence's features
# What it does: scales/NaNs of features, and checks the docs' warning that
# p0..p10 are NOT sorted price levels.
import sys, numpy as np, pyarrow.parquet as pq
PACK = "/content/wnn_connectome_starterpack"; sys.path.insert(0, PACK)
from utils import FEATURE_COLUMNS as FEATS
TRAIN = f"{PACK}/datasets/train.parquet"
seq = pq.ParquetFile(TRAIN).read_row_group(0).to_pandas()
print("one sequence shape:", seq.shape, "| seq_ix:", seq.seq_ix.unique())
X = seq[FEATS].to_numpy(np.float32)
print("NaN count:", np.isnan(X).sum(), "| inf count:", np.isinf(X).sum())
stats = seq[FEATS].describe().T[["mean", "std", "min", "max"]]
print(stats.round(4).to_string())

bid = seq[[f"i0_p{k}" for k in range(11)]].to_numpy()
ask = seq[[f"i0_p{k}" for k in range(11, 22)]].to_numpy()
print("\ni0 bid prices sorted descending in every row?", bool((np.diff(bid, axis=1) <= 0).all()))
print("i0 ask prices sorted ascending in every row?", bool((np.diff(ask, axis=1) >= 0).all()))
print("max bid < min ask in every row?", bool((bid.max(1) < ask.min(1)).all()))
print("\nfirst 3 rows of i0 prices:\n", seq[[f"i0_p{k}" for k in range(22)]].head(3).round(4).to_string())


# %% CELL 8 — Run the official baseline on validation (long: row-by-row on CPU)
# What it does: reproduces the 0.617052 baseline score and measures speed.
# Expect roughly 20-60 min for 37M rows. You can skip this for now and come back.
import os, time
PACK = "/content/wnn_connectome_starterpack"
os.chdir(PACK)
start = time.time()
get_ipython().system("python baseline/solution.py --validation datasets/valid.parquet")
el = time.time() - start
print(f"\nwall time {el/60:.1f} min  ->  {el/37.46e6*1e6:.1f} microseconds per row "
      f"(test budget: ~91 us/row for 39.4M rows in 60 min, on the scorer's 1 vCPU)")
