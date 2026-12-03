# =============================================================================
# Wunder Fund "Alpha Connectome" — Colab notebook, step 2: TRAIN A GRU -> ONNX -> ZIP
# =============================================================================
# Runtime: GPU (L4 or A100) **with High-RAM**. Copy each "# %% CELL N" block into
# its own Colab cell and run in order.
#
# After a runtime restart: re-run CELL 1 (config + all definitions), then continue
# from where you were. Data on /content survives a restart, but NOT a new session.
#
# Pipeline:
#   CELL 2  download starterpack (skip if present)           ~10-30 min, once per session
#   CELL 3  build float32 memmap cache on /content/cache     ~10-20 min, once per session
#   CELL 4  quick smoke test (300 sequences, 1 epoch)        ~3-5 min
#   CELL 4e smoke test of CELL 5e's 4-head model incl. ONNX export check   ~4 min
#   CELL 5  full training run, best checkpoint by valid WP   ~30-90 min
#   CELL 5b optional: same config on train + valid 300.. (valid 0..299 held out)  ~45 min
#   CELL 5c optional: 5b + per-sequence running statistics as inputs (448 inputs) + 2-GRU ensemble  ~45 min
#   CELL 5d optional: 5b + 2-GRU ensemble only (raw+delta)                          ~55 min
#   CELL 5e optional: #4's model + 4 averaged heads + 8 epochs                      ~65 min
#   CELL 5f optional: #4's model with i1_boost 3.0 (stronger mask-like loss weight)  ~50 min
#   CELL 5g optional: #4's model + LayerNorms + input skip to the head (public write-ups)  ~55 min
#   CELL 6  export ONNX + solution.py + verify vs PyTorch    ~2 min
#   CELL 7  official step-by-step scorer on 20 valid seqs + speed vs baseline  ~5 min
#   CELL 7c diagnostic: does the model know each sequence's target unit?   ~3 min
#   CELL 8  zip the submission (only for runs you will upload)              seconds  (always the LAST cell)
# =============================================================================


# %% CELL 1 — Config + all definitions (re-run after any restart)
import os, sys, json, time, math, gc, shutil, threading, queue, random, importlib.util
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
import torch, torch.nn as nn, torch.nn.functional as F

PACK = "/content/wnn_connectome_starterpack"
CACHE = "/content/cache"
RUNS = "/content/runs"
TRAIN_PQ, VALID_PQ = f"{PACK}/datasets/train.parquet", f"{PACK}/datasets/valid.parquet"
os.makedirs(CACHE, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
L, WARM, NF = 20_000, 99, 112
I1_PRICE = slice(52, 74)          # i1 price-like columns in the 112-feature state

CFG = dict(
    seed=42,
    n_train_seq=None,       # None = all cached train sequences; small number for a quick test
    features="raw+delta",   # "raw" (112 inputs) or "raw+delta" (224: x_t and x_t - x_{t-1})
    hidden=128, layers=2, dropout=0.0,     # final: h128 (~34 min est. on the platform); h96 = run #3 config (~27 min)
    act="gelu", inp_layer=True, head="mlp",   # Linear+GELU in, GRU, MLP head (best config so far)
    engine="onnx",          # "onnx" or "numpy" (numpy needs act="relu" and features="raw")
    batch=128,              # sequences per batch (RAM: ~1.2 GB per 128 seqs, x3 for prefetch)
    chunk=1000,             # truncated-BPTT length; hidden state is carried across chunks
    epochs=6, lr=1e-3, weight_decay=1e-4, grad_clip=1.0,
    loss="wmse",            # "wmse" = |y|-weighted MSE on clipped y (same weights as metric); "wcorr"
    i1_boost=1.0,           # extra loss weight on rows within 20 rows after an i1 price change (0 = off)
)
# run name follows the config automatically, so each config gets its own folder
CFG["run"] = (f"{CFG['engine']}_{'lean' if not CFG['inp_layer'] else 'mlp'}_h{CFG['hidden']}_l{CFG['layers']}"
              f"_{CFG['features'].replace('+', '')}_e{CFG['epochs']}")


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


FEATURE_MULT = {"raw": 1, "raw+delta": 2, "raw+delta+stats": 4}


def n_inputs(cfg):
    return NF * FEATURE_MULT[cfg["features"]]


def make_inputs(x, cfg):
    """x: (B, T, 112) float32 tensor of sequences that START at step 0.
    raw+delta+stats adds per-sequence running statistics (the target unit is fixed per sequence):
    mean of x since step 0, and log(1e-3 + mean |delta| since step 0). solution.py computes the same row by row."""
    f = cfg["features"]
    if f == "raw":
        return x
    d = torch.zeros_like(x)
    d[:, 1:] = x[:, 1:] - x[:, :-1]
    if f == "raw+delta":
        return torch.cat([x, d], -1)
    assert f == "raw+delta+stats", f
    t = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=torch.float64)[None, :, None]
    m = torch.cumsum(x.double(), 1).div_(t).float()
    a = torch.cumsum(d.abs().double(), 1).div_(t).add_(1e-3).log_().float()
    return torch.cat([x, d, m, a], -1)


def loss_weights(x, y, cfg):
    """Clipped targets and per-element weights (B, T, 2). Warm-up rows get weight 0."""
    yc = y.clamp(-2, 2)
    w = yc.abs()
    w[:, :WARM] = 0
    if cfg.get("i1_boost", 0) > 0:
        ch = torch.zeros(x.shape[:2], device=x.device)
        ch[:, 1:] = (x[:, 1:, I1_PRICE] != x[:, :-1, I1_PRICE]).any(-1).float()
        recent = F.max_pool1d(F.pad(ch[:, None], (19, 0)), 20, 1)[:, 0]   # causal 20-row window
        w = w * (1 + cfg["i1_boost"] * recent[..., None])
    return yc, w


class MultiHead(nn.Module):
    """K MLP heads (Linear(H,H)+act+Linear(H,2)) on the same GRU output, each trained with its own loss.
    Inference uses their mean, folded EXACTLY into one Linear(H, K*H) -> act -> MatMul(K*H, 2) (2 ONNX nodes)."""
    def __init__(self, hidden, k, A):
        super().__init__()
        self.k, self.H = k, hidden
        self.l1 = nn.Linear(hidden, k * hidden)            # rows k*H .. (k+1)*H-1 = head k's first layer
        self.act = A()
        bound = 1 / math.sqrt(hidden)                      # same init as nn.Linear(hidden, 2)
        self.W2 = nn.Parameter(torch.empty(k, hidden, 2).uniform_(-bound, bound))
        self.b2 = nn.Parameter(torch.empty(k, 2).uniform_(-bound, bound))

    def forward(self, o, split=False):
        z = self.act(self.l1(o))                           # (..., K*H)
        if split:                                          # per-head predictions (K, B, T, 2); o is (B, T, H)
            zk = z.reshape(o.shape[0], o.shape[1], self.k, self.H)
            return torch.einsum("btkh,khc->kbtc", zk, self.W2) + self.b2.view(self.k, 1, 1, 2)
        return z @ (self.W2.reshape(self.k * self.H, 2) / self.k) + self.b2.mean(0)


class Net(nn.Module):
    """[optional Linear+act] -> GRU -> head ("mlp" = Linear+act+Linear, "linear" = one Linear; heads>1 = MultiHead).
    norm=True (as in the strongest public Wunder RNN-challenge GRU): Linear -> LayerNorm before the GRU (no act) and
    LayerNorm on the head input. skip=S>0 (as in the 11th-place and Predictorium LSTM write-ups): Linear(inputs -> S)
    of the CURRENT row concatenated to the GRU output before the head."""
    def __init__(self, n_in, hidden, layers, dropout=0.0, act="gelu", inp_layer=True, head="mlp", heads=1,
                 norm=False, skip=0):
        super().__init__()
        A = nn.GELU if act == "gelu" else nn.ReLU
        self.heads = heads
        if inp_layer:
            self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.LayerNorm(hidden) if norm else A())
        else:
            self.inp = nn.Identity()
        self.gru = nn.GRU(hidden if inp_layer else n_in, hidden, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.skip = nn.Linear(n_in, skip) if skip else None
        hin = hidden + skip
        if heads > 1:
            assert head == "mlp" and not norm and not skip, "multi-head needs head='mlp', no norm/skip"
            self.head = MultiHead(hidden, heads, A)
        elif head == "mlp":
            self.head = nn.Sequential(*([nn.LayerNorm(hin)] if norm else []),
                                      nn.Linear(hin, hidden), A(), nn.Linear(hidden, 2))
        else:                                  # plain nn.Linear when norm is off (keeps old checkpoints/numpy export)
            self.head = nn.Sequential(nn.LayerNorm(hin), nn.Linear(hin, 2)) if norm else nn.Linear(hin, 2)

    def forward(self, x, h, split=False):
        o, h = self.gru(self.inp(x), h)
        if self.skip is not None:
            o = torch.cat([o, self.skip(x)], -1)
        if split and self.heads > 1:
            return self.head(o, split=True), h
        return self.head(o), h


class Ens(nn.Module):
    """K independent Nets trained in the same data pass (each with its own loss); output = mean of the members.
    The hidden state is the members' states concatenated on the last dim: (layers, B, K * hidden)."""
    def __init__(self, k, *args, **kw):
        super().__init__()
        self.m = nn.ModuleList([Net(*args, **kw) for _ in range(k)])
        self.H = args[1]

    def forward(self, x, h, split=False):
        hs = [None] * len(self.m) if h is None else [t.contiguous() for t in torch.split(h, self.H, dim=-1)]
        outs = [m(x, hk) for m, hk in zip(self.m, hs)]
        ps, h = [o[0] for o in outs], torch.cat([o[1] for o in outs], -1)
        return (ps, h) if split else (sum(ps) / len(ps), h)


def h_width(cfg):
    return cfg["hidden"] * cfg.get("members", 1)


def build_net(cfg):
    args = (n_inputs(cfg), cfg["hidden"], cfg["layers"], cfg["dropout"])
    kw = dict(act=cfg.get("act", "gelu"), inp_layer=cfg.get("inp_layer", True), head=cfg.get("head", "mlp"),
              heads=cfg.get("heads", 1), norm=cfg.get("norm", False), skip=cfg.get("skip", 0))
    k = cfg.get("members", 1)
    return Net(*args, **kw) if k == 1 else Ens(k, *args, **kw)


def wmse(p, y, w):
    return (w * (p - y) ** 2).sum() / w.sum().clamp_min(1e-8)


def wcorr(p, y, w):
    out = 0.0
    for k in range(2):
        ww, yy, pp = w[..., k], y[..., k], p[..., k]
        W = ww.sum().clamp_min(1e-8)
        my, mp = (ww * yy).sum() / W, (ww * pp).sum() / W
        cov = (ww * (yy - my) * (pp - mp)).sum() / W
        vy, vp = (ww * (yy - my) ** 2).sum() / W, (ww * (pp - mp) ** 2).sum() / W
        out = out + cov / torch.sqrt(vy * vp + 1e-12)
    return -out / 2


from concurrent.futures import ThreadPoolExecutor
_POOL = ThreadPoolExecutor(8)


class SeqReader:
    """Reads whole sequences from a .npy cache file with large parallel preads.
    (Indexing a memmap faults pages in small pieces, which ran at ~40 MB/s on Colab's disk.)"""
    def __init__(self, path):
        a = np.load(path, mmap_mode="r")
        self.shape, self.dtype, self.off = a.shape, a.dtype, a.offset
        self.nbytes = int(np.prod(a.shape[1:])) * a.dtype.itemsize
        self.tdtype = torch.from_numpy(np.zeros(0, a.dtype)).dtype
        self.fd = os.open(path, os.O_RDONLY)
        del a

    def __len__(self):
        return self.shape[0]

    def take(self, g, pin=True, into=None):
        t = torch.empty((len(g),) + tuple(self.shape[1:]), dtype=self.tdtype, pin_memory=pin) if into is None else into
        out = t.numpy()

        def one(j):
            mv = memoryview(out[j]).cast("B")
            pos, done = self.off + int(g[j]) * self.nbytes, 0
            while done < self.nbytes:
                n = os.preadv(self.fd, [mv[done:]], pos + done)
                if n <= 0:
                    raise IOError(f"short read at seq {g[j]}")
                done += n
        list(_POOL.map(one, range(len(g))))
        return t


class Combo:
    """Train SeqReader followed by extra in-RAM sequences (valid seqs used for training).
    Index i < len(reader) reads train seq i; index len(reader) + j is extra[j]."""
    def __init__(self, reader, extra):
        self.r, self.e, self.n = reader, extra, len(reader)

    def __len__(self):
        return self.n + len(self.e)

    def take(self, g, pin=True):
        g = np.asarray(g)
        assert np.all(np.diff(g) >= 0), "Combo.take needs sorted indices"
        k = int((g < self.n).sum())                    # sorted, so train indices come first
        t = torch.empty((len(g),) + tuple(self.r.shape[1:]), dtype=self.r.tdtype, pin_memory=pin)
        if k:
            self.r.take(g[:k], into=t[:k])
        if k < len(g):
            t[k:].numpy()[...] = self.e[g[k:] - self.n]
        return t


def take(a, g):
    if isinstance(a, (SeqReader, Combo)):
        return a.take(g)
    return torch.from_numpy(np.ascontiguousarray(a[g])).pin_memory()


def timed(gen, acc):
    """Wraps a generator; adds the seconds spent waiting for each item to acc[0]."""
    try:
        while True:
            t = time.time()
            try:
                item = next(gen)
            except StopIteration:
                return
            acc[0] += time.time() - t
            yield item
    finally:
        gen.close()


def batches(arrays, idx, batch, rng=None):
    """Background-thread loader (SeqReader or in-RAM arrays). Yields (indices, [pinned tensors])."""
    idx = np.asarray(idx)
    if rng is not None:
        idx = rng.permutation(idx)
    groups = [np.sort(idx[i:i + batch]) for i in range(0, len(idx), batch)]
    q = queue.Queue(maxsize=2)
    stop = threading.Event()

    def work():
        for g in groups:
            if stop.is_set():
                return
            q.put((g, [take(a, g) for a in arrays]))
        q.put(None)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while (item := q.get()) is not None:
            yield item
    finally:   # on interrupt/early exit: stop the worker and free its pinned batches (else RAM leaks per re-run)
        stop.set()
        while th.is_alive():
            try:
                q.get(timeout=0.1)
            except queue.Empty:
                pass


def open_cache():
    meta = json.load(open(f"{CACHE}/meta.json"))
    X = np.load(f"{CACHE}/train_X.npy", mmap_mode="r")
    Y = np.load(f"{CACHE}/train_Y.npy", mmap_mode="r")
    Xv = np.load(f"{CACHE}/valid_X.npy", mmap_mode="r")
    Yv = np.load(f"{CACHE}/valid_Y.npy", mmap_mode="r")
    Sv = np.load(f"{CACHE}/valid_S.npy", mmap_mode="r")
    return meta, X, Y, Xv, Yv, Sv


@torch.no_grad()
def predict_full(net, X, cfg, idx, batch=64, chunk=5000, dev="cuda"):
    """Stateful full-sequence predictions (N, L, 2), exactly like inference (h starts at 0)."""
    net.eval()
    P = np.zeros((len(idx), L, 2), np.float32)
    pos = {g: i for i, g in enumerate(idx)}
    for g, (xb,) in batches([X], idx, batch):
        x = make_inputs(xb.to(dev, non_blocking=True), cfg)
        h, outs = None, []
        for s in range(0, L, chunk):
            p, h = net(x[:, s:s + chunk], h)
            outs.append(p.float().cpu())
        out = torch.cat(outs, 1).numpy()
        for j, gi in enumerate(g):
            P[pos[gi]] = out[j]
    return P


def score(P, Y, S):
    """Official metric (utils.weighted_pearson) on the valid mask and on ALL required rows."""
    sys.path.insert(0, PACK)
    from utils import weighted_pearson
    need = np.zeros(L, bool); need[WARM:] = True
    res = {}
    for name, m in [("masked", np.asarray(S) & need), ("all_rows", np.broadcast_to(need, P.shape[:2]))]:
        r = [weighted_pearson(np.asarray(Y[..., k])[m], P[..., k][m]) for k in range(2)]
        res[name] = dict(t0=round(r[0], 5), t1=round(r[1], 5), wp=round(float(np.mean(r)), 5))
    return res


def train(cfg):
    seed_all(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = "cuda"
    meta, X, Y, Xv, Yv, Sv = open_cache()
    n = len(X) if cfg["n_train_seq"] is None else min(cfg["n_train_seq"], len(X))
    vidx = np.arange(len(Xv)) if cfg["n_train_seq"] is None else np.arange(min(300, len(Xv)))
    X, Y = SeqReader(f"{CACHE}/train_X.npy"), SeqReader(f"{CACHE}/train_Y.npy")
    t0 = time.time()
    Xv = SeqReader(f"{CACHE}/valid_X.npy").take(vidx, pin=False).numpy()   # valid lives in RAM (~17 GB)
    Yv, Sv = np.array(Yv[vidx]), np.array(Sv[vidx])
    print(f"valid loaded into RAM in {time.time() - t0:.0f}s ({Xv.nbytes / 1e9:.1f} GB)")
    hold = cfg.get("train_on_valid")   # None, or K: also train on valid seqs K.., evaluate on valid seqs 0..K-1 only
    if hold:
        assert cfg["n_train_seq"] is None and 0 < hold < len(Xv)
        X, Y = Combo(X, Xv[hold:]), Combo(Y, Yv[hold:])
        n = len(X)
        Xv, Yv, Sv = Xv[:hold], Yv[:hold], Sv[:hold]
        print(f"train_on_valid: training on {n} seqs (train + valid {hold}..{hold + len(X.e) - 1}); "
              f"evaluating on valid 0..{hold - 1} only")
    vidx = np.arange(len(Xv))
    out = f"{RUNS}/{cfg['run']}"; os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(f"{out}/cfg.json", "w"), indent=2)

    net = build_net(cfg)
    if cfg.get("heads", 1) > 1:     # self-check on CPU (no TF32): folded inference path == mean of the K heads
        with torch.no_grad():
            xt = torch.randn(3, 7, n_inputs(cfg))
            ps, _ = net(xt, None, split=True); pm, _ = net(xt, None)
            err = (ps.mean(0) - pm).abs().max().item()
        assert ps.shape[0] == cfg["heads"] and err < 1e-5, f"multi-head fold mismatch {err}"
        print(f"multi-head self-check OK: {cfg['heads']} heads, max |mean(heads) - folded| = {err:.1e}")
    net = net.to(dev)
    print(f"params: {sum(p.numel() for p in net.parameters()):,} | train seqs {n} | valid seqs {len(vidx)}")
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = math.ceil(n / cfg["batch"]) * math.ceil(L / cfg["chunk"]) * cfg["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps + 10, pct_start=0.05)
    loss_fn = wmse if cfg["loss"] == "wmse" else wcorr
    rng = np.random.default_rng(cfg["seed"])
    best = -1.0

    for ep in range(cfg["epochs"]):
        net.train(); t0 = time.time(); tot = cnt = 0; wait = [0.0]
        for bi, (g, (xb, yb)) in enumerate(timed(batches([X, Y], np.arange(n), cfg["batch"], rng), wait)):
            xr = xb.to(dev, non_blocking=True); y = yb.to(dev, non_blocking=True)
            x = make_inputs(xr, cfg)
            yc, w = loss_weights(xr, y, cfg)
            h = None
            for s in range(0, L, cfg["chunk"]):
                e = s + cfg["chunk"]
                if isinstance(net, Ens) or cfg.get("heads", 1) > 1:   # each member/head gets its own loss
                    ps, h = net(x[:, s:e], h, split=True)
                    loss = sum(loss_fn(p, yc[:, s:e], w[:, s:e]) for p in ps) / len(ps)
                else:
                    p, h = net(x[:, s:e], h)
                    loss = loss_fn(p, yc[:, s:e], w[:, s:e])
                h = h.detach()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
                opt.step(); sched.step()
                lv = loss.item()
                if not math.isfinite(lv):
                    raise RuntimeError(f"non-finite loss {lv} at epoch {ep} batch {bi} chunk {s} (lower lr?)")
                tot += lv; cnt += 1
            if bi % 10 == 0:
                print(f"  ep {ep} batch {bi} loss {tot / cnt:.5f} ({time.time() - t0:.0f}s, data wait {wait[0]:.0f}s)")
        t_train = time.time() - t0
        P = predict_full(net, Xv, cfg, vidx)
        res = score(P, Yv, Sv)
        rec = dict(epoch=ep, train_loss=tot / cnt, sec=round(time.time() - t0), train_sec=round(t_train),
                   data_wait_sec=round(wait[0]), **res)
        print("EPOCH", json.dumps(rec))
        with open(f"{out}/log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if res["masked"]["wp"] > best or not os.path.exists(f"{out}/best.pt"):
            best = res["masked"]["wp"]
            torch.save(net.state_dict(), f"{out}/best.pt")
            print(f"  -> new best masked WP {best:.5f}, saved")
        del P; gc.collect()
    print("best masked valid WP:", best)
    return best


def compare_heldout(runs, k=300):
    """Scores each run's best.pt on valid seqs 0..k-1 (held out by train_on_valid=k). Train-only runs picked
    their best epoch on all of valid, so they are slightly favoured here."""
    _, _, _, _, Yv, Sv = open_cache()
    hidx = np.arange(k)
    Xh = SeqReader(f"{CACHE}/valid_X.npy").take(hidx, pin=False).numpy()
    Yh, Sh = np.array(Yv[:k]), np.array(Sv[:k])
    for r in runs:
        if not os.path.exists(f"{RUNS}/{r}/best.pt"):
            print(r, "has no best.pt, skipped"); continue
        c = json.load(open(f"{RUNS}/{r}/cfg.json")); m = build_net(c).cuda()
        m.load_state_dict(torch.load(f"{RUNS}/{r}/best.pt", map_location="cuda"))
        print(f"HELD-OUT valid 0..{k - 1}:", r, score(predict_full(m, Xh, c, hidx), Yh, Sh))
        if isinstance(m, Ens):                 # each member alone -> shows what the ensemble adds
            for j, mj in enumerate(m.m):
                print(f"    member {j} alone:", score(predict_full(mj, Xh, c, hidx), Yh, Sh))
        del m
    del Xh; gc.collect(); torch.cuda.empty_cache()


SOLUTION_PY = r'''"""GRU solution (stateful ONNX) for the Wunder Fund Alpha Connectome competition."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort

_HERE = Path(__file__).resolve().parent


class PredictionModel:
    def __init__(self):
        cfg = json.loads((_HERE / "config.json").read_text())
        feats = cfg["features"]
        self.delta = feats in ("raw+delta", "raw+delta+stats")
        self.stats = feats == "raw+delta+stats"
        n_in = {"raw": 112, "raw+delta": 224, "raw+delta+stats": 448}[feats]
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        o.use_per_session_threads = True
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        o.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(_HERE / "model.onnx"), sess_options=o,
                                         providers=["CPUExecutionProvider"])
        self.h0 = np.zeros((cfg["layers"], 1, cfg["hidden"]), np.float32)
        self.inp = np.zeros((1, 1, n_in), np.float32)
        self.x_now = self.inp[0, 0, :112]          # views into the input buffer (no per-row allocation)
        self.d_now = self.inp[0, 0, 112:224]
        self.st = self.inp[0, 0, 224:448]          # stats: [mean x since step 0 | mean |delta| -> log(1e-3 + .)]
        self.l_now = self.inp[0, 0, 336:448]
        self.S = np.zeros(224, np.float64)         # running sums [sum x | sum |delta|] in float64 like training's
        self.Sx, self.Sa = self.S[:112], self.S[112:]   # cumsum (float32 sums drift ~5e-4 over 20k rows)
        self.tmp = np.zeros(112, np.float32)
        self.t = 0
        self.feed = {"features": self.inp, "h": self.h0}
        self.outs = ["pred", "h_out"]
        self.seq = None
        self.first = True

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:          # new sequence: reset all state
            self.seq = data_point.seq_ix
            self.feed["h"] = self.h0
            self.first = True
        x = data_point.state
        if self.delta:
            if self.first:                          # delta = 0 at the first row (same as training)
                self.d_now[:] = 0.0
                self.first = False
                self.S[:] = 0.0
                self.t = 0
            else:
                np.subtract(x, self.x_now, out=self.d_now)   # x_t - x_{t-1}; x_now still holds x_{t-1}
            self.x_now[:] = x
            if self.stats:
                self.t += 1
                self.Sx += self.x_now
                np.abs(self.d_now, out=self.tmp)
                self.Sa += self.tmp
                np.multiply(self.S, 1.0 / self.t, out=self.st)
                self.l_now += 1e-3
                np.log(self.l_now, out=self.l_now)
        else:
            self.inp[0, 0, :] = x
        pred, h = self.sess.run(self.outs, self.feed)
        self.feed["h"] = h
        if not data_point.need_prediction:
            return None
        out = pred[0, 0]
        a, b = float(out[0]), float(out[1])
        if a - a != 0.0 or b - b != 0.0:            # cheap NaN/inf check; on failure reset state, output 0
            self.feed["h"] = self.h0
            return np.zeros(2, np.float32)
        return out
'''


SOLUTION_NP = r'''"""GRU solution (pure numpy, stateful) for the Wunder Fund Alpha Connectome competition.
Same maths as torch.nn.GRU (gate order r, z, n). No ONNX Runtime: avoids its ~35 us per-call overhead."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent


class PredictionModel:
    def __init__(self):
        cfg = json.loads((_HERE / "config.json").read_text())
        w = np.load(_HERE / "weights.npz")
        f = lambda k: np.ascontiguousarray(w[k], dtype=np.float32)
        self.H = cfg["hidden"]
        self.inp = (f("inp_W"), f("inp_b")) if cfg["inp_layer"] else None       # W stored as (in, out)
        self.gru = [(f(f"Wih{l}"), f(f"bih{l}"), f(f"Whh{l}"), f(f"bhh{l}")) for l in range(cfg["layers"])]
        self.head = [(f(f"head_W{k}"), f(f"head_b{k}")) for k in range(cfg["n_head"])]
        self.h = [np.zeros(self.H, np.float32) for _ in self.gru]
        self.seq = None

    def _reset(self):
        for h in self.h:
            h[:] = 0.0

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:          # new sequence: reset all state
            self.seq = data_point.seq_ix
            self._reset()
        x = np.asarray(data_point.state, dtype=np.float32)
        H = self.H
        if self.inp is not None:
            x = x @ self.inp[0]; x += self.inp[1]; np.maximum(x, 0.0, out=x)
        for h, (Wih, bih, Whh, bhh) in zip(self.h, self.gru):
            gi = x @ Wih; gi += bih                 # (3H,) input part  [r | z | n]
            gh = h @ Whh; gh += bhh                 # (3H,) hidden part [r | z | n]
            rz = gi[:2 * H]; rz += gh[:2 * H]       # sigmoid(r, z) in place
            np.clip(rz, -30.0, 30.0, out=rz)        # sigmoid is exactly 0/1 in float32 beyond this; avoids slow denormals
            np.negative(rz, out=rz); np.exp(rz, out=rz); rz += 1.0; np.reciprocal(rz, out=rz)
            n = gh[2 * H:]; n *= rz[:H]; n += gi[2 * H:]; np.tanh(n, out=n)
            h -= n; h *= rz[H:]; h += n             # h' = (1 - z) * n + z * h
            x = h
        if not data_point.need_prediction:
            return None
        W, b = self.head[0]
        y = x @ W; y += b
        if len(self.head) == 2:
            np.maximum(y, 0.0, out=y)
            W, b = self.head[1]
            y = y @ W; y += b
        a, c = float(y[0]), float(y[1])
        if a - a != 0.0 or c - c != 0.0:            # cheap NaN/inf check; on failure reset state, output 0
            self._reset()
            return np.zeros(2, np.float32)
        return y
'''


SOLUTION_NP_FAST = r'''"""GRU solution (pure numpy, stateful, fused) for the Wunder Fund Alpha Connectome competition.
Same maths as torch.nn.GRU + Linear head. Per layer ONE matmul: [x, h, 1] @ Wc gives
[0.5*(r,z) pre-activations | W_in x + b_in | 0.5*(W_hn h + b_hn)], and sigmoid(v) = 0.5*(1 + tanh(v/2))."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent


class PredictionModel:
    def __init__(self):
        cfg = json.loads((_HERE / "config.json").read_text())
        w = np.load(_HERE / "weights.npz")
        H = cfg["hidden"]
        self.layers = []
        for l in range(cfg["layers"]):
            Wc = np.ascontiguousarray(w[f"Wc{l}"], dtype=np.float32)    # (I + H + 1, 4H)
            I = Wc.shape[0] - H - 1
            buf = np.zeros(Wc.shape[0], np.float32); buf[-1] = 1.0      # [input | h | 1]
            g = np.zeros(4 * H, np.float32)
            self.layers.append((buf, Wc, g, g[:2 * H], g[:H], g[H:2 * H], g[2 * H:3 * H], g[3 * H:],
                                buf[I:I + H], buf[:I]))
        self.Wo = np.ascontiguousarray(w["Wo"], dtype=np.float32)        # (H + 1, 2), last row = bias
        last = self.layers[-1][0]
        self.tail = last[last.shape[0] - H - 1:]                        # view [h_last | 1]
        self.x0 = self.layers[0][9]
        self.seq = None

    def _reset(self):
        for lay in self.layers:
            lay[8][:] = 0.0

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:          # new sequence: reset all state
            self.seq = data_point.seq_ix
            self._reset()
        self.x0[:] = data_point.state
        prev_h = None
        for buf, Wc, g, t, tr, tz, gin, ghn, h, inp in self.layers:
            if prev_h is not None:
                inp[:] = prev_h                     # layer input = previous layer's new h
            np.matmul(buf, Wc, out=g)
            np.tanh(t, out=t); t += 1.0             # t = 2 * sigmoid(r, z)
            ghn *= tr; ghn += gin; np.tanh(ghn, out=ghn)        # n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
            h -= ghn; h *= tz; h *= 0.5; h += ghn               # h' = n + z * (h - n)
            prev_h = h
        if not data_point.need_prediction:
            return None
        y = self.tail @ self.Wo
        a, c = float(y[0]), float(y[1])
        if a - a != 0.0 or c - c != 0.0:            # cheap NaN/inf check; on failure reset state, output 0
            self._reset()
            return np.zeros(2, np.float32)
        return y
'''


def export_numpy_fast(net, cfg, sub):
    """Lean models only (no input layer, linear head): fused weights for SOLUTION_NP_FAST."""
    t = lambda p: p.detach().cpu().numpy().astype(np.float64)
    H, W = cfg["hidden"], {}
    for l in range(cfg["layers"]):
        Wih, bih = t(getattr(net.gru, f"weight_ih_l{l}")), t(getattr(net.gru, f"bias_ih_l{l}"))
        Whh, bhh = t(getattr(net.gru, f"weight_hh_l{l}")), t(getattr(net.gru, f"bias_hh_l{l}"))
        I = Wih.shape[1]
        Wc = np.zeros((I + H + 1, 4 * H))
        Wc[:I, :2 * H] = 0.5 * Wih[:2 * H].T                    # r, z: halved for the tanh form of sigmoid
        Wc[I:I + H, :2 * H] = 0.5 * Whh[:2 * H].T
        Wc[I + H, :2 * H] = 0.5 * (bih[:2 * H] + bhh[:2 * H])
        Wc[:I, 2 * H:3 * H] = Wih[2 * H:].T                     # W_in x + b_in
        Wc[I + H, 2 * H:3 * H] = bih[2 * H:]
        Wc[I:I + H, 3 * H:] = 0.5 * Whh[2 * H:].T               # 0.5 * (W_hn h + b_hn); times 2*sigmoid(r) later
        Wc[I + H, 3 * H:] = 0.5 * bhh[2 * H:]
        W[f"Wc{l}"] = Wc.astype(np.float32)
    W["Wo"] = np.concatenate([t(net.head.weight).T, t(net.head.bias)[None]], 0).astype(np.float32)
    np.savez(f"{sub}/weights.npz", **W)
    json.dump({"engine": "numpy", "fast": True, "features": cfg["features"], "hidden": H, "layers": cfg["layers"]},
              open(f"{sub}/config.json", "w"))
    open(f"{sub}/solution.py", "w").write(SOLUTION_NP_FAST)


def export_numpy(net, cfg, sub):
    """weights.npz + config.json + numpy solution.py (engine="numpy"). ReLU + raw inputs only."""
    assert cfg["features"] == "raw", "numpy engine supports features='raw' only"
    if not cfg.get("inp_layer", True) and cfg.get("head", "mlp") == "linear":
        return export_numpy_fast(net, cfg, sub)     # lean model: fused, fewer numpy calls per row
    assert cfg.get("act", "gelu") == "relu" or (not cfg.get("inp_layer", True) and cfg.get("head", "mlp") == "linear"), \
        "numpy engine needs act='relu' (numpy has no erf for exact GELU)"
    t = lambda p: p.detach().cpu().numpy().astype(np.float32)
    W = {}
    if cfg.get("inp_layer", True):
        W["inp_W"], W["inp_b"] = t(net.inp[0].weight).T, t(net.inp[0].bias)
    for l in range(cfg["layers"]):
        W[f"Wih{l}"], W[f"bih{l}"] = t(getattr(net.gru, f"weight_ih_l{l}")).T, t(getattr(net.gru, f"bias_ih_l{l}"))
        W[f"Whh{l}"], W[f"bhh{l}"] = t(getattr(net.gru, f"weight_hh_l{l}")).T, t(getattr(net.gru, f"bias_hh_l{l}"))
    lins = [net.head[0], net.head[2]] if cfg.get("head", "mlp") == "mlp" else [net.head]
    for k, lin in enumerate(lins):
        W[f"head_W{k}"], W[f"head_b{k}"] = t(lin.weight).T, t(lin.bias)
    np.savez(f"{sub}/weights.npz", **{k: np.ascontiguousarray(v) for k, v in W.items()})
    json.dump({"engine": "numpy", "features": cfg["features"], "hidden": cfg["hidden"], "layers": cfg["layers"],
               "inp_layer": bool(cfg.get("inp_layer", True)), "n_head": len(lins)}, open(f"{sub}/config.json", "w"))
    open(f"{sub}/solution.py", "w").write(SOLUTION_NP)


def export(run):
    """Single-step model (ONNX or numpy, per cfg['engine']) + config.json + solution.py into RUNS/run/submission."""
    out = f"{RUNS}/{run}"
    cfg = json.load(open(f"{out}/cfg.json"))
    net = build_net(cfg)
    net.load_state_dict(torch.load(f"{out}/best.pt", map_location="cpu"))
    return export_net(net, cfg, f"{out}/submission")


def export_net(net, cfg, sub):
    net = net.cpu().eval()
    shutil.rmtree(sub, ignore_errors=True); os.makedirs(sub)
    if cfg.get("engine", "onnx") == "numpy":
        assert (cfg.get("members", 1) == 1 and cfg.get("heads", 1) == 1 and not cfg.get("norm")
                and not cfg.get("skip")), "numpy engine supports a single plain model only"
        export_numpy(net, cfg, sub)
        return net, cfg, sub
    x = torch.zeros(1, 1, n_inputs(cfg)); h = torch.zeros(cfg["layers"], 1, h_width(cfg))
    kw = dict(input_names=["features", "h"], output_names=["pred", "h_out"], opset_version=17)
    try:      # classic TorchScript exporter (handles nn.GRU well); may be removed in new torch versions
        torch.onnx.export(net, (x, h), f"{sub}/model.onnx", dynamo=False, **kw)
    except Exception as e:
        print(f"classic ONNX exporter failed ({type(e).__name__}: {e}); trying the dynamo exporter")
        kw["opset_version"] = 18
        torch.onnx.export(net, (x, h), f"{sub}/model.onnx", dynamo=True, external_data=False, **kw)
    json.dump({"features": cfg["features"], "hidden": h_width(cfg), "layers": cfg["layers"],   # hidden = state width
               "members": cfg.get("members", 1)}, open(f"{sub}/config.json", "w"))
    open(f"{sub}/solution.py", "w").write(SOLUTION_PY)
    return net, cfg, sub


def load_solution(sub):
    sys.dont_write_bytecode = True    # otherwise __pycache__/ lands inside the submission folder and zip
    spec = importlib.util.spec_from_file_location(f"solution_{time.time_ns()}", f"{sub}/solution.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.PredictionModel


print("CELL 1 OK | torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
import subprocess
print(subprocess.run("free -g | head -2", shell=True, capture_output=True, text=True).stdout)  # os.system output is invisible in Colab
total, used, free = shutil.disk_usage("/content")
print(f"/content disk free: {free / 1e9:.0f} GB of {total / 1e9:.0f} GB")


# %% CELL 2 — Download + extract the starterpack (skip if already present)
# Downloads to a file first (resumable), checks its size, then extracts. Needs ~70 GB free at peak.
import subprocess
URL = "https://files.wundernn.io/wnn_connectome_starterpack.tar.gz"
TGZ = "/content/starterpack.tar.gz"

def pack_ok():
    try:
        for p in (TRAIN_PQ, VALID_PQ):
            md = pq.ParquetFile(p).metadata          # reads the footer: fails if the file is truncated
            print(f"  OK {p.split('/')[-1]}: {md.num_row_groups} row groups, {os.path.getsize(p) / 1e9:.1f} GB")
        return True
    except Exception as e:
        print("  starterpack missing/incomplete:", type(e).__name__, e)
        return False

if pack_ok():
    print("Starterpack present and readable.")
else:
    shutil.rmtree(PACK, ignore_errors=True)            # remove the partial extraction
    t0 = time.time()
    head = subprocess.run(f"curl -sIL '{URL}'", shell=True, capture_output=True, text=True).stdout.lower()
    size = int([l for l in head.splitlines() if l.startswith("content-length")][-1].split()[1])
    for attempt in range(10):
        have = os.path.getsize(TGZ) if os.path.exists(TGZ) else 0
        if have >= size:
            break
        print(f"download attempt {attempt + 1}: have {have / 1e9:.1f} of {size / 1e9:.1f} GB")
        get_ipython().system(f"curl -L -C - --retry 5 -# -o {TGZ} '{URL}'")
    assert os.path.getsize(TGZ) == size, f"download incomplete: {os.path.getsize(TGZ)} of {size} bytes"
    print(f"downloaded in {(time.time() - t0) / 60:.1f} min; extracting...")
    get_ipython().system(f"cd /content && tar -xzf {TGZ}")
    os.remove(TGZ)
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    assert pack_ok(), "extraction incomplete"
get_ipython().system("pip install -q onnx onnxscript onnxruntime==1.23.2")


# %% CELL 3 — Build float32 memmap cache (/content/cache). Uses as many train seqs as fit on disk.
# float32 (not float16) on purpose: row-to-row feature changes can be tiny and float16 could erase them.
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, PACK)
from utils import FEATURE_COLUMNS as FEATS

def fill(path, groups, arrs, with_mask, workers=8):
    local = threading.local()
    cols = ["step_in_seq"] + FEATS + ["t0", "t1"] + (["is_scored"] if with_mask else [])
    def job(args):
        i, g = args
        if not hasattr(local, "pf"):
            local.pf = pq.ParquetFile(path)
        tb = local.pf.read_row_group(int(g), columns=cols, use_threads=False)
        steps = tb.column("step_in_seq").to_numpy()
        assert len(steps) == L and (steps == np.arange(L)).all(), f"row group {g}: rows not steps 0..{L - 1} in order"
        arrs[0][i] = np.stack([tb.column(c).to_numpy() for c in FEATS], 1)
        arrs[1][i] = np.stack([tb.column("t0").to_numpy(), tb.column("t1").to_numpy()], 1)
        if with_mask:
            arrs[2][i] = tb.column("is_scored").to_numpy()
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(job, enumerate(groups))):
            if k % 500 == 0:
                print(f"  {path.split('/')[-1]}: {k}/{len(groups)} ({time.time() - t0:.0f}s)")
    for a in arrs:
        a.flush()

if os.path.exists(f"{CACHE}/meta.json"):
    print("Cache already built:", json.load(open(f"{CACHE}/meta.json")))
else:
    shutil.rmtree(CACHE, ignore_errors=True); os.makedirs(CACHE)   # clear half-built files from an interrupted run
    nv = pq.ParquetFile(VALID_PQ).metadata.num_row_groups
    nt_all = pq.ParquetFile(TRAIN_PQ).metadata.num_row_groups
    per_seq = L * (NF + 2) * 4
    free = shutil.disk_usage("/content").free
    budget = free - nv * per_seq - nv * L - 15e9          # keep 15 GB spare
    nt = int(min(nt_all, max(0, budget // per_seq)))
    print(f"free {free / 1e9:.0f} GB -> caching {nt}/{nt_all} train seqs ({nt * per_seq / 1e9:.0f} GB) "
          f"+ {nv} valid seqs ({nv * per_seq / 1e9:.0f} GB)")
    mm = lambda name, shape, dt: np.lib.format.open_memmap(f"{CACHE}/{name}.npy", mode="w+", dtype=dt, shape=shape)
    va = [mm("valid_X", (nv, L, NF), np.float32), mm("valid_Y", (nv, L, 2), np.float32), mm("valid_S", (nv, L), np.bool_)]
    fill(VALID_PQ, range(nv), va, True); del va
    tr = [mm("train_X", (nt, L, NF), np.float32), mm("train_Y", (nt, L, 2), np.float32)]
    fill(TRAIN_PQ, range(nt), tr, False); del tr
    json.dump(dict(n_train=nt, n_valid=nv), open(f"{CACHE}/meta.json", "w"))
    print("cache done:", json.load(open(f"{CACHE}/meta.json")))
get_ipython().system(f"du -sh {CACHE}; df -h /content | tail -1")


# %% CELL 4 — Smoke test: 300 train seqs, 1 epoch, 300 valid seqs (checks the whole pipeline fast)
smoke = dict(CFG, run="smoke", n_train_seq=300, epochs=1)
shutil.rmtree(f"{RUNS}/smoke", ignore_errors=True)
train(smoke)


# %% CELL 4e — Smoke test of CELL 5e's model (~4 min): 4 heads, 300 train seqs, 1 epoch, then export + ONNX check.
# Run it right before CELL 5e. Catches code errors in minutes instead of after the 65-min run. Does not change CFG.
sm = dict(CFG, features="raw+delta", members=1, hidden=128, heads=4, epochs=1, n_train_seq=300,
          train_on_valid=None, run="smoke_heads")
shutil.rmtree(f"{RUNS}/smoke_heads", ignore_errors=True)
train(sm)
net_s, cfg_s, sub_s = export("smoke_heads")
_, _, _, Xv_s, _, _ = open_cache()
with torch.no_grad():
    ref_s, _ = net_s(make_inputs(torch.from_numpy(np.array(Xv_s[0:1, :3000])), cfg_s), None)
sys.path.insert(0, PACK)
from utils import DataPoint
m_s = load_solution(sub_s)()
got_s = np.stack([m_s.predict(DataPoint(0, s, True, np.asarray(Xv_s[0, s]))) for s in range(3000)])
d_s = np.abs(got_s - ref_s[0].numpy()).max()
print(f"SMOKE 4 heads: max |onnx solution - torch| = {d_s:.2e} (want < 1e-3) | files {sorted(os.listdir(sub_s))}")
assert d_s < 1e-3, "ONNX export of the multi-head model does not match torch: do not submit this export"
print("SMOKE OK -> run CELL 5e")


# %% CELL 5 — Full training run (edit CFG in CELL 1 to change the experiment, give it a new run name)
shutil.rmtree(f"{RUNS}/{CFG['run']}", ignore_errors=True)
best = train(CFG)
get_ipython().system(f"cat {RUNS}/{CFG['run']}/log.jsonl")


# %% CELL 5b — Second model: same config, trained on train + valid seqs 300..1872 (valid 0..299 held out).
# Run CELL 1 first (new definitions), then this cell instead of CELL 5. CELLS 6-8 then use this run.
# Valid seqs 0..19 (CELL 7) and 0..299 (comparison below) are never trained on, so those scores stay honest.
PREV = CFG["run"].removesuffix("_tv")            # the train-only model from CELL 5, for comparison
CFG = dict(CFG, train_on_valid=300, run=PREV + "_tv")
shutil.rmtree(f"{RUNS}/{CFG['run']}", ignore_errors=True)
best = train(CFG)
get_ipython().system(f"cat {RUNS}/{CFG['run']}/log.jsonl")
compare_heldout([PREV, CFG["run"]])     # both models on the same 300 held-out valid seqs


# %% CELL 5c — Final model: CELL 5b's setup + per-sequence running statistics as extra inputs (mean of each feature
# since step 0 and log mean |change| since step 0: 448 inputs) + an ensemble of 2 GRUs (h96 each, averaged; one
# ONNX graph). Ensembling GRUs gave ~+0.003 in published Wunder RNN-challenge write-ups. Run CELL 1 first, then this
# cell. CELLS 6-8 then use this run. About 45 min on L4; expected platform time ~40 min (check CELL 7).
BASE = "onnx_mlp_h128_l2_rawdelta_e6"
CFG = dict(CFG, features="raw+delta+stats", train_on_valid=300, members=2, hidden=96,
           run="onnx_mlp_2xh96_l2_rawdeltastats_e6_tv")
shutil.rmtree(f"{RUNS}/{CFG['run']}", ignore_errors=True)
best = train(CFG)
get_ipython().system(f"cat {RUNS}/{CFG['run']}/log.jsonl")
compare_heldout([BASE, BASE + "_tv", CFG["run"]])


# %% CELL 5d — Ensemble only: 2 GRUs (h96 each, averaged) on raw+delta, train + valid 300.. (no running statistics;
# CELL 7c showed the model already infers the per-sequence regime). Same CPU cost as h128 (~36 min on the platform).
# Run CELL 1 first if this is a fresh kernel. CELLS 6-8 then use this run.
BASE = "onnx_mlp_h128_l2_rawdelta_e6"
CFG = dict(CFG, features="raw+delta", train_on_valid=300, members=2, hidden=96,
           run="onnx_mlp_2xh96_l2_rawdelta_e6_tv")
shutil.rmtree(f"{RUNS}/{CFG['run']}", ignore_errors=True)
best = train(CFG)
get_ipython().system(f"cat {RUNS}/{CFG['run']}/log.jsonl")
compare_heldout([BASE + "_tv", "onnx_mlp_2xh96_l2_rawdeltastats_e6_tv", CFG["run"]])


# %% CELL 5e — Last run: submission #4's model (single h128 GRU, train + valid 300..) + 4 averaged MLP heads
# (multi-head output ensemble, +0.003 in the 11th-place Wunder RNN write-up; folds into one wider head at inference,
# ~+10 us/row, ~38-39 min on the platform) + 8 epochs of OneCycle instead of 6. ~60-70 min on L4.
# In a fresh session run CELLS 1, 2, 3 first; the old runs are then "skipped" in the comparison: compare with #4's
# held-out numbers instead (masked 0.68731, all-rows 0.51852). Upload only if all-rows > ~0.5205. CELLS 6-8 use this run.
CFG = dict(CFG, features="raw+delta", train_on_valid=300, members=1, hidden=128, heads=4, epochs=8,
           run="onnx_mlp_h128x4heads_l2_rawdelta_e8_tv")
shutil.rmtree(f"{RUNS}/{CFG['run']}", ignore_errors=True)
best = train(CFG)
get_ipython().system(f"cat {RUNS}/{CFG['run']}/log.jsonl")
compare_heldout(["onnx_mlp_h128_l2_rawdelta_e6_tv", "onnx_mlp_2xh96_l2_rawdelta_e6_tv", CFG["run"]])


# %% CELL 5f — Last try: #4's exact model (single h128, 6 epochs, train + valid 300..) with a stronger mask-like loss
# weight: i1_boost 3.0 instead of 1.0 (rows within 20 rows after an i1 price change are 2.6x more likely to be
# scored; only scored rows count in the metric). Config change only, same speed as #4 (~34 min on the platform).
# ~50 min on L4. Upload only if held-out MASKED WP > ~0.6893 (#4: 0.68731) and all-rows stays >= ~0.515.
CFG = dict(CFG, features="raw+delta", train_on_valid=300, members=1, hidden=128, heads=1, epochs=6, i1_boost=3.0,
           run="onnx_mlp_h128_l2_rawdelta_e6_tv_b3")
shutil.rmtree(f"{RUNS}/{CFG['run']}", ignore_errors=True)
best = train(CFG)
get_ipython().system(f"cat {RUNS}/{CFG['run']}/log.jsonl")
compare_heldout(["onnx_mlp_h128x4heads_l2_rawdelta_e8_tv", CFG["run"]])


# %% CELL 5g — Architecture from the public Wunder write-ups: LayerNorm after the input layer and on the head input
# (msrishav CausalGRUForecaster: Linear -> LayerNorm -> GRU -> LayerNorm -> MLP) + a skip path from the CURRENT row's
# inputs to the head (KlishevDA 11th place: MLP branch on x_t; dozken LSTM: Linear(features -> 64) concatenated).
# Same h128 2-layer GRU as #4, train + valid 300.., 6 epochs. i1_boost 3.0 if CELL 5f clearly beat #4, else 1.0.
# Starts with a ~2 min smoke test (300 seqs + ONNX export check), then the ~52 min run. CELLS 6-8 then use this run.
# Upload only if held-out beats #4 (masked 0.68731 / all-rows 0.51852) by > ~0.002 on one without losing on the other.
b3 = f"{RUNS}/onnx_mlp_h128_l2_rawdelta_e6_tv_b3/log.jsonl"
boost = 1.0
if os.path.exists(b3):
    boost = 3.0 if max(json.loads(l)["masked"]["wp"] for l in open(b3)) > 0.6888 else 1.0
print("i1_boost for this run:", boost)
ARCH = dict(features="raw+delta", members=1, hidden=128, heads=1, norm=True, skip=64, i1_boost=boost)
sm = dict(CFG, **ARCH, epochs=1, n_train_seq=300, train_on_valid=None, run="smoke_norm")
shutil.rmtree(f"{RUNS}/smoke_norm", ignore_errors=True)
train(sm)
net_s, cfg_s, sub_s = export("smoke_norm")
_, _, _, Xv_s, _, _ = open_cache()
with torch.no_grad():
    ref_s, _ = net_s(make_inputs(torch.from_numpy(np.array(Xv_s[0:1, :3000])), cfg_s), None)
sys.path.insert(0, PACK)
from utils import DataPoint
m_s = load_solution(sub_s)()
got_s = np.stack([m_s.predict(DataPoint(0, s, True, np.asarray(Xv_s[0, s]))) for s in range(3000)])
d_s = np.abs(got_s - ref_s[0].numpy()).max()
print(f"SMOKE norm+skip: max |onnx solution - torch| = {d_s:.2e} (want < 1e-3) | files {sorted(os.listdir(sub_s))}")
assert d_s < 1e-3, "ONNX export of the norm+skip model does not match torch: do not submit this export"
print("SMOKE OK -> full run")
CFG = dict(CFG, **ARCH, train_on_valid=300, epochs=6, run=f"onnx_mlp_h128_l2_rawdelta_e6_tv_normskip_b{boost:g}")
shutil.rmtree(f"{RUNS}/{CFG['run']}", ignore_errors=True)
best = train(CFG)
get_ipython().system(f"cat {RUNS}/{CFG['run']}/log.jsonl")
compare_heldout(["onnx_mlp_h128_l2_rawdelta_e6_tv_b3", "onnx_mlp_h128x4heads_l2_rawdelta_e8_tv", CFG["run"]])


# %% CELL 6 — Export ONNX + solution.py, and verify ONNX step-by-step == PyTorch full sequence
RUN = CFG["run"]                      # or set to another run name, e.g. "smoke"
net, cfg, sub = export(RUN)
meta, X, Y, Xv, Yv, Sv = open_cache()
seq0 = torch.from_numpy(np.array(Xv[0:1]))
with torch.no_grad():
    ref, _ = net(make_inputs(seq0, cfg), None)          # CPU PyTorch, full sequence
ref = ref[0].numpy()

sys.path.insert(0, PACK)
from utils import DataPoint
Model = load_solution(sub)
m = Model()
got = np.zeros((L, 2), np.float32)
t0 = time.time()
for s in range(L):
    r = m.predict(DataPoint(0, s, s >= WARM, np.asarray(Xv[0, s])))
    if r is not None:
        got[s] = r
el = time.time() - t0
diff = np.abs(got[WARM:] - ref[WARM:]).max()
print(f"engine {cfg.get('engine', 'onnx')}: max |solution - torch| = {diff:.2e}  (want < 1e-3)")
print(f"speed on this Colab CPU: {el / L * 1e6:.1f} us/row")
print("submission files:", {f: f"{os.path.getsize(f'{sub}/{f}') / 1e6:.2f} MB" for f in os.listdir(sub)})


# %% CELL 7 — Official scorer (utils.ScorerStepByStep) on 20 valid seqs + determinism + speed vs baseline
from utils import ScorerStepByStep
mini = f"{CACHE}/valid_mini20.parquet"
if not os.path.exists(mini):
    pf = pq.ParquetFile(VALID_PQ)
    pq.write_table(pa.concat_tables([pf.read_row_group(i) for i in range(20)]), mini, row_group_size=L)
t0 = time.time()
r1 = ScorerStepByStep(mini).score(load_solution(sub)())
el = time.time() - t0
print("official scorer, 20 valid seqs:", r1)
print(f"time {el:.0f}s -> {el / (20 * L) * 1e6:.1f} us/row incl. harness -> "
      f"test set estimate {el / (20 * L) * 39.4e6 / 60:.0f} min (limit 60, scorer CPU may differ)")
r2 = ScorerStepByStep(mini).score(load_solution(sub)())
print("deterministic across two runs:", r1["weighted_pearson"] == r2["weighted_pearson"])
P = predict_full(net.cuda(), Xv, cfg, np.arange(20))
print("GPU-side WP on the same 20 seqs (should match closely):", score(P, Yv[:20], Sv[:20])["masked"])
# official baseline on the same 20 seqs, for a like-for-like speed/score comparison
t0 = time.time()
rb = ScorerStepByStep(mini).score(load_solution(f"{PACK}/baseline")())
elb = time.time() - t0
print(f"BASELINE on same 20 seqs: WP {rb['weighted_pearson']:.5f}, {elb / (20 * L) * 1e6:.1f} us/row "
      f"| ours: WP {r1['weighted_pearson']:.5f}, {el / (20 * L) * 1e6:.1f} us/row")


# %% CELL 7b — CPU speed lab: untrained variants (speed doesn't depend on weights) vs the baseline
# Times PredictionModel.predict over one full valid sequence (20,000 rows), as the scorer calls it
# (minus the scorer's own overhead, which is the same for every model). Best of 2 passes.
from collections import Counter
import onnx
sys.path.insert(0, PACK)
from utils import DataPoint
_, _, _, Xv, _, _ = open_cache()
rows = [DataPoint(0, s, s >= WARM, np.array(Xv[0, s])) for s in range(L)]

def time_model(Model):
    best = 1e9
    for _ in range(2):
        m = Model()
        t = time.perf_counter()
        for dp in rows:
            m.predict(dp)
        best = min(best, (time.perf_counter() - t) / L * 1e6)
    return best

R = dict(features="raw", i1_boost=1.0, engine="numpy", act="relu", layers=1)   # raw inputs, numpy, 1 layer
LEAN = dict(R, inp_layer=False, head="linear")
VARIANTS = {f"numpy lean 1L h{h}": dict(LEAN, hidden=h) for h in (48, 64, 80, 96, 112, 128)}
VARIANTS["numpy relu inp+mlp 1L h64"] = dict(R, hidden=64, inp_layer=True, head="mlp")
# Platform estimate: submission #1 measured 79.8 us/row in ScorerStepByStep here (~52 min) and took 26m46s on
# the platform, so the platform is ~0.51x Colab's time.
SLOW, HARNESS = 0.51, 9.5   # platform/Colab time: submission #1 took 26.8 min vs 52 min Colab est.; harness: scorer minus 7b timing (9.5 numpy, ~17 onnx)
est = lambda us: (us + HARNESS) * 39.4e6 / 1e6 / 60 * SLOW
res = {"BASELINE (official)": time_model(load_solution(f"{PACK}/baseline"))}
for name, ov in VARIANTS.items():
    c = dict(CFG, **ov)
    torch.manual_seed(0)
    net_c = build_net(c)
    sub_v = f"/content/speedtest/{abs(hash(name))}"
    export_net(net_c, c, sub_v)
    Model = load_solution(sub_v)
    if c["engine"] == "numpy":              # sanity: numpy solution == torch on random weights
        with torch.no_grad():
            ref, _ = net_c.eval()(torch.from_numpy(np.array(Xv[0:1, :2000])), None)
        m = Model(); got = [m.predict(DataPoint(0, s, True, np.array(Xv[0, s]))) for s in range(2000)]
        chk = f"| max|np - torch| {np.abs(np.stack(got) - ref[0].numpy()).max():.1e}"
    else:
        chk = f"| {len(onnx.load(f'{sub_v}/model.onnx').graph.node)} onnx nodes"
    res[name] = time_model(Model)
    print(f"{name:30s} {res[name]:6.1f} us/row | params {sum(p.numel() for p in build_net(c).parameters()):>7,} "
          f"| platform est >= {est(res[name]):3.0f} min {chk}")
b = res["BASELINE (official)"]
print(f"\nBASELINE {b:.1f} us/row (platform est >= {est(b):.0f} min). Target: platform est <= 40 min.")
for k, v in res.items():
    print(f"  {v / b:4.2f}x baseline | est >= {est(v):3.0f} min | {k}")
ok = [int(k.split("h")[-1]) for k, v in res.items() if k.startswith("numpy lean") and est(v) <= 40]
print("")
print(f"RECOMMENDED: set hidden={max(ok)} in CELL 1's CFG (largest lean size with platform est <= 40 min)"
      if ok else "RECOMMENDED: nothing reaches 40 min; try a smaller model")


# %% CELL 7c — Diagnostic (~3 min): does the model know each sequence's target unit (0.657 / 0.469 / 0.241 / 0.125)?
# Targets are integer x one per-sequence unit. If the model's prediction scale ignores the unit, rescaling by the
# TRUE unit (an oracle, not usable at test time) scores much higher -> worth adding sequence-level regime inputs.
DIAG_RUN = "onnx_mlp_h128_l2_rawdelta_e6"        # train-only model (valid 0..399 are fair for it except best-epoch pick)
UNITS = np.array([0.656868, 0.468536, 0.125433, 0.241330])
c = json.load(open(f"{RUNS}/{DIAG_RUN}/cfg.json")); m = build_net(c).cuda()
m.load_state_dict(torch.load(f"{RUNS}/{DIAG_RUN}/best.pt", map_location="cuda"))
meta, X, Y, Xv, Yv, Sv = open_cache()
di = np.arange(400)
Xd = SeqReader(f"{CACHE}/valid_X.npy").take(di, pin=False).numpy()
Yd, Sd = np.array(Yv[:400]), np.array(Sv[:400])
P = predict_full(m, Xd, c, di)
del Xd; gc.collect()


def seq_unit(y):
    a = np.abs(y).ravel(); a = a[a > 1e-6]
    return np.nan if len(a) == 0 else UNITS[np.argmin(np.abs(UNITS - a.min()))]


u = np.array([seq_unit(Yd[i]) for i in range(len(di))])
u[~np.isfinite(u)] = np.nanmean(u)
s = P[:, WARM:].std(1)                                   # (N, 2) per-seq prediction std
fit = lambda Q: Q * (P[:, WARM:].std() / Q[:, WARM:].std())   # same global scale as P (clipping at +/-2 unchanged)
print("seqs per unit:", {round(float(k), 3): int((u == k).sum()) for k in UNITS})
for k in UNITS:
    g = u == k
    if g.any():
        print(f"unit {k:.3f}: {g.sum():3d} seqs | mean |y| {np.abs(Yd[g, WARM:]).mean():.3f} "
              f"| mean pred std {s[g].mean():.3f} | pred std / unit {s[g].mean() / k:.3f}")
print("corr(per-seq pred std, unit):", round(float(np.corrcoef(s.mean(1), u)[0, 1]), 3))
print("A model as is            ", score(P, Yd, Sd))
print("B model x true unit      ", score(fit(P * u[:, None, None]), Yd, Sd))
print("C model, scale = unit    ", score(fit(P * (u[:, None] / s)[:, None, :]), Yd, Sd))
print("D model, scale = mean seq", score(fit(P / s[:, None, :]), Yd, Sd))
del P; gc.collect()


# %% CELL 8 — Zip the submission folder of RUN (set in CELL 6). Only for runs you intend to upload.
sub = f"{RUNS}/{RUN}/submission"
shutil.rmtree(f"{sub}/__pycache__", ignore_errors=True)
print("zipping", RUN, "->", os.listdir(sub))
zip_path = shutil.make_archive(f"{RUNS}/{RUN}_submission", "zip", sub)
print("ZIP:", zip_path, round(os.path.getsize(zip_path) / 1e6, 2), "MB (limit 20 MB)")
import zipfile, onnxruntime as _ort
print("zip entries (must be at the root, no folder):", zipfile.ZipFile(zip_path).namelist(),
      f"| tested with numpy {np.__version__} (scorer 2.2.6), onnxruntime {_ort.__version__} (scorer 1.23.2)")
print("Download it from the Colab file browser (left panel) and upload on the competition submit page.")
