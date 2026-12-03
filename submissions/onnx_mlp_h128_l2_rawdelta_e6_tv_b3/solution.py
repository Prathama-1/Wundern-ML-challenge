"""GRU solution (stateful ONNX) for the Wunder Fund Alpha Connectome competition."""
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
