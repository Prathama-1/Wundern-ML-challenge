# Alpha Connectome (Wunder Fund RNN Challenge): a one-GRU, CPU-budget solution

A write-up of my entry to the **Alpha Connectome** competition run by Wunder Fund (September to November 2026). It finished at **rank 416 out of roughly 5,000 participants on the private leaderboard, with a score of 0.66570** (up 113 places from rank 529 on the public leaderboard).

I did the main work in about one day on a single Colab GPU. This page explains the task, the model I built, how it was trained and how it fit the time limit. 


---

## 1. The task in one paragraph

Each row of data is one moment in time for two trading instruments, **i0** and **i1**, described by 112 anonymised numbers (order-book-like prices and volumes, trade information and 8 unexplained extras). For every moment you must predict two hidden quantities, **t0** and **t1**, which describe how a trade in i0 would turn out. Only i0 has targets. i1 is extra information. Data comes in sequences of exactly 20,000 rows, and a prediction may only use the current row and earlier rows of the same sequence.

| Item | Value |
|---|---|
| Training data | 10,607 sequences (212 million rows) |
| Validation data | 1,873 sequences (37 million rows), with a mask marking the rows that count |
| Test data | 1,970 sequences (39.4 million rows), hidden |
| Warm-up | The first 99 rows of each sequence need no prediction |
| Hard limits | 1 CPU core, 16 GB RAM, **60 minutes for the entire test set**, 20 MB submission |
| Baseline | An official GRU scoring 0.617 on the validation set |

It is a **code competition**: you upload inference code, and the organisers run it row by row on their machines with no internet.

## 2. What the score means

The score is a **weighted Pearson correlation** between predictions and true targets:

- Targets and predictions are both clipped to the range -2 to +2.
- Each row is weighted by the size of its target. Large moves dominate the score. Rows with a target of exactly zero count for nothing.
- The correlation is computed for t0 and t1 separately over all scored rows pooled together, and the two values are averaged.
- Only the *shape* of the predictions matters. Their scale and offset do not.

A score of 1.0 would be perfect and 0 means no usable signal. A constant prediction scores exactly 0.

The score is noisy. Another team measured a spread of about 0.009 between public and private scores for the same model, so small differences between ranks are partly luck.

## 3. Final result

| | Public leaderboard | Private leaderboard |
|---|---|---|
| Rank | 529 | **416** (out of roughly 5,000 participants) |
| Score | 0.65644 | **0.66570** |

Two other models scored almost the same on the public board (0.65647 and 0.65563). The one above, which also had the best held-out and local scores, was the best of my submissions on the private board.

## 4. The solution

### 4.1 The model

A deliberately small, standard design:

1. **Input:** the 112 features of the current row, plus the *change* since the previous row (the difference between this row and the last one) for all 112. That gives 224 numbers per row.
2. **Input layer:** one linear layer to width 128 with a smooth activation (GELU).
3. **Memory:** a 2-layer GRU with hidden size 128. It is **stateful**: it carries its memory from row to row through all 20,000 rows of a sequence and resets at the start of each new sequence.
4. **Output head:** a small two-layer network that turns the GRU output into the two predictions.
5. **Size:** about 244,000 parameters, roughly 1 MB once exported. Inference uses ONNX Runtime with a handful of lines of plain Python around it.

### 4.2 Training

- **Whole sequences, not windows.** The model trains on full 20,000-row sequences in chunks of 1,000 rows, carrying the memory between chunks (truncated backpropagation through time). This matches how it runs at test time, where the memory runs unbroken through a sequence.
- **Loss that mimics the metric.** The loss is mean squared error with each row weighted by |target|, on targets clipped to -2..+2. Rows the metric ignores (zero targets, warm-up rows) therefore contribute nothing.
- **Mask-aware weighting.** The scoring mask is not random: the scored rows are much more likely to follow a price change in the other instrument, i1. I multiplied the loss weight of rows shortly after an i1 price change. A factor of 3 worked better than 1.
- **Optimiser:** AdamW with a one-cycle learning-rate schedule over 6 epochs. Single fixed seed (42).
- **More data:** after developing on the training set alone, I added most of the validation set to the training data (1,573 of the 1,873 validation sequences) and kept 300 sequences held out for selecting checkpoints and comparing models.
- **Hardware:** one Colab L4 GPU, about 7 minutes per epoch. Most of that time was waiting for data from disk, not computing.

### 4.3 Meeting the time limit

The 60-minute limit for 39.4 million rows works out to about **91 microseconds per row**, including all Python overhead. Even the organisers' baseline took about 85 microseconds per row on my Colab CPU, which would be around 55 minutes. So speed shaped every decision:

- Model width, depth and feature choices were chosen from measured per-row timings, not guesses.
- Adding the change features costs around 16 microseconds per row, but they helped on my validation sequences, so I kept them.
- On the competition platform my final model needed about **31 minutes**. The platform ran at roughly 0.51 to 0.55 times my Colab timing across several submissions, which made Colab a good predictor.
- Exported models were checked to give identical outputs to the training framework (differences of about one in a million), and repeated runs gave identical predictions.

## 5. Reproducing it

The repository contains:

| Path | Contents |
|---|---|
| `colab_train.py` | The full training pipeline, written as ordered notebook cells: download, cache, smoke test, training, export, official scoring check, submission zip |
| `colab.py` | The early data exploration notebook |
| `submissions/` | Three exported models (the final one, its LayerNorm variant and the version without extra i1 weighting), each with its config, ONNX file and inference script |

Not included: the competition data, training weights and my private working notes. Training expects the organisers' starter pack. Seeds are fixed (42) and the exported models were verified deterministic. Training time for the final model is about 45 minutes on an L4 GPU after about 25 minutes of one-off data caching.