# Convolution Architecture Audit & Fixes (`conv-improvements`)

This branch diagnoses and fixes structural, geometric, expressive, grading, and runtime bottlenecks in the transformer + board-convolution models ([`experiments/conv_transformer_model.py`](experiments/conv_transformer_model.py), [`experiments/multiboard_model.py`](experiments/multiboard_model.py), [`experiments/multiboard_kilter.py`](experiments/multiboard_kilter.py), [`experiments/conv_grading.py`](experiments/conv_grading.py), [`experiments/conv_finetune_grader.py`](experiments/conv_finetune_grader.py), and [`kilter/export_web.py`](kilter/export_web.py)).

---

## 1. Problems Diagnosed in the Original Implementation

Measurements below were taken on the codebase on `main` and the served [`web/public/model/model.onnx`](web/public/model/model.onnx) (`multiboard_conv_nostop` exported through `KilterMultiBoardModel`):

1. **50.1% Dead Spatial Parameters (`33,920 / 67,712` weights; `36.7%` of `BodyConvolution`)**
   - Every board in the dataset sits on a single checkerboard parity: `(row + col) % 2 == 0` for all holds on Kilter Original (`476`), Tension 2 Mirror/Spray (`690`), and all four MoonBoards (`141`/`198`), and `(row + col) % 2 == 1` on Tension 1 (`303`). Across all 8 layouts, `dr + dc` is always even, so `264 / 529` odd-parity cells in the `23×23` kernel are never visited.
   - Because `rule_loss = True` masks placing another role on an already-used hold (`p == q`), the center `(11, 11)` cell also receives zero generator gradient.
   - In `model.onnx`, those `265 / 529` dead cells sit at `rms = 0.08128` (`0.08261` at center) purely from AdamW weight decay, whereas active outer cells (`26–64 in`) stay at `0.174–0.191` RMS with `0.7089` axial correlation even beyond `40 in`.

2. **Kilter Set-Parity Aliasing & MoonBoard Grid Discretization Error**
   - On Kilter, `set_id = 1` (`323` bolt-on holds) occupies only `(odd, odd)` lattice cells while `set_id = 20` (`153` screw-on holds) occupies only `(even, even)` cells. Unconstrained grid cells show systematic `(odd, odd)` vs. `(even, even)` amplitude splits across radii (`0.184` vs `0.167` at `42–50 in`), encouraging set-parity memorization and overfitting (`body23_c64` stopped early at epoch 11, worse than `body23_c32` in [`experiments/README.md`](experiments/README.md)).
   - Meanwhile, `MultiGrid` snapped MoonBoard coordinates (`200 mm = 7.874 in` spacing, `220 mm = 8.661 in` panel seams) onto a `CELL_INCHES = 4.0` grid, introducing up to `1.41 in` (`mean ~0.71–0.75 in`) coordinate distortion and mapping MoonBoard holds strictly onto `(even, even)` offsets (`0` hits on `(odd, odd)`).

3. **Unstructured Left-Right Kernel Parameters**
   - On active cells in `model.onnx`, L-R reflection correlation is `0.6451` (`L-R symmetric RMS = 0.1844` vs. `antisymmetric RMS = 0.0854`; ~82% symmetric energy). Storing unconstrained full `23×23` weights learns bilateral structure redundantly across halves.

4. **Severe Edge Clipping on Kilter (`83.2%` of Holds Clipped)**
   - `396 / 476` Kilter holds lie within `11` cells (`44 in`) of the `38 × 35` bounding box edge, leaving only `80` interior holds with unclipped `23×23` windows (`min=50, median=137.0, max=205` valid neighbors out of `264`). Zero-padding outside the wall distorts negative/crowding channels near edges and the `35` kickboard holds.

5. **Single Linear Sum + `GELU` Expressivity Bottleneck & Missing Conditioning / `EOS`**
   - `responses` sums linearly over placed holds with no length normalization and a single `GELU`, causing `20 / 32` channels in `model.onnx` to use negative mean weights + positive biases (5 strong anti-crowding gates with `bias > 0.05` and `mean_w < -0.02`, up to `bias = +0.294`) while failing to saturate positive multi-hold counts or compute cross-role conjunctions before `readout(hidden)`.
   - Candidate holds receive no conditioning on their own hold attributes (`kickboard`, `screw_on`) or wall `angle / 90` inside `body`, and `SPECIALS` (including `EOS`) are hard-coded to `0` body logit (`model.body` shifts all 1,904 hold logits while contributing `0` to `EOS`).

6. **One-Way Late Additive Fusion**
   - `BodyConvolution` only adds to output logits at the end (`logits + body(...)`), so Transformer self-attention blocks never see spatial density around already-placed holds (in 100 real climbs, `body` gives `+1.325` target advantage for `finish` and `+0.716` for `foot`, vs only `+0.369` for `start`, and frozen `conv_mlp` graders miss `body` unless bolted on separately).

7. **Downstream Grading Pooling Drowns in Unoccupied & Edge Cells**
   - [`conv_grading.py`](experiments/conv_grading.py) `board_reads` and [`conv_finetune_grader.py`](experiments/conv_finetune_grader.py) `ConvFineTunedGenerator.board` take `mean` and `amax` over all `476` hold cells. Because `~97.5%` of holds on a 12-hold climb are unoccupied, `mean` stays near empty-board `gelu(bias)` (`RMS diff = 0.1224`), `amax` hits occupied holds only `3.4%` of the time (vs `2.5%` chance baseline) and hits deep-edge holds (`< 6` cells from edge) `40.5%` of the time, and role distinctions (`START`, `HAND`, `FINISH`, `FOOT`) are collapsed together.

8. **Training & Export Overhead + Bias Weight Decay**
   - With gradients enabled, `BodyConvolution.stamps()` rebuilt a `[1908, 15232]` (`116 MB`) table every step, ran `cumsum(1)` over `PAD`/prefix positions before masking, and `MultiBodyConvolution.index` held `63.92 MB` in `int64` (`experiments/README.md` noted `0.067 s` vs `0.021 s`/step on RTX A4500).
   - `conv_transformer_model.py` and `multiboard_model.py` applied `weight_decay = 0.01` to all parameters including 1D biases.
   - `kilter/export_web.py`'s `NextToken` traced `CumSum`, `Erf`, `readout`, and `Einsum` across all `L` sequence positions before slicing `[:, -1, :]`.

---

## 2. Fixes Implemented in Code

### A. Continuous Metric Basis with L-R Symmetry Sectors & Zero Dead Weights
- **Files**: [`experiments/conv_transformer_model.py`](experiments/conv_transformer_model.py), [`experiments/multiboard_model.py`](experiments/multiboard_model.py), [`experiments/multiboard_kilter.py`](experiments/multiboard_kilter.py)
- Replaced the discrete `kernel × kernel` table with `build_metric_geometry`, `_raw_basis_blocks`, `spatial_whitening`, and `evaluate_spatial_basis`:
  - Uses exact unquantized metric displacements `(dx, dy)` in inches inside `max(|dx|, |dy|) <= half_span` (`((kernel - 1) // 2 + 0.5) * 4.0`, `46.0 in` at `kernel=23`), preserving MoonBoard's exact `7.874 in` and `8.661 in` sub-inch spacing alongside Kilter and Tension (`494` unique `(dx, dy)` offsets across all 8 boards, `264` on Kilter alone, `0` dead parameters).
  - Explicitly sets `p == q` and special/out-of-window entries to a single shared zero sentinel row (`ROLES * n_unique`).
  - Uses a smooth outer cosine taper (`0.90–1.00 * half_span`) and continuous SVD whitening per parity sector (`cond = 1.89` on Kilter, `4.55` on MoonBoard; `K = 32 + 26 = 58` modes).
  - Factorizes spatial weights into L-R symmetric (`n_sym = channels - max(1, channels // 4)`) and L-R antisymmetric (`n_anti`) channel banks (`3,904` spatial weights at `c=32` vs `67,712` previously; `7,808` at `c=64` vs `135,424`).
  - Halves `MultiBodyConvolution.index` dtype from `int64` (`63.92 MB`) to `int32` (`31.96 MB`).

### B. Boundary, Morphology, Angle Conditioning & Nonlinear Per-Cell Mixing
- **Files**: [`experiments/conv_transformer_model.py`](experiments/conv_transformer_model.py) (`BodyConvolution.cell_features`, `build_metric_geometry`), [`experiments/multiboard_model.py`](experiments/multiboard_model.py) (`MultiGrid`)
- Added per-layout `10`-dim `hold_meta` (`x_norm`, `y_norm`, center distance, L-R/bottom/top edge margins, receptive-field `box_coverage`, relative `neighbor_density`, `kickboard`, `screw_on`) projected by `meta_proj` into a candidate/edge-compensated baseline bias.
- Added sinusoidal wall-angle FiLM (`angle_film(angle_features)` returning `(gamma, beta)`).
- Upgraded post-accumulation features from bare `F.gelu(responses)` to `F.gelu(h) + cell_mlp([cell_norm(h), tanh(h)])`, combining length-normalized contrast, bounded multi-hold saturation (`tanh`), and cross-role/cross-symmetry interaction per candidate cell before `readout(hidden)`.

### C. Spatial `EOS` Logit & Causal Transformer Feedback
- **Files**: [`experiments/conv_transformer_model.py`](experiments/conv_transformer_model.py) (`BodyConvolution.token_feedback`, `BodyConvolution.pair_responses`, `BodyConvolution._eos_logits`, `ConvClimbTransformer._encode`), [`experiments/multiboard_model.py`](experiments/multiboard_model.py), [`experiments/multiboard_kilter.py`](experiments/multiboard_kilter.py)
- Added `eos_readout(hidden)` dotted with valid-hold `[mean, max]` pooled `features` so `EOS` (`token 2`) reflects climb completion and board saturation while `[PAD, BOS, SEP]` stay `0`.
- Added strictly causal local spatial feedback (`token_feedback` -> `feedback_norm` -> `feedback_proj`) into `ConvClimbTransformer._encode` before self-attention blocks so Transformer layers, `hidden()`, frozen context probes, and fine-tuned graders all receive spatial context around placed holds (`responses` is computed once in `forward()` and `hidden()` keeps its 2-tuple signature).

### D. Role-Grouped Occupied vs. Empty Pooling for Downstream Grading
- **Files**: [`experiments/conv_transformer_model.py`](experiments/conv_transformer_model.py) (`BodyConvolution.board_features`), [`experiments/conv_grading.py`](experiments/conv_grading.py) (`board_reads`), [`experiments/conv_finetune_grader.py`](experiments/conv_finetune_grader.py) (`ConvFineTunedGenerator`)
- Replaced global 476-hold `[mean, amax]` pooling with `body.board_features(tokens, conditions)` (`8 * channels` features = `256` at `c=32`):
  - Per-role means over placed `HAND`, `FOOT`, `START`, and `FINISH` holds (using `scatter_add_` so slot 0 holds cannot be clobbered by special tokens),
  - Overall `occupied` `[mean, max]` across placed holds only (masked per valid layout slot),
  - Overall `empty` `[mean, max]` across unoccupied holds.
- Both frozen grading (`conv_grading.py`) and end-to-end fine-tuning (`conv_finetune_grader.py`, `multiboard_finetune_grader.py`) now share this single helper cleanly and pass climb angle into `angle_film`.

### E. Faster Training, Bias Decay Exemption & CumSum-Free `NextToken` ONNX Export
- **Files**: [`experiments/conv_transformer_model.py`](experiments/conv_transformer_model.py) (`BodyConvolution.kernel_table`, `pair_responses`, `forward_last`, `next_token_logits`, `optimizer_for`), [`experiments/multiboard_model.py`](experiments/multiboard_model.py), [`kilter/export_web.py`](kilter/export_web.py) (`NextToken`)
- Eliminated the dynamic `[1908, 15232]` stamp table during training in favor of indexing `kernel_table()` (`[4 * U + 1, C]`, ~`135 KB` on Kilter), cutting PyTorch CPU `BodyConvolution` forward+backward time at `B=32, L=20` from `420.67 ms` to `286.13 ms` even with the added `cell_mlp`, `angle_film`, `eos_readout`, and `feedback` layers (`body` parameters also drop from `92,448` to `54,656` at `c=32`).
- Exempted `<2D` parameters (biases, `LayerNorm` weights) from `weight_decay` via `optimizer_for`.
- Added `ConvClimbTransformer.next_token_logits` (`pair_responses` + `forward_last` sharing a single `self.index[tokens]` gather) and wired `kilter.export_web.NextToken` to call it, removing extra `CumSum` nodes from exported ONNX (`15.49 MB` vs `15.59 MB`, single-thread CPU ONNX inference at `L=35`: `5.21 ms` vs `6.72 ms`).

---

## 3. Verification Status & What Needs to Be Done Later to Test This

### Verified Locally on This Machine
Updated unit tests in [`tests/test_conv_transformer.py`](tests/test_conv_transformer.py) and [`tests/test_multiboard.py`](tests/test_multiboard.py) pass (`Ran 38 tests` across `test_conv_transformer`, `test_multiboard`, `test_graders`, `test_probes`, `OK (skipped=2)` for missing `lightgbm`; full suite `Ran 100 tests`, `OK (skipped=12)` for optional extras `xgboost`, `lightgbm`, `wireframe`):
- Continuous metric basis equivalence (`kernel=23` and `kernel=5`), `0` dead cells, `p == q` zeroing, L-R symmetry factorization, MoonBoard `7.87/8.66 in` sub-inch resolution, edge/angle sensitivity, causal masking & empty `output_mask`, `EOS` logits, cache invalidation across in-place `EMA` `_foreach_lerp_`, full gradient flow, `optimizer_for` parameter grouping, role-grouped `board_features`, `KilterMultiBoardModel` exact multi-board parity, and `NextToken` ONNX export + ONNXRuntime parity across dynamic sequence lengths.

### Todo Later (on GPU / Full Environment)

1. **Quick Pipeline Smoke Test (Before Full Runs)**
   - Verify end-to-end multiboard training + data loading + loss scaling on one epoch of 3,000 rows:
     ```bash
     .venv/bin/python experiments/multiboard.py --conv --smoke
     ```
   - Also spot-check one single-board seed (`seed 42`) and monitor training step time vs. `main`'s `0.067 s`/step on RTX A4500:
     ```bash
     .venv/bin/python experiments/conv_transformer.py --only body23_c32 --seed 42
     ```

2. **Re-run Single-Board Sweep & 3-Seed Evaluation (`experiments/conv_transformer.py`)**
   - Because `BodyConvolution` now uses only `~7.8k` spatial weights at `c=64` (vs `135k` previously), re-run the sweep to see whether `body23_c64` beats `body23_c32` without overfitting at epoch 11, and compare against `main`'s Kilter baseline (`36.90 ± 0.02` val / `36.78 ± 0.03` test `selection_nll_rules`, control `37.00 ± 0.03`):
     ```bash
     .venv/bin/python experiments/conv_transformer.py
     ```

3. **Re-run Multi-Board Training & Compare All 8 Layouts (`experiments/multiboard.py`)**
   - Retrain 3 seeds (`42, 43, 44`) and check whether exact unquantized metric coordinates + boundary/angle conditioning improve MoonBoard (`17.93`, `21.83`, `19.75`, `20.04` on `main`), Tension (`28.96`, `32.46`, `32.52`), and Kilter (`36.61` test single-seed; `36.28` 3-seed ensemble):
     ```bash
     .venv/bin/python experiments/multiboard.py --conv --no-early-stopping --seeds 42 43 44
     .venv/bin/python experiments/multiboard_ensemble.py
     ```

4. **Re-run Downstream Grading & Hold-Label Probes**
   - `experiments/conv_grading.py` reuses `results/conv_grading/predictions.npz` if it already exists, so pass a fresh `--predictions` path (or remove the cached `.npz`) when evaluating newly trained checkpoints. Compare against `main` test RMSE (`conv_board_mlp 1.292`, `mbconv_board_mlp 1.282`, `conv_finetuned 1.246`, `mbconv_finetuned 1.242`):
     ```bash
     .venv/bin/python experiments/conv_finetune_grader.py
     .venv/bin/python experiments/multiboard_finetune_grader.py
     .venv/bin/python experiments/conv_grading.py --predictions results/conv_grading/predictions_conv_improvements.npz
     .venv/bin/python experiments/hold_label_probes.py --model conv
     .venv/bin/python experiments/hold_label_probes.py --model multiboard_conv
     ```
   - Also check whether `context` probe F1 (`0.6319` Kilter / `0.6895` multiboard on `main`) improves further now that `token_feedback` feeds local spatial density directly into the Transformer blocks.

5. **Re-export ONNX & Run Browser / PlayWright Parity Tests**
   - Once a new `multiboard_conv` checkpoint is trained, export to `web/public/model/` (verifies PyTorch vs `KilterMultiBoardModel` vs ONNXRuntime parity automatically) and run the web unit + browser tests:
     ```bash
     .venv/bin/python experiments/export_multiboard_web.py
     cd web && npm test && npx playwright test
     ```

6. **Post-Training Weight Diagnostics**
   - Inspect the newly exported `web/public/model/model.onnx` weights/diagnostics to confirm:
     - Zero dead kernel parameters (no `0.081` weight-decay noise floor),
     - `angle_film` learns distinct gains/shifts across slab vs. steep overhang angles,
     - `eos_readout` contributes calibrated completion logits, and
     - Wall-edge holds show balanced activations via `meta_proj(hold_meta)`.
