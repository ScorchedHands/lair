# Bidirectional attention accumulator vectorization — local attribution, 2026-11-29T05-29-51Z

Change measured: the encoder-side `LayerOps.BidirectionalAttention` walk (`src/Lair.Models/Engine/LayerOps.cs`) now runs its rescale-on-new-max pass, its weighted-V add and its final normalization through the shared accumulator helpers every causal kernel already uses — eight lanes at a time on an AVX2 host with a scalar tail past the last whole 8-lane group, two roundings kept (`Avx.Multiply` then `Avx.Add`, never `Fma.MultiplyAdd`). Before this change those three passes were plain per-element loops in that kernel. Nothing else moved: no route, default posture, tuning key or config surface participates; the score path, grouped-query mapping, windowed range selection and block-selection reads are untouched.

## Posture (identical to `commands.md`, restated for readers of this file alone)

Host 13th Gen Intel Core i9-13900K (24 physical / 32 logical), Windows 11 Pro build 26300, .NET SDK 10.0.403, AVX2 host (`avx2=True` on every posture line). CPU-only arms; no CUDA participation. Measurement tool: `Lair.Bench encoder-attention` (new bench verb), one untimed parity pass + two untimed settle passes per shape, then 3 timed rounds with arm order rotated round by round; medians below are the harness's own `med_ms`, dispersion is its `stddev_ms` / `band_pct`.

Fixtures — all non-Qwen2 and none Q4_K_M:
- `models/SmolLM-135M-Instruct-F16.gguf` (llama arch, unquantized F16 dense), 30 layers, hidden 576, heads 9 / kvHeads 3 (groups of three), headDim 64.
- `models/gemma-3-1b-it-Q3_K_S.gguf` (gemma3 arch, Q3_K_S weights, declared sliding_window 512), 26 layers, hidden 1152, heads 4 / kvHeads 1, headDim 256.
- `models/Llama-3.2-1B-Instruct-Q8_0.gguf` (llama arch, Q8_0 weights), 16 layers, hidden 2048, heads 32 / kvHeads 8 (groups of four), headDim 64.

Every arm pair publishes `bit_parity=bit_identical`: the engine kernel and the pre-change scalar twin write byte-identical output buffers for every shape at every length on all three fixtures. No tolerance is used anywhere in this report or in the new tests — comparisons are on raw bits.

## Attention-kernel medians (engine arm vs the pre-change scalar twin), ms per encoder-shaped call

`SmolLM-135M-Instruct-F16`, threads=1, chunk 8 queries, layer 29:

| shape | length | engine_vectorized med_ms | scalar_twin med_ms | delta_pct | separation |
|---|---|---|---|---|---|
| full_uncapped (softcap off) | 64 | 0.1257 | 0.4084 | -69.2% | full |
| capped_full softcap=50 | 64 | 0.1796 | 0.4353 | -58.7% | full |
| windowed_capped_w64 | 64 | 0.1681 | 0.3393 | -50.5% | full |
| full_uncapped | 128 | 0.2440 | 0.6017 | -59.5% | full |
| capped_full softcap=50 | 128 | 0.3605 | 0.6595 | -45.3% | full |
| windowed_capped_w128 | 128 | 0.3553 | 0.6518 | -45.5% | full |
| full_uncapped | 256 | 0.4963 | 1.1439 | -56.6% | full |
| capped_full softcap=50 | 256 | 0.7574 | 1.8399 | -58.8% | full |
| windowed_capped_w256 | 256 | 0.7587 | 1.4638 | -48.2% | full |

Same fixture at threads=8, length 256: `full_uncapped` 0.5222 vs 1.2358 (-57.7%), `capped_full` 0.7892 vs 1.5750 (-49.9%), `windowed_capped_w256` 0.7680 vs 1.6905 (-54.6%) — the accumulator walk is single-threaded inside one call, so thread quota moves only the dot posture and the delta holds.

`gemma-3-1b-it-Q3_K_S`, threads=1, chunk 8, layer 25:

| shape | length | engine med_ms | twin med_ms | delta_pct | separation |
|---|---|---|---|---|---|
| full_uncapped | 64 | 0.1953 | 0.5972 | -67.3% | full |
| capped_full softcap=50 | 64 | 0.2190 | 0.4920 | -55.5% | full (twin had one 6.033 ms outlier sample) |
| windowed_capped_w64 | 64 | 0.2165 | 0.4413 | -50.9% | full |
| full_uncapped | 256 | 0.9888 | 1.8588 | -46.8% | full |
| capped_full softcap=50 | 256 | 0.9381 | 1.8624 | -49.6% | full |
| windowed_capped_w256 | 256 | 0.8578 | 1.7076 | -49.8% | full |

`Llama-3.2-1B-Instruct-Q8_0`, threads=4, chunk 8, layer 15:

| shape | length | engine med_ms | twin med_ms | delta_pct | separation |
|---|---|---|---|---|---|
| full_uncapped | 64 | 0.7636 | 1.7557 | -56.5% | full |
| capped_full softcap=50 | 64 | 1.1789 | 2.1935 | -46.3% | overlap (both arms carried outlier samples) |
| windowed_capped_w64 | 64 | 1.1378 | 1.8832 | -39.6% | full |
| full_uncapped | 192 | 2.2102 | 4.6610 | -52.6% | full |
| capped_full softcap=50 | 192 | 3.0169 | 5.3993 | -44.1% | full |
| windowed_capped_w192 | 192 | 4.5619 | 7.7616 | -41.2% | full |

Every group on every fixture separated its arms completely except the one overlap case named above; sample lists, minima, maxima and dispersion are in `smollm-f16-t1.txt`, `smollm-f16-t8.txt`, `gemma3-q3ks-t1.txt` and `llama32-q8-t4.txt`.

## Whole-encode wall medians (measured) and derived window share

Measured encoder-forward walls on the current build (`group=encode_wall` lines): SmolLM F16 threads=1 — 813.95 ms at length 64, 1706.63 ms at 128, 3591.96 ms at 256; threads=8 at 256 — 1845.06 ms. gemma-3 Q3_K_S threads=1 — 6918.81 ms at 64, 43393.17 ms at 256. Llama-3.2 Q8_0 threads=4 — 3800.09 ms at 64, 8186.52 ms at 192.

The window-level delta is **derived, not measured**, because both arms run inside one build (see `commands.md` method note): multiply the per-call medians by the encoder's own call count for that shape — layers × chunks of 8 queries:
- SmolLM F16 length 256 threads=1 uncapped: 30 layers × 32 chunks = 960 calls → ≈476 ms engine vs ≈1098 ms pre-change, delta ≈ -622 ms against a measured 3591.96 ms window median (≈ -17% of that window).
- Llama-3.2 Q8_0 length 192 threads=4 uncapped: 16 × 24 = 384 calls → ≈849 ms vs ≈1790 ms, delta ≈ -941 ms against a measured 8186.52 ms median (≈ -11.5%).
- gemma-3 Q3_K_S length 256 threads=1 uncapped: 26 × 32 = 832 calls → ≈823 ms vs ≈1547 ms, delta ≈ -724 ms against a measured 43393.17 ms median (≈ -1.7%): that fixture's encoder forward is dominated by its wide-head weight traversal, so the substage win stays visible while the window share is small.

## Verdict

Promotion-worthy on this host for the local merge: a bit-identical change to an existing attention path with measured -40% to -69% reductions in that path's cost at every shape on three pinned non-Qwen2 fixtures (one fully unquantized F16, one Q3_K_S, one Q8_0 — none is Q4_K_M), full arm separation everywhere but the single overlap case, and green gates including 154/154 unchanged parity. Two honest limits: this is a single dev host, so no cross-host claim is made here (a lab-Xeon re-run would be needed before quoting these numbers beside Xeon posture claims), and window-level percentages above are derived from measured substage medians rather than measured before-build windows.

## Mermaid charts — representative `full_uncapped` arms only

These charts summarize a subset of the authoritative tables above: SmolLM F16 threads=1 lengths 64/128/256, Gemma Q3_K_S threads=1 lengths 64/256, and Llama-3.2 Q8_0 threads=4 lengths 64/192. The full tables above carry every measured arm, min/max/stddev/sample list, softcap/windowed shape, thread posture, fixture geometry, and separation classification; the raw `.txt` logs are authoritative for sample data.

```mermaid
xychart-beta
    title "Engine vectorized attention medians — representative full_uncapped arms"
    x-axis ["SmolLM 64", "SmolLM 128", "SmolLM 256", "Gemma 64", "Gemma 256", "Llama Q8_0 64", "Llama Q8_0 192"]
    y-axis "median ms" 0 --> 3
    bar [0.1257, 0.2440, 0.4963, 0.1953, 0.9888, 0.7636, 2.2102]
```

```mermaid
xychart-beta
    title "Scalar-twin attention medians — representative full_uncapped arms"
    x-axis ["SmolLM 64", "SmolLM 128", "SmolLM 256", "Gemma 64", "Gemma 256", "Llama Q8_0 64", "Llama Q8_0 192"]
    y-axis "median ms" 0 --> 3
    bar [0.4084, 0.6017, 1.1439, 0.5972, 1.8588, 1.7557, 4.6610]
```

```mermaid
xychart-beta
    title "Engine vs scalar delta percent — representative full_uncapped arms"
    x-axis ["SmolLM 64", "SmolLM 128", "SmolLM 256", "Gemma 64", "Gemma 256", "Llama Q8_0 64", "Llama Q8_0 192"]
    y-axis "delta percent" -70 --> 0
    bar [-69.22, -59.45, -56.61, -67.30, -46.80, -56.50, -52.60]
```

`data.json` and `report.html`, when present in a report directory, are optional machine-readable/Chart.js extras under the current Markdown/Mermaid reporting contract; the committed tables plus Mermaid charts carry the authoritative posture numbers.
