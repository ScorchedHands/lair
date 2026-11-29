# Batched draft-verify seam: CPU measurement and verdict

Scope: what `BatchedDraftVerifier` (`src/Lair.Models/Engine/BatchedDraftVerifier.cs`) costs against the sequential accept-prefix path and an undrafted run, on the pinned CPU fixture. As of 2026-11-29. Raw logs for every number below live in this directory's `raw/`; the exact commands are in [commands.md](./commands.md).

## Measurement posture

| Fact | Value |
|---|---|
| Model file | `models/SmolLM-135M-Instruct-F16.gguf`, 270,885,792 bytes (resolved absolute in each raw log's first line) |
| Geometry | arch `llama`, layers 30, hidden 576, vocab 49152, FP32 KV posture |
| Backend path | CPU backend with explicit thread quota (`--threads`), AVX2 allowed; decode steps through the ordinary single-vector route, verify windows through the prompt-window row route with an all-row output head |
| Harness | `bench/Lair.Bench` verb `mtp`, Release build, `dotnet run --project bench/Lair.Bench -c Release` |
| Run shape | context 256, one untimed warm advance plus three timed windows of 32 tokens each, generation ceiling 129 generated tokens per arm (first token from prompt logits + 128 decode positions), `blockTokens: 8`, pool capacity as printed in each log (`poolBlocks=`) |
| Arms | undrafted greedy baseline; sequential drafted arms via `SpeculativeDecoder`; batched drafted arms via `BatchedDraftVerifier` — scripted oracle head (replays the reference continuation, accept rate 1.0000 everywhere) and always-wrong head (a provably out-of-continuation id at every position, accept rate 0.0000) |
| Engine ceiling | one verify window carries at most `MaxDraftVerifyRows = 32` rows in a single sub-batch on this engine (`TransformerModel.MaxDraftVerifyRows`) |

## Accepted-draft throughput (oracle head, accept rate 1.0000)

Medians of the three timed windows, tokens/s; multipliers are batched arm ÷ baseline and batched ÷ sequential arm from the same run. `windowForwards` counts one bounded window forward per boundary; `stepsAdvanced` is identical on both drafted arms in every posture (tally parity lines in each raw log).

| Thread quota | Draft window | Baseline tok/s | Sequential tok/s (×baseline) | Batched tok/s | ×Baseline | ×Sequential | Window forwards for 128 tokens |
|---|---|---|---|---|---|---|---|
| 4 | 1 | 74.468 | 73.305 (0.984) | 42.935 | **0.577** | 0.586 | 128 |
| 4 | 2 | 66.561 | 73.031 (1.097) | 78.353 | **1.177** | 1.073 | 64 |
| 4 | 4 | 72.327 | 78.938 (1.091) | 109.389 | **1.512** | 1.386 | 32 |
| 4 | 8 | 75.327 | 74.040 (0.983) | 156.590 | **2.079** | 2.115 | 16 |
| 8 | 1 | 63.013 | 63.908 (1.014) | 37.874 | **0.601** | 0.593 | 128 |
| 8 | 2 | 62.873 | 65.931 (1.049) | 69.306 | **1.102** | 1.051 | 64 |
| 8 | 4 | 59.617 | 62.035 (1.041) | 103.406 | **1.735** | 1.667 | 32 |
| 8 | 8 | 59.543 | 58.786 (0.987) | 158.707 | **2.665** | 2.700 | 16 |
| 1 | 4 | 30.732 | 31.851 (1.036) | 48.073 | **1.564** | 1.509 | 32 |
| 1 | 8 | 34.164 | 33.715 (0.987) | 53.134 | **1.555** | 1.576 | 16 |

```mermaid
xychart-beta
    title "Batched vs undrafted median tok/s, oracle head, threads=4"
    x-axis ["window 1", "window 2", "window 4", "window 8"]
    y-axis "batched / baseline multiplier" 0 --> 3
    bar [0.5766, 1.1772, 1.5124, 2.0788]
```

```mermaid
xychart-beta
    title "Batched vs undrafted median tok/s, oracle head, threads=8"
    x-axis ["window 1", "window 2", "window 4", "window 8"]
    y-axis "batched / baseline multiplier" 0 --> 3
    bar [0.6010, 1.1023, 1.7345, 2.6654]
```

The tables above are authoritative; the charts restate them for shape only. A one-proposal window is slower than stepping in every posture: with nothing to amortize it pays scratch seeding and region copies per token. From two proposals up, batching wins wherever drafts keep being accepted — a 128-token run that spends 16 window forwards instead of 128 decode steps reaches 2.079× (4 threads) and 2.665× (8 threads) of the undrafted median.

## Rejected-draft cost (always-wrong head, accept rate 0.0000)

| Thread quota | Draft window | Batched tok/s | ×Baseline | Window forwards for 128 tokens |
|---|---|---|---|---|
| 4 | 1 | 49.356 | 0.663 | 128 |
| 4 | 2 | 41.501 | 0.624 | 128 |
| 4 | 4 | 28.253 | 0.391 | 128 |
| 4 | 8 | 20.978 | 0.279 | 128 |
| 8 | 1 | 38.972 | 0.619 | 128 |
| 8 | 2 | 34.546 | 0.549 | 128 |
| 8 | 4 | 29.900 | 0.502 | 128 |
| 8 | 8 | 20.081 | 0.337 | 128 |
| 1 | 4 | 13.059 | 0.425 | 128 |
| 1 | 8 | 8.864 | 0.260 | 128 |

This is the seam's honest cost when drafts do not pan out: every window row still runs its attention and carries the shared weight pass, while only the pending token's own position commits to the served sequence — so a rejected-everything run costs one full-width window per token instead of one narrow decode step. The sequential arm under the same head stays near baseline (its acceptance dies at each boundary's first proposal having consumed no extra rows), which is why `×Sequential` for these arms sits between 0.29 and 0.70 in the raw logs.

## Equivalence and safety facts

- All ten postures: four drafted arms per run compared position-by-position against the undrafted reference continuation, all reporting `equivalence=match`; runs exit non-zero on any drift, and every log under `raw/` exited 0.
- Tally parity lines in each raw log report batched tallies equal to the sequential arm's for both heads (`StepsAdvanced`, proposed/accepted/rejected, mismatched steps, fully accepted steps).
- Test-side gates over the same fixture: byte-level K/V equality against an undrafted run after drafting with oracle and always-wrong heads, per-boundary sequence-length tracking under ragged/clamped windows, scratch block discipline (pool footprint equals what the served sequence alone needs while drafted sequences are alive, and returns to its pre-drafting value once they are released), refusal of a window wider than `MaxDraftVerifyRows` without touching the sequence or tallies, and identical greedy streams and tallies at thread quotas 1 and 4 — see `tests/Lair.Tests/MtpBatchedVerifyTests.cs`, gate lines in [commands.md](./commands.md).

## Verdict

The batched draft-verify seam is a **measured improvement under sustained acceptance on this CPU fixture, landed unpromoted**: it changes nothing about served models (no config key, no route selection, no default behavior change), and remains reachable only through host-supplied drafting assemblies in bench/test code. `MaxDraftVerifyRows` stays 32 rows per sub-batch here; the seam refuses qwen4exp engines and quantized KV pairs by name rather than running another posture behind them (`TransformerModel.RequireDraftVerifySeam`). The wrong-head table above is the documented cost of that posture choice: unaccepted speculative width costs throughput, exactly as it does in any accept-prefix verifier.
