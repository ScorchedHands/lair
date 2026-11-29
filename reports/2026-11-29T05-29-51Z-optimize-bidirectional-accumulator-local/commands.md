# Commands — bidirectional attention accumulator attribution, 2026-11-29

Host: 13th Gen Intel Core i9-13900K (24 physical / 32 logical cores), Windows 11 Pro build 26300, .NET SDK 10.0.403, AVX2 host (`avx2=True` in every posture line). Local dev box, not the lab Xeon; no CUDA participation anywhere (CPU-only arms, `Category!=Cuda`).

## Build / gates

```powershell
dotnet build Lair.sln                              # Debug: 0 warnings / 0 errors
dotnet test Lair.sln -c Release --nologo --filter "FullyQualifiedName~BidirectionalAttentionKernelTests"
dotnet test Lair.sln -c Release --nologo --filter "Category=DenseWeightFusion|Kernel|CpuTuning|Profile&Category!=Cuda"
dotnet test Lair.sln -c Release --nologo --filter "Category=Parity"
```

## Measurement harness (new bench verb, no engine posture or config change)

`encoder-attention` times one encoder-shaped `LayerOps.BidirectionalAttention` call per arm: this build's kernel against a bench-local twin of that same kernel as it stood before its accumulator loops were vectorized. Both arms read the same real KV bytes produced by an untimed `TransformerModel.Encode` pass over the fixture, share the same backend instance and dot calls, and are checked bit-for-bit against each other in-run (`bit_parity=` on every group line). Each group runs one untimed parity pass, two untimed settle passes (forward then reversed), then 3 timed rounds with the arm order rotated round by round so neither arm gets a warmer machine state.

```powershell
dotnet run --project bench\Lair.Bench -c Release --no-build -- encoder-attention `
  --model "C:\source\gitlab.scorchedhands.com\personal\LAIR\models\SmolLM-135M-Instruct-F16.gguf" `
  --threads 1 --reps 3 --lengths 64,128,256            # -> smollm-f16-t1.txt

dotnet run --project bench\Lair.Bench -c Release --no-build -- encoder-attention `
  --model "C:\source\gitlab.scorchedhands.com\personal\LAIR\models\SmolLM-135M-Instruct-F16.gguf" `
  --threads 8 --reps 3 --lengths 256                   # -> smollm-f16-t8.txt

dotnet run --project bench\Lair.Bench -c Release --no-build -- encoder-attention `
  --model "C:\source\gitlab.scorchedhands.com\personal\LAIR\models\gemma-3-1b-it-Q3_K_S.gguf" `
  --threads 1 --reps 3 --lengths 64,256                # -> gemma3-q3ks-t1.txt

dotnet run --project bench\Lair.Bench -c Release --no-build -- encoder-attention `
  --model "C:\source\gitlab.scorchedhands.com\personal\LAIR\models\Llama-3.2-1B-Instruct-Q8_0.gguf" `
  --threads 4 --reps 3 --lengths 64,192                # -> llama32-q8-t4.txt
```

Model files are the main checkout's pinned fixtures addressed by absolute path (this worktree carries no `models/` directory). Shapes per group: encoder chunk width 8 queries (`TransformerModel.EncodeChunkTokens`), last layer of the fixture, three range shapes — unbounded `[0..n-1]` uncapped at the profile's own softcap value (every pinned fixture resolves `profile_softcap=0`, so that arm is the uncapped path), a capped full-range arm with `softcap=50.0` forced on to exercise the cap branch, and a backward-only windowed span (`window = min(n, 256)`) ending at each query.

## Method note (what "before" means here)

The before-arm is not a second build of the engine: it is the pre-change kernel body — same selection resolution, same per-head ascending walk over that selection's positions, same `CpuBackend.Dot` and cap order, plain scalar rescale / weighted-add / normalize loops — carried verbatim in the bench harness (`ScalarTwin`) so both arms run interleaved inside one process against identical operands. That keeps the comparison host-state-fair; window-level numbers below are therefore derived from measured substage medians and labelled as such rather than presented as measured windows.

## Gates re-run on the final tree (2026-11-29, after docs and bench harness landed)

```powershell
dotnet build Lair.sln --nologo                                             # 0 Warning(s), 0 Error(s)
dotnet test Lair.sln -c Release --filter "Category=DenseWeightFusion|Kernel|CpuTuning|Profile&Category!=Cuda"   # Passed: 710, Failed: 0 — trx parse shows BidirectionalAttentionKernelTests admitted = 200
dotnet test Lair.sln -c Release --filter Category=Parity                   # Passed: 154, Failed: 0 (Duration 1 m 32 s)
```

Documentation link check for the changed pages (`docs/engine/cpu-kernels.md`, `docs/engine/tricks-and-tweaks.md`, `docs/engine/measurement-harnesses.md`, `DEVELOP.md`): every relative markdown link resolves and both report paths named there exist.

`data.json` and `report.html` are derived from the committed raw arm logs in this directory after measurement; they do not change engine posture or config, only render machine-readable summaries/charts for the already-measured arms.
