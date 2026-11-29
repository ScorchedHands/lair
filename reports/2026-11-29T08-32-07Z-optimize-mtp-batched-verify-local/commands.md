# Commands behind this run

All commands ran from `C:\source\gitlab.scorchedhands.com\personal\LAIR\.agent-worktrees\mvp7` (branch `phase/mvp7`). The bench resolves the pinned fixture through its own relative-path walk, so every command below uses the default model path; each raw log's first line records the resolved absolute file and byte count.

## Correctness gates (Release unless noted)

```powershell
dotnet build Lair.sln                                   # Debug full-solution gate: 0 Warning(s), 0 Error(s)
dotnet build Lair.sln -c Release                        # Release build for every gate below
dotnet test tests/Lair.Tests -c Release --no-build --filter "FullyQualifiedName~MtpBatchedVerifyTests"   # raw/mtp-new-class.log — Passed: 10, Failed: 0 (8 s)
dotnet test tests/Lair.Tests -c Release --no-build --filter "Category=Mtp"                               # raw/mtp-category.log    — Passed: 22, Failed: 0 (12 s)
dotnet test tests/Lair.Tests -c Release --no-build --filter "Category=Parity"                            # raw/parity.log          — Passed: 154, Failed: 0 (2 m 11 s)
dotnet test tests/Lair.Tests -c Release --no-build --filter "Category=Prefill|Engine|Kv|Attention|Kernel|Serve|Mtp&Category!=Cuda"   # raw/noncuda.log — Passed: 1050, Failed: 0 (4 m 38 s)
```

## Measurement matrix

One command per posture; `--threads` selects the CPU backend quota (`allowAvx2: true` is the bench default), `--context`, `--decode`, `--windows` and `--draft-window` are the harness knobs unchanged from before this change. Each arm advances one continuous drafted run with a single generation ceiling of `1 + (windows + 1) * decodeTokens = 129` generated tokens: one untimed warm advance plus three timed windows of `decodeTokens` each.

```powershell
dotnet run --project bench/Lair.Bench -c Release --no-build -- mtp --threads 4 --context 256 --decode 32 --windows 3 --draft-window 1   # raw/t4-w1.log
dotnet run --project bench/Lair.Bench -c Release --no-build -- mtp --threads 4 --context 256 --decode 32 --windows 3 --draft-window 2   # raw/t4-w2.log
dotnet run --project bench/Lair.Bench -c Release --no-build -- mtp --threads 4 --context 256 --decode 32 --windows 3 --draft-window 4   # raw/t4-w4.log
dotnet run --project bench/Lair.Bench -c Release --no-build -- mtp --threads 4 --context 256 --decode 32 --windows 3 --draft-window 8   # raw/t4-w8.log
dotnet run --project bench/Lair.Bench -c Release --no-build -- mtp --threads 8 --context 256 --decode 32 --windows 3 --draft-window 1   # raw/t8-w1.log
dotnet run --project bench/Lair.Bench -c Release --no-build -- mtp --threads 8 --context 256 --decode 32 --windows 3 --draft-window 2   # raw/t8-w2.log
dotnet run --project bench/Lair.Bench -c Release --no-build -- mtp --threads 8 --context 256 --decode 32 --windows 3 --draft-window 4   # raw/t8-w4.log
dotnet run --project bench/Lair.Bench -c Release --no-build -- mtp --threads 8 --context 256 --decode 32 --windows 3 --draft-window 8   # raw/t8-w8.log
dotnet run --project bench/Lair.Bench -c Release --no-build -- mtp --threads 1 --context 256 --decode 32 --windows 3 --draft-window 4   # raw/t1-w4.log
dotnet run --project bench/Lair.Bench -c Release --no-build -- mtp --threads 1 --context 256 --decode 32 --windows 3 --draft-window 8   # raw/t1-w8.log
```

Each run exits `0`, which requires all four drafted arms' streams to equal the undrafted reference and both batched arms' tallies to equal their sequential twins; the per-arm `equivalence=match` lines are in every raw log.
