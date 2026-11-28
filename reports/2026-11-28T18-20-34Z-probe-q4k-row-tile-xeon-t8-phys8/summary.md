# Q4_K row-tile Xeon probe — 2026-11-28T18-20-34Z

Scope: target-host attribution for the landed-but-unpromoted staged-row traversal seam (`engine.cpu.tuning.q4k_row_tile_batch_width`). Raw logs in this directory are authoritative; Markdown tables summarize key medians and bands. This report closes Candidate E as a measurement probe only — no promotion/default posture change is accepted from these numbers.

## Host build / worktree posture

| item | value |
|---|---|
| Host | `lair-lab`, root@192.168.33.53:22, Xeon E5-2683 v4 dual socket |
| NUMA posture names used | node0 physical cores `taskset -c 0-15`; node0 HT-pinned `taskset -c 0-15,32-47`; unpinned host affinity |
| Host worktree | `/root/lair-measurements/qwen25-small-cpu/repo-q4k-row-tile` at commit `31a122ddc72e96c0b907b284f1052845779bb9de` |
| Bench build command | `/usr/local/dotnet/dotnet build bench/Lair.Bench/Lair.Bench.csproj -c Release --nologo -v minimal` |
| Build result | succeeded, 0 warnings, 0 errors; reused for all measurement logs below |

## Measurement commands

```text
taskset -c 0-15 timeout 900 /usr/local/dotnet/dotnet bench/Lair.Bench/bin/Release/net10.0/Lair.Bench.dll q4k-widebatch --threads 8 --reps 7 --counts 32,64 --row-tile 16,32,64 > wb-r1.log
taskset -c 0-15,32-47 timeout 900 /usr/local/dotnet/dotnet bench/Lair.Bench/bin/Release/net10.0/Lair.Bench.dll q4k-widebatch --threads 16 --reps 7 --counts 32,64 --row-tile 16,32,64 > wb-t16-node0ht.log
timeout 900 /usr/local/dotnet/dotnet bench/Lair.Bench/bin/Release/net10.0/Lair.Bench.dll q4k-widebatch --threads 32 --reps 7 --counts 32,64 --row-tile 16,32,64 > wb-unpinned-t32.log
```

## Key medians lower better (ms)

Bands are the per-arm `band_pct` from the raw logs. "Separated" means the row-tile arm's min/max band sits above the best auto/tile bands in that cell; where noted otherwise, overlap is with degraded streaming arms or noisy wider quotas.

| Posture | Count | Shape | tile med [band] | auto med [band] | Best rowtile width / med [band] | Verdict vs production routes |
|---|---:|---|---:|---:|---:|---|
| `taskset -c 0-15`, threads=8 | 32 | gate/up `11008x2048` | **14.955** [17.30%] | 21.885 [21.11%] | w16/w32 ≈ **55.19** / **55.20** [17.51%/11.32%] | null/regressive; row-tile separated above auto/tile |
| `taskset -c 0-15`, threads=8 | 64 | gate/up `11008x2048` | **24.486** [37.14%] | 36.789 [13.49%] | w64 **149.969** [9.10%] | null/regressive; row-tile separated far above auto/tile |
| `taskset -c 0-15`, threads=8 | 32 | down `2048x11008` | **18.057** [23.94%] | 23.336 [9.30%] | w32 **57.328** [18.37%] | null/regressive; row-tile separated above auto/tile |
| `taskset -c 0-15`, threads=8 | 64 | down `2048x11008` | **32.102** [25.25%] | 41.012 [18.20%] | w32 **147.716** [22.12%] | null/regressive; row-tile separated far above auto/tile |
| `taskset -c 0-15,32-47`, threads=16 | 32 | gate/up `11008x2048` | **8.095** [37.45%] | 11.430 [40.26%] | w32 **28.424** [16.53%] | null/regressive; row-tile separated above auto/tile despite HT noise |
| `taskset -c 0-15,32-47`, threads=16 | 64 | gate/up `11008x2048` | **12.796** [11.13%] | 18.700 [11.47%] | w64 **74.131** [5.96%] | null/regressive; row-tile separated above auto/tile |
| `taskset -c 0-15,32-47`, threads=16 | 32 | down `2048x11008` | **14.506** [28.96%] | 17.908 [30.86%] | w32 **39.922** [4.83%] | null/regressive; row-tile separated above auto/tile |
| `taskset -c 0-15,32-47`, threads=16 | 64 | down `2048x11008` | **16.697** [24.09%] | 22.359 [20.28%] | w64 **81.239** [12.68%] | null/regressive; row-tile separated above auto/tile |
| unpinned, threads=32 | 32 | gate/up `11008x2048` | **8.762** [21.73%] | 11.115 [43.65%] | w32 **29.544** [19.47%] | null/regressive; row-tile separated above auto/tile |
| unpinned, threads=32 | 64 | gate/up `11008x2048` | **12.376** [8.97%] | 18.636 [16.70%] | w32 **62.270** [6.40%] | null/regressive; row-tile separated far above auto/tile |
| unpinned, threads=32 | 32 | down `2048x11008` | **9.956** [29.95%] | 12.192 [32.39%] | w16 **23.669** [23.33%] | null/regressive; row-tile separated above auto/tile |
| unpinned, threads=32 | 64 | down `2048x11008` | **16.858** [18.16%] | 20.911 [26.97%] | w64 **67.683** [24.11%] | null/regressive; row-tile separated above auto/tile |

## Unpinned threads=32 count-64 medians (representative full arm set)

| Shape | auto | tile | streaming | rowtile-w16 | rowtile-w32 | rowtile-w64 |
|---|---:|---:|---:|---:|---:|---:|
| gate/up `11008x2048` | 18.636 [16.70%] | **12.376** [8.97%] | 66.909 [14.74%] | 65.851 [16.90%] | 62.270 [6.40%] | 64.022 [6.88%] |
| down `2048x11008` | 20.911 [26.97%] | **16.858** [18.16%] | 77.704 [16.66%] | 77.322 [24.16%] | 73.495 [16.38%] | 67.683 [24.11%] |

```mermaid
xychart-beta
  title "Unpinned threads=32 gate/up @64 med_ms (lower better)"
  x-axis ["auto", "tile", "streaming", "w16", "w32", "w64"]
  y-axis "ms" 0 --> 80
  bar [18.636, 12.376, 66.909, 65.851, 62.270, 64.022]
```

## Interpretation and closure posture

- Every eligible count group reported `arms_bit_parity=bit_identical`, so the candidate's correctness behavior is sound: it stages operands without changing accumulation semantics.
- Target-host attribution does not support promotion at any useful wide-count posture measured here: physical-core threads=8, node0 HT-pinned threads=16, and unpinned threads=32 all place row-tile arms behind auto/tile with separated bands versus the production routes in count 32/64 for both gate/up-style and down-style synthetic Q4_K shapes.
- The staged-row arm often sits near or beyond degraded streaming fallback once staging gets large enough to matter, matching the local dev-box null/regression rather than finding a Xeon-specific win.
- Candidate E is therefore closed as landed-but-unpromoted measurement seam only for this phase: auto posture remains `0`, no public YAML/config key is exposed from this commit, Parity goldens remain untouched because default traversal never engages the staged row, and promotion/default enablement is refused on committed local + target-host evidence.
- Future reopening should not continue micro-tuning this activation-slab idea alone; a next high-signal substrate move would need to combine resident/repacked weight placement with explicit node-local first-touch/placement or redesign matrix layout so the staged-row traversal can keep both weights and activations hot without paying staging overhead per pass.
