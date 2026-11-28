# Q4_K row-tile local probe — 2026-11-28T17-48-18Z

Scope: dev-box synthetic `q4k-widebatch` attribution for the unpromoted staged-row traversal seam (`engine.cpu.tuning.q4k_row_tile_batch_width`). The raw log is authoritative; tables summarize key medians and bands. Markdown/Mermaid are the report contract here.

## Posture

| item | value |
|---|---|
| Host posture | local AVX2 dev box, `avx2=yes`, threads=8, reps=5 |
| Bench command | `dotnet run --project bench/Lair.Bench -c Release -- q4k-widebatch --threads 8 --reps 5 --row-tile 16,32,64` |
| Synthetic shapes | gate/up-style `11008x2048`, down-style `2048x11008` |
| Counts measured | 1, 8, 16, 32, 64 |
| Arms | float auto/streaming/tile plus row-tile widths 16/32/64 |
| Bit parity | every eligible count group reported `arms_bit_parity=bit_identical` |

## Key medians lower better (ms)

### Gate/up-style shape: `11008x2048`

| Count | auto | streaming | tile | rowtile-w16 | rowtile-w32 | rowtile-w64 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | **3.743** [3.251–8.291], band 134.66% | 8.129 [7.469–9.777], band 28.39% | 4.159 [3.449–4.436], band 23.73% | 9.054 [8.948–9.987], band 11.47% | skipped below width | skipped below width |
| 32 | 8.919 [8.352–9.238], band 9.93% | 23.442 [21.839–24.401], band 10.93% | **6.858** [6.313–7.264], band 13.86% | 35.510 [33.064–37.469], band 12.40% | 40.939 [39.172–42.144], band 7.26% | skipped below width |
| 64 | 15.617 [14.820–16.101], band 8.21% | 44.322 [40.099–52.614], band 28.24% | **11.815** [11.650–12.583], band 7.90% | 48.756 [46.382–53.719], band 15.05% | 55.271 [53.768–56.125], band 4.27% | 57.045 [54.880–60.163], band 9.26% |

```mermaid
xychart-beta
  title "Gate/up-style local row-tile medians (lower better)"
  x-axis ["auto", "streaming", "tile", "rowtile-w16", "rowtile-w32", "rowtile-w64"]
  y-axis "ms" 0 --> 70
  bar [8.919, 23.442, 6.858, 35.510, 40.939, null]
```

### Down-style shape: `2048x11008`

| Count | auto | streaming | tile | rowtile-w16 | rowtile-w32 | rowtile-w64 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | **4.546** [4.092–5.032], band 20.69% | 9.955 [9.546–10.691], band 11.50% | 4.344 [4.163–5.097], band 21.50% | 11.951 [11.409–13.291], band 15.75% | skipped below width | skipped below width |
| 32 | 7.902 [5.092–8.820], band 47.18% | 20.113 [18.948–20.980], band 10.10% | **6.557** [6.108–7.400], band 19.71% | 20.645 [14.237–25.863], band 56.32% | 20.724 [14.061–21.228], band 34.58% | skipped below width |
| 64 | 15.976 [14.722–18.921], band 26.29% | 42.425 [39.112–42.717], band 8.50% | **12.907** [12.230–13.998], band 13.70% | 62.082 [60.636–66.818], band 9.96% | 63.864 [60.293–67.163], band 10.76% | 56.029 [51.674–58.269], band 11.77% |

```mermaid
xychart-beta
  title "Down-style local row-tile medians (lower better)"
  x-axis ["auto", "streaming", "tile", "rowtile-w16", "rowtile-w32", "rowtile-w64"]
  y-axis "ms" 0 --> 70
  bar [7.902, 20.113, 6.557, 20.645, 20.724, null]
```

## Interpretation

- The staged-row arm is bit-identical under the bench's float parity guard at every eligible count group.
- Locally it does **not** beat either auto or tile at useful wide counts; on both default shapes its medians sit near or beyond the deliberately degraded streaming fallback once staging gets large enough to matter.
- This supports the hypothesis that removing weight re-walks pays for itself in activation-block reads per chain instead of keeping packed rows hot on this AVX box, but it does not justify promotion locally and leaves target-host attribution as the decision gate.

## Verification commands run before committing candidate E status

| Command | Result |
|---|---|
| `dotnet build Lair.sln -c Release --nologo -v minimal` | Build succeeded, 0 warnings, 0 errors |
| `dotnet test Lair.sln --filter "FullyQualifiedName~Q4KRowTileTests" -c Release --nologo -v minimal` | Passed: 33/33 |
| `dotnet test Lair.sln --filter "Category=DenseWeightFusion\|Kernel\|CpuTuning\|Profile&Category!=Cuda" -c Release --nologo -v minimal` | Passed: 510/510 unchanged |
| `dotnet test Lair.sln --filter "Category=Kernel\|CpuTuning&Category!=Cuda" -c Release --nologo -v minimal` | Passed: 872/872 |
| `dotnet test Lair.sln --filter Category=Parity -c Release --nologo -v minimal` | Passed: 154/154 unchanged |

## Decision posture

Candidate E remains landed-but-unpromoted. Auto posture stays 0; no public YAML/config key is exposed from this commit. The local run rejects promotion locally and does not close the candidate by itself because target-host Xeon band-separated attribution at counts 32/64 across quota postures is still required before any production/default change or promotion claim.
