# Candidate F fixed target-host probe — Xeon residency placement (2026-11-29)

Scope: committed target-host attribution for the landed internal/bench-pinned repacked Q4_K residency **placement gate** after the Linux `set_mempolicy` syscall and cpu_set_t sizing fix at commit `b339706af1a1602f8b09669f34f87abd5ef1f26d`. Raw logs in this directory are authoritative; Markdown tables summarize key medians, ranges, and placement facts. This probe does **not** promote a default posture or expose public YAML/config keys.

## Posture facts

Host profile: `lair-lab` Xeon CPU-only measurement lane with two NUMA nodes recorded by the run:
- node0 CPUs: `0-15,32-47` (physical cores plus HT siblings)
- node1 CPUs: `16-31,48-63`

Tool/build posture from `host.json`, `commands.md`, and raw logs:
- Bench verb: `q4k-widebatch`.
- Shapes/counts: synthetic Q4_K feed-forward matrices `11008x2048` (gate/up-style) and `2048x11008` (down-style), counts 32 and 64.
- Repacked arm options: `--repacked-residency 8 --repacked-cap-mb auto --repacked-residency-node auto`.
- Resident synthetic block bytes per prepared copy: `23953408`; first-touch window: `first_touch_pages=5848`, `first_touch_bytes=23953408`.
- Arms measured beside baselines: `auto`, `streaming`, `tile`, `integer-dot`, and `repacked-w8`.

The earlier host probe `reports/...2026-11-29T01-48-37Z-probe-q4k-residency-placement-xeon` is superseded diagnostic evidence for the first syscall/mask bug. This fixed directory carries the promotion decision after that fix.

## Placement proof facts

| Posture | Shape | `pages_by_node` from raw logs | Promotion proof |
|---:|---|---:|---|
| node0 physical-core threads=8 (`taskset -c 0-15`) | `11008x2048` | `N0=5995` | yes — all counted pages attributed to asked node 0 under applied affinity/`MPOL_BIND` first-touch |
| node0 physical-core threads=8 (`taskset -c 0-15`) | `2048x11008` | `N0=5995` | yes — all counted pages attributed to asked node 0 under applied affinity/`MPOL_BIND` first-touch |
| node0 HT-pinned threads=16 (`taskset -c 0-15,32-47`) | `11008x2048` | `N0=6147` | yes — all counted pages attributed to asked node 0 under applied affinity/`MPOL_BIND` first-touch |
| node0 HT-pinned threads=16 (`taskset -c 0-15,32-47`) | `2048x11008` | `N0=6147` | yes — all counted pages attributed to asked node 0 under applied affinity/`MPOL_BIND` first-touch |
| unpinned threads=32 | `11008x2048` | `N0=6449,N1=2` | no — 2 of the 6451 counted pages landed on node1 despite applied affinity/`MPOL_BIND` first-touch |
| unpinned threads=32 | `2048x11008` | `N0=6450,N1=1` | no — 1 of the 6451 counted pages landed on node1 despite applied affinity/`MPOL_BIND` first-touch |

The fixed run shows that the placement primitives now work: each posture records restored preparing-thread affinity and an applied memory policy. The strict locality gate still refuses unpinned threads=32 because `/proc/self/numa_maps` attributes a small number of resident-copy pages to node1.

## Throughput medians vs baselines

Lower `med_ms` is better. Baseline row uses the best measured non-repacked arm by median; ranges are min–max from raw logs. "Not separated" means candidate/baseline ranges overlap or the difference does not clear both arms' noise bands enough to promote.

| Posture | Shape / count | Best baseline med [min–max] | `repacked-w8` med [min–max] | Δ vs best baseline | Reading |
|---:|---|---:|---:|---:|---|
| node0 physical threads=8 | `11008x2048` @32 | tile 17.203 [16.609–20.043] | 14.735 [13.497–16.740] | −14.4% | possible improvement, not separated vs noisy `tile` band |
| node0 physical threads=8 | `11008x2048` @64 | tile 26.179 [22.663–30.372] | 23.962 [22.311–25.955] | −8.5% | possible improvement, not separated vs noisy `tile` band |
| node0 physical threads=8 | `2048x11008` @32 | tile 21.988 [17.699–28.279] | 18.314 [17.320–22.419] | −16.7% | possible improvement, not separated vs noisy `tile` band |
| node0 physical threads=8 | `2048x11008` @64 | tile 39.802 [30.184–42.125] | 44.972 [33.495–48.062] | +13.0% | null/regression inside overlapping bands |
| node0 HT-pinned threads=16 | `11008x2048` @32 | tile 10.117 [9.740–12.857] | 9.896 [9.529–14.158] | −2.2% | near tie / noise-overlapped |
| node0 HT-pinned threads=16 | `11008x2048` @64 | tile 14.260 [13.298–15.397] | 13.102 [12.509–15.285] | −8.1% | possible improvement, not separated vs overlapping bands |
| node0 HT-pinned threads=16 | `2048x11008` @32 | tile 11.851 [11.653–12.297] | 12.155 [12.008–12.549] | +2.6% | near tie / slight regression inside bands |
| node0 HT-pinned threads=16 | `2048x11008` @64 | tile 25.017 [20.994–26.157] | 26.939 [25.720–27.641] | +7.7% | null/regression inside overlapping bands |
| unpinned threads=32 | `11008x2048` @32 | tile 7.744 [6.526–10.706] | 6.781 [5.962–13.430] | −12.4% | possible improvement, not separated and proof unavailable |
| unpinned threads=32 | `11008x2048` @64 | tile 12.002 [11.478–17.397] | 12.998 [12.009–16.793] | +8.3% | null/mixed inside bands and proof unavailable |
| unpinned threads=32 | `2048x11008` @32 | tile 8.889 [7.542–11.222] | 12.902 [11.642–14.553] | +45.1% | clear regression vs baselines and proof unavailable |
| unpinned threads=32 | `2048x11008` @64 | tile 15.192 [14.259–21.648] | 23.496 [21.361–24.195] | +54.7% | clear median/stddev regression vs baselines and proof unavailable |

## Verdict

Candidate F target-host attribution is now committed, but the promotion gate fails:

- The placement primitives are fixed and produce proven node-local residency in pinned physical-core and HT-pinned postures for both synthetic feed-forward shapes.
- Unpinned threads=32 still cannot prove strict locality because 1–2 pages out of roughly 6450 land on node1 despite applied affinity and `MPOL_BIND`.
- Performance against current baselines is mixed: pinned/HT arms show possible improvements in some cells, but not clean band-separated wins versus the noisy `tile` baseline across all postures; unpinned threads=32 shows clear down-shape regressions while also lacking proof.

Therefore Candidate F remains a landed-but-unpromoted internal measurement seam only. No default dense route changes, no public YAML/config key is exposed, and Parity goldens remain untouched because default traversal never engages the resident repacked Q4_K path. Any future reopening needs either a stricter page-locality substrate that survives unpinned worker dispersion or fresh real-model stage-profile evidence separating a residency win from cross-NUMA null/regression without relying on unproven unpinned arms.
