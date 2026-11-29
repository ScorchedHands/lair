# Candidate F local placement-gate probe — Windows dev box (2026-11-29)

This report records the landed internal/bench-pinned repacked Q4_K residency **placement gate** on the local AVX-VNNI dev box. It proves refusal and fact-token semantics only; it does not provide target-host throughput evidence or any promotion claim. The host family is Windows, so Linux affinity/memory-policy/`numa_maps` proof cannot be claimed here.

## Measurement posture

- Tool: `bench/Lair.Bench` verb `q4k-widebatch`.
- Local build: Release binaries already built from the Candidate F worktree state; commands used `dotnet bench/Lair.Bench/bin/Release/net10.0/Lair.Bench.dll ...` to avoid repeated rebuilds.
- Shape/count arms in this smoke report: synthetic Q4_K matrix `512x256`, count `8`, threads `1`, reps `3`. This is a refusal/fact-token probe, not the target-host Candidate F gate (`counts 32/64` on both feed-forward shapes).
- Kernel/backend posture forced by bench: AVX2-only backend with Q4_K repacked residency width pinned to `8`; activation quantization divergence from float arms is classified as integer-route loss.

## Commands and outcomes

| Command | Exit | Outcome recorded in raw log |
|---|---:|---|
| `q4k-widebatch --threads 1 --reps 3 --shapes 512x256 --counts 8 --repacked-residency 8` | `0` | Passive placement facts printed; promotion claim unavailable because no Linux lane and no node ask. See `raw-passive.log`. |
| `q4k-widebatch --threads 1 --reps 3 --shapes 512x256 --counts 8 --repacked-residency 8 --repacked-residency-node auto` | `0` | Host-auto mode resolved no node on Windows and printed facts/refusal; measurement continued without promotion proof. See `raw-auto.log`. |
| `q4k-widebatch --threads 1 --reps 3 --shapes 512x256 --counts 8 --repacked-residency 8 --require-repacked-placement` | `0` for the overall run; repacked arm refused before timing. Strict placement gate refusal names missing Linux primitives and no node ask. See `raw-strict-refusal.log`. |
| `q4k-widebatch --threads 1 --reps 3 --shapes 512x256 --counts 8 --repacked-residency 8 --repacked-residency-node 0` | `0` for the overall run; repacked arm refused before allocation. Stated node refusal names this host family as stating no NUMA nodes. See `raw-stated0-refusal.log`. |

## Key local facts and refusals

- Passive mode records:
  - `mode=passive`, `node_asked=none`, `pages_by_node=unreadable`, `promotion_proof=[no:...]`.
  - Backend promotion claim unavailable because the copy was unasked and no Linux placement lane exists.
- Host-auto mode on Windows records:
  - `mode=hostauto`, `node_resolution=[no Linux placement lane on this host family]`, `affinity=[refused:no node resolved from this host's worker placement]`.
- Strict passive ask refuses because strict proof cannot be built without a real node ask and Linux primitives.
- Stated Windows node `0` refuses before allocation because the host states no NUMA nodes; it does not fall back to an unproven residency under a claimed node id.

## Local arm medians from passive run (`512x256`, count 8, threads 1)

Lower is better for `med_ms`. These numbers are posture facts only and do not satisfy Candidate F promotion evidence because the target-host gate requires counts `32/64` on both feed-forward shapes under pinned/unpinned/HT postures.

| Arm | med_ms | min_ms | max_ms | ns_per_mac | gflops | weight_gbs |
|---|---:|---:|---:|---:|---:|---:|
| auto | 1.714 | 1.705 | 1.777 | 1.6349 | 1.223 | 0.043 |
| streaming | 1.687 | 1.680 | 1.759 | 1.6086 | 1.243 | 0.044 |
| tile | 0.190 | 0.178 | 0.217 | 0.1810 | 11.049 | 0.388 |
| repacked-w8 passive | 0.322 | 0.318 | 0.334 | 0.3071 | 6.513 | 0.229 |

The same passive run classified resident-copy divergence against the float bit-parity guard as:
- `arms_bit_parity=bit_identical` for float arms,
- `repacked-w8_divergence=[differing_elements=4096/4096,max_abs_diff=3.198E+000]`.

This divergence is expected activation-quantization classification from the landed integer resident route; it is not a promotion claim and does not widen any Parity gate.

```mermaid
xychart-beta
  title "Local q4k-widebatch count8 med_ms lower better"
  x-axis ["auto", "streaming", "tile", "repacked-w8"]
  y-axis "med_ms" 0 --> 2
  bar [1.714, 1.687, 0.190, 0.322]
```

## Decision posture for this local evidence

Candidate F's placement gate is landed as an internal measurement seam with honest refusal semantics on Windows: passive facts are recorded but cannot carry a promotion claim; strict asks refuse when locality cannot be proven; stated node ids refuse before allocation where the host states no NUMA topology. No default dense route changes, and no public YAML/config knob was added. Target-host Xeon attribution is still required before any resident-copy traversal can be promoted or closed as a substrate candidate.