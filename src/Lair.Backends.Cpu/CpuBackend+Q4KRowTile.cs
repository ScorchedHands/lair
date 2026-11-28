using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Lair.Contracts;

namespace Lair.Backends.Cpu;

/// <summary>
/// Q4_K row-tile batch traversal (internal, unpromoted): the activation block a call carries is staged once for this matrix — one copy of every
/// batch vector into one slab, built in the dispatch scope before any weight walk and shared read-only by every participant — then each weight row
/// is materialized exactly once with the same fused-scale dequant kernel the scratch route already runs (<see cref="DequantQ4KAvx2"/>), and one
/// ascending pass of that hot staged row's eight-column chunks feeds the whole batch's accumulator chains instead of re-walking it once per chain
/// group. The shape is what the wide-batch measurements left open: today's auto route keeps up to <see cref="CpuKernelTuning.ChainGroupMax"/>
/// register-resident chains live and pays ceil(count / group) walks of its staged row, while this arm trades that register residency for a single
/// walk over a staged activation block. Which side wins at counts 32 and above is a target-host question no posture decides, so nothing resolves to it
/// (see CpuKernelTuning). Bit-identity holds by construction: every chain still advances its own eight-lane accumulator through that row's ascending
/// groups and chunks with the same fused dequant arithmetic the streaming kernels build in a register — <c>fma(scale, q, -(min * m))</c> stored once
/// versus held once — adds at most seven scalar tail elements per group against the stored value of exactly those positions (ragged column widths are
/// excluded by eligibility before staging happens: they keep their streaming route's own split), and folds with the same <see cref="HSum"/> reduction,
/// so batched equals solo equals threaded at any worker count whatever row block a dispatch splits between participants. Staging copies operands and
/// grouping chooses which chains share one walk; neither can move a value. The seam refuses rather than substitute: it runs only over the float Q4_K
/// batched-dot routes (a pass another unpromoted claim already took stays on what that claim chose, exactly as an integer or resident-copy arm does),
/// needs this backend's vector posture and block-aligned columns, and requires its staged row block — one float per (activation vector, column) plus
/// the materialized weight row every chunk feeds from — to fit <see cref="CpuKernelTuning.RowTileScratchFloatsMax"/>. A stated width that cannot be held
/// names what it cannot hold instead of running another traversal.
/// </summary>
public sealed unsafe partial class CpuBackend
{
    /// <summary>Whether this call's stated crossover claims it for the row-tile traversal at all: only when a width is stated (no resolved posture states one) and its batch count reached it.</summary>
    internal bool Q4KRowTileStated(QuantFormat format, int count) =>
        _tuning.Q4KRowTileBatchWidth > 0 && format == QuantFormat.Q4_K && count >= _tuning.Q4KRowTileBatchWidth;

    /// <summary>The staged row block one call needs, in floats: the activation slab (one float per activation vector and column) plus one materialized weight row. Reported in floats so a refusal names both terms against the ceiling it exceeded.</summary>
    internal static long Q4KRowTileStagedFloats(int count, int cols) => (long)(count + 1) * cols;

    /// <summary>Why a stated crossover cannot run this call, or null when nothing claims the pass and the resolved traversal runs unchanged. Every reason names the qualified key so an attribution run can tell "refused" from "not asked for".</summary>
    internal string? Q4KRowTileRefusal(QuantFormat format, int cols, int count)
    {
        CpuKernelTuning tuning = _tuning;

        if (tuning.Q4KRowTileBatchWidth == 0 || count < tuning.Q4KRowTileBatchWidth)
        {
            return null; // unstated or below its crossover: this seam says nothing about the pass.
        }

        if (format != QuantFormat.Q4_K)
        {
            return $"engine.cpu.tuning.q4k_row_tile_batch_width={tuning.Q4KRowTileBatchWidth} states the Q4_K row-tile traversal, but this pass carries weights in format {format}: no other format takes that walk.";
        }

        if (!_useAvx2)
        {
            return $"engine.cpu.tuning.q4k_row_tile_batch_width={tuning.Q4KRowTileBatchWidth} states the Q4_K row-tile traversal, but this backend is opened without its vector posture: the staged chains are Vector256 accumulator lanes and the staged row comes from the AVX2 dequant kernel.";
        }

        if (cols % 32 != 0)
        {
            return $"engine.cpu.tuning.q4k_row_tile_batch_width={tuning.Q4KRowTileBatchWidth} states the Q4_K row-tile traversal, but this matrix has {cols} columns: a partial final quant group leaves ragged elements for scalar chain adds at positions the staged walk folds into vector lanes, so unaligned widths keep their streaming kernel instead.";
        }

        long needed = Q4KRowTileStagedFloats(count, cols);
        if (needed > CpuKernelTuning.RowTileScratchFloatsMax)
        {
            return $"engine.cpu.tuning.q4k_row_tile_batch_width={tuning.Q4KRowTileBatchWidth} states the Q4_K row-tile traversal for a batch of {count} at {cols} columns, which stages {needed} floats (one per activation vector and column plus one materialized weight row) — past this build's staged-row-block budget of {CpuKernelTuning.RowTileScratchFloatsMax} floats.";
        }

        return null;
    }

    // One call's staged activation block, built once for the whole matrix pass: every batch vector copied in order into one slab ahead of any weight walk.
    // The copy is a pure operand move — each chain later reads exactly its own vector's values at the same positions it would have read them from the
    // caller's buffer — so no output value depends on staging happening, and the slab is read-only for every participant that shares it.
    private static void StageQ4KRowTileActivations(float* inputs, float* slab, int count, int cols)
    {
        long total = (long)count * cols;

        long i = 0;
        for (; i + 8 <= total; i += 8)
        {
            Avx.Store(slab + i, Avx.LoadVector256(inputs + i)); // whole vectors: the block is count x cols of contiguous floats.
        }

        for (; i < total; i++)
        {
            slab[i] = inputs[i]; // ragged copy tail of a partial vector block: same values, scalar move.
        }
    }

    /// <summary>
    /// One row's row-tile walk over this call's staged activation block. The weight row is materialized once with its own bit-exact dequant kernel — the
    /// stored value of every position is exactly the fused-scale chunk the streaming kernels hold in a register — and one ascending pass of eight-column
    /// chunks feeds every chain's stack-resident accumulator, so no chain group re-walks this row. Chain order, chunk positions, tail accumulation, and the
    /// final reduction are those of every other float Q4_K batch route here; only which chains share a walk differs. Callers hold pinned spans for the whole
    /// call, stage nothing inside a weight-row loop, and run this for a row block whatever participant claimed it.
    /// </summary>
    private static void RowBatchDotQ4KRowTile(byte* rowBytes, float* slabBase, int cols, int count, int rows, float* outBase)
    {
        float[]? scratch = s_rowScratch;
        if (scratch is null || scratch.Length < cols)
        {
            scratch = new float[cols]; // the same per-thread row staging the fused-pair and scratch routes already grow to their widest matrix.
            s_rowScratch = scratch;
        }

        Span<float> acc = stackalloc float[MaxBatch * 8];
        Span<float> tail = stackalloc float[MaxBatch];
        BatchInit(acc, tail, count); // the same per-row chain block every batch kernel zeroes before its walk.

        fixed (float* pScratch = scratch)
        fixed (float* pAcc = acc)
        {
            DequantQ4KAvx2(rowBytes, pScratch, cols); // one dequant pass per weight row: the unpacking work happens once for every chain of this call.

            for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
            {
                for (int j = 0; j < 8; j++)
                {
                    int subStart = baseIdx + j * 32;
                    if (subStart >= cols)
                    {
                        break; // zero-padded tail block: no elements left to consume.
                    }

                    int limit = Math.Min(32, cols - subStart); // the dequant kernel stores nothing past the real column count either.

                    for (int c = 0; c + 8 <= limit; c += 8)
                    {
                        Vector256<float> wchunk = Avx.LoadVector256(pScratch + subStart + c); // one hot staged-row read feeds every chain of the batch.
                        for (int b = 0; b < count; b++)
                        {
                            float* chain = pAcc + b * 8;
                            Avx.Store(chain, Fma.MultiplyAdd(Avx.LoadVector256(slabBase + (long)b * cols + subStart + c), wchunk, Avx.LoadVector256(chain)));
                        }
                    }

                    for (int l = (limit / 8) * 8; l < limit; l++)
                    {
                        // Partial final chunk of the group: scalar cleanup against this position's stored value, at most seven elements per group.
                        float w = pScratch[subStart + l];
                        for (int b = 0; b < count; b++)
                        {
                            tail[b] += w * slabBase[(long)b * cols + subStart + l];
                        }
                    }
                }
            }

            BatchFinish(pAcc, tail, count, rows, outBase); // each chain's eight lanes fold with the reduction every other Q4_K batch route uses.
        }
    }
}
