using Lair.Backends.Cpu;
using Lair.Contracts;

namespace Lair.Tests;

/// <summary>
/// The Q4_K row-tile batch traversal (internal, unpromoted): what a posture may and may not run with it, its bit-identity against every other
/// float Q4_K route in this build, and the refusal semantics that keep an attribution measurement honest. No resolved posture states a width for it;
/// only an internal seam does. Whatever claims a pass, each chain keeps its own eight-lane accumulator walking that row's groups and chunks in
/// ascending order with the same fused dequant arithmetic (<c>fma(scale, q, -(min * m))</c>), the same scalar-tail cleanup over exactly those ragged
/// positions, and the same lane reduction — so batched equals independent single-vector calls equals threaded at any worker count. The seam refuses
/// rather than substitute: it claims only an eligible Q4_K pass (block-aligned columns, this backend's vector posture, a staged row block that fits
/// its budget), never reaches another format or a fused pair, and leaves a pass already claimed by the integer executor or a stated tile crossover on
/// what that claim chose. A ragged column count is refused outright because the staged walk folds those elements into vector lanes while the streaming
/// kernel splits them into scalar chain adds — measuring both under one arm name would hide which route produced a number.
/// </summary>
[Trait("Category", "Kernel")]
public sealed class Q4KRowTileTests
{
    // The dense feed-forward geometries this traversal exists for, plus shapes that straddle quant-block boundaries with block-aligned columns:
    // one 256-element super-block, several super-blocks, and a partial final tile of rows. Ragged column counts are covered by the refusal cases below.
    private static readonly (int Rows, int Cols)[] MatrixSizes = [(100, 160), (9, 288), (130, 544), (512, 1024), (1536, 2048)];

    // Counts at and above the stated crossover, ragged counts across nothing but the batch itself, and the ceiling every dense kernel's scratch is sized for.
    private static readonly int[] RowTileCounts = [8, 9, 16, 32, 63, 64];

    // ---------------------------------------------------------------- no posture promotes it: only a stated width claims a pass

    [Fact]
    public void Resolve_Q4KRowTileWidthStaysUnpromotedAtEveryPosture()
    {
        Assert.Equal(0, CpuKernelTuning.Resolve(32, vectorPosture: true, CpuKernelTuningOverrides.Auto).Q4KRowTileBatchWidth); // no auto posture states a width for it
        Assert.Equal(0, CpuKernelTuning.Resolve(1, vectorPosture: false, CpuKernelTuningOverrides.Auto).Q4KRowTileBatchWidth); // and without a vector posture nothing runs anyway
    }

    [Fact]
    public void Resolve_Q4KRowTilePinResolvesExactly()
    {
        foreach (int width in new[] { 0, 1, 8, 32, 64 })
        {
            CpuKernelTuning tuning = CpuKernelTuning.Resolve(32, vectorPosture: true, new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = width });

            Assert.Equal(width, tuning.Q4KRowTileBatchWidth);
        }
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(65)] // past the batch ceiling every dense kernel's scratch is sized for
    public void Resolve_Q4KRowTilePinOutsideItsSpan_RefusesNamingQualifiedKeyAndValue(int value)
    {
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(
            () => CpuKernelTuning.Resolve(8, vectorPosture: true, new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = value }));

        Assert.Equal("engine.cpu.tuning.q4k_row_tile_batch_width", error.ParamName);
        Assert.Contains($"engine.cpu.tuning.q4k_row_tile_batch_width {value}", error.Message);
    }

    [Fact]
    public void BackendOpen_AutoPostureResolvesZero_StatedWidthResolvesExactly()
    {
        using CpuBackend unpinned = new(threads: 8);
        Assert.Equal(0, unpinned.ResolvedTuning.Q4KRowTileBatchWidth); // an auto open keeps today's traversal at every posture

        using CpuBackend pinned = new(threads: 8, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 32 });
        Assert.Equal(32, pinned.ResolvedTuning.Q4KRowTileBatchWidth); // and only a stated width opens it there
    }

    // ---------------------------------------------------------------- bit-identity against every other float Q4_K route here

    public static TheoryData<int, int> MatrixSizesData()
    {
        TheoryData<int, int> data = [];
        foreach ((int rows, int cols) in MatrixSizes)
        {
            data.Add(rows, cols);
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(MatrixSizesData))]
    public void GemvBatch_Q4KRowTile_IsBitIdenticalToTheResolvedRoute(int rows, int cols)
    {
        foreach (int count in RowTileCounts)
        {
            (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 81_000 + count, vectors: count);
            WeightRef weight = new(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K);

            using CpuBackend resolved = new(threads: 1); // today's traversal: the scratch route above a full chain group, streaming below it.
            float[] expected = new float[count * rows];
            resolved.GemvBatch(inputs, count, weight, expected);

            using CpuBackend rowTile = new(threads: 1, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });
            float[] actual = new float[count * rows];
            rowTile.GemvBatch(inputs, count, weight, actual);

            BatchKernelTests.AssertBitsEqual(expected, actual, $"Q4_K row-tile route at {rows}x{cols} count {count}");
        }
    }

    [Theory]
    [MemberData(nameof(MatrixSizesData))]
    public void GemvBatch_Q4KRowTile_BatchedEqualsIndependentSingleVectorCalls(int rows, int cols)
    {
        const int Count = 32;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 82_000 + cols, vectors: Count);
        TensorShape shape = new([rows, cols]);
        WeightRef weight = new(weights, shape, QuantFormat.Q4_K);

        using CpuBackend solo = new(threads: 1); // one vector per call through the single-vector kernel.
        float[] expected = new float[Count * rows];
        for (int b = 0; b < Count; b++)
        {
            solo.Gemv(inputs.AsSpan(b * cols, cols), weight, expected.AsSpan(b * rows, rows));
        }

        using CpuBackend rowTile = new(threads: 1, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });
        float[] actual = new float[Count * rows];
        rowTile.GemvBatch(inputs, Count, weight, actual);

        BatchKernelTests.AssertBitsEqual(expected, actual, $"batched Q4_K row-tile route at {rows}x{cols} against {Count} single-vector calls");
    }

    [Theory]
    [MemberData(nameof(MatrixSizesData))]
    public void GemvBatch_Q4KRowTile_ThreadedEqualsSingleThreaded(int rows, int cols)
    {
        const int Count = 32;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 83_000 + cols, vectors: Count);
        WeightRef weight = new(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K);

        using CpuBackend single = new(threads: 1, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });
        float[] expected = new float[Count * rows];
        single.GemvBatch(inputs, Count, weight, expected);

        // Forced tiny row blocks past the threshold hand every row to a worker: each participant stages nothing and walks whole rows from this call's one staged activation block.
        using CpuBackend threaded = new(threads: 8, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8, RowBlock = 3, ParallelRowThreshold = 1 });
        float[] actual = new float[Count * rows];
        threaded.GemvBatch(inputs, Count, weight, actual);

        BatchKernelTests.AssertBitsEqual(expected, actual, $"threaded Q4_K row-tile route at {rows}x{cols}");
    }

    [Theory]
    [InlineData(1)] // below the stated crossover: this seam says nothing about the pass, so today's traversal runs bit-for-bit
    [InlineData(3)]
    [InlineData(7)]
    public void GemvBatch_Q4KBelowRowTileWidth_KeepsResolvedRoute_BitIdentical(int count)
    {
        const int Rows = 300;
        const int Cols = 1024;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q4_K, seed: 84_000 + count, vectors: count);
        WeightRef weight = new(weights, new TensorShape([Rows, Cols]), QuantFormat.Q4_K);

        using CpuBackend reference = new(threads: 1);
        float[] expected = new float[count * Rows];
        reference.GemvBatch(inputs, count, weight, expected);

        using CpuBackend pinned = new(threads: 1, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });
        float[] actual = new float[count * Rows];
        pinned.GemvBatch(inputs, count, weight, actual);

        BatchKernelTests.AssertBitsEqual(expected, actual, $"Q4_K batch({count}) below the stated row-tile width at {Rows}x{Cols}");
    }

    // ---------------------------------------------------------------- eligibility budget and refusal semantics: refuse naming what cannot be held

    [Fact]
    public void GemvBatch_Q4KRowTile_RaggedQuantColumns_RefuseNamingTheAlignmentInsteadOfSubstituting()
    {
        const int Rows = 130;
        const int Cols = 300; // not a multiple of Q4_K's 32-element groups: the streaming kernel splits that final group into scalar chain adds

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q4_K, seed: 85_000, vectors: 16); // the packed bytes stay referenced by the call inside the lambda below: WeightRef is a ref struct and cannot live outside it.

        using CpuBackend pinned = new(threads: 1, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });

        ArgumentException error = Assert.Throws<ArgumentException>(() => pinned.GemvBatch(inputs, 16, new WeightRef(weights, new TensorShape([Rows, Cols]), QuantFormat.Q4_K), new float[16 * Rows]));

        Assert.Equal("w", error.ParamName); // the refusal comes from GemvBatch's own weight argument
        Assert.Contains("engine.cpu.tuning.q4k_row_tile_batch_width=8", error.Message);
        Assert.Contains($"{Cols} columns", error.Message); // the refusal names the shape term it cannot hold instead of running another traversal.
    }

    [Fact]
    public void GemvBatch_Q4KRowTile_RaggedQuantColumns_BelowStatedWidth_KeepStreamingRouteBitIdentical()
    {
        const int Rows = 130;
        const int Cols = 300;
        const int Count = 7; // below the crossover: nothing is claimed, so no eligibility gate speaks about this pass

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q4_K, seed: 86_000, vectors: Count);
        WeightRef weight = new(weights, new TensorShape([Rows, Cols]), QuantFormat.Q4_K);

        using CpuBackend reference = new(threads: 1);
        float[] expected = new float[Count * Rows];
        reference.GemvBatch(inputs, Count, weight, expected);

        using CpuBackend pinned = new(threads: 1, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });
        float[] actual = new float[Count * Rows];
        pinned.GemvBatch(inputs, Count, weight, actual);

        BatchKernelTests.AssertBitsEqual(expected, actual, "a stated row-tile width below its crossover leaves a ragged-column batch on its streaming route");
    }

    [Fact]
    public void GemvBatch_Q4KRowTile_StagedRowBlockOverBudget_RefusesNamingTheBudget()
    {
        const int Rows = 2;
        const int Cols = 16_384; // block-aligned, so only the staged-row-block budget can refuse this call: (count + 1) * cols floats of staging
        const int Count = 64;

        long needed = CpuBackend.Q4KRowTileStagedFloats(Count, Cols);
        Assert.True(needed > CpuKernelTuning.RowTileScratchFloatsMax); // the seam's own budget arithmetic, asserted before it is quoted in a refusal

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q4_K, seed: 87_000, vectors: Count);

        using CpuBackend pinned = new(threads: 1, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });

        ArgumentException error = Assert.Throws<ArgumentException>(() => pinned.GemvBatch(inputs, Count, new WeightRef(weights, new TensorShape([Rows, Cols]), QuantFormat.Q4_K), new float[Count * Rows])); // WeightRef is a ref struct: the refused call builds it inside the lambda.

        Assert.Contains("engine.cpu.tuning.q4k_row_tile_batch_width=8", error.Message);
        Assert.Contains($"{needed} floats", error.Message); // both terms of the staged row block: one float per activation vector and column plus the materialized weight row.
        Assert.Contains($"budget of {CpuKernelTuning.RowTileScratchFloatsMax} floats", error.Message);
    }

    [Fact]
    public void GemvBatch_Q4KRowTile_StagedRowBlockJustInsideBudget_RunsBitIdentically()
    {
        const int Rows = 5;
        const int Cols = 16_128; // (count + 1) * cols lands just under the budget: this call stages and measures instead of refusing
        const int Count = 64;

        long needed = CpuBackend.Q4KRowTileStagedFloats(Count, Cols);
        Assert.True(needed <= CpuKernelTuning.RowTileScratchFloatsMax && (long)(Count + 1) * 16_384 > CpuKernelTuning.RowTileScratchFloatsMax);

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q4_K, seed: 88_000, vectors: Count);
        WeightRef weight = new(weights, new TensorShape([Rows, Cols]), QuantFormat.Q4_K);

        using CpuBackend reference = new(threads: 1); // auto staging ceiling covers this width too, so both arms stage a row and only the chain grouping differs.
        float[] expected = new float[Count * Rows];
        reference.GemvBatch(inputs, Count, weight, expected);

        using CpuBackend pinned = new(threads: 1, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });
        float[] actual = new float[Count * Rows];
        pinned.GemvBatch(inputs, Count, weight, actual);

        BatchKernelTests.AssertBitsEqual(expected, actual, $"Q4_K row-tile route at a staged row block of {needed} floats");
    }

    [Fact]
    public void GemvBatch_Q4KRowTile_ScalarPosture_RefusesNamingTheVectorPosture()
    {
        const int Rows = 130;
        const int Cols = 544;
        const int Count = 8;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q4_K, seed: 89_000, vectors: Count);

        using CpuBackend scalarPosture = new(threads: 1, allowAvx2: false, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });
        Assert.Equal(IntegerDotPath.Scalar, scalarPosture.ResolvedIntegerDotPath);

        ArgumentException error = Assert.Throws<ArgumentException>(() => scalarPosture.GemvBatch(inputs, Count, new WeightRef(weights, new TensorShape([Rows, Cols]), QuantFormat.Q4_K), new float[Count * Rows])); // a stated crossover this posture cannot stage refuses instead of running reference dots under its name.

        Assert.Contains("engine.cpu.tuning.q4k_row_tile_batch_width=8", error.Message);
        Assert.Contains("without its vector posture", error.Message); // the staged chains and the staged row are AVX2 work: a scalar backend says so instead of measuring something else.
    }

    // ---------------------------------------------------------------- each seam claims only its own traversal

    [Fact]
    public void GemvBatch_Q4KRowTilePin_DoesNotExtendToQ6K()
    {
        const int Rows = 300;
        const int Cols = 1024;
        const int Count = 16;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q6_K, seed: 90_000, vectors: Count);
        WeightRef weight = new(weights, new TensorShape([Rows, Cols]), QuantFormat.Q6_K);

        using CpuBackend reference = new(threads: 1);
        float[] expected = new float[Count * Rows];
        reference.GemvBatch(inputs, Count, weight, expected);

        using CpuBackend pinnedForQ4K = new(threads: 1, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });
        float[] actual = new float[Count * Rows];
        pinnedForQ4K.GemvBatch(inputs, Count, weight, actual);

        BatchKernelTests.AssertBitsEqual(expected, actual, "the Q4_K row-tile pin leaves a Q6_K batch on its own traversal"); // no format substitution anywhere.
    }

    [Fact]
    public void GemvBatch_Q4KRowTile_AndIntegerDotPin_IntegerExecutorKeepsThePass()
    {
        const int Rows = 130;
        const int Cols = 544;
        const int Count = 16;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q4_K, seed: 91_000, vectors: Count);
        WeightRef weight = new(weights, new TensorShape([Rows, Cols]), QuantFormat.Q4_K);

        using CpuBackend integerOnly = new(threads: 1, cpuFeatures: new CpuFeaturePosture(Avx2Available: true, AvxVnniAvailable: false), tuning: new CpuKernelTuningOverrides { Q4KIntegerDotBatchWidth = 8 });
        Assert.Equal(IntegerDotPath.Avx2, integerOnly.ResolvedIntegerDotPath); // the rung both seams could claim this pass on, forced so it holds on any machine
        float[] expected = new float[Count * Rows];
        integerOnly.GemvBatch(inputs, Count, weight, expected);

        using CpuBackend bothStated = new(threads: 1, cpuFeatures: new CpuFeaturePosture(Avx2Available: true, AvxVnniAvailable: false), tuning: new CpuKernelTuningOverrides { Q4KIntegerDotBatchWidth = 8, Q4KRowTileBatchWidth = 8 });
        float[] actual = new float[Count * Rows];
        bothStated.GemvBatch(inputs, Count, weight, actual);

        BatchKernelTests.AssertBitsEqual(expected, actual, "a pass already claimed by the integer executor is not re-claimed by a stated row-tile width"); // separate measurement seams over the same rows, never stacked routes.
    }

    [Fact]
    public void GemvBatch_Q4KRowTile_AndQ4KMatmulRoutePin_TileExecutorKeepsThePass()
    {
        const int Rows = 130;
        const int Cols = 544;
        const int Count = 16;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q4_K, seed: 92_000, vectors: Count);
        WeightRef weight = new(weights, new TensorShape([Rows, Cols]), QuantFormat.Q4_K);

        using CpuBackend tileOnly = new(threads: 1, tuning: new CpuKernelTuningOverrides { MatmulRouteBatchWidthQ4K = 8 });
        float[] expected = new float[Count * Rows];
        tileOnly.GemvBatch(inputs, Count, weight, expected);

        using CpuBackend bothStated = new(threads: 1, tuning: new CpuKernelTuningOverrides { MatmulRouteBatchWidthQ4K = 8, Q4KRowTileBatchWidth = 8 });
        float[] actual = new float[Count * Rows];
        bothStated.GemvBatch(inputs, Count, weight, actual);

        BatchKernelTests.AssertBitsEqual(expected, actual, "a pass already claimed by a stated tile crossover is not re-claimed by the row-tile seam"); // and neither claim changes what either route writes.
    }

    [Fact]
    public void TryGemvBatchSharedInput_Q4KPair_FusesAtStatedRowTileWidth_BitIdenticallyToDefaultPosture()
    {
        const int Rows = 256;
        const int Cols = 1024;
        const int Count = 16;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q4_K, seed: 93_000, vectors: Count);
        WeightRef weight = new(weights, new TensorShape([Rows, Cols]), QuantFormat.Q4_K);

        using CpuBackend defaultPosture = new(threads: 1);
        float[] expectedA = new float[Count * Rows];
        float[] expectedB = new float[Count * Rows];
        Assert.True(((IDenseWeightPairFusion)defaultPosture).TryGemvBatchSharedInput(inputs, Count, weight, expectedA, weight, expectedB));

        using CpuBackend statedWidth = new(threads: 1, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8 });
        float[] outA = new float[Count * Rows];
        float[] outB = new float[Count * Rows];

        Assert.True(((IDenseWeightPairFusion)statedWidth).TryGemvBatchSharedInput(inputs, Count, weight, outA, weight, outB)); // the seam says nothing about a shared-input pair: that traversal is its own measured posture
        BatchKernelTests.AssertBitsEqual(expectedA, outA, $"gate side at {Rows}x{Cols} under a stated row-tile width");
        BatchKernelTests.AssertBitsEqual(expectedB, outB, $"up side at {Rows}x{Cols} under a stated row-tile width");
    }

    [Fact]
    public void GemvBatch_Q4KRowTile_ThreadedAndStaticPartition_IsBitIdenticalToDynamicClaiming()
    {
        const int Rows = 512;
        const int Cols = 1024;
        const int Count = 32;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(Rows, Cols, QuantFormat.Q4_K, seed: 94_000, vectors: Count);
        WeightRef weight = new(weights, new TensorShape([Rows, Cols]), QuantFormat.Q4_K);

        using CpuBackend dynamic = new(threads: 8, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8, RowBlock = 3, ParallelRowThreshold = 1 });
        float[] expected = new float[Count * Rows];
        dynamic.GemvBatch(inputs, Count, weight, expected);

        // The other unpromoted dispatch seam over the same rows: contiguous per-participant ranges walking whole rows from one staged activation block.
        using CpuBackend staticPartition = new(threads: 8, tuning: new CpuKernelTuningOverrides { Q4KRowTileBatchWidth = 8, StaticRowPartitionBatchWidth = 8, RowBlock = 3, ParallelRowThreshold = 1 });
        float[] actual = new float[Count * Rows];
        staticPartition.GemvBatch(inputs, Count, weight, actual);

        BatchKernelTests.AssertBitsEqual(expected, actual, "row-tile rows claimed by contiguous ranges write the same bytes as dynamically claimed blocks");
    }
}
