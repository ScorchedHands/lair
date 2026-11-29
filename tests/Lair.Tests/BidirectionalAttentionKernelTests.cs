using System.Runtime.InteropServices;

using Lair.Backends.Cpu;
using Lair.Contracts;
using Lair.Kv;
using Lair.Loader;
using Lair.Models;
using Lair.Models.Engine;
using Lair.Tokenizer;

namespace Lair.Tests;

/// <summary>
/// Bit-identity tests for the encoder-side attention accumulator walk: <see cref="LayerOps.BidirectionalAttention"/> now runs its
/// rescale-on-new-max, weighted-V add, and final normalization through the same eight-lane helpers every causal kernel uses —
/// <see cref="LayerOps.ScaleAccumulator"/> with a scalar tail past the last whole 8-lane group, and
/// <see cref="LayerOps.AccumulateWeighted"/> keeping the scalar loop's two roundings (multiply, then add) instead of a fused one.
/// Every lane compares the production kernel against a scalar reference written out in this file — literally the operation
/// sequence that walk ran before those helpers existed — byte for byte on the raw bits of each float, and covers head dimensions
/// that are whole 8-lane groups next to ones that leave a tail, grouped-query mappings where fewer kv-heads than heads share a
/// K/V row (including uneven groups), full ranges whose edges fall inside partial blocks, block-local mid-sequence windows,
/// backward-only windowed spans offset from the start of the table, and softcap on against softcap off. The restricted-range
/// lanes also prove each bidirectional row lands bit-for-bit on <see cref="LayerOps.CausalAttention"/> over the same positions —
/// with a cap active too, where scores differ before the online max sees them. A final lane replays real dense-fixture KV bytes
/// (a non-Qwen2 F16 model's encoder cache) through this kernel and against the scalar reference, so the claim is not limited to
/// synthetic operands. No tolerance appears anywhere in this file: every comparison below is on raw bits.
/// </summary>
[Trait("Category", "Kernel")]
public sealed class BidirectionalAttentionKernelTests
{
    // Head dimensions straddling the 8-lane vector boundary: exact groups, pure tails, mixed tails, and production-sized rows.
    private static readonly int[] HeadDims = [1, 3, 7, 8, 9, 12, 13, 16, 24, 31, 32, 33, 64];

    // Grouped-query geometries: a shared-kv-head run of every head, an even split, and an uneven split whose groups differ in length.
    private static readonly (int HeadCount, int KvHeadCount)[] GqaMappings = [(4, 1), (4, 2), (5, 2), (6, 2), (7, 3)];

    [Theory]
    [MemberData(nameof(HeadDimsAndMappings))]
    public void BidirectionalAttentionKernel_FullRange_MatchesScalarReference_BitForBit(int headDim, int headCount, int kvHeadCount)
    {
        const int Positions = 9; // spans two whole blocks plus a partial one at blockTokens 4
        Fixture fixture = Fixture.Build(headCount, kvHeadCount, headDim, positions: Positions);

        using CpuBackend backend = new(threads: 1, allowAvx2: true);
        using BlockPool pool = new(blockTokens: 4, layerCount: 1, kvHeads: kvHeadCount, headDim, capacityBlocks: 8, backend);
        using SequenceKv kv = new(pool);
        fixture.WriteTo(kv);

        int region = headCount * headDim;
        float[] production = new float[Positions * region];
        LayerOps.BidirectionalAttention(
            backend, fixture.QPositions, Positions, queryPositionOffset: 0, fromPosition: 0, toPosition: Positions - 1,
            headCount, kvHeadCount, headDim, kv, layer: 0, attnScale: 0.125f, softcap: 0f, window: 0, production);

        float[] reference = ReferenceBidirectionalAttention(
            backend, fixture, kv, Positions, queryPositionOffset: 0, fromPosition: 0, toPosition: Positions - 1,
            headCount, kvHeadCount, headDim, softcap: 0f, window: 0);

        AssertBitsEqual(reference, production, $"full-range bidirectional attention at headDim={headDim} heads={headCount} kvHeads={kvHeadCount}");

        foreach (float v in production)
        {
            Assert.True(float.IsFinite(v), "a full-range bidirectional output entry is not finite");
        }
    }

    [Theory]
    [MemberData(nameof(HeadDimsAndMappings))]
    public void BidirectionalAttentionKernel_BlockLocalRange_MatchesScalarReference_BitForBit(int headDim, int headCount, int kvHeadCount)
    {
        const int Positions = 10;
        Fixture fixture = Fixture.Build(headCount, kvHeadCount, headDim, positions: Positions);

        using CpuBackend backend = new(threads: 1, allowAvx2: true);
        using BlockPool pool = new(blockTokens: 3, layerCount: 1, kvHeads: kvHeadCount, headDim, capacityBlocks: 8, backend);
        using SequenceKv kv = new(pool);
        fixture.WriteTo(kv);

        // A chunk-local window whose edges fall inside partial blocks at both ends: the selection this call must walk exactly.
        int region = headCount * headDim;
        float[] production = new float[Positions * region];
        LayerOps.BidirectionalAttention(
            backend, fixture.QPositions, Positions, queryPositionOffset: 0, fromPosition: 2, toPosition: 7,
            headCount, kvHeadCount, headDim, kv, layer: 0, attnScale: 0.125f, softcap: 4f, window: 0, production);

        float[] reference = ReferenceBidirectionalAttention(
            backend, fixture, kv, Positions, queryPositionOffset: 0, fromPosition: 2, toPosition: 7,
            headCount, kvHeadCount, headDim, softcap: 4f, window: 0);

        AssertBitsEqual(reference, production, $"block-local [2..7] bidirectional attention at headDim={headDim} heads={headCount} kvHeads={kvHeadCount}");
    }

    [Theory]
    [MemberData(nameof(HeadDimsAndMappings))]
    public void BidirectionalAttentionKernel_WindowedBackwardSpan_MatchesScalarReference_BitForBit(int headDim, int headCount, int kvHeadCount)
    {
        const int Positions = 10; // KV positions 0..9
        const int QueryOffset = 3; // the queries live at 3..6, so each backward span clamps against fromPosition for some of them
        const int Window = 4;

        Fixture fixture = Fixture.Build(headCount, kvHeadCount, headDim, positions: Positions);

        using CpuBackend backend = new(threads: 1, allowAvx2: true);
        using BlockPool pool = new(blockTokens: 3, layerCount: 1, kvHeads: kvHeadCount, headDim, capacityBlocks: 8, backend);
        using SequenceKv kv = new(pool);
        fixture.WriteTo(kv);

        int region = headCount * headDim;
        float[] production = new float[Positions * region]; // oversized buffer: only the query rows this call writes are compared
        LayerOps.BidirectionalAttention(
            backend, fixture.QPositions, Positions - QueryOffset, queryPositionOffset: QueryOffset, fromPosition: 1, toPosition: Positions - 1,
            headCount, kvHeadCount, headDim, kv, layer: 0, attnScale: 0.125f, softcap: 4f, window: Window, production);

        float[] reference = ReferenceBidirectionalAttention(
            backend, fixture, kv, Positions - QueryOffset, queryPositionOffset: QueryOffset, fromPosition: 1, toPosition: Positions - 1,
            headCount, kvHeadCount, headDim, softcap: 4f, window: Window);

        AssertBitsEqual(reference, production.AsSpan(0, (Positions - QueryOffset) * region), $"windowed backward span at headDim={headDim} heads={headCount} kvHeads={kvHeadCount}");
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void BidirectionalAttentionKernel_WindowedSpan_MatchesCausalKernel_BitForBit(bool withSoftcap)
    {
        const int Positions = 10;
        const int QueryOffset = 2;
        const int Window = 3;
        float softcap = withSoftcap ? 50f : 0f;

        foreach (int headDim in new[] { 8, 13 }) // an exact group and a tail row at production-like widths
        {
            Fixture fixture = Fixture.Build(headCount: 4, kvHeadCount: 2, headDim, positions: Positions);

            using CpuBackend backend = new(threads: 1, allowAvx2: true);
            using BlockPool pool = new(blockTokens: 3, layerCount: 1, kvHeads: 2, headDim, capacityBlocks: 8, backend);
            using SequenceKv kv = new(pool);
            fixture.WriteTo(kv);

            int region = 4 * headDim;
            float[] bidirectionalOut = new float[(Positions - QueryOffset) * region];
            LayerOps.BidirectionalAttention(
                backend, fixture.QPositions, Positions - QueryOffset, queryPositionOffset: QueryOffset, fromPosition: 0, toPosition: Positions - 1,
                4, 2, headDim, kv, layer: 0, attnScale: 0.125f, softcap, window: Window, bidirectionalOut);

            // The same positions under the decode kernel's own narrowing: identical selection, identical online-softmax order.
            for (int p = 0; p < Positions - QueryOffset; p++)
            {
                float[] causalOut = new float[region];
                LayerOps.CausalAttention(
                    backend, fixture.QPositions.AsSpan(p * region, region), 4, 2, headDim, kv, layer: 0, position: QueryOffset + p,
                    attnScale: 0.125f, softcap, window: Window, causalOut);

                AssertBitsEqual(
                    causalOut, bidirectionalOut.AsSpan(p * region, region),
                    $"query at position {QueryOffset + p} under a backward-only window of {Window} (softcap={softcap}) against CausalAttention");
            }
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void BidirectionalAttentionKernel_CausalPrefixRange_MatchesCausalKernel_BitForBit(bool withSoftcap)
    {
        const int Positions = 7; // two whole blocks plus a partial tail block
        float softcap = withSoftcap ? 4f : 0f;

        foreach ((int headCount, int kvHeadCount) in GqaMappings)
        {
            Fixture fixture = Fixture.Build(headCount, kvHeadCount, headDim: 9, positions: Positions); // a pure-tail dimension against every mapping

            using CpuBackend backend = new(threads: 1, allowAvx2: true);
            using BlockPool pool = new(blockTokens: 4, layerCount: 1, kvHeads: kvHeadCount, headDim: 9, capacityBlocks: 8, backend);
            using SequenceKv kv = new(pool);
            fixture.WriteTo(kv);

            int region = headCount * 9;
            for (int p = 0; p < Positions; p++)
            {
                float[] causalOut = new float[region];
                LayerOps.CausalAttention(
                    backend, fixture.QPositions.AsSpan(p * region, region), headCount, kvHeadCount, 9, kv, layer: 0, position: p,
                    attnScale: 0.125f, softcap, window: 0, causalOut);

                float[] prefixOut = new float[(p + 1) * region]; // one query whose visible range is exactly the causal prefix
                LayerOps.BidirectionalAttention(
                    backend, fixture.QPositions.AsSpan(p * region, region), queryCount: 1, queryPositionOffset: p, fromPosition: 0, toPosition: p,
                    headCount, kvHeadCount, 9, kv, layer: 0, attnScale: 0.125f, softcap, window: 0, prefixOut);

                AssertBitsEqual(
                    causalOut, prefixOut.AsSpan(0, region),
                    $"bidirectional over the [0..{p}] causal prefix (heads={headCount} kvHeads={kvHeadCount} softcap={softcap}) against CausalAttention");
            }
        }
    }

    // ---------------------------------------------------------------- dense real-model lane

    /// <summary>
    /// The same accumulator claim over bytes that came from a model rather than this file's fixture arithmetic: the encoder cache of
    /// <c>models/SmolLM-135M-Instruct-F16.gguf</c> — an unquantized dense non-Qwen2 checkpoint, so neither its architecture nor its
    /// weight format is the quantized Q4_K_M lane this repo's other reports lean on. Its stored K/V rows are replayed through the
    /// production bidirectional kernel and against the scalar reference below, with each query head's operands taken from real cached
    /// K rows so every dot sees model-derived floats. The case skips when the fixture is absent, like the repo's other real-model lanes.
    /// </summary>
    [Fact]
    public void BidirectionalAttentionKernel_DenseFixtureKv_MatchesScalarReference_BitForBit()
    {
        string? modelPath = ModelFixture.ResolveRepoRelative("models/SmolLM-135M-Instruct-F16.gguf");
        if (modelPath is null)
        {
            return; // real-model tests skip when the fixture is absent
        }

        using GgufFile gguf = GgufFile.Open(modelPath);

        GgufTokenizer tokenizer = GgufTokenizer.FromGguf(gguf);
        int[] prompt = BuildPrompt(tokenizer, 12);

        using CpuBackend backend = new(threads: 1, allowAvx2: true);
        using TransformerModel model = TransformerModel.Open(gguf, backend, maxContextTokens: 32);
        Assert.Contains(QuantFormat.F16, model.MatmulWeightFormats); // the dense unquantized posture this lane names
        Assert.DoesNotContain(QuantFormat.Q4_K, model.MatmulWeightFormats); // and not the quantized route the other attention lanes lean on

        using BlockPool pool = new(blockTokens: 4, layerCount: model.Desc.LayerCount, kvHeads: model.Desc.KvHeadCount, headDim: model.Desc.HeadDim, capacityBlocks: 8, backend);
        using SequenceKv kv = new(pool);

        float[] encoded = model.Encode(prompt, kv); // fills every position's K/V for every layer with real forward-derived floats
        Assert.Equal(prompt.Length * model.Desc.HiddenSize, encoded.Length);
        foreach (float v in encoded)
        {
            Assert.True(float.IsFinite(v), "the dense fixture encode produced a non-finite hidden value");
        }

        int headCount = model.Desc.HeadCount;
        int kvHeadCount = model.Desc.KvHeadCount;
        int headDim = model.Desc.HeadDim;
        int region = headCount * headDim;
        float attnScale = 1f / MathF.Sqrt(headDim);

        // Two layers' worth of real KV, two range shapes: the whole table and a block-local mid-sequence span with a cap active.
        foreach (int layer in new[] { 0, model.Desc.LayerCount - 1 })
        {
            foreach ((int fromPosition, int toPosition) in new[] { (0, prompt.Length - 1), (2, prompt.Length - 3) })
            {
                // Queries come out of the cache itself: each head's operand is that kv-head's K row at another real position.
                float[] qPositions = new float[prompt.Length * region];
                for (int p = 0; p < prompt.Length; p++)
                {
                    int operandPosition = (p + 1) % prompt.Length;
                    ReadOnlySpan<float> kRow = kv.ReadK(operandPosition, layer);
                    for (int h = 0; h < headCount; h++)
                    {
                        int kvHead = h * kvHeadCount / headCount;
                        kRow.Slice(kvHead * headDim, headDim).CopyTo(qPositions.AsSpan(p * region + h * headDim, headDim));
                    }
                }

                float[] production = new float[prompt.Length * region];
                LayerOps.BidirectionalAttention(
                    backend, qPositions, prompt.Length, queryPositionOffset: 0, fromPosition, toPosition,
                    headCount, kvHeadCount, headDim, kv, layer, attnScale, softcap: model.Desc.AttentionSoftcap > 0f ? model.Desc.AttentionSoftcap : 50f, window: 0, production);

                float[] reference = ReferenceBidirectionalAttention(
                    backend, qPositions, prompt.Length, queryPositionOffset: 0, fromPosition, toPosition,
                    headCount, kvHeadCount, headDim, attnScale, softcap: model.Desc.AttentionSoftcap > 0f ? model.Desc.AttentionSoftcap : 50f, window: 0, kv, layer);

                AssertBitsEqual(reference, production, $"dense fixture KV at layer {layer} range [{fromPosition}..{toPosition}]");

                foreach (float v in production)
                {
                    Assert.True(float.IsFinite(v), "a dense-fixture bidirectional output entry is not finite");
                }
            }
        }
    }

    // ---------------------------------------------------------------- scalar references

    /// <summary>
    /// The exact operation sequence this kernel ran before its accumulator loops were vectorized: the same windowed selection,
    /// the same per-head ascending walk over that selection's positions, and plain scalar rescale / weighted-add / normalize loops.
    /// </summary>
    private static float[] ReferenceBidirectionalAttention(
        CpuBackend backend, Fixture fixture, SequenceKv kv, int queryCount, int queryPositionOffset, int fromPosition, int toPosition,
        int headCount, int kvHeadCount, int headDim, float softcap, int window) =>
        ReferenceBidirectionalAttention(
            backend, fixture.QPositions, queryCount, queryPositionOffset, fromPosition, toPosition,
            headCount, kvHeadCount, headDim, 0.125f, softcap, window, kv, layer: 0);

    private static float[] ReferenceBidirectionalAttention(
        CpuBackend backend, ReadOnlySpan<float> qPositions, int queryCount, int queryPositionOffset, int fromPosition, int toPosition,
        int headCount, int kvHeadCount, int headDim, float attnScale, float softcap, int window, SequenceKv kv, int layer)
    {
        int region = headCount * headDim;
        float[] outConcat = new float[queryCount * region];

        for (int p = 0; p < queryCount; p++)
        {
            int queryPosition = queryPositionOffset + p;
            int firstVisible = fromPosition;
            int lastVisible = toPosition;
            if (window > 0)
            {
                firstVisible = Math.Max(firstVisible, queryPosition - window + 1);
                lastVisible = Math.Min(lastVisible, queryPosition);
            }

            ReadOnlySpan<float> qAtPosition = qPositions.Slice(p * region, region);
            Span<float> outAtPosition = outConcat.AsSpan(p * region, region);

            BlockSelection read = kv.SelectRangeRead(firstVisible, lastVisible);
            int blockTokens = kv.BlockTokens;

            for (int h = 0; h < headCount; h++)
            {
                ReadOnlySpan<float> qh = qAtPosition.Slice(h * headDim, headDim);
                int kvHead = h * kvHeadCount / headCount;
                Span<float> outHead = outAtPosition.Slice(h * headDim, headDim);

                float runningMax = float.NegativeInfinity;
                float sumExp = 0f;
                outHead.Clear();

                for (int blockIndex = read.FirstBlockIndex; blockIndex <= read.LastBlockIndex; blockIndex++)
                {
                    int slotFirst = Math.Max(read.FirstPosition, blockIndex * blockTokens);
                    int slotLast = Math.Min(read.LastPosition, (blockIndex + 1) * blockTokens - 1);

                    for (int t = slotFirst; t <= slotLast; t++)
                    {
                        ReadOnlySpan<float> kt = kv.ReadK(read, t, layer).Slice(kvHead * headDim, headDim);
                        float score = backend.Dot(qh, kt) * attnScale;
                        if (softcap > 0f)
                        {
                            score = LayerOps.Softcap(score, softcap);
                        }

                        if (score > runningMax)
                        {
                            if (!float.IsNegativeInfinity(runningMax))
                            {
                                float rescale = MathF.Exp(runningMax - score);
                                sumExp *= rescale;

                                for (int j = 0; j < headDim; j++)
                                {
                                    outHead[j] *= rescale;
                                }
                            }

                            runningMax = score;
                        }

                        float weight = MathF.Exp(score - runningMax);
                        sumExp += weight;

                        ReadOnlySpan<float> vt = kv.ReadV(read, t, layer).Slice(kvHead * headDim, headDim);
                        for (int j = 0; j < headDim; j++)
                        {
                            outHead[j] += weight * vt[j];
                        }
                    }
                }

                float invSum = 1f / sumExp;
                for (int j = 0; j < headDim; j++)
                {
                    outHead[j] *= invSum;
                }
            }
        }

        return outConcat;
    }

    // ---------------------------------------------------------------- fixture

    /// <summary>
    /// Signed, position- and head-varying Q/K/V values so every dot is non-trivial, several scores tie near each other, and the
    /// rescale branch fires repeatedly across a walk. Queries are position-major (queryCount == KV length here).
    /// </summary>
    private sealed class Fixture
    {
        public float[] QPositions { get; private set; } = [];
        public float[][] KValues { get; private set; } = [];
        public float[][] VValues { get; private set; } = [];

        public static Fixture Build(int headCount, int kvHeadCount, int headDim, int positions)
        {
            Fixture fixture = new();

            fixture.QPositions = new float[positions * headCount * headDim];
            for (int p = 0; p < positions; p++)
            {
                for (int h = 0; h < headCount; h++)
                {
                    for (int j = 0; j < headDim; j++)
                    {
                        fixture.QPositions[p * headCount * headDim + h * headDim + j] =
                            (p - positions / 2) * 0.125f + (h + 1) * 0.25f + (j % 4 - 1.5f) * 0.375f + 1f / (j + 3);
                    }
                }
            }

            float[][] kValues = new float[positions][];
            float[][] vValues = new float[positions][];
            for (int p = 0; p < positions; p++)
            {
                float[] kVec = new float[kvHeadCount * headDim];
                float[] vVec = new float[kvHeadCount * headDim];
                for (int h = 0; h < kvHeadCount; h++)
                {
                    for (int j = 0; j < headDim; j++)
                    {
                        kVec[h * headDim + j] = (h - kvHeadCount / 2) * 1.5f + (p - positions / 2) * 0.75f + (j % 5 - 2) * 0.125f;
                        vVec[h * headDim + j] = -(h + 1) * 0.5f - p * 0.3125f + (j % 7 - 3) * 0.0625f;
                    }
                }

                kValues[p] = kVec;
                vValues[p] = vVec;
            }

            fixture.KValues = kValues;
            fixture.VValues = vValues;

            return fixture;
        }

        public void WriteTo(SequenceKv kv)
        {
            for (int position = 0; position < KValues.Length; position++)
            {
                kv.Append();
                kv.WriteK(position, 0, KValues[position]);
                kv.WriteV(position, 0, VValues[position]);
            }
        }
    }

    // ---------------------------------------------------------------- helpers

    public static TheoryData<int, int, int> HeadDimsAndMappings()
    {
        TheoryData<int, int, int> data = [];
        foreach (int headDim in HeadDims)
        {
            foreach ((int headCount, int kvHeadCount) in GqaMappings)
            {
                data.Add(headDim, headCount, kvHeadCount);
            }
        }

        return data;
    }

    private static int[] BuildPrompt(GgufTokenizer tokenizer, int tokens)
    {
        const string line = "The quick brown fox jumps over the lazy dog while the patient cat watches the rain. ";

        List<int> ids = [];
        while (ids.Count < tokens)
        {
            ids.AddRange(tokenizer.Encode(line));
        }

        Assert.True(ids.Count >= tokens, $"prompt build produced {ids.Count} tokens; expected at least {tokens}");
        return [.. ids.Take(tokens)];
    }

    /// <summary>Compares two float windows on the raw bits of the floats: NaN payloads and signed zeros must match too.</summary>
    private static void AssertBitsEqual(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, string context)
    {
        Assert.Equal(expected.Length, actual.Length);

        ReadOnlySpan<byte> expectedBytes = MemoryMarshal.AsBytes(expected);
        ReadOnlySpan<byte> actualBytes = MemoryMarshal.AsBytes(actual);

        for (int i = 0; i < expectedBytes.Length; i++)
        {
            Assert.True(
                expectedBytes[i] == actualBytes[i],
                $"{context}: first differing byte at {i} (float {i / 4}): expected 0x{expectedBytes[i]:X2}, got 0x{actualBytes[i]:X2}");
        }
    }
}
