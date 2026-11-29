using System.Diagnostics;
using System.Runtime.InteropServices;

using Lair.Backends.Cpu;
using Lair.Kv;
using Lair.Loader;
using Lair.Models;
using Lair.Models.Engine;
using Lair.Tokenizer;

namespace Lair.Bench;

/// <summary>
/// Encoder-side attention accumulator attribution (bench-only, no posture or config change): the same encoder query chunk over the
/// same real dense-fixture KV walked twice — once through this build's `LayerOps.BidirectionalAttention`, whose rescale-on-new-max,
/// weighted-V add and final normalization run through the shared eight-lane accumulator helpers with a scalar tail, and once through
/// a bench-local twin of that kernel exactly as it stood before those loops were vectorized (plain per-element multiply / multiply-add
/// loops over the same selection, positions and dot calls). Both arms write bit-identical output buffers for every shape, verified in
/// run beside the timing, so only how the accumulator walks its lanes differs. Fixtures are unquantized or non-Q4_K_M dense CPU paths:
/// the pinned SmolLM F16 embedding-style checkpoint and any stated non-Qwen2 file, each forwarded through `TransformerModel.Encode` to
/// fill real KV bytes that both arms then read back; query operands come out of that same cache so every dot sees model-derived floats.
/// Arms are measured like the committed runners measure them: one untimed parity pass per shape, two untimed settle passes (forward
/// then reversed) so tier-up and page settling land on both arms before timing, then `--reps` timed rounds with the arm order rotated
/// round by round; each line publishes median/min/max wall ms plus sample stddev_ms and max-min band_pct for its own arm, the paired
/// delta_pct between arms and whether their samples separate at all. A whole-encode wall-time group per length records how much of the
/// encoder forward this substage carries on this fixture, posture facts beside it: model file, context length, thread quota, resolved
/// ISA/backend posture, chunk width, block tokens, measurement tool.
/// </summary>
internal static class EncoderAttentionBench
{
    private const string DefaultModel = @"C:\source\gitlab.scorchedhands.com\personal\LAIR\models\SmolLM-135M-Instruct-F16.gguf";

    public static int Run(string[] args)
    {
        if (args.Length > 1 && (args[1] == "help" || args[1] == "--help"))
        {
            Usage();
            return 0;
        }

        string modelPath = DefaultModel;
        int threads = 1; // the accumulator walk is single-threaded inside one attention call: thread quota only sets the dot posture
        int reps = 3;
        List<int> lengths = [64, 128, 256];

        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--model":
                    if (i + 1 >= args.Length)
                    {
                        Console.WriteLine("encoder-attention: option --model needs a path");
                        return 1;
                    }

                    modelPath = args[++i];
                    break;
                case "--threads":
                    if (!TryInt(args, ++i, out threads) || threads < 1)
                    {
                        Console.WriteLine("encoder-attention: --threads must be at least 1");
                        return 1;
                    }

                    break;
                case "--reps":
                    if (!TryInt(args, ++i, out reps) || reps < 3)
                    {
                        Console.WriteLine("encoder-attention: --reps must be at least 3 (one forward and one reverse settle pass plus timed rounds)");
                        return 1;
                    }

                    break;
                case "--lengths":
                    if (!TryIntList(args, ++i, out List<int> parsed))
                    {
                        Console.WriteLine("encoder-attention: --lengths needs a comma list of token counts");
                        return 1;
                    }

                    lengths = [.. parsed.Distinct().OrderBy(l => l)];
                    break;
                default:
                    Console.WriteLine($"encoder-attention: unknown option '{args[i]}'");
                    Usage();
                    return 1;
            }
        }

        if (!File.Exists(modelPath))
        {
            Console.WriteLine($"encoder-attention: model file not found at '{modelPath}'");
            return 1;
        }

        using GgufFile gguf = GgufFile.Open(modelPath);
        using CpuBackend backend = new(threads: threads, allowAvx2: true);
        int maxContext = lengths[^1] + TransformerModel.EncodeChunkTokens;
        using TransformerModel model = TransformerModel.Open(gguf, backend, maxContextTokens: maxContext, logLine: null);

        ModelDesc desc = model.Desc;
        Console.WriteLine(
            $"encoder-attention posture tool=Lair.Bench encoder-attention fixture='{modelPath}' size_bytes={new FileInfo(modelPath).Length} " +
            $"arch={desc.Architecture} layers={desc.LayerCount} hidden={desc.HiddenSize} heads={desc.HeadCount} kvHeads={desc.KvHeadCount} headDim={desc.HeadDim} " +
            $"profile_softcap={desc.AttentionSoftcap:G6} threads={threads} avx2={(System.Runtime.Intrinsics.X86.Avx2.IsSupported ? "True" : "False")} " +
            $"chunk={TransformerModel.EncodeChunkTokens} blockTokens=16 lengths=[{string.Join(",", lengths)}] reps={reps}");

        GgufTokenizer tokenizer = GgufTokenizer.FromGguf(gguf);
        int region = desc.HeadCount * desc.HeadDim;
        float attnScale = 1f / MathF.Sqrt(desc.HeadDim);

        foreach (int length in lengths)
        {
            int[] prompt = BuildPrompt(tokenizer, length);

            using BlockPool pool = new(blockTokens: 16, layerCount: desc.LayerCount, kvHeads: desc.KvHeadCount, headDim: desc.HeadDim, capacityBlocks: length + 16, backend);
            using SequenceKv kv = new(pool);

            // Whole-encode wall time on the engine's own encoder forward: posture context for how much of the window this substage carries.
            List<double> encodeSamples = [];
            model.Encode(prompt, kv); // untimed basis pass also fills this sequence's KV that every attention arm below reads back
            int encodeRounds = Math.Max(3, reps);
            var encodeWatch = new Stopwatch();
            for (int r = 0; r < encodeRounds; r++)
            {
                using SequenceKv encodeKv = new(pool);
                encodeWatch.Restart();
                model.Encode(prompt, encodeKv);
                encodeWatch.Stop();
                encodeSamples.Add(encodeWatch.Elapsed.TotalMilliseconds);
            }

            Console.WriteLine(
                $"group=encode_wall length={length} med_ms={Median(encodeSamples):F3} min_ms={encodeSamples.Min():F3} max_ms={encodeSamples.Max():F3} " +
                $"stddev_ms={StdDev(encodeSamples):F3} band_pct={(encodeSamples.Max() - encodeSamples.Min()) / Median(encodeSamples) * 100.0:F2} samples=[{string.Join(",", encodeSamples.Select(s => s.ToString("F3")))}]");

            int queryCount = TransformerModel.EncodeChunkTokens;
            int lastLayer = desc.LayerCount - 1;
            int window = Math.Min(length, 256);

            foreach ((string shapeName, int queryOffset, bool capped) in new (string, int, bool)[]
            {
                ("full_uncapped", length - queryCount, false),
                ("capped_full", length - queryCount, true),
                ($"windowed_capped_w{window}", length - queryCount, true),
            })
            {
                float softcap = capped ? 50f : desc.AttentionSoftcap;

                // Query operands read back out of this run's cache: each head's operand is its kv-head K row at a rotating real position.
                float[] qPositions = new float[queryCount * region];
                for (int p = 0; p < queryCount; p++)
                {
                    int operandPosition = (queryOffset + p + length / 2) % length;
                    ReadOnlySpan<float> kRow = kv.ReadK(operandPosition, lastLayer);
                    for (int h = 0; h < desc.HeadCount; h++)
                    {
                        int kvHead = h * desc.KvHeadCount / desc.HeadCount;
                        kRow.Slice(kvHead * desc.HeadDim, desc.HeadDim).CopyTo(qPositions.AsSpan(p * region + h * desc.HeadDim, desc.HeadDim));
                    }
                }

                float[] outEngine = new float[queryCount * region];
                float[] outTwin = new float[queryCount * region];

                void EngineArm() => LayerOps.BidirectionalAttention(
                    backend, qPositions, queryCount, queryPositionOffset: queryOffset, fromPosition: 0, toPosition: length - 1,
                    desc.HeadCount, desc.KvHeadCount, desc.HeadDim, kv, lastLayer, attnScale, softcap, window: shapeName.StartsWith("windowed") ? window : 0, outEngine);

                void TwinArm() => ScalarTwin(
                    backend, qPositions, queryCount, queryOffset, fromPosition: 0, toPosition: length - 1,
                    desc.HeadCount, desc.KvHeadCount, desc.HeadDim, kv, lastLayer, attnScale, softcap, shapeName.StartsWith("windowed") ? window : 0, outTwin);

                EngineArm();
                TwinArm();
                bool bitIdentical = BitsEqual(outEngine, outTwin);

                // Two untimed settle passes per arm (forward then reversed) before timing anything.
                EngineArm();
                TwinArm();
                TwinArm();
                EngineArm();

                List<double> engineSamples = [];
                List<double> twinSamples = [];
                var watch = new Stopwatch();
                for (int r = 0; r < reps; r++)
                {
                    // Rotated arm order per round: neither arm gets a warmer machine state than the other saw.
                    if (r % 2 == 0)
                    {
                        watch.Restart();
                        EngineArm();
                        watch.Stop();
                        engineSamples.Add(watch.Elapsed.TotalMilliseconds);

                        watch.Restart();
                        TwinArm();
                        watch.Stop();
                        twinSamples.Add(watch.Elapsed.TotalMilliseconds);
                    }
                    else
                    {
                        watch.Restart();
                        TwinArm();
                        watch.Stop();
                        twinSamples.Add(watch.Elapsed.TotalMilliseconds);

                        watch.Restart();
                        EngineArm();
                        watch.Stop();
                        engineSamples.Add(watch.Elapsed.TotalMilliseconds);
                    }
                }

                double engineMedian = Median(engineSamples);
                double twinMedian = Median(twinSamples);
                bool separated = Math.Max(engineSamples.Min(), twinSamples.Min()) > 0 && (engineSamples.Max() < twinSamples.Min() || twinSamples.Max() < engineSamples.Min());

                Console.WriteLine(
                    $"group=attention_kernel shape={shapeName} length={length} layer={lastLayer} softcap={softcap:G6} window={(shapeName.StartsWith("windowed") ? window : 0)} " +
                    $"bit_parity={(bitIdentical ? "bit_identical" : "DIVERGED")}");
                Console.WriteLine(
                    $"  arm=engine_vectorized med_ms={engineMedian:F4} min_ms={engineSamples.Min():F4} max_ms={engineSamples.Max():F4} stddev_ms={StdDev(engineSamples):F4} " +
                    $"band_pct={(engineSamples.Max() - engineSamples.Min()) / engineMedian * 100.0:F2} samples=[{string.Join(",", engineSamples.Select(s => s.ToString("F4")))}]");
                Console.WriteLine(
                    $"  arm=scalar_twin med_ms={twinMedian:F4} min_ms={twinSamples.Min():F4} max_ms={twinSamples.Max():F4} stddev_ms={StdDev(twinSamples):F4} " +
                    $"band_pct={(twinSamples.Max() - twinSamples.Min()) / twinMedian * 100.0:F2} samples=[{string.Join(",", twinSamples.Select(s => s.ToString("F4")))}]");
                Console.WriteLine(
                    $"  delta_pct={(engineMedian - twinMedian) / twinMedian * 100.0:+0.00;-0.00;0.00} separation={(separated ? "full" : "overlap")}");
            }
        }

        return 0;
    }

    // The kernel body exactly as it stood before the accumulator loops were vectorized: same selection, same per-head ascending walk over that
    // selection's positions, same dot and cap order — only rescale / weighted-add / normalize are plain scalar element loops.
    private static void ScalarTwin(
        CpuBackend backend, ReadOnlySpan<float> qPositions, int queryCount, int queryPositionOffset, int fromPosition, int toPosition,
        int headCount, int kvHeadCount, int headDim, SequenceKv kv, int layer, float attnScale, float softcap, int window, Span<float> outConcat)
    {
        int region = headCount * headDim;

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
            Span<float> outAtPosition = outConcat.Slice(p * region, region);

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
    }

    private static int[] BuildPrompt(GgufTokenizer tokenizer, int tokens)
    {
        const string line = "The quick brown fox jumps over the lazy dog while the patient cat watches the rain. ";

        List<int> ids = [];
        while (ids.Count < tokens)
        {
            ids.AddRange(tokenizer.Encode(line));
        }

        return [.. ids.Take(tokens)];
    }

    private static bool BitsEqual(ReadOnlySpan<float> left, ReadOnlySpan<float> right) =>
        MemoryMarshal.AsBytes(left).SequenceEqual(MemoryMarshal.AsBytes(right));

    private static double Median(List<double> samples)
    {
        List<double> sorted = [.. samples.Order()];
        int n = sorted.Count;
        return n % 2 == 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0;
    }

    private static double StdDev(List<double> samples)
    {
        if (samples.Count < 2)
        {
            return 0d;
        }

        double mean = samples.Average();
        return Math.Sqrt(samples.Sum(s => (s - mean) * (s - mean)) / (samples.Count - 1));
    }

    private static bool TryInt(string[] args, int index, out int value)
    {
        if (index < args.Length && int.TryParse(args[index], out value))
        {
            return true;
        }

        value = 0;
        return false;
    }

    private static bool TryIntList(string[] args, int index, out List<int> values)
    {
        values = [];
        if (index >= args.Length)
        {
            return false;
        }

        foreach (string part in args[index].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (!int.TryParse(part, out int parsed) || parsed < 1)
            {
                values = [];
                return false;
            }

            values.Add(parsed);
        }

        return values.Count > 0;
    }

    private static void Usage() => Console.WriteLine(
        "usage: Lair.Bench encoder-attention [--model <path>] [--threads N] [--reps N (min 3)] [--lengths a,b,c]");
}
