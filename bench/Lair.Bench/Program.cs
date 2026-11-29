using System.Diagnostics;
using System.Globalization;
using System.Runtime.Intrinsics.X86;
using Lair.Backends.Cpu;
using Lair.Bench;
using Lair.Contracts;
using Lair.Kv;
using Lair.Loader;
using Lair.Models;
using Lair.Models.Engine;
using Lair.Tokenizer;

if (args.Length == 0)
{
    Console.WriteLine("usage: Lair.Bench <gemv|gguf-dump|gemv-file|prefill-profile|kv-spike|kv-micro|q4-parity|kv-quant|mtp|cuda-gemv|cuda-gemm|cuda-prefill|cuda-concurrency|gather|ple-latency|ple-policy|lowrank-svd|qwen4exp-forward-file|q4k-widebatch|encoder-attention|help>");
    return 1;
}

return args[0] switch
{
    "gemv" => BenchGemv(),
    "gguf-dump" => DumpGguf(args.Length > 1 ? args[1] : @"models\SmolLM-135M-Instruct-F16.gguf"),
    "gemv-file" => BenchFileGemv(args),
    "prefill-profile" => BenchPrefillProfile(args),
    "kv-spike" => KvFormatSpike.RunDecode(args),
    "kv-micro" => KvFormatSpike.RunMicro(args),
    "q4-parity" => KvFormatSpike.RunParity(args), // q4-K viability measurement: bench-only, no production route or config posture changes
    "kv-quant" => KvQuantDecodeBench.Run(args), // Manual Quant Recommendation measurement: production quantized KV serving routes against the FP32 baseline, bench-only with no posture or config change
    "mtp" => MtpDraftBench.Run(args), // CPU speculative-draft seam measurement: scripted draft heads over SpeculativeDecoder (accept-prefix verify through ordinary decode forwards) put against an undrafted greedy baseline on a pinned small fixture — median/min/max tok/s per window, accept-rate tallies, drafted-vs-baseline stream equality; multipliers document drafting overhead until single-forward batched verification exists in the engine, bench-only with no posture or config change
    "cuda-gemv" => CudaGemvBench.Run(args), // Bench Gate measurement: per-format CUDA-vs-CPU GEMV over deterministic pinned synthetic fixtures (CPU scalar-oracle and auto-threaded wall time vs CUDA launch wall plus device-measured kernel-busy), bench-only with no posture or config change
    "cuda-gemm" => CudaGemmBench.Run(args), // Bench Gate measurement: per-format CUDA-vs-CPU blocked matmul over the same pinned fixtures (CPU scalar-oracle and auto-threaded wall time on each format's own weight-pass route - GemmBatch where SupportsGemm is true, otherwise batched-row GemvBatch - vs CUDA launch wall plus device-measured kernel-busy), bench-only with no posture or config change
    "cuda-prefill" => CudaPrefillBench.Run(args), // Composition measurement: CPU dense prefill vs CUDA device-step composed prefill over the pinned dense fixture (whole-prefill wall time per arm, kernel-busy and runtime-transfer tallies for the CUDA arm beside its pool's residency facts, one untimed parity basis line per length with no band asserted), bench-only with no posture or config change
    "cuda-concurrency" => CudaConcurrencyBench.Run(args), // Co-scheduling payoff measurement: two independent weight passes on the same pinned fixtures serialized through today's legacy-stream pipeline versus overlapped across two CU_STREAM_NON_BLOCKING streams in one shared primary context (bench-side hand-rolled launches only, independent of the production stream seam and no posture or config change), bench-only with no posture or config change
    "gather" => MoeGatherBench.Run(args), // Union-gather measurement: identical sequences and token streams through the engine's merged-decode union gather (contiguous expert slabs gathered once per shared expert per layer step) versus dense-equivalent solo stepping, bit-for-bit parity between arms plus the step's union active-expert amortization over a pinned synthetic qwen2moe fixture, bench-only with no posture or config change
    "ple-latency" => PleLatencyBench.Run(args), // PLE n-gram gather measurement: the reference hash and history normalization turning each token position into one row per head, those rows addressed out of the shard holding the table through the loader's row gather, mapped first-touch versus warm reads versus unbuffered FILE_FLAG_NO_BUFFERING baseline, byte-for-byte parity between mapped rows and independent file reads, and residency accounting against a declared PLE ceiling — storage/governance evidence only with no posture or config change
    "ple-policy" => PlePolicyBench.Run(args), // PLE access-scheduling measurement: demand-only gather, bounded computed-address prefetch overlap, frequency-sketch hot-row residency with and without prefetch under declared caps, and Linux NUMA/huge-page placement facts where the host offers them — storage/governance evidence only with no posture or config change
    "lowrank-svd" => LowRankSvdBench.Run(args), // Analytical low-rank viability measurement: contiguous per-expert slabs of the stacked MoE gate/up/down tensors dequantize row-by-row through the engine's CPU dequant route into float32 matrices (one expert resident at a time over slab views, never a whole-stack copy), their exact singular spectra come from numpy.linalg.svd driven by the bench-side spike script, and rank-energy fractions plus per-role median aggregates publish beside an active-routed-expert bytes/token baseline read off the assembled tensor table against conservative fp32-factorization storage estimates for candidate ranks; analytical viability evidence only - it measures how much energy each matrix's leading singular directions hold, benchmarks no low-rank kernel throughput, and changes no posture or config
    "qwen4exp-forward-file" => Qwen4ExpForwardBench.Run(args), // Bounded qwen4exp CPU forward measurement: short synthetic prompt windows and argmax-driven single-token steps run through the engine's assembly-internal chunk seam over a plain CPU backend against real (possibly split) pinned shards, publishing prefill/decode tokens-per-second plus peak working-set facts or one status=refused line naming what this build cannot open that file; no serving route, KV pool, lane posture or config change participates
            "q4k-widebatch" => Q4KWideBatchBench.Run(args), // Kernel-level attribution seam for the Q4_K batched dense dot: auto scratch traversal vs forced streaming fallback (and an optional chain-group-1 diagnostic arm) over synthetic pinned tensors at realistic feed-forward widths and counts 1/8/16/32/64, publishing per-count med/min/max ms with stddev_ms and band_pct dispersion, ns/MAC, GFLOP/s and effective weight GB/s plus a bit-parity guard between arms; optional integer-domain arms and optional static contiguous row-partition schedule arms (bench-only measurement seam - no posture or config change)
    "encoder-attention" => EncoderAttentionBench.Run(args), // Encoder-side attention accumulator attribution: this build's bidirectional attention kernel walked over a real dense non-Qwen fixture KV against a bench-local twin of that kernel as it stood before its accumulator loops were vectorized, same selection and dots with a bit-parity guard between arms; settle passes plus rotated timed rounds publish per-arm median/min/max wall ms with stddev_ms and band_pct beside whole-encode wall medians and the run's posture facts (bench-only measurement seam - no posture or config change)
    _ => Usage(),
};

static int Usage()
{
    Console.WriteLine("qwen4exp-forward-file <gguf path> [--prompt-tokens N] [--gen-tokens M] [--context C] [--chunk K] [--threads T] [--reps R] [--skip-ple] [--profile-layers] (bounded qwen4exp CPU forward measurement over real pinned shards: synthetic in-vocabulary prompt ids and argmax-driven single-token steps through the engine's assembly-internal chunk seam on a plain CPU backend, publishing prefill/decode tokens-per-second plus peak working-set facts beside the plan-resolved geometry and stage timings (plan_ms/open_ms) beside prefill_best_ms/prefill_mean_ms/decode_ms/argmax_ms; --threads T sets the backend's global worker request so the reported threads= matches the effective worker count, --threads 0 keeps the auto posture, an omitted --context sizes the opened ceiling from the requested windows, --skip-ple opens a qwen4exp file whose n-gram module tensors this seam has no composition over by pointing those six roles at absent names and marks parity=not_full_target_parity instead of claiming full-target forward parity, --profile-layers turns on the engine's bounded stage/layer profiling for the measured windows only and prints one machine-readable profile line per window (stage=prefill|decode with seed_ms/hyper_mix_ms/hyper_mix_attn_ms/hyper_mix_ffn_ms/attention_linear_ms/attention_sparse_ms/moe_ffn_ms beside its substage partition moe_router_ms/moe_gate_ms/moe_up_ms/moe_down_ms/moe_shared_ms/moe_combine_ms/dense_ffn_ms/combine_ms/logits_ms/total_ms plus top_layers=layer:kind:ms); every loader/plan/engine refusal prints one status=refused line naming what this build cannot run against that file, exit code 2)");
    Console.WriteLine("encoder-attention [--model <path>] [--threads N] [--reps R (min 3)] [--lengths a,b,c] (encoder-side attention accumulator attribution over a real dense non-Qwen fixture: this build's bidirectional attention kernel versus a bench-local scalar-twin of that kernel as it stood before the accumulator helpers, bit-parity guarded between arms, per-arm median/min/max wall ms plus stddev_ms and band_pct, whole-encode wall medians for context; no posture or config change)");
    Console.WriteLine("gather [--seqs N] [--tokens T] [--reps R] [--layers L] [--hidden H] [--experts E] [--routed K] [--inter I] [--vocab V] [--out DIR] [--fixture-dir DIR] [--substrate mmap|stream] [--hot-budget-mb MB] [--hot-reserve-mb MB] [--hot-swap-period N] (union-gather measurement; --substrate selects the weight substrate: mmap is the historical OS-cached mapping, stream answers stacked expert-role tensors from cold whole-tensor reads — FILE_FLAG_NO_BUFFERING on Windows, O_DIRECT preads with a posix_fadvise-discard fallback on Linux — while dense weights stay cached, and --fixture-dir places the synthetic fixture outside RAM-backed temp dirs so streaming arms read real storage; per-arm cold-read tallies publish in bench.json)");
    Console.WriteLine("ple-latency <gguf path> [--tokens N] [--reps R] [--substrate mmap|nocache|compare] [--resident-rows N] [--ple-cap-mb MB] [--sample K] [--out DIR] (PLE n-gram gather measurement over a real pinned model: the reference hash/history normalization per token, rows addressed out of the owning shard through the loader's row gather with first-touch and warm passes separated, an unbuffered FILE_FLAG_NO_BUFFERING baseline for those same rows, byte-for-byte parity between mapped rows and independent sector-aligned file reads, distinct-row reach tallied against a declared PLE residency ceiling; storage/governance evidence only - no forward pass runs and no posture or config change)");
    Console.WriteLine("ple-policy <gguf path> [--tokens N] [--reps R] [--caps MiB,MiB,...] [--inflight-rows D] [--overlap-depth K] [--token-dist uniform|zipf] [--vocab-window W] [--ple-cap-mb MB] [--numa] [--substrate-label TEXT] [--out DIR] (PLE access-scheduling measurement over a real pinned model: demand-only gather, bounded computed-address prefetch overlap, frequency-sketch hot-row residency with and without prefetch under declared caps, and Linux NUMA/huge-page placement facts where the host offers them; storage/governance evidence only - no forward pass runs and no posture or config change)");
    Console.WriteLine("lowrank-svd <gguf path> [--layers 0,16,32] [--experts 0,7] [--roles gate,up,down] (analytical low-rank viability spike for stacked MoE expert tensors: per-expert slab views dequantized to float32 through the engine CPU route, exact numpy singular spectra, rank-energy aggregates, and an active-bytes-per-token storage comparison; analytical evidence only - no kernel throughput benchmark and no posture or config change), mtp [models/SmolLM-135M-Instruct-F16.gguf] [--threads N] [--context C] [--decode D] [--windows W] [--draft-window K] (CPU speculative-draft seam measurement on a pinned small fixture: scripted draft heads over SpeculativeDecoder's accept-prefix verify put against an undrafted greedy baseline - median/min/max tok/s per window, accept-rate tallies, and drafted-vs-baseline stream equality; multipliers document drafting overhead until single-forward batched verification exists in the engine)");
    Console.WriteLine("unknown subcommand; expected gemv, gguf-dump <path>, gemv-file <gguf path> [--threads N] [--reps R] [--max-rows M] [--grid scalar|gather|compare] [--prefetch on|off|compare], prefill-profile <gguf path> [--threads N] [--lengths L1,L2,...] [--widths W1,W2,...] [--kernel gemv,tiled,gemm] [--reps R] [--per-token] [--stage-profile] [--out <path>], kv-spike [model.gguf] [--modes baseline,f32block,q8k,q4] [--threads N] [--context C] [--decode D] [--windows N], q4-parity <gguf path> [--ref llama-ref.json] [--out measurement.txt] [--prompts p1,p2,p3,p4] [--threads N] [--context C], kv-micro [model.gguf] [--modes baseline,f32block,q8k,q4] [--threads N] [--context P], cuda-concurrency [--rows R] [--cols C] [--batch B] [--reps R] [--sweeps S] [--pairs mixed_gemv_q4k__gemm_f16,two_gemv_q8_0__q6_k,two_gemm_q8_0__bf16] [--out <path>] (MVP6.1 co-scheduling payoff measurement: the same pinned fixtures and seam kernels serialized on the legacy stream versus overlapped across two non-blocking CUstreams in one shared primary context, with single-arm baselines, device-measured busy tallies per arm, a bit-exact equivalence check between arms, and per-sweep payoff ratios; bench-side measurement seam only - independent of the production stream seam and no posture or config change), or kv-quant [models/SmolLM-135M-Instruct-F16.gguf] [--modes baseline,q8q8,k8v4] [--threads N] [--context C] [--decode D] [--windows N] [--stage-profile] (production CPU quantized KV decode routes - f32/f32, q8_0/q8_0, q8_0/q4_0 - measured against the FP32 baseline: median/min/max tok/s per mode, argmax and max-abs-logit equivalence vs the run's own baseline probe, pool footprint bytesPerBlock/reservedKvBytes), cuda-gemv [--rows R] [--cols C] [--batch B] [--reps R] [--formats F1,F2,...] (Bench Gate measurement over deterministic pinned synthetic fixtures at rows=512 cols=1024 batch=32 reps=7 by default, sweeping every QuantFormat the CUDA seam carries today: per-format CPU wall time on a single-threaded scalar-oracle arm and an auto-threaded engine arm with its worker count reported vs CudaBackend.GemvBatch launch wall after untimed warm-up (activation upload/output download/launch/sync inside each timed call, one-time device weight copy excluded), plus that launch's device-measured kernel-busy microseconds read off KernelBusyMicrosecondsTotal deltas; speed ratios CPU-vs-CUDA total pass and CPU-wall-vs-kernel-busy compute-only labeled as excluding PCIe/runtime transfer overhead; one untimed paired pass per format reports max relative drift between the CPU scalar chain and the CUDA chain over identical inputs without asserting or widening any band; stdout only, no model file required), cuda-gemm [--rows R] [--cols C] [--batch B] [--reps R] [--formats F1,F2,...] (Bench Gate measurement over the same pinned fixtures at rows=512 cols=1024 batch=32 reps=7 by default, sweeping every QuantFormat CudaBackend.HasGemmKernel answers true for: per-format CPU wall time on a single-threaded scalar-oracle arm used for untimed equivalence and an auto-threaded engine arm with its worker count reported, both taking that format's own dense-matrix weight pass (CpuBackend.GemmBatch where SupportsGemm is true - Q8_0/Q4_K/IQ4_XS - otherwise CpuBackend.GemvBatch as the batched-row alternative, printed per format as cpuRoute=gemm|gemv) vs CudaBackend.GemmBatch launch wall after untimed warm-up (activation upload/output download/launch/sync inside each timed call, one-time device copy excluded), plus that launch's device-measured kernel-busy microseconds read off KernelBusyMicrosecondsTotal deltas; speed ratios CPU-vs-CUDA total pass and CPU-wall-vs-kernel-busy compute-only labeled as excluding PCIe/runtime transfer overhead, with GFLOP/s per arm from 2*rows*cols*batch; one untimed paired pass per format reports max relative drift between the scalar CPU chain of that route and the CUDA blocked matmul without asserting or widening any band; stdout only, no model file required)");
    return 1;
}

// Print every KV pair and tensor header of a GGUF file, for verifying metadata key spellings and tensor names.
static int DumpGguf(string path)
{
    using GgufFile gguf = GgufFile.Open(path);

    Console.WriteLine($"file={gguf.Path} version={gguf.Version} alignment={gguf.Alignment} dataStart={gguf.DataStart} size={gguf.FileSize}");
    Console.WriteLine($"kv_pairs={gguf.Metadata.Count} tensors={gguf.Tensors.Tensors.Count}");

    foreach (string key in gguf.Metadata.Keys.OrderBy(k => k, StringComparer.Ordinal))
    {
        GgufValue value = gguf.Metadata.Get(key);
        string rendered;
        if (value.Type == GgufValueType.Array)
        {
            IReadOnlyList<GgufValue> elements = value.AsArray();
            rendered = $"ARRAY[{elements.Count}] of {elements[0].Type}: " +
                string.Join(", ", elements.Take(8).Select(e => e.ToString()));
        }
        else
        {
            rendered = $"{value.Type}: {value}";
        }

        Console.WriteLine($"KV  {key} = {rendered}");
    }

    foreach (LogicalTensor tensor in gguf.Tensors.Tensors)
    {
        Console.WriteLine(
            $"TENSOR {tensor.Name} dims=[{string.Join(",", tensor.Shape.Dims)}] format={tensor.Format} " +
            $"offset={tensor.Offset} bytes={tensor.SizeBytes}");
    }

    return 0;
}

// Synthetic dense GEMV: a full 4096x4096 Q4_K weight matrix, decoded scalar / AVX2-single-threaded / threaded.
static int BenchGemv()
{
    const int Rows = 4096;
    const int Cols = 4096;

    TensorShape shape = new([Rows, Cols]);
    long strideBytes = shape.RowStrideBytes(QuantFormat.Q4_K); // ceil(4096/256) * 144 = 2304 bytes per row
    byte[] weights = new byte[Rows * strideBytes];
    PackSyntheticQ4K(weights, Rows, Cols);

    float[] x = new float[Cols];
    Random rng = new(20261031);
    for (int i = 0; i < Cols; i++)
    {
        x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
    }

    float[] output = new float[Rows];
    WeightRef w = new(weights, shape, QuantFormat.Q4_K);
    double weightBytes = weights.Length;

    Console.WriteLine($"gemv: Q4_K {Rows}x{Cols}, {weightBytes / (1024.0 * 1024.0):F1} MiB of packed weights");

    RunCase("scalar   (allowAvx2=false, threads=1)", new CpuBackend(threads: 1, allowAvx2: false), x, w, output, weightBytes);
    RunCase("avx2     (allowAvx2=true,  threads=1)", new CpuBackend(threads: 1, allowAvx2: true), x, w, output, weightBytes);
    RunCase("threaded (allowAvx2=true,  threads=auto)", new CpuBackend(), x, w, output, weightBytes);

    return 0;
}

static void RunCase(string label, CpuBackend backend, float[] x, WeightRef w, float[] output, double weightBytes)
{
    // Warm up the kernels and worker pool once, then time repeated runs.
    backend.Gemv(x, w, output);

    const int iterations = 5;
    double bestSeconds = double.PositiveInfinity;
    for (int rep = 0; rep < iterations; rep++)
    {
        Stopwatch sw = Stopwatch.StartNew();
        backend.Gemv(x, w, output);
        sw.Stop();
        bestSeconds = Math.Min(bestSeconds, sw.Elapsed.TotalSeconds);

        // Touch the result so timing cannot be optimized away and errors surface immediately.
        if (float.IsNaN(output[0]))
        {
            Console.WriteLine($"{label}: NaN in output");
        }
    }

    double rowsPerSecond = w.Shape.Rows / bestSeconds;
    double gigabytesPerSecond = weightBytes / bestSeconds / 1e9;
    Console.WriteLine($"{label,-42} time={bestSeconds * 1000.0:F2} ms  rows/s={rowsPerSecond:F0}  GB/s={gigabytesPerSecond:F2}");

    backend.Dispose();
}

// Fill the packed image with structurally valid Q4_K blocks: safe half-float scales, plausible 6-bit group codes,
// and pseudo-random nibbles. Exact weight values do not matter for throughput; block structure does.
static void PackSyntheticQ4K(byte[] weights, int rows, int cols)
{
    const ushort dBits = 0x2E3B; // ~0.185 half-float scale so decoded magnitudes stay near unity

    Random rng = new(99);
    for (int row = 0; row < rows; row++)
    {
        int blocks = (cols + 255) / 256; // cols is a multiple of 256 here: no padded tail needed in the bench
        for (int b = 0; b < blocks; b++)
        {
            int blockBase = (int)(row * ((long)((cols + 255) / 256) * 144)) + b * 144;

            weights[blockBase] = (byte)(dBits & 0xFF);
            weights[blockBase + 1] = (byte)(dBits >> 8);
            weights[blockBase + 2] = (byte)(dBits & 0xFF); // dmin uses the same safe scale
            weights[blockBase + 3] = (byte)(dBits >> 8);

            for (int s = 0; s < 12; s++)
            {
                byte v = (byte)rng.Next(64); // stays inside the 6-bit fields after masking by the kernel
                weights[blockBase + 4 + s] = v;
            }

            for (int q = 0; q < 128; q++)
            {
                weights[blockBase + 16 + q] = (byte)rng.Next(256); // both nibbles are valid quants
            }
        }
    }
}

// Real-file GEMV: mmap one GGUF, take representative weight rows per quant format that file actually carries, and time
// CpuBackend.Gemv single-threaded plus GemvBatch at a thread quota over the packed bytes exactly as they sit in the
// file. No LAIR-side packer runs here: every byte timed is a byte read from the model file through the same mmap
// weight source the engine uses, so per-format cost is measured against real quantized data rather than synthetic blocks.
static int BenchFileGemv(string[] args)
{
    if (args.Length < 2)
    {
        Console.WriteLine("usage: gemv-file <gguf path> [--threads N] [--reps R] [--max-rows M] [--grid scalar|gather|compare] [--prefetch on|off|compare]");
        return 1;
    }

    int quota = 8;
    // reps is deliberately large: on a box running other workloads, the first passes over a tensor region are dominated
    // by page residency rather than kernel cost, and a small rep count reports those as if they were warm. At this many
    // repetitions every selected tensor converges (verified against 30/60/150-rep runs on Q4_K_M: the first-measured
    // tensor in each format group inflated ~2-4x at low reps and settled by 150).
    int reps = 150;
    int maxRows = 1024;
    GridLoadEncoding? grid = null;      // sub-4-bit grid-load encoding forcing seam: absent keeps the backend's auto resolution.
    bool? prefetch = null;              // weight prefetch-hint seam: absent lets each posture default its own behavior.
    bool compareGrid = false;           // when set, one run measures both sub-4-bit grid encodings against identical file bytes instead of only forcing one encoding.
    bool comparePrefetch = false;       // when set, one run measures the prefetched and unprefetched Q8_K row loops against identical file bytes at the same resolved grid encoding.
    for (int i = 2; i < args.Length; i += 2)
    {
        if (i + 1 >= args.Length)
        {
            Console.WriteLine($"gemv-file: option '{args[i]}' needs a value");
            return 1;
        }

        switch (args[i])
        {
            case "--threads":
                quota = ParseOption(args[i + 1], quota);
                break;
            case "--reps":
                reps = Math.Max(1, ParseOption(args[i + 1], reps));
                break;
            case "--max-rows":
                maxRows = ParseOption(args[i + 1], maxRows);
                break;
            case "--grid":
                if (string.Equals(args[i + 1], "scalar", StringComparison.OrdinalIgnoreCase))
                {
                    grid = GridLoadEncoding.Scalar;
                }
                else if (string.Equals(args[i + 1], "gather", StringComparison.OrdinalIgnoreCase))
                {
                    grid = GridLoadEncoding.Gather;
                }
                else if (string.Equals(args[i + 1], "compare", StringComparison.OrdinalIgnoreCase))
                {
                    compareGrid = true;
                }
                else
                {
                    Console.WriteLine("gemv-file: --grid must be scalar, gather, or compare");
                    return 1;
                }

                break;
            case "--prefetch":
                if (args[i + 1] == "on")
                {
                    prefetch = true;
                }
                else if (args[i + 1] == "off")
                {
                    prefetch = false;
                }
                else if (args[i + 1] == "compare")
                {
                    comparePrefetch = true;
                }
                else
                {
                    Console.WriteLine("gemv-file: --prefetch must be on, off, or compare");
                    return 1;
                }

                break;
            default:
                Console.WriteLine($"gemv-file: unknown option '{args[i]}'");
                return 1;
        }
    }

    if (quota < 1)
    {
        Console.WriteLine("gemv-file: --threads must be at least 1");
        return 1;
    }

    if ((grid == GridLoadEncoding.Gather || compareGrid) && !Avx2.IsSupported)
    {
        // The backend would refuse a forced gather the same way it refuses a forced ISA, but reporting it before opening any file keeps the bench usage message-shaped.
        Console.WriteLine("gemv-file: --gather needs an AVX2 host; this process reports none");
        return 1;
    }

    if (compareGrid || comparePrefetch)
    {
        return BenchSub4BitComparison(args[1], quota, reps, maxRows, grid, prefetch, compareGrid, comparePrefetch);
    }

    const int BatchProbe = 16;      // CpuBackend's batch cap, so the probe measures the engine's widest batched shape
    const int ParallelRowProbe = 256; // CpuBackend's row-parallel threshold, used only to label whether a run engaged workers

    using GgufFile gguf = GgufFile.Open(args[1]);
    string arch = gguf.Metadata.GetString("general.architecture", "general");
    int hidden = gguf.Metadata.GetInt($"{arch}.embedding_length", 0);

    Console.WriteLine($"gemv-file file={gguf.Path} version={gguf.Version} alignment={gguf.Alignment} tensors={gguf.Tensors.Tensors.Count} size={gguf.FileSize}");
    Console.WriteLine(
        $"  arch={arch} embedding_length={hidden} avx2={Avx2.IsSupported} physicalCores={CpuBackend.DetectedPhysicalCoreCount} " +
        $"logicalProcessors={Environment.ProcessorCount} quotaThreads={quota} reps={reps} maxRowsPerTensor={maxRows}");

    List<RowView> views = [];
    foreach (LogicalTensor tensor in gguf.Tensors.Tensors)
    {
        int[] dims = tensor.Shape.Dims;
        if (dims.Length < 2 || dims[^1] <= 0)
        {
            continue; // one-dimensional tensors (norms, biases) are not GEMV operands
        }

        int cols = dims[^1];
        long stride = tensor.Shape.RowStrideBytes(tensor.Format);
        if (stride <= 0 || stride > int.MaxValue)
        {
            continue;
        }

        if (tensor.SizeBytes > int.MaxValue)
        {
            continue; // this bench measures one full mapped tensor span at a time; oversized tensors need a bounded streaming source instead
        }

        // A GGUF payload is one packed row after another over its innermost dimension, so a rank-3 slab reads as rows x cols too.
        long flatRows = tensor.Shape.ElementCount / cols;
        if (flatRows * stride != tensor.SizeBytes)
        {
            continue; // not a plain row stream for this format: skip rather than guess at its packing
        }

        views.Add(new RowView(tensor, cols, flatRows, dims.Length > 2));
    }

    using GgufMmapWeightSource source = new(gguf);

    // With no forcing these are exactly the engine postures as before; with --grid/--prefetch they open through the internal seam so one run can compare encodings on identical data.
    using CpuBackend singleThreaded = grid is null && prefetch is null ? new(threads: 1, allowAvx2: true) : new(threads: 1, coreSet: null, threadQuota: null, allowAvx2: true, requestedIsa: CpuIsa.Auto, cpuFeatures: null, forcedGrid: grid, forcePrefetchWeights: prefetch);
    using CpuBackend quotaBackend = grid is null && prefetch is null ? new(threadQuota: quota, allowAvx2: true) : new(threads: 0, coreSet: null, threadQuota: quota, allowAvx2: true, requestedIsa: CpuIsa.Auto, cpuFeatures: null, forcedGrid: grid, forcePrefetchWeights: prefetch); // engine posture: auto thread choice capped by the model quota

    Console.WriteLine($"  backend workers: gemv1T={singleThreaded.EffectiveWorkerCount} quotaRun={quotaBackend.EffectiveWorkerCount}");
    Console.WriteLine(
        $"  sub4bit axis: forcedGrid={(grid is null ? "auto" : grid.Value.ToString().ToLowerInvariant())} forcedPrefetch={(prefetch is null ? "auto" : prefetch.Value ? "on" : "off")} " +
        $"resolvedGrid={singleThreaded.ResolvedGridEncoding.ToString().ToLowerInvariant()} prefetchHints={(singleThreaded.PrefetchWeightsEnabled ? "on" : "off")}");

    Random activations = new(20261110);
    foreach (QuantFormat format in views.Select(v => v.Tensor.Format).Distinct().OrderBy(f => f.ToString(), StringComparer.Ordinal))
    {
        List<RowView> pool = [.. views.Where(v => v.Tensor.Format == format)];

        // Prefer attention/MLP tensors whose contraction width is the model's embedding length: those are the rows decode streams.
        List<RowView> selected;
        string geometryNote;
        List<RowView> attnMlpHidden = [.. pool
            .Where(v => v.Cols == hidden && IsAttentionOrMlp(v.Tensor.Name))
            .OrderBy(v => v.Tensor.Name, StringComparer.Ordinal)
            .Take(4)];
        if (attnMlpHidden.Count > 0)
        {
            selected = attnMlpHidden;
            geometryNote = "attention/MLP rows at embedding width";
        }
        else
        {
            List<RowView> hiddenWidthAny = [.. pool
                .Where(v => v.Cols == hidden)
                .OrderBy(v => v.Tensor.Name, StringComparer.Ordinal)
                .Take(4)];
            if (hiddenWidthAny.Count > 0)
            {
                selected = hiddenWidthAny;
                geometryNote = "embedding/LM-head rows at embedding width (no attention/MLP tensor of this format carries it)";
            }
            else
            {
                selected = [.. pool.OrderByDescending(v => v.Tensor.SizeBytes).ThenBy(v => v.Tensor.Name, StringComparer.Ordinal).Take(4)];
                geometryNote = $"rows of contraction width {selected[0].Cols} (no tensor of this format carries the embedding width)";
            }
        }

        long rowsTotal = 0;
        long elementsTotal = 0;
        double bytesTotal = 0;
        double secondsSingle = 0;
        double secondsQuotaGemv = 0;
        double secondsQuotaBatch = 0;
        double coldSecondsSingle = 0;
        double coldSecondsQuotaGemv = 0;
        double secondsSingleRes = 0;
        double secondsQuotaGemvRes = 0;
        double secondsQuotaBatchRes = 0;
        bool anySerialAtQuota = false;

        Console.WriteLine($"FORMAT {format} ({geometryNote}) tensors={selected.Count}");
        foreach (RowView view in selected)
        {
            LogicalTensor tensor = view.Tensor;
            long stride = tensor.Shape.RowStrideBytes(format);
            int rows = (int)Math.Min(view.Rows, maxRows);

            ReadOnlySpan<byte> full = source.Resolve(tensor);
            ReadOnlySpan<byte> bytes = full.Slice(0, checked((int)(rows * stride)));
            TensorShape shape = new([rows, view.Cols]);
            WeightRef w = new(bytes, shape, format);

            float[] x = NextActivations(activations, view.Cols);
            float[] output = new float[rows];
            (double coldSingle, double s1) = TimeGemv(singleThreaded, w, x, output, reps);

            float[] batchInputs = new float[checked((long)BatchProbe * view.Cols)]; // GemvBatch's input layout is count activation vectors of cols each
            for (int vector = 0; vector < BatchProbe; vector++)
            {
                NextActivations(activations, view.Cols).CopyTo(batchInputs.AsSpan(vector * view.Cols, view.Cols));
            }

            float[] batchOutputs = new float[checked((long)BatchProbe * rows)]; // the engine's count*rows output layout
            (double coldBatch, double sB) = TimeGemvBatch(quotaBackend, w, batchInputs, BatchProbe, batchOutputs, reps);

            bool threadedEngages = quotaBackend.EffectiveWorkerCount > 1 && rows >= ParallelRowProbe;
            if (!threadedEngages)
            {
                anySerialAtQuota = true;
            }

            (double coldQuotaGemv, double sQ) = TimeGemv(quotaBackend, w, x, output, reps); // threaded single-vector GEMV: the decode shape

            rowsTotal += rows;
            elementsTotal += (long)rows * view.Cols;
            bytesTotal += rows * stride;
            secondsSingle += s1;
            secondsQuotaGemv += sQ;
            secondsQuotaBatch += sB;
            coldSecondsSingle += coldSingle;
            coldSecondsQuotaGemv += coldQuotaGemv;

            // Second pass on a private copy of the identical bytes: this machine runs other workloads alongside the bench,
            // so a mapping-timed run can be dominated by demand faults and page trimming rather than kernel cost. Copying
            // the mapped rows into an array keeps every timed byte real file content but separates streaming cost from
            // kernel cost. Both sets of numbers are reported.
            long regionBytes = checked(rows * stride);
            byte[] residentBytesBuffer = new byte[(int)regionBytes]; // private committed memory holding a copy of the mapped file bytes
            full.Slice(0, (int)regionBytes).CopyTo(residentBytesBuffer);

            {
                WeightRef wResident = new(residentBytesBuffer, shape, format);

                (double coldR1, double r1) = TimeGemv(singleThreaded, wResident, x, output, reps);
                (double coldRB, double rb) = TimeGemvBatch(quotaBackend, wResident, batchInputs, BatchProbe, batchOutputs, reps);
                (double coldRQ, double rq) = TimeGemv(quotaBackend, wResident, x, output, reps);

                secondsSingleRes += r1;
                secondsQuotaGemvRes += rq;
                secondsQuotaBatchRes += rb;

                Console.WriteLine(
                    $"  tensor {tensor.Name} dims=[{string.Join(",", tensor.Shape.Dims)}]" +
                    (view.Flattened ? " viewed as flat rows" : string.Empty) +
                    $" measuredRows={rows} cols={view.Cols} strideBytes={stride} bpw={(stride * 8.0 / view.Cols):F2}");
                Console.WriteLine(
                    $"    mmap-direct gemv1T warm ns/GEMV={s1 * 1e9 / rows:F1} GB/s={rows * (double)stride / s1 / 1e9:F2}" +
                    $" firstPass ns/GEMV={coldSingle * 1e9 / rows:F1}");
                Console.WriteLine(
                    $"    mmap-direct gemv{quotaBackend.EffectiveWorkerCount}T warm ns/GEMV={sQ * 1e9 / rows:F1} GB/s={rows * (double)stride / sQ / 1e9:F2}" +
                    $" firstPass ns/GEMV={coldQuotaGemv * 1e9 / rows:F1}" +
                    $" (threading {(threadedEngages ? "engaged" : "serial: below the 256-row threshold")})");
                Console.WriteLine(
                    $"    mmap-direct batch{BatchProbe} warm ns/dot={sB * 1e9 / ((long)rows * BatchProbe):F2}" +
                    $" GB/s={rows * (double)stride / sB / 1e9:F2} firstPass ns/dot={coldBatch * 1e9 / ((long)rows * BatchProbe):F2}");
                Console.WriteLine(
                    $"    resident    gemv1T ns/GEMV={r1 * 1e9 / rows:F1} GB/s={regionBytes / r1 / 1e9:F2}" +
                    $" firstPass ns/GEMV={coldR1 * 1e9 / rows:F1}");
                Console.WriteLine(
                    $"    resident    gemv{quotaBackend.EffectiveWorkerCount}T ns/GEMV={rq * 1e9 / rows:F1} GB/s={regionBytes / rq / 1e9:F2}" +
                    $" firstPass ns/GEMV={coldRQ * 1e9 / rows:F1}");
                Console.WriteLine(
                    $"    resident    batch{BatchProbe} ns/dot={rb * 1e9 / ((long)rows * BatchProbe):F2}" +
                    $" GB/s={regionBytes / rb / 1e9:F2} firstPass ns/dot={coldRB * 1e9 / ((long)rows * BatchProbe):F2}");
            }
        }

        double bpw = bytesTotal * 8.0 / elementsTotal;
        Console.WriteLine($"SUMMARY {format,-8} rows={rowsTotal} colsAvg={(double)elementsTotal / rowsTotal:F0} bpw={bpw:F2} bytes={bytesTotal:F0}");
        Console.WriteLine(
            $"  mmap-direct gemv   threads=1     warm ns/GEMV={secondsSingle * 1e9 / rowsTotal:F1}  ns/elt={secondsSingle * 1e9 / elementsTotal:F3}  " +
            $"GB/s={bytesTotal / secondsSingle / 1e9:F2}  firstPass GB/s={bytesTotal / coldSecondsSingle / 1e9:F2}");
        Console.WriteLine(
            $"  mmap-direct gemv   threads={quotaBackend.EffectiveWorkerCount}     warm ns/GEMV={secondsQuotaGemv * 1e9 / rowsTotal:F1}  " +
            $"GB/s={bytesTotal / secondsQuotaGemv / 1e9:F2}{(anySerialAtQuota ? "  (some tensors stayed serial: below the 256-row parallel threshold)" : string.Empty)}");
        Console.WriteLine(
            $"  mmap-direct batch{BatchProbe} threads={quotaBackend.EffectiveWorkerCount}     warm ns/dot={secondsQuotaBatch * 1e9 / ((rowsTotal) * BatchProbe):F3}  " +
            $"GB/s={bytesTotal / secondsQuotaBatch / 1e9:F2}");
        Console.WriteLine(
            $"  resident    gemv   threads=1     ns/GEMV={secondsSingleRes * 1e9 / rowsTotal:F1}  ns/elt={secondsSingleRes * 1e9 / elementsTotal:F3}  " +
            $"GB/s={bytesTotal / secondsSingleRes / 1e9:F2}");
        Console.WriteLine(
            $"  resident    gemv   threads={quotaBackend.EffectiveWorkerCount}     ns/GEMV={secondsQuotaGemvRes * 1e9 / rowsTotal:F1}  " +
            $"GB/s={bytesTotal / secondsQuotaGemvRes / 1e9:F2}");
        Console.WriteLine(
            $"  resident    batch{BatchProbe} threads={quotaBackend.EffectiveWorkerCount}     ns/dot={secondsQuotaBatchRes * 1e9 / ((rowsTotal) * BatchProbe):F3}  " +
            $"GB/s={bytesTotal / secondsQuotaBatchRes / 1e9:F2}");
    }

    return 0;
}

// One timed GEMV shape: time every pass, including the first (which pays the mmap demand faults), and report both
// the cold first pass and the best warmed pass. The warmed number is what a resident decode loop sees; the cold one
// records how much of a measurement was page-fault cost rather than kernel cost.
static (double FirstPass, double Best) TimeGemv(CpuBackend backend, WeightRef w, ReadOnlySpan<float> x, Span<float> output, int reps)
{
    Stopwatch first = Stopwatch.StartNew();
    backend.Gemv(x, w, output);
    first.Stop();

    double best = first.Elapsed.TotalSeconds;
    for (int rep = 0; rep < reps; rep++)
    {
        Stopwatch sw = Stopwatch.StartNew();
        backend.Gemv(x, w, output);
        sw.Stop();
        best = Math.Min(best, sw.Elapsed.TotalSeconds);
    }

    if (float.IsNaN(output[0]))
    {
        Console.WriteLine("  NaN in GEMV output");
    }

    return (first.Elapsed.TotalSeconds, best);
}

static (double FirstPass, double Best) TimeGemvBatch(CpuBackend backend, WeightRef w, ReadOnlySpan<float> inputs, int count, Span<float> outputs, int reps)
{
    Stopwatch first = Stopwatch.StartNew();
    backend.GemvBatch(inputs, count, w, outputs);
    first.Stop();

    double best = first.Elapsed.TotalSeconds;
    for (int rep = 0; rep < reps; rep++)
    {
        Stopwatch sw = Stopwatch.StartNew();
        backend.GemvBatch(inputs, count, w, outputs);
        sw.Stop();
        best = Math.Min(best, sw.Elapsed.TotalSeconds);
    }

    if (float.IsNaN(outputs[0]))
    {
        Console.WriteLine("  NaN in batched GEMV output");
    }

    return (first.Elapsed.TotalSeconds, best);
}

static float[] NextActivations(Random rng, int cols)
{
    float[] x = new float[cols];
    for (int i = 0; i < cols; i++)
    {
        x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
    }

    return x;
}

static bool IsAttentionOrMlp(string name) =>
    name.Contains(".attn_", StringComparison.Ordinal) || name.Contains(".ffn_", StringComparison.Ordinal);

static bool IsSub4BitQuant(QuantFormat format) =>
    format is QuantFormat.IQ2_XXS or QuantFormat.IQ2_XS or QuantFormat.IQ2_S or QuantFormat.IQ3_XXS or QuantFormat.IQ3_S;

static List<RowView> BuildRowViews(GgufFile gguf)
{
    List<RowView> views = [];
    foreach (LogicalTensor tensor in gguf.Tensors.Tensors)
    {
        int[] dims = tensor.Shape.Dims;
        if (dims.Length < 2 || dims[^1] <= 0)
        {
            continue; // one-dimensional tensors (norms, biases) are not GEMV operands
        }

        int cols = dims[^1];
        long stride = tensor.Shape.RowStrideBytes(tensor.Format);
        if (stride <= 0 || stride > int.MaxValue)
        {
            continue;
        }

        if (tensor.SizeBytes > int.MaxValue)
        {
            continue; // this bench measures one full mapped tensor span at a time; oversized tensors need a bounded streaming source instead
        }

        // A GGUF payload is one packed row after another over its innermost dimension, so a rank-3 slab reads as rows x cols too.
        long flatRows = tensor.Shape.ElementCount / cols;
        if (flatRows * stride != tensor.SizeBytes)
        {
            continue; // not a plain row stream for this format: skip rather than guess at its packing
        }

        views.Add(new RowView(tensor, cols, flatRows, dims.Length > 2));
    }

    return views;
}

static (List<RowView>, string) SelectTensorsForFormat(List<RowView> pool, int hidden)
{
    if (pool.Count == 0)
    {
        return ([], "no tensors of this format in the file");
    }

    // Prefer attention/MLP tensors whose contraction width is the model's embedding length: those are the rows decode streams.
    List<RowView> selected;
    string geometryNote;
    List<RowView> attnMlpHidden = [.. pool
        .Where(v => v.Cols == hidden && IsAttentionOrMlp(v.Tensor.Name))
        .OrderBy(v => v.Tensor.Name, StringComparer.Ordinal)
        .Take(4)];
    if (attnMlpHidden.Count > 0)
    {
        selected = attnMlpHidden;
        geometryNote = "attention/MLP rows at embedding width";
    }
    else
    {
        List<RowView> hiddenWidthAny = [.. pool
            .Where(v => v.Cols == hidden)
            .OrderBy(v => v.Tensor.Name, StringComparer.Ordinal)
            .Take(4)];
        if (hiddenWidthAny.Count > 0)
        {
            selected = hiddenWidthAny;
            geometryNote = "embedding/LM-head rows at embedding width (no attention/MLP tensor of this format carries it)";
        }
        else
        {
            selected = [.. pool.OrderByDescending(v => v.Tensor.SizeBytes).ThenBy(v => v.Tensor.Name, StringComparer.Ordinal).Take(4)];
            geometryNote = $"rows of contraction width {selected[0].Cols} (no tensor of this format carries the embedding width)";
        }
    }

    return (selected, geometryNote);
}

static int BenchSub4BitComparison(string path, int quota, int reps, int maxRows, GridLoadEncoding? explicitGrid, bool? explicitPrefetch, bool compareGrid, bool comparePrefetch)
{
    using GgufFile gguf = GgufFile.Open(path);
    string arch = gguf.Metadata.GetString("general.architecture", "general");
    int hidden = gguf.Metadata.GetInt($"{arch}.embedding_length", 0);

    Console.WriteLine($"sub4bit-compare file={gguf.Path} version={gguf.Version} alignment={gguf.Alignment} tensors={gguf.Tensors.Tensors.Count} size={gguf.FileSize}");
    Console.WriteLine(
        $"  arch={arch} embedding_length={hidden} avx2={Avx2.IsSupported} physicalCores={CpuBackend.DetectedPhysicalCoreCount} " +
        $"logicalProcessors={Environment.ProcessorCount} quotaThreads={quota} reps={reps} maxRowsPerTensor={maxRows}");

    List<RowView> views = BuildRowViews(gguf);
    if (!views.Any(v => IsSub4BitQuant(v.Tensor.Format)))
    {
        Console.WriteLine("  no sub-4-bit i-quant tensors to compare in this file");
        return 1;
    }

    using GgufMmapWeightSource source = new(gguf);
    CpuFeaturePosture features = CpuIsaProbe.Detect();
    GridLoadEncoding resolvedGrid = CpuBackend.ResolveAutoGrid(features);

    if (compareGrid)
    {
        // Encoding comparisons keep hints off unless the caller states otherwise, so scalar/gather cost is isolated from row-hint overhead.
        bool prefForEncodings = explicitPrefetch ?? false;
        using CpuBackend scalarBackend = new(threads: 0, coreSet: null, threadQuota: quota, allowAvx2: true, requestedIsa: CpuIsa.Auto, cpuFeatures: features, forcedGrid: GridLoadEncoding.Scalar, forcePrefetchWeights: prefForEncodings);
        using CpuBackend gatherBackend = new(threads: 0, coreSet: null, threadQuota: quota, allowAvx2: true, requestedIsa: CpuIsa.Auto, cpuFeatures: features, forcedGrid: GridLoadEncoding.Gather, forcePrefetchWeights: prefForEncodings);
        RunSub4BitComparisonFormats(views, hidden, source, "grid", ["scalar", "gather"], [scalarBackend, gatherBackend], reps, maxRows);
    }

    if (comparePrefetch)
    {
        GridLoadEncoding gridForPrefetch = explicitGrid ?? resolvedGrid;
        using CpuBackend offBackend = new(threads: 0, coreSet: null, threadQuota: quota, allowAvx2: true, requestedIsa: CpuIsa.Auto, cpuFeatures: features, forcedGrid: gridForPrefetch, forcePrefetchWeights: false);
        using CpuBackend onBackend = new(threads: 0, coreSet: null, threadQuota: quota, allowAvx2: true, requestedIsa: CpuIsa.Auto, cpuFeatures: features, forcedGrid: gridForPrefetch, forcePrefetchWeights: true);
        RunSub4BitComparisonFormats(views, hidden, source, "prefetch", ["off", "on"], [offBackend, onBackend], reps, maxRows);
    }

    return 0;
}

static void RunSub4BitComparisonFormats(List<RowView> allViews, int hidden, GgufMmapWeightSource source, string axis, List<string> labels, CpuBackend[] backends, int reps, int maxRows)
{
    Console.WriteLine(
        $"  comparison={axis} resolvedGrids={(string.Join(",", backends.Select(b => b.ResolvedGridEncoding.ToString().ToLowerInvariant())))} " +
        $"prefetchHints={(string.Join(",", backends.Select(b => b.PrefetchWeightsEnabled ? "on" : "off")))} workers={backends[0].EffectiveWorkerCount}");

    double[] allSeconds = new double[backends.Length];
    long allRows = 0;
    double allBytes = 0;
    bool allExact = true;

    foreach (QuantFormat format in allViews.Where(v => IsSub4BitQuant(v.Tensor.Format)).Select(v => v.Tensor.Format).Distinct().OrderBy(f => f.ToString(), StringComparer.Ordinal))
    {
        List<RowView> pool = [.. allViews.Where(v => v.Tensor.Format == format)];
        (List<RowView> selected, string geometryNote) = SelectTensorsForFormat(pool, hidden);
        if (selected.Count == 0)
        {
            continue;
        }

        long rowsTotal = 0;
        double bytesTotal = 0;
        bool exactAll = true;
        double[] seconds = new double[backends.Length];

        Console.WriteLine($"FORMAT {format} ({geometryNote}) comparison={axis} tensors={selected.Count}");
        foreach (RowView view in selected)
        {
            LogicalTensor tensor = view.Tensor;
            long stride = tensor.Shape.RowStrideBytes(format);
            int rows = (int)Math.Min(view.Rows, maxRows);
            if (rows <= 0 || view.Cols <= 0)
            {
                continue;
            }

            ReadOnlySpan<byte> full = source.Resolve(tensor);
            ReadOnlySpan<byte> bytes = full.Slice(0, checked((int)(rows * stride)));
            TensorShape shape = new([rows, view.Cols]);
            WeightRef w = new(bytes, shape, format);

            Random activations = new(unchecked(20261117 ^ view.Cols));
            float[] x = NextActivations(activations, view.Cols);

            (double[] firstSeconds, double[] bestSeconds, bool exactTensor) = TimeInterleavedGemv(backends, w, x, rows, reps);
            if (!exactTensor)
            {
                Console.WriteLine($"  {axis} mismatch tensor={tensor.Name} rows={rows} cols={view.Cols}");
                exactAll = false;
            }

            for (int i = 0; i < backends.Length; i++)
            {
                seconds[i] += bestSeconds[i];
            }

            Console.WriteLine(
                $"  tensor {tensor.Name} dims=[{string.Join(",", tensor.Shape.Dims)}]" +
                (view.Flattened ? " viewed as flat rows" : string.Empty) +
                $" measuredRows={rows} cols={view.Cols} strideBytes={stride} bpw={(stride * 8.0 / view.Cols):F2}" +
                $" exact={(exactTensor ? "yes" : "no")}");
            Console.WriteLine($"    {axis} warm {FormatComparisonTimes(labels, bestSeconds, rows, "ns/GEMV")}");
            Console.WriteLine($"    {axis} cold {FormatComparisonTimes(labels, firstSeconds, rows, "firstPass ns/GEMV")}");

            rowsTotal += rows;
            bytesTotal += (double)rows * stride;
        }

        if (rowsTotal == 0)
        {
            continue;
        }

        double[] summarySeconds = new double[backends.Length];
        for (int i = 0; i < backends.Length; i++)
        {
            summarySeconds[i] = seconds[i] / rowsTotal * 1e9;
        }

        Console.WriteLine($"SUMMARY {format,-8} comparison={axis} exact={(exactAll ? "yes" : "no")} bytes={bytesTotal:F0}");
        Console.WriteLine($"    warm ns/GEMV {(string.Join(" ", Enumerable.Range(0, labels.Count).Select(i => $"{labels[i]}={summarySeconds[i]:F1}")))}");

        for (int i = 0; i < backends.Length; i++)
        {
            allSeconds[i] += seconds[i];
        }

        allRows += rowsTotal;
        allBytes += bytesTotal;
        allExact &= exactAll;

        if (backends.Length == 2)
        {
            double speedup = seconds[0] > 0 ? ((seconds[0] - seconds[1]) / seconds[0]) * 100.0 : 0;
            Console.WriteLine($"    {labels[1]} vs {labels[0]} warm delta%={speedup:F3} (positive means {labels[1]} is faster)");
        }
    }

    if (allRows > 0)
    {
        double[] allSummarySeconds = new double[backends.Length];
        for (int i = 0; i < backends.Length; i++)
        {
            allSummarySeconds[i] = allSeconds[i] / allRows * 1e9;
        }

        Console.WriteLine($"SUMMARY SUB4BIT comparison={axis} exact={(allExact ? "yes" : "no")} rows={allRows} bytes={allBytes:F0}");
        Console.WriteLine($"    warm ns/GEMV {(string.Join(" ", Enumerable.Range(0, labels.Count).Select(i => $"{labels[i]}={allSummarySeconds[i]:F1}")))}");

        if (backends.Length == 2)
        {
            double speedup = allSeconds[0] > 0 ? ((allSeconds[0] - allSeconds[1]) / allSeconds[0]) * 100.0 : 0;
            Console.WriteLine($"    {labels[1]} vs {labels[0]} warm delta%={speedup:F3} (positive means {labels[1]} is faster)");
        }
    }

}

static (double[], double[], bool) TimeInterleavedGemv(CpuBackend[] backends, WeightRef w, ReadOnlySpan<float> x, int rows, int reps)
{
    float[][] outputs = new float[backends.Length][];
    for (int i = 0; i < backends.Length; i++)
    {
        outputs[i] = new float[rows];
    }

    double[] firstSeconds = new double[backends.Length];
    double[] bestSeconds = new double[backends.Length];

    for (int i = 0; i < backends.Length; i++)
    {
        Stopwatch sw = Stopwatch.StartNew();
        backends[i].Gemv(x, w, outputs[i]);
        sw.Stop();
        firstSeconds[i] = sw.Elapsed.TotalSeconds;
        bestSeconds[i] = firstSeconds[i];
    }

    for (int rep = 0; rep < reps; rep++)
    {
        for (int i = 0; i < backends.Length; i++)
        {
            Stopwatch sw = Stopwatch.StartNew();
            backends[i].Gemv(x, w, outputs[i]);
            sw.Stop();

            if (sw.Elapsed.TotalSeconds < bestSeconds[i])
            {
                bestSeconds[i] = sw.Elapsed.TotalSeconds;
            }
        }
    }

    bool exact = true;
    for (int i = 1; i < backends.Length && exact; i++)
    {
        if (!ExactFloatArrays(outputs[0], outputs[i]))
        {
            exact = false;
        }
    }

    return (firstSeconds, bestSeconds, exact);
}

static bool ExactFloatArrays(float[] left, float[] right)
{
    if (left.Length != right.Length)
    {
        return false;
    }

    for (int i = 0; i < left.Length; i++)
    {
        if (BitConverter.SingleToInt32Bits(left[i]) != BitConverter.SingleToInt32Bits(right[i]))
        {
            return false;
        }
    }

    return true;
}

static string FormatComparisonTimes(List<string> labels, double[] seconds, int rows, string unit) =>
    string.Join(" ", Enumerable.Range(0, labels.Count).Select(i => $"{labels[i]}={seconds[i] * 1e9 / Math.Max(1, rows):F2} {unit}"));

// Prefill cost profile: forward prompt windows of the requested lengths through the engine's batched-prefill path
// (and optionally through the single-token forward, the route prefill took before row batching) over a fresh KV per
// measurement, then split each window's measured cost into a weight-traversal term and an attention term. A window of
// L rows runs in ceil(L / resolvedPrefillRowWidth) sub-batches — 16 unless --widths resolves another count — and every
// dense weight matrix is traversed once per sub-batch regardless of row count, so the weight term is a step function of
// L while attention grows with the summed causal span, L(L+1)/2 per layer and head. Both coefficients come from one
// least-squares fit of measured cost against the two terms over every measured length. The implied GB/s divides the
// packed attention/FFN bytes the engine streams per traversal by the fitted weight cost. The crossover length is where
// the fitted attention term reaches the fitted weight term. With --widths each candidate row width opens its own engine
// through the plan-resolved seam and gets its own fit, table, sub-batch counts at that resolved count, and a byte
// estimate of one full sub-batch's activation streams computed from geometry — allocation bytes at that row count, not
// measured residency. Omitting --widths runs exactly the single default engine as before. --kernel gemv,tiled,gemm adds
// a second axis: every named selection opens its own engine and gets its own fit, and a selection the file cannot run is
// reported as a refusal line naming what the engine lacks rather than falling back to a route that happens to work. The
// report closes with this process's peak working set, which is one number for the whole run: per-kernel peaks come from
// separate processes. Omitting --kernel keeps the default selection and the output shape unchanged.
static int BenchPrefillProfile(string[] args)
{
    if (args.Length < 2)
    {
        Console.WriteLine("usage: prefill-profile <gguf path> [--threads N] [--lengths 16,32,...] [--widths 16,32,...] [--kernel gemv,tiled,gemm] [--reps R] [--per-token] [--stage-profile] [--matmul-route off|on|N] [--q4k-matmul-route off|on|N] [--pair-matmul-route off|on|N] [--attention-batch-dots off|on|N] [--static-row-partition off|on|N] [--repacked-residency off|on|N] [--repacked-cap-mb auto|N] [--out <path>]");
        return 1;
    }

    int threads = 0; // 0 = the backend's auto-sizing, same posture as the serve surface with engine.threads unset
    int reps = 3;
    bool perToken = false;
    bool stageProfile = false; // off keeps every report line exactly as this profile has always printed them
    int? matmulRouteWidth = null; // --matmul-route off|on|N pins the hybrid dense-matrix route's batch width for measurement; absent keeps the posture-resolved default
    int? matmulRouteWidthQ4K = null; // --q4k-matmul-route off|on|N states the Q4_K crossover of that same route, which no resolved posture promotes on its own; absent leaves every Q4_K batched pass on its current traversal
    int? pairMatmulRouteWidth = null; // --pair-matmul-route off|on|N states the fused-pair crossover into that same tile executor, which no resolved posture states either; absent keeps every fused pair on its staged traversal
    int? sharedDotChainGroup = null; // --attention-batch-dots off|on|N pins how many score-dot accumulator chains share one pass over a shared K operand; absent keeps the posture-resolved default
    int? staticRowPartitionWidth = null; // --static-row-partition off|on|N states the unpromoted contiguous per-participant row-range crossover for threaded dense dispatches, which no resolved posture promotes on its own; absent keeps every threaded pass on dynamic block claiming
    int? repackedResidencyWidth = null; // --repacked-residency off|on|N states the engine-open Q4_K resident-read crossover. Stating it opens a bench-side measurement arm and pins this profile's backend to the AVX2 integer-dot rung so the candidate posture is comparable across off/on runs; absent leaves every pass on its resolved traversal unchanged.
    long repackedCapMegabytes = 0; // --repacked-cap-mb auto|N: zero states per-tensor exact-fit rounded-up caps for admitted copies; a stated value applies that ceiling to each dense Q4_K profile weight and prints refusal lines instead of narrowing anything.
    string? outPath = null;
    List<int> lengths = [16, 32, 64, 128, 256, 512, 1024, 1536, 2048];
    List<int>? rowWidths = null; // the resolved-row-count axis: one candidate engine per listed width; absent keeps the single default engine
    List<PrefillKernel> kernels = [PrefillKernel.GemV]; // the kernel axis: one candidate engine per named selection; absent keeps the engine's default route
    bool kernelAxis = false; // an explicit --kernel prints a kernel header per candidate section; the omitted default keeps the report shape unchanged
    for (int i = 2; i < args.Length; i++)
    {
        switch (args[i])
        {
            case "--threads":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--threads' needs a value");
                    return 1;
                }

                threads = ParseOption(args[++i], threads);
                break;
            case "--reps":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--reps' needs a value");
                    return 1;
                }

                reps = Math.Max(1, ParseOption(args[++i], reps));
                break;
            case "--lengths":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--lengths' needs a value");
                    return 1;
                }

                List<int> parsed = [];
                foreach (string part in args[++i].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                {
                    if (!int.TryParse(part, out int length) || length < 1)
                    {
                        Console.WriteLine($"prefill-profile: invalid length '{part}'");
                        return 1;
                    }

                    parsed.Add(length);
                }

                if (parsed.Count == 0)
                {
                    Console.WriteLine("prefill-profile: --lengths listed no positive lengths");
                    return 1;
                }

                lengths = [.. parsed.Distinct().OrderBy(l => l)];
                break;
            case "--widths":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--widths' needs a value");
                    return 1;
                }

                List<int> parsedWidths = [];
                foreach (string part in args[++i].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                {
                    if (!int.TryParse(part, out int width) || width < 1)
                    {
                        Console.WriteLine($"prefill-profile: invalid row width '{part}'");
                        return 1;
                    }

                    parsedWidths.Add(width);
                }

                if (parsedWidths.Count == 0)
                {
                    Console.WriteLine("prefill-profile: --widths listed no positive row widths");
                    return 1;
                }

                rowWidths = [.. parsedWidths.Distinct().OrderBy(w => w)];
                break;
            case "--kernel":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--kernel' needs a value");
                    return 1;
                }

                List<PrefillKernel> parsedKernels = [];
                foreach (string part in args[++i].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                {
                    switch (part)
                    {
                        case PrefillKernelNames.GemV:
                            parsedKernels.Add(PrefillKernel.GemV);
                            break;
                        case PrefillKernelNames.Tiled:
                            parsedKernels.Add(PrefillKernel.Tiled);
                            break;
                        case PrefillKernelNames.Gemm:
                            parsedKernels.Add(PrefillKernel.Gemm);
                            break;
                        default:
                            Console.WriteLine($"prefill-profile: invalid kernel '{part}' (expected {PrefillKernelNames.GemV}, {PrefillKernelNames.Tiled}, or {PrefillKernelNames.Gemm})");
                            return 1;
                    }
                }

                if (parsedKernels.Count == 0)
                {
                    Console.WriteLine("prefill-profile: --kernel listed no kernels");
                    return 1;
                }

                kernels = [.. parsedKernels.Distinct()];
                kernelAxis = true;
                break;
            case "--per-token":
                perToken = true;
                break;
            case "--stage-profile":
                stageProfile = true; // the engine's dense stage/layer seam reports one machine-readable line per measured window group
                break;
            case "--matmul-route":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--matmul-route' needs a value");
                    return 1;
                }

                string routeValue = args[++i];
                matmulRouteWidth = routeValue switch
                {
                    "off" => 0, // every batched pass keeps its batched-row kernel
                    "on" => 8, // the auto crossover width, pinned explicitly
                    _ => int.TryParse(routeValue, NumberStyles.Integer, CultureInfo.InvariantCulture, out int pinned) ? pinned : -1,
                };

                if (matmulRouteWidth < 0 || matmulRouteWidth > CpuKernelTuning.MatmulRouteBatchWidthMax)
                {
                    Console.WriteLine($"prefill-profile: --matmul-route '{routeValue}' must be off, on, or a batch width 0..{CpuKernelTuning.MatmulRouteBatchWidthMax}");
                    return 1;
                }

                break;
            case "--q4k-matmul-route":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--q4k-matmul-route' needs a value");
                    return 1;
                }

                string q4KRouteValue = args[++i];
                matmulRouteWidthQ4K = q4KRouteValue switch
                {
                    "off" => 0, // every Q4_K batched pass keeps its current traversal — what no posture resolves on its own anyway
                    "on" => 8, // the crossover width this route is measured at for Q6_K, stated explicitly for Q4_K measurement
                    _ => int.TryParse(q4KRouteValue, NumberStyles.Integer, CultureInfo.InvariantCulture, out int pinnedWidth) ? pinnedWidth : -1,
                };

                if (matmulRouteWidthQ4K < 0 || matmulRouteWidthQ4K > CpuKernelTuning.MatmulRouteBatchWidthMax)
                {
                    Console.WriteLine($"prefill-profile: --q4k-matmul-route '{q4KRouteValue}' must be off, on, or a batch width 0..{CpuKernelTuning.MatmulRouteBatchWidthMax}");
                    return 1;
                }

                break;
            case "--pair-matmul-route":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--pair-matmul-route' needs a value");
                    return 1;
                }

                string pairRouteValue = args[++i];
                pairMatmulRouteWidth = pairRouteValue switch
                {
                    "off" => 0, // every fused pair keeps its staged traversal — what no posture resolves on its own anyway
                    "on" => 8, // the crossover width the single-matrix tile route is measured at, stated for fused pairs as well
                    _ => int.TryParse(pairRouteValue, NumberStyles.Integer, CultureInfo.InvariantCulture, out int pinnedPairWidth) ? pinnedPairWidth : -1,
                };

                if (pairMatmulRouteWidth < 0 || pairMatmulRouteWidth > CpuKernelTuning.MatmulRouteBatchWidthMax)
                {
                    Console.WriteLine($"prefill-profile: --pair-matmul-route '{pairRouteValue}' must be off, on, or a batch width 0..{CpuKernelTuning.MatmulRouteBatchWidthMax}");
                    return 1;
                }

                break;
            case "--static-row-partition":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--static-row-partition' needs a value");
                    return 1;
                }

                string partitionValue = args[++i];
                staticRowPartitionWidth = partitionValue switch
                {
                    "off" => 0, // every threaded dense dispatch keeps dynamic block claiming — what no posture resolves on its own anyway.
                    "on" => 8, // the batch width existing schedule measurements compare at, stated explicitly for this seam.
                    _ => int.TryParse(partitionValue, NumberStyles.Integer, CultureInfo.InvariantCulture, out int pinnedWidth) ? pinnedWidth : -1,
                };

                if (staticRowPartitionWidth < 0 || staticRowPartitionWidth > CpuKernelTuningOverrides.StaticRowPartitionMax)
                {
                    Console.WriteLine($"prefill-profile: --static-row-partition '{partitionValue}' must be off, on, or a batch width 0..{CpuKernelTuningOverrides.StaticRowPartitionMax}");
                    return 1;
                }

                break;
            case "--attention-batch-dots":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--attention-batch-dots' needs a value");
                    return 1;
                }

                string sharedDotValue = args[++i];
                sharedDotChainGroup = sharedDotValue switch
                {
                    "off" => 0, // every score dot against a shared K operand stays an individual Dot call
                    "on" => CpuKernelTuning.SharedInputDotChainGroupMax, // the auto chain-group width, pinned explicitly
                    _ => int.TryParse(sharedDotValue, NumberStyles.Integer, CultureInfo.InvariantCulture, out int pinnedWidth) ? pinnedWidth : -1,
                };

                if (sharedDotChainGroup < 0 || sharedDotChainGroup > CpuKernelTuning.SharedInputDotChainGroupMax)
                {
                    Console.WriteLine($"prefill-profile: --attention-batch-dots '{sharedDotValue}' must be off, on, or a chain group 0..{CpuKernelTuning.SharedInputDotChainGroupMax}");
                    return 1;
                }

                break;
            case "--repacked-residency":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--repacked-residency' needs a value");
                    return 1;
                }

                string residencyValue = args[++i];
                repackedResidencyWidth = residencyValue switch
                {
                    "off" => 0, // measurement mode is opened but no engine-open read engages: every dense Q4_K pass keeps its resolved traversal.
                    "on" => 8, // the crossover existing kernel measurements compare at, stated explicitly for this seam.
                    _ => int.TryParse(residencyValue, NumberStyles.Integer, CultureInfo.InvariantCulture, out int pinnedResidencyWidth) ? pinnedResidencyWidth : -1,
                };

                if (repackedResidencyWidth < 0 || repackedResidencyWidth > CpuKernelTuning.MatmulRouteBatchWidthMax)
                {
                    Console.WriteLine($"prefill-profile: --repacked-residency '{residencyValue}' must be off, on, or a batch width 0..{CpuKernelTuning.MatmulRouteBatchWidthMax}");
                    return 1;
                }

                break;
            case "--repacked-cap-mb":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--repacked-cap-mb' needs a value");
                    return 1;
                }

                string capValue = args[++i];
                if (string.Equals(capValue, "auto", StringComparison.OrdinalIgnoreCase))
                {
                    repackedCapMegabytes = 0; // per-tensor exact-fit rounded up: the default engine-open arm set measures admitted copies rather than gate refusals.
                }
                else if (!long.TryParse(capValue, NumberStyles.Integer, CultureInfo.InvariantCulture, out long parsedCap) || parsedCap < 0)
                {
                    Console.WriteLine($"prefill-profile: invalid --repacked-cap-mb '{capValue}' (expected auto or a non-negative megabyte count)");
                    return 1;
                }
                else
                {
                    repackedCapMegabytes = parsedCap;
                }

                break;
            case "--out":
                if (i + 1 >= args.Length)
                {
                    Console.WriteLine("prefill-profile: option '--out' needs a value");
                    return 1;
                }

                outPath = args[++i];
                break;
            default:
                Console.WriteLine($"prefill-profile: unknown option '{args[i]}'");
                return 1;
        }
    }

    if (threads < 0)
    {
        Console.WriteLine("prefill-profile: --threads must be 0 (auto) or positive");
        return 1;
    }

    // A candidate width past the engine's allocation ceiling is refused here naming it, before a file opens — the same refusal the engine raises at open for an out-of-range count.
    if (rowWidths is not null)
    {
        foreach (int width in rowWidths)
        {
            if (width > TransformerModel.MaxPrefillRowWidth)
            {
                Console.WriteLine($"prefill-profile: row width {width} exceeds the engine's resolved prefill row ceiling of {TransformerModel.MaxPrefillRowWidth}");
                return 1;
            }
        }
    }

    CpuKernelTuningOverrides? pinnedTuning = matmulRouteWidth is null && matmulRouteWidthQ4K is null && pairMatmulRouteWidth is null && sharedDotChainGroup is null && staticRowPartitionWidth is null
        ? null // nothing stated: every knob resolves from the opened posture, exactly as an engine open would.
        : new CpuKernelTuningOverrides { MatmulRouteBatchWidth = matmulRouteWidth, MatmulRouteBatchWidthQ4K = matmulRouteWidthQ4K, PairMatmulRouteBatchWidth = pairMatmulRouteWidth, SharedInputDotChainGroup = sharedDotChainGroup, StaticRowPartitionBatchWidth = staticRowPartitionWidth };

    if (repackedResidencyWidth is { } statedRepackedWidth)
    {
        pinnedTuning = (pinnedTuning ?? new CpuKernelTuningOverrides()) with { Q4KRepackedResidencyBatchWidth = statedRepackedWidth };
    }

    using GgufFile gguf = GgufFile.Open(args[1]);
    // A stated engine-open repacked arm pins the whole profile backend to the AVX2 integer-dot rung this resident read is built for; omitting --repacked-residency keeps today's auto feature posture. The off value still opens a comparable measurement process (same forced ISA and weight-source seam) without preparing or engaging any copy, so an off/on pair differs only in residency engagement/cap facts.
    using CpuBackend backend = repackedResidencyWidth is null
        ? new(threads: threads, allowAvx2: true, tuning: pinnedTuning)
        : new(threads: threads, allowAvx2: true, cpuFeatures: new Lair.Backends.Cpu.CpuFeaturePosture(Avx2Available: true, AvxVnniAvailable: false), tuning: pinnedTuning);

    using GgufMmapWeightSource? measurementWeights = repackedResidencyWidth is null ? null : new(gguf); // when stated, the profile's models read this bench-owned mapping instead of opening their own mmap per candidate; backend disposal releases any prepared resident copies at method exit.
    List<string> repackedMeasurementLines = [];

    if (repackedResidencyWidth is { } prepStatedWidth && measurementWeights is GgufMmapWeightSource weights)
    {
        repackedMeasurementLines.AddRange(PreparePrefillProfileRepackedResidency(gguf, weights, backend, prepStatedWidth, repackedCapMegabytes));
    }

    // Without a stated engine-open arm each candidate opens its own mmap view through TransformerModel.Open; with one, this bench-owned source stays alive for the whole profile and every candidate reads tensors from that same mapping. The backend owns any prepared resident copies it admits and releases them at method exit after peak-working-set reporting.
    int maxLength = lengths[^1];

    // Geometry every candidate shares over one file: pool sizing and the header line come from the resolved plan so no measurement depends on whichever engine happens to be open. Candidate engines differ only in their resolved prefill row count.
    ModelPlan geometry = ModelPlans.Resolve(gguf);

    // Packed bytes the engine streams per weight traversal: the per-layer attention and feed-forward matrices. The
    // output head is read once per window, not once per sub-batch, so it is accounted as its own constant term.
    long traversalBytes = 0;
    long outputHeadBytes = 0;
    foreach (LogicalTensor tensor in gguf.Tensors.Tensors)
    {
        if (IsAttentionOrMlp(tensor.Name))
        {
            traversalBytes += tensor.SizeBytes;
        }
        else if (tensor.Name.Contains("output.weight", StringComparison.Ordinal) || tensor.Name.Contains("lm_head", StringComparison.Ordinal))
        {
            outputHeadBytes += tensor.SizeBytes;
        }
    }

    int[] prompt = BuildSyntheticPrefillPrompt(geometry.VocabSize, maxLength);

    int blockTokens = 16; // the same block granularity the tests and the engine's KV side use
    int capacityBlocks = (maxLength + blockTokens - 1) / blockTokens + 8; // slack past the longest window so no measurement trips the pool
    using BlockPool pool = new(blockTokens, geometry.LayerCount, geometry.KvHeadCount, geometry.HeadDim, capacityBlocks, backend);

    int windowedLayers = 0;
    for (int layer = 0; layer < geometry.LayerCount; layer++)
    {
        if (geometry.AttentionWindowForLayer(layer) > 0)
        {
            windowedLayers++;
        }
    }

    Console.WriteLine($"prefill-profile file={gguf.Path} bytes={gguf.FileSize} threads={backend.EffectiveWorkerCount} maxBatchSequences={TransformerModel.MaxBatchSequences}");
    Console.WriteLine(
        $"  arch={geometry.Architecture} layers={geometry.LayerCount} hidden={geometry.HiddenSize} heads={geometry.HeadCount} " +
        $"kvHeads={geometry.KvHeadCount} headDim={geometry.HeadDim} vocab={geometry.VocabSize} windowedLayers={windowedLayers} avx2={Avx2.IsSupported}");
    Console.WriteLine(
        $"  traversalBytes={traversalBytes} outputHeadBytes={outputHeadBytes} kvBlocks={capacityBlocks} blockTokens={blockTokens} " +
        $"reps={reps} perToken={(perToken ? "on" : "off")} lengths={string.Join(",", lengths)}" +
        (rowWidths is not null ? $" rowWidths={string.Join(",", rowWidths)}" : "") +
        (kernelAxis ? $" kernels={string.Join(",", kernels.Select(PrefillKernelNames.Of))}" : "") +
        (stageProfile ? " stageProfile=on" : ""));

    // One engine per candidate resolved width per requested kernel; without either axis this is exactly the single default engine the profile has always opened. Each candidate disposes before the next opens, so peak model memory stays one engine wide even as their tables interleave in the report body below. A kernel the engine refuses for this file contributes a refusal line and no table: the selection never falls back to the route that happens to run.
    List<int> candidateWidths = rowWidths ?? [0]; // 0: public open with no explicit resolution — whatever the plan resolves today
    List<(PrefillKernel Kernel, int Width)> candidateEngines = [];
    foreach (PrefillKernel kernel in kernels)
    {
        foreach (int width in candidateWidths)
        {
            candidateEngines.Add((kernel, width));
        }
    }

    List<string> reportBody = [.. repackedMeasurementLines]; // stated engine-open facts precede candidate tables; omitted measurements leave the original shape unchanged.
    foreach (string measurementLine in repackedMeasurementLines)
    {
        Console.WriteLine(measurementLine);
    }

    PrefillKernel? sectionedKernel = null; // a kernel header is printed once per kernel section when the axis was requested
    foreach ((PrefillKernel kernel, int requested) in candidateEngines)
    {
        string kernelName = PrefillKernelNames.Of(kernel);
        if (kernelAxis && kernel != sectionedKernel)
        {
            Console.WriteLine();
            string kernelLine = $"prefill-profile kernel={kernelName}";
            reportBody.Add(kernelLine);
            Console.WriteLine(kernelLine);
            sectionedKernel = kernel;
        }

        TransformerModel? opened;
        string? refusalReason;

        if (measurementWeights is GgufMmapWeightSource profileWeights)
        {
            opened = OpenMeasurementCandidate(gguf, profileWeights, backend, maxLength, kernel, requested, out refusalReason);
        }
        else
        {
            opened = OpenCandidate(gguf, backend, maxLength, kernel, requested, out refusalReason);
        }
        if (opened is null)
        {
            string refusalLine = $"  kernel={kernelName} status=refused reason={refusalReason}";
            reportBody.Add(refusalLine);
            Console.WriteLine(refusalLine);
            continue;
        }

        using TransformerModel model = opened;

        if (stageProfile)
        {
            // The engine's own dense stage/layer seam: additive clock reads around existing spans only, so every measured window below still lands on the same logits and KV bytes an unprofiled run leaves.
            model.EnableDenseForwardProfiling();
        }

        int resolvedRows = model.ResolvedPrefillRowWidth; // the engine's own answer to what its prompt windows carry

        if (rowWidths is not null)
        {
            Console.WriteLine();
            string axisLine = $"prefill-profile rowWidth={resolvedRows} subBatchActivationBytes={EstimatedSubBatchActivationBytes(geometry, resolvedRows)}";
            reportBody.Add(axisLine);
            Console.WriteLine(axisLine);
        }

        List<PrefillRow> rows = [];
        List<string> stageLines = []; // one dense stage line per measured window group when --stage-profile is set; empty otherwise

        foreach (int length in lengths)
        {
            int subBatches = (length + resolvedRows - 1) / resolvedRows;

            // Warm pass then best-of-reps timed passes, each over a fresh SequenceKv: a window that reused a previous
            // window's KV would score against already-written blocks and report the shorter run's residency instead.
            double batchedMs = double.PositiveInfinity;
            for (int rep = 0; rep < reps + 1; rep++)
            {
                using SequenceKv kv = new(pool);

                if (rep == 1 && stageProfile)
                {
                    model.ResetDenseForwardProfile(); // the untimed warm pass must not land in the measured profile
                }

                Stopwatch sw = Stopwatch.StartNew();
                model.Prefill(prompt.AsSpan(0, length).ToArray(), kv);
                sw.Stop();
                if (rep > 0)
                {
                    batchedMs = Math.Min(batchedMs, sw.Elapsed.TotalMilliseconds);
                }
            }

            if (stageProfile)
            {
                stageLines.Add(DenseStageLine(model, kernelName, resolvedRows, length, "window", reps));
            }

            double perTokenMs = double.NaN;
            if (perToken)
            {
                perTokenMs = double.PositiveInfinity;
                for (int rep = 0; rep < reps + 1; rep++)
                {
                    using SequenceKv kv = new(pool);

                    if (rep == 1 && stageProfile)
                    {
                        model.ResetDenseForwardProfile(); // the stepwise profile describes its own timed forwards only
                    }

                    Stopwatch sw = Stopwatch.StartNew();
                    for (int i = 0; i < length; i++)
                    {
                        model.DecodeNext(prompt[i], kv); // the route prefill used before row batching: one token at each next free position
                    }

                    sw.Stop();
                    if (rep > 0)
                    {
                        perTokenMs = Math.Min(perTokenMs, sw.Elapsed.TotalMilliseconds);
                    }
                }

                if (stageProfile)
                {
                    stageLines.Add(DenseStageLine(model, kernelName, resolvedRows, length, "stepwise", reps));
                }
            }

            rows.Add(new PrefillRow(length, subBatches, batchedMs, perTokenMs));
        }

        // Cost model: measured cost is a weight term proportional to the sub-batch count plus an attention term
        // proportional to the summed causal span, L(L+1)/2. Both coefficients come from one least-squares fit over every
        // measured length, solved as 2x2 normal equations, so neither term is read off a single measurement and one bad
        // measurement on one length cannot flip the split.
        double weightMsPerTraversal = double.NaN;
        double attentionMsPerPair = double.NaN;
        string fitNote;
        double s11 = 0.0;
        double s12 = 0.0;
        double s22 = 0.0;
        double b1 = 0.0;
        double b2 = 0.0;
        foreach (PrefillRow row in rows)
        {
            double traversals = row.SubBatches;
            double pairs = (double)row.Length * (row.Length + 1) / 2.0;
            s11 += traversals * traversals;
            s12 += traversals * pairs;
            s22 += pairs * pairs;
            b1 += traversals * row.BatchedMs;
            b2 += pairs * row.BatchedMs;
        }

        double determinant = s11 * s22 - s12 * s12;
        if (rows.Count >= 2 && determinant > 0.0)
        {
            weightMsPerTraversal = (b1 * s22 - b2 * s12) / determinant;
            attentionMsPerPair = (s11 * b2 - s12 * b1) / determinant;
            fitNote = $"least-squares fit over {rows.Count} lengths";
        }
        else
        {
            PrefillRow only = rows.OrderBy(r => r.BatchedMs / r.SubBatches).First();
            weightMsPerTraversal = only.BatchedMs / only.SubBatches;
            attentionMsPerPair = 0.0;
            fitNote = "from min per-traversal cost (the fit needs at least two distinct sub-batch counts)";
        }

        // A negative attention coefficient means the measured costs do not rise with the causal span, which happens when
        // another workload steals cores mid-run: the cost curve stops being a function of the prompt length at all. The
        // split is reported as unusable rather than printed as a model that no measurement supports.
        bool splitUsable = attentionMsPerPair > 0.0 && weightMsPerTraversal > 0.0;
        if (!splitUsable)
        {
            fitNote = "UNRELIABLE: measured costs are not separable into the two terms on this run";
        }

        double impliedWeightGbPerSecond = traversalBytes / (weightMsPerTraversal / 1000.0) / 1e9;

        // Crossover at this engine's resolved row width: the first length where the fitted attention term reaches the
        // fitted weight term. The quadratic term is only valid up to the model's resolved attention windows, so the
        // crossover is a floor.
        PrefillRow last = rows[^1];
        int crossover = -1;
        if (splitUsable)
        {
            for (int length = 1; length <= 4 * maxLength; length++)
            {
                double attention = attentionMsPerPair * length * (length + 1) / 2.0;
                double weight = ((length + resolvedRows - 1) / resolvedRows) * weightMsPerTraversal;
                if (attention >= weight)
                {
                    crossover = length;
                    break;
                }
            }
        }

        string[] summaryLines =
        [
            $"  weightFit={weightMsPerTraversal:F2} ms/traversal ({fitNote}) impliedWeightGB/s={impliedWeightGbPerSecond:F2}",
            $"  attentionFit={attentionMsPerPair * 1000.0:F3} us per position pair",
            crossover > 0
                ? $"  crossover: fitted attention term >= fitted weight term at length >= {crossover}"
                : $"  crossover: not reached within 4x the longest measured length ({last.Length} tokens)",
        ];

        foreach (string summaryLine in summaryLines)
        {
            reportBody.Add(summaryLine);
            Console.WriteLine(summaryLine);
        }

        Console.WriteLine();
        List<string> headers = ["length", "subBatches", "batchedMs", "batchedTok/s"];
        if (perToken)
        {
            headers.Add("perTokenMs");
            headers.Add("perTokenTok/s");
        }

        headers.Add("weightMs");
        headers.Add("attentionMs");
        headers.Add("fitResidualMs");
        headers.Add("weightGB/s");
        string headerLine = string.Join("  ", headers.Select(h => h.PadLeft(Math.Max(h.Length, 12))));
        reportBody.Add(headerLine);
        Console.WriteLine(headerLine);

        foreach (PrefillRow row in rows)
        {
            double weightEst = row.SubBatches * weightMsPerTraversal;
            double attentionEst = attentionMsPerPair * (double)row.Length * (row.Length + 1) / 2.0;
            List<string> cells =
            [
                row.Length.ToString(CultureInfo.InvariantCulture),
                row.SubBatches.ToString(CultureInfo.InvariantCulture),
                $"{row.BatchedMs:F1}",
                $"{row.Length / (row.BatchedMs / 1000.0):F2}",
            ];

            if (perToken)
            {
                cells.Add($"{row.PerTokenMs:F1}");
                cells.Add($"{row.Length / (row.PerTokenMs / 1000.0):F2}");
            }

            cells.Add($"{weightEst:F1}");
            cells.Add($"{attentionEst:F1}");
            cells.Add($"{row.BatchedMs - weightEst - attentionEst:F1}");
            cells.Add($"{impliedWeightGbPerSecond:F2}");
            string tableLine = string.Join("  ", cells.Select(c => c.PadLeft(12)));
            reportBody.Add(tableLine);
            Console.WriteLine(tableLine);
        }

        foreach (string stageLine in stageLines)
        {
            reportBody.Add(stageLine);
            Console.WriteLine(stageLine);
        }
    }

    // Peak working set of this process at the close of the run — the engine's own mapped weights plus whatever the
    // measured windows allocated. It is one number for the whole process: a run that measured several kernels reports
    // the peak across all of them, so committed per-kernel peaks come from separate single-kernel processes.
    double peakWorkingSetMb = Process.GetCurrentProcess().PeakWorkingSet64 / (1024.0 * 1024.0);
    string peakLine = kernels.Count > 1
        ? $"  peakWorkingSetMb={peakWorkingSetMb:F1} cumulative across this process run: measure per-kernel peaks in separate processes"
        : $"  peakWorkingSetMb={peakWorkingSetMb:F1}";
    reportBody.Add(peakLine);
    Console.WriteLine(peakLine);

    if (outPath is not null)
    {
        List<string> fileLines =
        [
            $"prefill-profile file={gguf.Path} bytes={gguf.FileSize} threads={backend.EffectiveWorkerCount} maxBatchSequences={TransformerModel.MaxBatchSequences}",
            $"  arch={geometry.Architecture} layers={geometry.LayerCount} hidden={geometry.HiddenSize} heads={geometry.HeadCount} kvHeads={geometry.KvHeadCount} headDim={geometry.HeadDim} vocab={geometry.VocabSize} windowedLayers={windowedLayers} avx2={Avx2.IsSupported}",
            $"  traversalBytes={traversalBytes} outputHeadBytes={outputHeadBytes} kvBlocks={capacityBlocks} blockTokens={blockTokens} reps={reps} perToken={(perToken ? "on" : "off")} lengths={string.Join(",", lengths)}" + (rowWidths is not null ? $" rowWidths={string.Join(",", rowWidths)}" : "") + (kernelAxis ? $" kernels={string.Join(",", kernels.Select(PrefillKernelNames.Of))}" : "") + (stageProfile ? " stageProfile=on" : "") + (matmulRouteWidth is { } mw ? $" matmulRoute={mw}" : "") + (matmulRouteWidthQ4K is { } mqw ? $" q4kMatmulRoute={mqw}" : "") + (pairMatmulRouteWidth is { } pmw ? $" pairMatmulRoute={pmw}" : "") + (sharedDotChainGroup is { } sdg ? $" attentionBatchDots={sdg}" : "") + (staticRowPartitionWidth is { } spw ? $" staticRowPartition={spw}" : ""),
            .. reportBody,
        ];

        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath))!);
        File.WriteAllLines(outPath, fileLines);
        Console.WriteLine($"wrote table to {outPath}");
    }

    return 0;
}

// A prompt of exactly the requested token count using deterministic in-vocabulary ids: token values only drive
// embedding lookups, so synthetic ids exercise the same weight and attention work without depending on tokenizer metadata.
static int[] BuildSyntheticPrefillPrompt(int vocabSize, int tokens)
{
    int safeVocab = Math.Max(2, vocabSize);
    int[] prompt = new int[tokens];
    for (int i = 0; i < tokens; i++)
    {
        prompt[i] = 1 + (int)((long)i * 1_000_003L % (safeVocab - 1));
    }

    return prompt;
}

// Activation bytes one full sub-batch carries at a given row count, computed from the plan's geometry as FP32 stream
// widths: each row holds its residual, normed, and projection streams (hidden), its query heads plus attention output
// (headCount x headDim), its k/v write sources twice (kvHeadCount x headDim), and the gate/up feed-forward halves
// (intermediateSize). The vocab-sized logits tail stays out: a prefill window reaches the output head only through
// its final row. These are allocation bytes at that row count, not measured process residency.
static long EstimatedSubBatchActivationBytes(ModelPlan plan, int rows) =>
    4L * rows * (3L * plan.HiddenSize + 2L * plan.HeadCount * plan.HeadDim + 2L * plan.KvHeadCount * plan.HeadDim + 2L * plan.IntermediateSize);

// One machine-readable dense stage line for a measured window group on this candidate engine: the engine's own accumulated stage and per-layer
// totals since its last reset, with the three heaviest whole-block layers ranked beside them. Parent stages cover their substages — attention
// weight/kernel/KV-write times partition the attention stage, feed-forward traversal partitions its parent, and each traversal parent is exactly
// the sum of its traversal substages (projection + output, gate/up + down, or a sparse block's named chain) — so a reader names the dominant
// substage without double-counting it. forwardCalls states how many forwards those totals describe, because every stage figure is a sum over
// that group rather than one window's cost.
static string DenseStageLine(TransformerModel model, string kernelName, int rowWidth, int length, string windowKind, int forwardCalls)
{
    DenseForwardProfile profile = model.DenseForwardProfileSummary();

    List<string> topLayers = [.. profile.Layers
        .OrderByDescending(timing => timing.TotalMs)
        .Take(3)
        .Select(timing => $"{timing.Layer}:{timing.TotalMs:F3}")];

    return $"  prefill-profile stage window={windowKind} kernel={kernelName} rowWidth={rowWidth} length={length} forwardCalls={forwardCalls}" +
           $" seed_ms={profile.SeedMs:F3} cache_append_ms={profile.CacheAppendMs:F3}" +
           $" attention_ms={profile.AttentionMs:F3} attention_weight_ms={profile.AttentionWeightMs:F3}" +
           $" attention_projection_ms={profile.AttentionProjectionMs:F3} attention_output_ms={profile.AttentionOutputMs:F3}" +
           $" attention_kernel_ms={profile.AttentionKernelMs:F3} kv_write_ms={profile.KvWriteMs:F3}" +
           $" feed_forward_ms={profile.FeedForwardMs:F3} feed_forward_weight_ms={profile.FeedForwardWeightMs:F3}" +
           $" feed_forward_gate_up_ms={profile.FeedForwardGateUpMs:F3} feed_forward_down_ms={profile.FeedForwardDownMs:F3}" +
           $" sparse_chain_ms={profile.SparseChainMs:F3}" +
           $" logits_head_ms={profile.LogitsHeadMs:F3} total_ms={profile.TotalMs:F3}" +
           $" top_layers={string.Join(",", topLayers)}";
}

// Open one candidate engine on a stated kernel and resolved row width (0 keeps the plan's default row count). A kernel
// this file cannot run comes back as null with the engine's refusal reason, so the caller reports the refusal instead of
// opening some other route.
static TransformerModel? OpenCandidate(GgufFile gguf, CpuBackend backend, int maxContextTokens, PrefillKernel kernel, int rowWidth, out string? refusalReason)
{
    try
    {
        refusalReason = null;
        return rowWidth == 0
            ? TransformerModel.Open(gguf, backend, maxContextTokens: maxContextTokens, logLine: null, kernel)
            : TransformerModel.Open(gguf, backend, maxContextTokens: maxContextTokens, logLine: null, kernel, rowWidth);
    }
    catch (ModelException failure)
    {
        refusalReason = CollapseWhitespace(failure.Message);
        return null;
    }
}

// Opens one engine through the alternate-weight-source seam so a stated repacked arm can read tensors from the same mapping its resident copies were prepared from. A kernel this file cannot run still comes back null with the engine's own refusal reason, never as some fallback route.
static TransformerModel? OpenMeasurementCandidate(GgufFile gguf, GgufMmapWeightSource weights, CpuBackend backend, int maxContextTokens, PrefillKernel kernel, int rowWidth, out string? refusalReason)
{
    try
    {
        refusalReason = null;
        return TransformerModel.Open(gguf, weights, backend, maxContextTokens, kernel, rowWidth);
    }
    catch (ModelException failure)
    {
        refusalReason = CollapseWhitespace(failure.Message);
        return null;
    }
}

// A refusal arrives as one long sentence; collapsing its whitespace keeps it on a single report line without rewording it.
static string CollapseWhitespace(string text) => string.Join(' ', text.Split(" \t\r\n", StringSplitOptions.RemoveEmptyEntries));

// Prepares the engine-open repacked Q4_K arm for prefill-profile only: every dense profile weight this build already counts as attention/MLP/output-head traversal is offered to the backend's budget gate, admitted copies stay resident until the profile backend disposes, and refused tensors print their own refusal line rather than narrowing anything.
static List<string> PreparePrefillProfileRepackedResidency(GgufFile gguf, GgufMmapWeightSource weights, CpuBackend backend, int width, long capMegabytes)
{
    const long MiB = 1024L * 1024;

    if (width == 0)
    {
        return [
            $"  prefill-profile repacked_residency engagement=off stated_width=0 resolved_width={backend.ResolvedTuning.Q4KRepackedResidencyBatchWidth} cap_mb={(capMegabytes == 0 ? "auto" : capMegabytes.ToString(CultureInfo.InvariantCulture))} admitted_matrices=0 refused_matrices=0 resident_backend_bytes=0",
        ];
    }

    int admitted = 0;
    int refused = 0;
    List<string> refusalLines = [];

    foreach (LogicalTensor tensor in gguf.Tensors.Tensors)
    {
        if (tensor.Format != QuantFormat.Q4_K || tensor.Shape.Dims.Length < 2 || tensor.Shape.Dims[0] <= 0 || tensor.Shape.Dims[^1] <= 0)
        {
            continue; // only dense matrix rows have a repacked Q4_K layout to read back.
        }

        if (!IsAttentionOrMlp(tensor.Name) && !tensor.Name.Contains("output.weight", StringComparison.Ordinal) && !tensor.Name.Contains("lm_head", StringComparison.Ordinal))
        {
            continue; // this profile counts attention/MLP/output-head traversal bytes as the dense weight passes that stage profiles report.
        }

        int rows = tensor.Shape.Dims[0];
        int cols = tensor.Shape.Dims[^1];
        long requiredRepackedBytes = (long)rows * Q4KResidencyLayout.RepackedRowBytes(cols);
        long tensorCapMegabytes = capMegabytes == 0 ? (requiredRepackedBytes + MiB - 1L) / MiB : capMegabytes;

        try
        {
            backend.PrepareDenseQ4KResidency(new WeightRef(weights.Resolve(tensor), tensor.Shape, QuantFormat.Q4_K), tensorCapMegabytes);
            admitted++;
        }
        catch (Exception error) when (error is Q4KRepackedResidencyException or OutOfMemoryException || error is OverflowException)
        {
            refused++; // the gate's own refusal text carries packed bytes, repacked bytes, per-row costs, and the ceiling it compared.
            refusalLines.Add($"  prefill-profile tensor={tensor.Name} status=refused cap_mb={tensorCapMegabytes.ToString(CultureInfo.InvariantCulture)} reason={CollapseWhitespace(error.Message)}");
        }
    }

    string? engagementReason = null;

    try
    {
        backend.EnableQ4KRepackedResidencyMeasurements(capMegabytes);
    }
    catch (Exception error) when (error is Q4KRepackedResidencyException or InvalidOperationException || error is ArgumentOutOfRangeException)
    {
        engagementReason = CollapseWhitespace(error.Message);
    }

    List<string> lines = [
        $"  prefill-profile repacked_residency engagement={(engagementReason is null ? "on" : "refused")} stated_width={width} resolved_width={backend.ResolvedTuning.Q4KRepackedResidencyBatchWidth} cap_mb={(capMegabytes == 0 ? "auto" : capMegabytes.ToString(CultureInfo.InvariantCulture))} admitted_matrices={admitted} refused_matrices={refused} resident_backend_bytes={backend.PreparedQ4KResidencyBytes}",
    ];

    if (engagementReason is not null)
    {
        lines.Add($"  prefill-profile repacked_residency engagement_refusal reason={engagementReason}");
    }

    return [.. lines, .. refusalLines];
}


static int ParseOption(string value, int fallback) => int.TryParse(value, out int parsed) ? parsed : fallback;

internal sealed record RowView(LogicalTensor Tensor, int Cols, long Rows, bool Flattened);

internal sealed record PrefillRow(int Length, int SubBatches, double BatchedMs, double PerTokenMs);
