using System.Buffers;
using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Lair.Contracts;

namespace Lair.Backends.Cpu;

/// <summary>
/// CPU compute backend: aligned arena management plus dense kernels. GEMV fuses dequantization for F16/Q8_0/Q4_K/
/// Q5_0/Q5_K/Q6_K/Q2_K/Q3_K/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS/Q2_0/BF16 in a single pass over the packed bytes, taking an
/// AVX2 fast path when the runtime supports it and scalar reference paths otherwise. Rows are partitioned into blocks
/// executed by a persistent worker pool; each row is computed independently so results are bit-identical regardless
/// of thread count.
/// </summary>
public sealed unsafe partial class CpuBackend : IBackend
{
    // Q8_0: 32 int8 quants with one half-float block scale per 32 elements (34 bytes per block).
    private const int Qk8 = 32;

    // Q4_K super-blocks hold 256 elements in 144 bytes. The eight 6-bit group scales/mins are packed as:
    //   byte j      (0..3): low 6 bits of scale_j,        high 2 bits of scale_{j+4}
    //   byte 4+j    (0..3): low 6 bits of min_j,          high 2 bits of min_{j+4}
    //   byte 8+k    (0..3): low nibble of scale_{4+k},    high nibble of min_{4+k}
    private const int QkK = 256;

    // Upper bound on activation vectors per batched GEMV call: the stack scratch of every batch kernel is sized for
    // it, and it covers the widest sub-batch a forward engine may resolve — at least what a decode batch advances (16),
    // widened to 64 so prompt windows resolved past the decode width stream their weights in one pass per matrix. This is
    // a capability ceiling every caller must stay inside rather than a core-count knob: it never re-resolves with posture,
    // which is why forward callers can never throw unexpectedly across tuning postures. The core-count-dependent scheduling
    // knobs (row block, dispatch threshold, scratch chain grouping, scratch width) resolve per open — see CpuKernelTuning.
    private const int MaxBatch = 64;

    // The engine's own thread choice (0 = auto-sized) before any model quota capped it: the ceiling a hot quota edit
    // may restore participation up to — raising a quota beyond this would be an engine-wide change, not a placement one.
    private readonly int _uncappedThreads;

    // Workers currently let participate in threaded GEMV: min(uncapped choice, current quota). Read fresh at every
    // kernel call so an apply from another thread lands on the next step boundary; lowering it leaves pool workers
    // parked and idle rather than killing them.
    private volatile int _effectiveThreads;

    // Guards lazy pool creation/growth against racing with ApplyThreadQuota calls. Forward consumers of one backend
    // are serialized by the scheduler's gate, so a swap never races an in-flight kernel job.
    private readonly object _poolGate = new();

    // Processor set every pool worker pins to, as one or more 64-bit mask words: null when the model is placed by nothing. An explicit core set stays exactly its single group word (the documented [0,63] contract); Linux auto placement builds multi-word masks covering distinct physical cores selected from sysfs topology inside this process's allowed processor set.
    private readonly IReadOnlyList<ulong>? _coreSetMask;

    // What the internal auto-placement seam resolved to at open (null when nothing was derived — an explicit core set, a non-Linux host, or unresolvable topology). Internal measurement/reporting visibility only: no knob reaches it.
    private readonly PlacementSelection? _autoPlacement;
    private bool _samplingRequested; // test-only instrumentation flag, read when the pool is created and pushed on enable
    private readonly bool _useAvx2;
    private readonly CpuIsa _requestedIsa;
    private readonly IntegerDotPath _integerDot; // resolved once at open: every i-quant dot this backend runs uses this encoding for its whole lifetime
    private WorkerPool? _pool;

    // This backend's resolved kernel scheduling/scratch posture (row block, dispatch threshold, scratch chain grouping, scratch width):
    // resolved once at open from the effective worker count and vector posture, re-resolved whenever a quota change moves that count. Read
    // fresh per kernel call into one local snapshot — and captured whole by each row job — so a concurrent ApplyThreadQuota can never tear
    // one dispatch between its block count and its jobs' block width. Every resolved value only repartitions independent work, so output
    // bytes are identical at any posture (see CpuKernelTuning).
    private volatile CpuKernelTuning _tuning = null!;

    // The pins this backend was opened with (empty for an auto open), kept so a quota re-resolve applies the same stated values.
    private readonly CpuKernelTuningOverrides _tuningOverrides;

    /// <summary>
    /// Default auto-sizing rule: one worker per physical core, SMT siblings excluded. Dense GEMV decode is memory-
    /// bandwidth-bound and two threads on one core share that core's front-end, L1/L2 caches, and execution ports, so
    /// a sibling thread adds contention rather than bandwidth; logical processor counts therefore overstate usable
    /// parallelism for this workload. Physical cores come from <see cref="ThreadAffinity.DetectPhysicalCoreCount"/>
    /// (Windows topology API or Linux sysfs sibling groups restricted to this process's affinity mask, probed once per
    /// process); when detection is unavailable the count falls back to <see cref="Environment.ProcessorCount"/>, which
    /// can only overestimate and is then capped by it. An explicit nonzero thread request wins over auto-sizing, and a
    /// per-model quota caps either choice — placement follows the chosen count, sizing never overrides an explicit one.
    /// </summary>
    public static int AutoWorkerCount
    {
        get
        {
            int detected = ThreadAffinity.DetectPhysicalCoreCount();

            // Detection present (Windows topology or Linux sysfs sibling groups) sizes by physical cores, capped by the logical ceiling; detection absent (an unsupported probe shape or unreadable sysfs) sizes by the logical processor count rather than collapsing to a single worker, which is what the documented fallback promises.
            return detected > 0 ? Math.Min(detected, Environment.ProcessorCount) : Environment.ProcessorCount;
        }
    }

    /// <summary>
    /// Opens the CPU backend for one model placement. <paramref name="threads"/> is the global worker request (0 = auto-size by
    /// <see cref="AutoWorkerCount"/>); <paramref name="threadQuota"/> optionally caps that count to 1 or more; and a non-empty
    /// <paramref name="coreSet"/> pins every persistent pool worker to those logical cores for their whole lifetime, so all of the
    /// model's compute stays inside its configured processor set. A configured core set is applied on Windows (SetThreadAffinityMask)
    /// and Linux (sched_setaffinity); other platforms keep the documented no-op that warns once at startup. Core ids must lie within
    /// one 64-bit processor group ([0, 63]) because that is what an explicit affinity mask can express. With no configured core set on
    /// a Linux host, the backend places its workers itself: distinct physical cores selected from sysfs topology inside this process's
    /// allowed processor set (node-local first, SMT siblings only when quota exceeds capacity) — see WorkerPlacement; unresolvable
    /// topology or an empty selection falls back to today's unpinned posture silently.
    /// <paramref name="requestedIsa"/> is the engine.cpu.isa axis: it resolves against this host's reported CPU features exactly
    /// once here, and every i-quant integer dot this backend runs - solo GEMV, batched GEMV, threaded or not - uses that resolved
    /// encoding for the backend's whole lifetime. A forced ISA this CPU does not report fails the open naming the missing feature;
    /// <see cref="cpuFeatures"/> lets a caller state a posture other than what this process reports.
    /// </summary>
    public CpuBackend(int threads = 0, IReadOnlySet<int>? coreSet = null, int? threadQuota = null, bool allowAvx2 = true, CpuIsa requestedIsa = CpuIsa.Auto, CpuFeaturePosture? cpuFeatures = null, CpuKernelTuningOverrides? tuning = null)
        : this(threads, coreSet, threadQuota, allowAvx2, requestedIsa, cpuFeatures, forcedGrid: null, forcePrefetchWeights: null, tuning: tuning)
    {
    }

    // The full open seam every sub-4-bit axis flows through. Host config never reaches the last three parameters: a stated grid
    // encoding or prefetch posture arrives only from internal seams (test and bench opens), while an auto open resolves both
    // itself - the grid encoding from one process-wide sub-4-bit GEMV benchmark, cached for later auto opens. A forced gather on a
    // posture that cannot run gathers fails exactly like a forced ISA does, naming what is missing instead of substituting.
    // autoPlaceWorkers=false exists so measurement and tests can open an unpinned Linux backend without its physical-core
    // selection; it is not a host knob and changes no worker count — only whether the placement mask is derived at all.
    internal CpuBackend(
        int threads,
        IReadOnlySet<int>? coreSet,
        int? threadQuota,
        bool allowAvx2,
        CpuIsa requestedIsa,
        CpuFeaturePosture? cpuFeatures,
        GridLoadEncoding? forcedGrid,
        bool? forcePrefetchWeights,
        CpuKernelTuningOverrides? tuning = null,
        bool autoPlaceWorkers = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(threads);
        if (threadQuota is < 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(threadQuota), threadQuota, "A thread quota must be at least 1; omit it to leave the worker count uncapped.");
        }

        int global = threads == 0 ? AutoWorkerCount : threads;
        _uncappedThreads = global;
        _effectiveThreads = Math.Min(global, threadQuota ?? global);

        if (coreSet is { Count: > 0 })
        {
            // Validate ids before any pool exists so an out-of-group core set fails the open call instead of a worker loop.
            _coreSetMask = [ThreadAffinity.BuildCoreMask(coreSet)];
        }
        else if (autoPlaceWorkers && OperatingSystem.IsLinux())
        {
            // An unpinned model on Linux is placed by the backend itself: distinct physical cores, node-local first, confined to the processor set sched_getaffinity reports for this process. Sizing already follows detected physical cores above; placement now names those same cores so workers land where the measured improvement lives instead of wherever the OS puts threads (report 2026-11-27T14-14-58Z-optimize-q4k-widebatch-xeon-pinning). An unresolvable posture or an empty selection leaves today's unpinned posture standing, silently — this seam never adds a failure mode.
            CpuPlacementTopology? posture = WorkerPlacement.DetectLinuxPosture();
            if (posture is { IsResolvable: true })
            {
                PlacementSelection placement = WorkerPlacement.Select(posture.Cores, posture.AllowedProcessorIds, global);
                if (placement.IsResolved)
                {
                    _autoPlacement = placement;
                    _coreSetMask = placement.BuildMaskWords();
                }
            }
        }

        // One capability posture for this whole open, read once: it gates both the vector baseline every kernel uses and the
        // integer-dot encoding engine.cpu.isa resolves to. A forced selection this host cannot run fails here rather than at
        // some later token, because nothing downstream can tell a substituted path from the one that was asked for.
        CpuFeaturePosture features = cpuFeatures ?? CpuIsaProbe.Detect();

        if (!CpuIsaProbe.TryResolve(requestedIsa, features, out IntegerDotPath resolvedDot, out string? missingFeature))
        {
            throw new CpuIsaUnavailableException(requestedIsa, missingFeature!);
        }

        _useAvx2 = allowAvx2 && features.Avx2Available; // the same AVX2 + FMA + SSSE3 gate this backend has always applied, now read from one posture

        if (!allowAvx2)
        {
            if (requestedIsa != CpuIsa.Auto)
            {
                throw new ArgumentException(
                    $"engine.cpu.isa '{CpuIsaNames.Of(requestedIsa)}' cannot be forced on a backend opened with its vector posture disabled: forcing an ISA asks for a vector integer dot this posture never runs.",
                    nameof(allowAvx2));
            }

            resolvedDot = IntegerDotPath.Scalar; // the no-vector posture (the scalar-oracle test knob) keeps running reference dots whatever auto resolved to.
        }

        _requestedIsa = requestedIsa;
        _integerDot = resolvedDot;

        // The sub-4-bit staging axis resolves alongside the dot encoding and stays fixed for this backend's whole lifetime, so a
        // grid variant is never swapped mid-row. Gather needs the same vector posture every vector kernel runs: forcing it on an
        // AVX2-less posture fails the open naming what is missing rather than quietly running something else. Prefetch hints are
        // pure - outputs never depend on them - so they default to running whenever the vector Q8_K kernels do and can be forced
        // either way through internal seams for measurement.
        bool vectorPosture = allowAvx2 && features.Avx2Available;

        if (forcedGrid is GridLoadEncoding.Gather && !vectorPosture)
        {
            throw new ArgumentException(
                "The gather grid encoding cannot be forced on a backend opened without its vector posture: gathers are issued by the same AVX2 gate every vector kernel runs under.",
                nameof(allowAvx2));
        }

        _grid = forcedGrid ?? (vectorPosture ? ResolveAutoGrid(features) : GridLoadEncoding.Scalar);
        _prefetchWeights = forcePrefetchWeights ?? vectorPosture;

        // The scheduling/scratch posture resolves from this open's effective worker count and vector posture, with explicit pins applied
        // field by field. An override outside its accepted span fails the open naming the qualified key — nothing clamps a stated value quietly.
        _tuningOverrides = tuning ?? CpuKernelTuningOverrides.Auto;
        _tuning = CpuKernelTuning.Resolve(_effectiveThreads, vectorPosture, _tuningOverrides);
    }

    /// <summary>The engine.cpu.isa selection this backend was opened with, exactly as declared.</summary>
    internal CpuIsa RequestedCpuIsa => _requestedIsa;

    /// <summary>The integer-dot encoding that selection resolved to at open - scalar reference, AVX2 pair sums, or AVX-VNNI vpdpbusd - fixed for this backend's whole lifetime.</summary>
    /// <summary>The integer-dot encoding that selection resolved to at open - scalar reference, AVX2 pair sums, or AVX-VNNI vpdpbusd - fixed for this backend's whole lifetime. A host opening quantized KV attention passes this resolved fact to the model open: the quantized kernel runs it per scored position and never re-resolves it.</summary>
    public IntegerDotPath ResolvedIntegerDotPath => _integerDot;

    /// <summary>
    /// This opened backend's resolved CPU selection in host reporting shape: the ISA axis as declared (<c>auto</c>, <c>avx2</c>,
    /// <c>avx-vnni</c>), the integer-dot encoding it resolved to against this posture (<c>scalar</c>, <c>avx2</c>, <c>vnni</c>), and
    /// the grid staging that encoding feeds its i-quant dots (<c>scalar</c>, <c>gather</c>). Reporting only — every value is a fact
    /// already resolved once at open, nothing here is a knob, and an auto-resolved pair never claims a mode this backend does not run.
    /// </summary>
    public CpuSelectionReport ResolvedSelection => new(
        CpuIsaNames.Of(_requestedIsa),
        ResolvedIntegerDotNames.Of(_integerDot),
        GridLoadEncodingNames.Of(_grid));

    public string DeviceId => "cpu";

    /// <summary>Every kernel here reads weight bytes from host memory the weight source owns: the system-memory tier.</summary>
    public WeightTier WeightTier => Lair.Contracts.WeightTier.Dram;

    /// <summary>Worker count this backend actually runs threaded GEMV with (dispatcher plus pool workers), after quota and auto-sizing.</summary>
    public int EffectiveWorkerCount => _effectiveThreads;

    /// <summary>The kernel tuning this backend resolved from its posture — row block, dispatch threshold, scratch chain grouping, and scratch width ceiling. Internal so bench/test seams can read what an open actually applied (host pins arrive through the constructor's tuning overrides).</summary>
    internal CpuKernelTuning ResolvedTuning => _tuning;

    /// <summary>The engine's own thread choice this backend sizes from — the ceiling a live quota edit may restore participation up to. Internal so a host can re-derive lane shares against the same value this backend caps them with.</summary>
    internal int UncappedThreadChoice => _uncappedThreads;

    /// <summary>
    /// Applies a new per-model thread quota at runtime: the effective worker count becomes min(engine thread choice,
    /// quota) — lowering it idles pool workers starting with the next kernel call (the scheduler's next step), and
    /// raising participation back up to the engine's own thread choice re-grows the persistent pool once if needed.
    /// Participation above <c>engine.threads</c> is not a placement decision this model owns, so a quota beyond that
    /// ceiling simply reads as the uncapped count. Rows stay independent, so output bytes are unchanged at any worker
    /// count; returns the effective worker count now in force.
    /// </summary>
    public int ApplyThreadQuota(int? threadQuota)
    {
        if (threadQuota is < 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(threadQuota), threadQuota, "A thread quota must be at least 1; omit it to leave the worker count uncapped.");
        }

        lock (_poolGate)
        {
            _effectiveThreads = Math.Min(_uncappedThreads, threadQuota ?? _uncappedThreads);

            // The posture-resolved knobs track the effective worker count: re-resolve under the same gate so a quota change lands on
            // one whole snapshot. Explicit overrides stay pinned exactly as stated (Resolve applies them field by field).
            _tuning = CpuKernelTuning.Resolve(_effectiveThreads, _useAvx2, _tuningOverrides);

            return _effectiveThreads;
        }
    }

    /// <summary>Physical cores detected on the machine by the topology probe (0 when detection is unavailable — Windows API, Linux sysfs sibling groups inside this process's affinity mask, or neither); see <see cref="AutoWorkerCount"/>.</summary>
    public static int DetectedPhysicalCoreCount => ThreadAffinity.DetectPhysicalCoreCount();

    /// <summary>Whether the placement seam derives a processor-group node mask for an unpinned model (Windows today). On Linux nothing is derived from raw node cpulists — those masks carry HT siblings, and HT-wide pinning measured worse than distinct-physical-core selection on the lab lane (report 2026-11-27T14-14-58Z-optimize-q4k-widebatch-xeon-pinning); there the CPU backend places its own workers from sysfs topology instead. A host consults this before deriving a node mask for an unpinned model.</summary>
    public static bool SupportsCorePinning => ThreadAffinity.SupportsPinning;

    /// <summary>The highest logical core id a processor mask can express; ids above it cannot be pinned through this seam.</summary>
    public const int MaxMaskableCoreId = ThreadAffinity.MaxCoreId;

    /// <summary>
    /// Turns on lightweight per-block execution sampling: each worker block records which logical processor it ran on, readable
    /// through <see cref="ExecutionSamples"/>. Off by default so production runs pay no instrumentation cost beyond one field read.
    /// </summary>
    internal void EnableExecutionSampling() => _samplingRequested = true;

    /// <summary>The processor number of each sampled worker-block execution since sampling was enabled (empty before the first threaded call).</summary>
    internal IReadOnlyList<int> ExecutionSamples => _pool?.SampleSnapshot() ?? [];

    // Test-only instrumentation for the static contiguous row partition seam: one interlocked tally of threaded dense dispatches that
    // actually ran on stated contiguous per-participant ranges. It never touches a hot path when the seam is off (no statement reaches
    // it from any resolved posture), and it exists so tests can prove which schedule a call engaged instead of inferring it from timing.
    private long _staticPartitionDispatches;

    /// <summary>How many threaded dense dispatches this backend has run on static contiguous row ranges since open (test-only seam visibility).</summary>
    internal long StaticRowPartitionDispatchCount => Volatile.Read(ref _staticPartitionDispatches);

    public MemoryHandle AllocateAligned(long bytes, int alignment)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        if (alignment <= 0 || (alignment & (alignment - 1)) != 0)
        {
            throw new ArgumentException("Alignment must be a positive power of two.", nameof(alignment));
        }

        void* pointer = NativeMemory.AlignedAlloc((nuint)bytes, (nuint)alignment);
        if (pointer is null)
        {
            throw new OutOfMemoryException($"Failed to allocate {bytes} aligned bytes.");
        }

        return new MemoryHandle(pointer);
    }

    public void FreeAligned(MemoryHandle handle)
    {
        NativeMemory.AlignedFree(handle.Pointer);
    }

    /// <summary>
    /// Refused: every block this backend hands out lives in host memory, so there is no device-resident storage a KV
    /// mirror could copy into. The refusal names this backend, the tier the request declared, and the resource it asked
    /// to back, rather than answering with a host-only stand-in that would report device residency it cannot hold.
    /// </summary>
    public IKvDeviceMirror OpenKvMirror(KvMirrorRequest request) => throw new NotSupportedException(
        $"CpuBackend ('{DeviceId}') holds no device-resident storage for '{request.ResourceName}' at tier " +
        $"{request.Tier}: every block this backend hands out stays in host memory, so a device-backed KV mirror is " +
        "refused naming this backend rather than answered with a host-only stand-in.");

    /// <summary>
    /// The CPU backend carries a GEMV kernel for every stored format this build loads, so it answers yes for each one and
    /// no route naming a CPU segment is ever refused on capability grounds. Formats with no blocked matmul stay reported by
    /// <see cref="SupportsGemm"/> instead.
    /// </summary>
    /// <inheritdoc/>
    public bool SupportsGemv(QuantFormat format) => true;

    public void Gemv(ReadOnlySpan<float> x, WeightRef w, Span<float> output)
    {
        int[] dims = w.Shape.Dims;
        if (dims.Length < 2 || dims[0] <= 0 || dims[^1] <= 0)
        {
            throw new ArgumentException("Weight shape must be a matrix with positive row and column counts.", nameof(w));
        }

        int rows = dims[0];
        int cols = dims[^1];

        long strideBytes = w.Shape.RowStrideBytes(w.Format);
        if (strideBytes > int.MaxValue)
        {
            throw new ArgumentException("Row byte size exceeds the addressable span limit.", nameof(w));
        }

        long expectedBytes = rows * strideBytes;
        if ((long)w.Bytes.Length != expectedBytes)
        {
            throw new ArgumentException(
                $"WeightRef byte length is {w.Bytes.Length} but shape {rows}x{cols} in format {w.Format} " +
                $"requires {expectedBytes} bytes ({rows} rows x {strideBytes}-byte row stride).",
                nameof(w));
        }

        if (x.Length != cols)
        {
            throw new ArgumentException($"Input vector length {x.Length} must equal the weight column count {cols}.", nameof(x));
        }

        if (output.Length < rows)
        {
            throw new ArgumentException($"Output span length {output.Length} is shorter than the weight row count {rows}.", nameof(output));
        }

        int stride = (int)strideBytes;
        QuantFormat format = w.Format;

        // The sub-4-bit i-quants dot against a Q8_K quantization of the activation instead of its FP values: one shared
        // quantized copy per call, so every row and every worker sees identical operands. ArrayPool rentals are pinned
        // for the duration of the call and returned after WorkerPool.Run has finished with them.
        bool usesQ8K = UsesQ8KActivation(format);
        int q8Blocks = Q8KBlockCount(cols);
        byte[]? qaRent = null;
        float[]? daRent = null;
        if (usesQ8K)
        {
            qaRent = ArrayPool<byte>.Shared.Rent(q8Blocks * QkK);
            daRent = ArrayPool<float>.Shared.Rent(q8Blocks);
        }

        // The threaded job carries raw pointers and ints only: fixed locals, spans, and ref structs such as
        // WeightRef cannot be captured by delegates. Pinned spans are stable for the duration of the call.
        fixed (byte* pBytes = w.Bytes)
        fixed (float* pX = x)
        fixed (float* pOut = output)
        fixed (byte* qa = qaRent)
        fixed (float* da = daRent)
        {
            if (usesQ8K)
            {
                QuantizeActivationToQ8K(pX, cols, qa, da);
            }

            // One resolved sub-4-bit posture for the whole call: dot encoding, grid staging, and prefetch hints identical across
            // every row, worker, and batch vector, whatever partition claims them.
            Q8KKernelOptions opts = new(_integerDot, _grid, _prefetchWeights);

            // Participation is sampled per call so a quota applied on another thread takes effect from this kernel on. One tuning snapshot
            // for the whole call: block count and every claimed block's width come from the same resolved posture.
            int workers = _effectiveThreads;
            CpuKernelTuning tuning = _tuning;
            bool parallel = workers > 1 && rows >= tuning.ParallelRowThreshold;

            if (!parallel)
            {
                for (int row = 0; row < rows; row++)
                {
                    // Pure hint over this call's own row region: future rows streamed ahead. It runs for every dense format,
                    // not only the Q8_K ones, because single-token GEMV rows are cold DRAM reads the hint bridges ahead.
                    PrefetchRowWindow(pBytes, stride, rows, row, opts.Prefetch);

                    pOut[row] = usesQ8K
                        ? RowDotQ8K(pBytes + (long)row * stride, qa, da, cols, format, opts)
                        : RowDot(pBytes + (long)row * stride, pX, cols, format, _useAvx2);
                }
            }
            else
            {
                // Single-vector GEMV always keeps dynamic claiming: the static contiguous partition is gated on a batch count this call does not have,
                // and decode's one-row-per-call shape has no per-participant range to hand out (see GemvBatch and CpuKernelTuning).
                WorkerPool pool = GetOrCreatePool();
                pool.Run((rows + tuning.RowBlock - 1) / tuning.RowBlock, new RowBlockJob(pBytes, pX, qa, da, usesQ8K ? 1 : 0, pOut, stride, rows, cols, format, _useAvx2, opts, tuning));
            }
        }

        if (qaRent is not null)
        {
            ArrayPool<byte>.Shared.Return(qaRent);
        }

        if (daRent is not null)
        {
            ArrayPool<float>.Shared.Return(daRent);
        }
    }

    public void GemvBatch(ReadOnlySpan<float> inputs, int count, WeightRef w, Span<float> outputs)
    {
        int[] dims = w.Shape.Dims;
        if (dims.Length < 2 || dims[0] <= 0 || dims[^1] <= 0)
        {
            throw new ArgumentException("Weight shape must be a matrix with positive row and column counts.", nameof(w));
        }

        int rows = dims[0];
        int cols = dims[^1];

        long strideBytes = w.Shape.RowStrideBytes(w.Format);
        if (strideBytes > int.MaxValue)
        {
            throw new ArgumentException("Row byte size exceeds the addressable span limit.", nameof(w));
        }

        long expectedBytes = rows * strideBytes;
        if ((long)w.Bytes.Length != expectedBytes)
        {
            throw new ArgumentException(
                $"WeightRef byte length is {w.Bytes.Length} but shape {rows}x{cols} in format {w.Format} " +
                $"requires {expectedBytes} bytes ({rows} rows x {strideBytes}-byte row stride).",
                nameof(w));
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(count, MaxBatch);

        if ((long)inputs.Length != (long)count * cols)
        {
            throw new ArgumentException(
                $"Batched input length {inputs.Length} must equal count {count} times the weight column count {cols}.",
                nameof(inputs));
        }

        if ((long)outputs.Length < (long)count * rows)
        {
            throw new ArgumentException(
                $"Batched output length {outputs.Length} is shorter than count {count} times the weight row count {rows}.",
                nameof(outputs));
        }

        // The engine-open measurement seam only: a disabled or unmatched backend falls through to its resolved traversal unchanged. When it does
        // engage, the explicit repacked overload re-checks matrix identity and its own refusal semantics before any float route can run.
        if (TryRunQ4KMeasurementResidency(inputs, count, w, outputs))
        {
            return;
        }

        int stride = (int)strideBytes;
        QuantFormat format = w.Format;

        // The hybrid dense-matrix route: at or above the resolved batch width, a Q6_K batched pass runs its rows through
        // the blocked matmul tile executor instead of the per-row scratch batch dot — one activation-vector load per chunk
        // feeds every tile row's accumulator chain where the scratch route re-reads the activation batch once per chain
        // group. The same crossover applies to Q4_K only when a width is stated for it: no resolved posture promotes that
        // format (see CpuKernelTuning), so an auto open keeps today's batched-row kernels and an internal seam states a
        // width when a measurement wants the tile executor there instead. The tile executor's own bit-identity contract
        // covers either switch: every output element keeps the same ascending chunk walk, FMA association, and scalar-tail
        // cleanup as the batched-row kernel for it. Formats outside the blocked matmul keep their batched-row kernels
        // unchanged, and neither format is a Q8_K-activation one, so this route never interacts with the quantized-
        // activation staging below.
        bool q6KMatmulRoute = format == QuantFormat.Q6_K && _tuning.MatmulRouteBatchWidth > 0 && count >= _tuning.MatmulRouteBatchWidth;
        bool q4KMatmulRoute = format == QuantFormat.Q4_K && _tuning.MatmulRouteBatchWidthQ4K > 0 && count >= _tuning.MatmulRouteBatchWidthQ4K;

        // The unpromoted integer-domain Q4_K executor: a stated width (never resolved from posture, see CpuKernelTuning) plus an
        // ISA resolution that landed on the AVX2 rung claims this format's batched pass before any float traversal does. Staging
        // is the same shared Q8_K activation region the sub-4-bit dots build — one quantized copy per batch vector, built once for
        // the whole call so every row and worker sees identical operands — and stating it never reaches a fused pair or another format:
        // those keep their traversals. When both this seam and a stated Q4_K tile crossover are pinned for the same pass, the integer
        // executor claims it; the two statements are separate measurement seams over the same rows, not stacked routes.
        bool q4KIntegerDot = Q4KIntegerDotSelected(format, count);

        // The unpromoted row-tile traversal: a stated crossover (never resolved from posture, see CpuKernelTuning) claims an eligible Q4_K batched pass
        // before either float batched-row route does — staging this call's whole activation block once for the matrix and walking each materialized row's
        // chunks against every chain of the batch instead of re-walking that row per chain group. It never reaches another format, a fused pair or triple,
        // or a pass an integer executor already claimed; those keep their traversals exactly as they do today. A stated crossover this call cannot hold — no
        // vector posture to stage with, ragged quant columns whose scalar-tail split the staged walk would fold into lanes, or a staged row block past the seam's budget — refuses naming what it cannot hold rather than measuring some other traversal: nothing falls back mid-kernel.
        bool q4KRowTileStated = _tuning.Q4KRowTileBatchWidth > 0 && format == QuantFormat.Q4_K && count >= _tuning.Q4KRowTileBatchWidth;

        bool matmulRoute = (q6KMatmulRoute || q4KMatmulRoute) && !q4KIntegerDot; // a claimed integer executor is never also handed to the tile route.

        bool q4KRowTile = q4KRowTileStated && !q4KIntegerDot && !matmulRoute; // separate measurement seams over the same rows, not stacked routes: an already-claimed pass stays on what that claim chose.
        if (q4KRowTile)
        {
            string? rowTileRefusal = Q4KRowTileRefusal(format, cols, count);

            if (rowTileRefusal is not null)
            {
                throw new ArgumentException(rowTileRefusal, nameof(w)); // the stated width names its own key and the term it exceeded; no other traversal runs for it.
            }
        }

        // Same shared quantized activation as Gemv: one Q8_K region per batch vector, built once for the whole call — now also staged
        // when the unpromoted integer dot claims the pass, whose chains read exactly these identical operands.
        bool usesQ8K = UsesQ8KActivation(format);
        bool stageQuantizedActivation = usesQ8K || q4KIntegerDot;
        int q8Blocks = Q8KBlockCount(cols);
        byte[]? qaRent = null;
        float[]? daRent = null;
        if (stageQuantizedActivation)
        {
            qaRent = ArrayPool<byte>.Shared.Rent(count * q8Blocks * QkK);
            daRent = ArrayPool<float>.Shared.Rent(count * q8Blocks);
        }

        // The integer executor's other shared table: one exact activation group sum per (batch vector, super-block, group) as
        // an int16 lane value, built once for the whole call beside its Q8_K staging. Every row and worker reads identical
        // values from it, so a chain-group pass costs integer MACs rather than re-summing each chain's groups inside every
        // weight walk.
        short[]? groupSumsRent = null;
        if (q4KIntegerDot)
        {
            groupSumsRent = ArrayPool<short>.Shared.Rent(count * q8Blocks * Q4KGroups);
        }

        // The row-tile arm's staged activation block: one rented slab for the whole call, filled once here and read-only for every participant that walks a
        // row from it — staging is per matrix pass, never inside a weight-row loop. Its size was proven against the seam's budget before anything allocated (see CpuBackend+Q4KRowTile.cs).
        float[]? rowTileSlabRent = null;
        if (q4KRowTile)
        {
            rowTileSlabRent = ArrayPool<float>.Shared.Rent(count * cols);
        }

        // Same raw-pointer job contract as Gemv: pinned spans stay stable for the duration of the call and every
        // claimed block finishes before WorkerPool.Run returns. Rows are independent, so row partitioning stays
        // bit-identical; each batch vector is computed by its own accumulator chain exactly like a single GEMV.
        fixed (byte* pBytes = w.Bytes)
        fixed (float* pIn = inputs)
        fixed (float* pOut = outputs)
        fixed (byte* qa = qaRent)
        fixed (float* da = daRent)
        fixed (short* groupSums = groupSumsRent)
        fixed (float* slab = rowTileSlabRent)
        {
            if (stageQuantizedActivation)
            {
                QuantizeActivationsToQ8K(pIn, count, cols, qa, da); // identical operands for the i-quant dots and for the integer Q4_K chains alike.
            }

            if (q4KIntegerDot)
            {
                StageQ4KIntegerGroupSums(qa, q8Blocks, count, groupSums); // each chain's exact activation group sums, staged once here instead of re-summed per row and worker.
            }

            if (q4KRowTile)
            {
                StageQ4KRowTileActivations(pIn, slab, count, cols); // this call's whole activation block, staged once for the matrix ahead of every weight walk: each chain reads its own vector's values at the same positions it would have read from pIn.
            }

            Q8KKernelOptions opts = new(_integerDot, _grid, _prefetchWeights); // same resolved posture for every row and batch vector of the call

            // Participation is sampled per call so a quota applied on another thread takes effect from this kernel on. One tuning snapshot
            // for the whole call: block count, claimed-block width, scratch grouping, and the partition schedule all come from the same resolved posture.
            int workers = _effectiveThreads;
            CpuKernelTuning tuning = _tuning;
            bool parallel = workers > 1 && rows >= tuning.ParallelRowThreshold;

            // The unpromoted static contiguous row partition: a stated crossover (never resolved from posture, see CpuKernelTuning) plus this
            // call's own batch count claims the dispatch schedule for single-matrix dense passes at or above it — both the batched-row route and
            // the blocked-matmul tile route. Below the width, without threading, or with no width stated every posture keeps today's dynamic claim
            // loop; a fused pair/triple traversal and shared-operand dot batching are never reached by this gate at any value (those dispatches ask
            // for the partition explicitly and get none). Rows stay independent either way, so both schedules write identical bytes.
            bool staticRowPartition = tuning.StaticRowPartitionBatchWidth > 0 && count >= tuning.StaticRowPartitionBatchWidth;

            if (matmulRoute)
            {
                RunMatmulDispatch(pBytes, stride, pIn, pOut, rows, cols, count, format, staticRowPartition); // the same gate and snapshot this call already resolved.
            }
            else if (!parallel)
            {
                for (int row = 0; row < rows; row++)
                {
                    PrefetchRowWindow(pBytes, stride, rows, row, opts.Prefetch); // pure hint over this call's own row region: future rows streamed ahead, for every dense format.

                    if (usesQ8K)
                    {
                        RowBatchDotQ8K(pBytes + (long)row * stride, qa, da, q8Blocks, count, rows, format, opts, pOut + row);
                    }
                    else if (q4KIntegerDot)
                    {
                        RowBatchDotQ4KInteger(pBytes + (long)row * stride, qa, da, groupSums, q8Blocks, count, rows, tuning.ChainGroup, pOut + row); // the unpromoted integer executor over this call's staged activations and shared group sums.
                    }
                    else if (q4KRowTile)
                    {
                        RowBatchDotQ4KRowTile(pBytes + (long)row * stride, slab, cols, count, rows, pOut + row); // the unpromoted row-tile walk over this call's staged activation block: one materialized row, every chain fed from it.
                    }
                    else
                    {
                        RowBatchDot(pBytes + (long)row * stride, pIn, count, rows, cols, format, _useAvx2, tuning.ChainGroup, tuning.MaxScratchCols, pOut + row);
                    }
                }
            }
            else
            {
                WorkerPool pool = GetOrCreatePool();
                RunThreadedDispatch(pool, (rows + tuning.RowBlock - 1) / tuning.RowBlock, workers, staticRowPartition, new BatchRowJob(pBytes, pIn, slab, qa, da, groupSums, usesQ8K ? 1 : 0, q8Blocks, pOut, stride, rows, cols, count, format, _useAvx2, opts, tuning, q4KIntegerDot ? 1 : 0));
            }
        }

        if (qaRent is not null)
        {
            ArrayPool<byte>.Shared.Return(qaRent);
        }

        if (daRent is not null)
        {
            ArrayPool<float>.Shared.Return(daRent);
        }

        if (groupSumsRent is not null)
        {
            ArrayPool<short>.Shared.Return(groupSumsRent); // the table is this call's only extra buffer: rows and workers share it, never copy it.
        }

        if (rowTileSlabRent is not null)
        {
            ArrayPool<float>.Shared.Return(rowTileSlabRent); // staged once for this matrix pass and read-only across participants; every row block reuses the same slab.
        }
    }

    public void DequantRow(WeightRef w, int row, Span<float> output)
    {
        int[] dims = w.Shape.Dims;
        if (dims.Length < 2 || dims[0] <= 0 || dims[^1] <= 0)
        {
            throw new ArgumentException("Weight shape must be a matrix with positive row and column counts.", nameof(w));
        }

        int rows = dims[0];
        int cols = dims[^1];

        long strideBytes = w.Shape.RowStrideBytes(w.Format);
        if (strideBytes > int.MaxValue)
        {
            throw new ArgumentException("Row byte size exceeds the addressable span limit.", nameof(w));
        }

        long expectedBytes = rows * strideBytes;
        if ((long)w.Bytes.Length != expectedBytes)
        {
            throw new ArgumentException(
                $"WeightRef byte length is {w.Bytes.Length} but shape {rows}x{cols} in format {w.Format} " +
                $"requires {expectedBytes} bytes ({rows} rows x {strideBytes}-byte row stride).",
                nameof(w));
        }

        if ((uint)row >= (uint)rows)
        {
            throw new ArgumentOutOfRangeException(nameof(row), $"Row {row} is outside the weight of {rows} rows.");
        }

        if (output.Length < cols)
        {
            throw new ArgumentException($"Output span length {output.Length} is shorter than the weight column count {cols}.", nameof(output));
        }

        fixed (byte* pBytes = w.Bytes)
        fixed (float* pOut = output)
        {
            byte* rowPtr = pBytes + (long)row * strideBytes;
            switch (w.Format)
            {
                case QuantFormat.F32:
                    new ReadOnlySpan<float>(rowPtr, cols).CopyTo(new Span<float>(pOut, cols));
                    break;
                case QuantFormat.F16:
                    if (_useAvx2)
                    {
                        DequantF16Avx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int i = 0; i < cols; i++)
                        {
                            pOut[i] = ReadHalfLE(rowPtr + 2 * i);
                        }
                    }

                    break;
                case QuantFormat.Q8_0:
                    if (_useAvx2)
                    {
                        DequantQ8Avx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += Qk8)
                        {
                            byte* block = rowPtr + (long)(baseIdx / Qk8) * (Qk8 + 2);
                            float d = ReadHalfLE(block);

                            int limit = Math.Min(Qk8, cols - baseIdx); // padded quants are zero: stop at the real column count.
                            for (int l = 0; l < limit; l++)
                            {
                                pOut[baseIdx + l] = (float)(sbyte)block[2 + l] * d;
                            }
                        }
                    }

                    break;
                case QuantFormat.Q4_K:
                    if (_useAvx2)
                    {
                        DequantQ4KAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * Q4KBlockBytes;
                            float d = ReadHalfLE(block);
                            float min = ReadHalfLE(block + 2);

                            for (int j = 0; j < 8; j++)
                            {
                                int subStart = baseIdx + j * 32;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                GetScaleMinK4(j, block + 4, out byte sc, out byte m);
                                float scale = d * sc;
                                float shift = min * m;

                                byte* q = block + 16 + 32 * (j / 2); // group-pair window: bytes [q, q+32) always inside the block
                                int limit = Math.Min(32, cols - subStart); // padded nibbles are zero: stop at the real column count.
                                for (int l = 0; l < limit; l++)
                                {
                                    pOut[subStart + l] = ((q[l] >> (4 * (j & 1))) & 0xF) * scale - shift;
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.Q5_0:
                    if (_useAvx2)
                    {
                        DequantQ5_0Avx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += Qk8)
                        {
                            byte* block = rowPtr + (long)(baseIdx / Qk8) * Q5_0BlockBytes;
                            float d = ReadHalfLE(block);
                            uint qh = ReadQhLE(block);

                            int limit = Math.Min(Qk8, cols - baseIdx); // padded quants are zero: stop at the real column count.
                            for (int l = 0; l < limit; l++)
                            {
                                int five = ((block[6 + (l & 15)] >> (4 * (l >> 4))) & 0xF) | ((int)(qh >> l) & 1) << 4;
                                pOut[baseIdx + l] = (five - 16) * d;
                            }
                        }
                    }

                    break;
                case QuantFormat.Q5_K:
                    if (_useAvx2)
                    {
                        DequantQ5KAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * Q5KBlockBytes;
                            float d = ReadHalfLE(block);
                            float min = ReadHalfLE(block + 2);

                            for (int j = 0; j < 8; j++)
                            {
                                int subStart = baseIdx + j * 32;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                GetScaleMinK4(j, block + 4, out byte sc, out byte m);
                                float scale = d * sc;
                                float shift = min * m;

                                byte* q = block + 48 + 32 * (j / 2); // group-pair window: bytes [q, q+32) always inside the block
                                byte* qh = block + 16; // every group reads bit j of byte l in the one fixed 5th-bit plane at bytes 16..47
                                int limit = Math.Min(32, cols - subStart); // padded quants are zero: stop at the real column count.
                                for (int l = 0; l < limit; l++)
                                {
                                    int five = ((q[l] >> (4 * (j & 1))) & 0xF) | (((qh[l] >> j) & 1) << 4);
                                    pOut[subStart + l] = five * scale - shift;
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.Q6_K:
                    if (_useAvx2)
                    {
                        DequantQ6KAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * Q6KBlockBytes;
                            float d = ReadHalfLE(block + 208);

                            for (int g = 0; g < 16; g++)
                            {
                                int subStart = baseIdx + g * 16;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                int h = g >> 3; // 128-element half of the super-block
                                int k = g & 7; // 16-element group inside the half
                                int quarter = k >> 1; // 0..3: which 32-element quarter of the half the group starts in
                                byte* q = block + 64 * h + 16 * (k & 3); // ql window: bytes [q, q+16) always inside the block
                                byte* qh = block + 128 + 32 * h + 16 * (k & 1); // 2-bit fields for the same elements, shift 2*quarter
                                float scale = d * (sbyte)block[192 + g];
                                int limit = Math.Min(16, cols - subStart); // padded quants are zero: stop at the real column count.
                                for (int e = 0; e < limit; e++)
                                {
                                    int six = ((q[e] >> (4 * (quarter >> 1))) & 0xF) | (((qh[e] >> (2 * quarter)) & 3) << 4);
                                    pOut[subStart + e] = (six - 32) * scale;
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.Q2_K:
                    if (_useAvx2)
                    {
                        DequantQ2KAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * Q2KBlockBytes;
                            float d = ReadHalfLE(block + 80);
                            float min = ReadHalfLE(block + 82);

                            for (int g = 0; g < 16; g++)
                            {
                                int subStart = baseIdx + g * 16;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                int h = g >> 3; // 128-element half of the super-block
                                int k = g & 7; // 16-element group inside the half
                                byte sc = block[g];
                                float scale = d * (sc & 0xF);
                                float shift = min * (sc >> 4);

                                byte* q = block + 16 + 32 * h + 16 * (k & 1); // group-pair window: bytes [q, q+16) always inside the block
                                int limit = Math.Min(16, cols - subStart); // padded quants are zero: stop at the real column count.
                                for (int e = 0; e < limit; e++)
                                {
                                    pOut[subStart + e] = ((q[e] >> (2 * (k >> 1))) & 3) * scale - shift;
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.Q3_K:
                    if (_useAvx2)
                    {
                        DequantQ3KAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * Q3KBlockBytes;
                            float d = ReadHalfLE(block + 108);

                            for (int g = 0; g < 16; g++)
                            {
                                int subStart = baseIdx + g * 16;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                int h = g >> 3; // 128-element half of the super-block
                                int k = g & 7; // 16-element group inside the half
                                float scale = d * (GetQ3KScale(g, block + 96) - 32);

                                byte* q = block + 32 + 32 * h + 16 * (k & 1); // low-2-bit window: bytes [q, q+16) always inside the block
                                byte* hm = block + 16 * (k & 1); // element e keeps its high bit at hmask byte 16*(k&1) + e
                                int m = 1 << (4 * h + (k >> 1)); // bit selector: the four groups of half h use bits 4h..4h+3
                                int limit = Math.Min(16, cols - subStart); // padded quants are zero: stop at the real column count.
                                for (int e = 0; e < limit; e++)
                                {
                                    int three = ((q[e] >> (2 * (k >> 1))) & 3) - ((hm[e] & m) != 0 ? 0 : 4);
                                    pOut[subStart + e] = three * scale;
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.IQ2_XXS:
                    if (_useAvx2)
                    {
                        DequantIQ2XXSAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * IQ2XxsBlockBytes;
                            float d = ReadHalfLE(block);
                            byte* qs = block + 2; // grid-word region: bytes [qs, qs+64) always inside the block

                            for (int ib = 0; ib < 8; ib++)
                            {
                                int subStart = baseIdx + ib * 32;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                uint gridAux = ReadIQ2XXSGridLE(qs + 8 * ib); // four grid indices of the sub-block's groups
                                uint signAux = ReadIQ2XXSSignsLE(qs + 8 * ib + 4); // four sign-group codes plus the scale code
                                float db = d * (0.5f + (signAux >> 28)) * 0.25f;

                                int limit = Math.Min(32, cols - subStart); // padded quants are zero: stop at the real column count.
                                for (int e = 0; e < limit; e++)
                                {
                                    byte signs = GetKSignsIQ2XS()[(int)((signAux >> (7 * (e >> 3))) & 127)]; // seven-bit sign-group code of the group holding element e
                                    int gi = (int)((gridAux >> (8 * (e >> 3))) & 0xFF); // grid index: one entry covers one whole eight-value group
                                    int grid = GetIq2XXSGrid()[gi * 8 + (e & 7)];
                                    pOut[subStart + e] = db * grid * ((signs & KMaskIQ2XS(e & 7)) != 0 ? -1f : 1f);
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.IQ2_XS:
                    if (_useAvx2)
                    {
                        DequantIQ2XSAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * IQ2XsBlockBytes;
                            float d = ReadHalfLE(block);

                            for (int ib = 0; ib < 8; ib++)
                            {
                                int subStart = baseIdx + ib * 32;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                byte scaleByte = block[66 + ib]; // one byte carries the sub-block's two scale codes
                                float dbLo = d * (0.5f + (scaleByte & 0xF)) * 0.25f;
                                float dbHi = d * (0.5f + (scaleByte >> 4)) * 0.25f;
                                byte* qs = block + 2 + 8 * ib; // grid-word window for the sub-block: bytes [qs, qs+8) always inside the block

                                int limit = Math.Min(32, cols - subStart); // padded quants are zero: stop at the real column count.
                                for (int e = 0; e < limit; e++)
                                {
                                    ushort word = ReadIQ2XsWordLE(qs + 2 * (e >> 3)); // one grid word carries one whole eight-value group
                                    byte signs = GetKSignsIQ2XS()[word >> 9]; // seven-bit sign-group code of the group holding element e
                                    int grid = GetIq2XSGrid()[(word & 511) * 8 + (e & 7)];
                                    pOut[subStart + e] = (e < 16 ? dbLo : dbHi) * grid * ((signs & KMaskIQ2XS(e & 7)) != 0 ? -1f : 1f);
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.IQ2_S:
                    if (_useAvx2)
                    {
                        DequantIQ2SAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * IQ2SBlockBytes;
                            float d = ReadHalfLE(block);

                            for (int ib = 0; ib < 8; ib++)
                            {
                                int subStart = baseIdx + ib * 32;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                byte scaleByte = block[74 + ib]; // one byte carries the sub-block's two scale codes
                                float dbLo = d * (0.5f + (scaleByte & 0xF)) * 0.25f;
                                float dbHi = d * (0.5f + (scaleByte >> 4)) * 0.25f;
                                byte qh = block[66 + ib]; // bits 2l and 2l+1 carry the ninth index bit of grid index l
                                byte* qs = block + 2 + 4 * ib; // grid-index window for the sub-block: bytes [qs, qs+4) always inside the block
                                byte* signs = qs + 32; // the reference's sign plane: block bytes 34..65, inside the qs region

                                int limit = Math.Min(32, cols - subStart); // padded quants are zero: stop at the real column count.
                                for (int e = 0; e < limit; e++)
                                {
                                    int l = e >> 3; // eight-value group: one grid index and one sign byte cover the whole group
                                    int gi = qs[l] | (((qh >> (2 * l)) & 1) << 8) | (((qh >> (2 * l + 1)) & 1) << 9); // nine-bit grid index
                                    int grid = GetIq2SGrid()[gi * 8 + (e & 7)];
                                    pOut[subStart + e] = (e < 16 ? dbLo : dbHi) * grid * ((signs[l] & KMaskIQ2XS(e & 7)) != 0 ? -1f : 1f);
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.IQ3_XXS:
                    if (_useAvx2)
                    {
                        DequantIQ3XAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * IQ3XxsBlockBytes;
                            float d = ReadHalfLE(block);

                            for (int ib = 0; ib < 8; ib++)
                            {
                                int subStart = baseIdx + ib * 32;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                uint aux = ReadIQ3AuxLE(block + 66 + 4 * ib);
                                float db = d * (0.5f + (aux >> 28)) * 0.5f;
                                byte* qs = block + 2 + 8 * ib; // grid-index window for the sub-block: bytes [qs, qs+8) always inside the block

                                int limit = Math.Min(32, cols - subStart); // padded quants are zero: stop at the real column count.
                                for (int e = 0; e < limit; e++)
                                {
                                    byte signs = GetKSignsIQ2XS()[(int)((aux >> (7 * (e >> 3))) & 127)]; // seven-bit sign-group code of the group holding element e
                                    int gi = qs[2 * (e >> 3) + ((e >> 2) & 1)]; // grid index: low four values from the first entry, high four from the second
                                    int grid = GetIq3XXSGrid()[gi * 4 + (e & 3)];
                                    pOut[subStart + e] = db * grid * ((signs & KMaskIQ2XS(e & 7)) != 0 ? -1f : 1f);
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.IQ3_S:
                    if (_useAvx2)
                    {
                        DequantIQ3SAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * IQ3SBlockBytes;
                            float d = ReadHalfLE(block);

                            for (int ib = 0; ib < 8; ib++)
                            {
                                int subStart = baseIdx + ib * 32;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                float db = d * (1 + 2 * ((block[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF)); // the sub-block's scale code half
                                byte* qs = block + 2 + 8 * ib; // grid-index window for the sub-block: bytes [qs, qs+8) always inside the block
                                byte qh = block[66 + ib]; // bit 2l carries the ninth index bit of the low half of grid index l, bit 2l+1 of the high half
                                byte* signs = block + 74 + 4 * ib; // four sign bytes, one per eight-value group

                                int limit = Math.Min(32, cols - subStart); // padded quants are zero: stop at the real column count.
                                for (int e = 0; e < limit; e++)
                                {
                                    int l = e >> 3;
                                    int half = (e >> 2) & 1; // low four values take the first grid index, high four the second
                                    int gi = qs[2 * l + half] | (((qh >> (2 * l + half)) & 1) << 8); // nine-bit grid index
                                    int grid = GetIq3SGrid()[gi * 4 + (e & 3)];
                                    pOut[subStart + e] = db * grid * ((signs[l] & KMaskIQ2XS(e & 7)) != 0 ? -1f : 1f);
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.IQ4_NL:
                    if (_useAvx2)
                    {
                        DequantIQ4NAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += Qk4Nl)
                        {
                            byte* block = rowPtr + (long)(baseIdx / Qk4Nl) * IQ4NlBlockBytes;
                            float d = ReadHalfLE(block);

                            int limit = Math.Min(Qk4Nl, cols - baseIdx); // padded nibbles are zero: stop at the real column count.
                            for (int l = 0; l < limit; l++)
                            {
                                pOut[baseIdx + l] = d * KValueIQ4(((block[2 + (l & 15)] >> (4 * (l >> 4))) & 0xF));
                            }
                        }
                    }

                    break;
                case QuantFormat.IQ4_XS:
                    if (_useAvx2)
                    {
                        DequantIQ4XAvx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += QkK)
                        {
                            byte* block = rowPtr + (long)(baseIdx / QkK) * IQ4XsBlockBytes;
                            float d = ReadHalfLE(block);
                            ushort scalesH = ReadScalesHLE(block);

                            for (int ib = 0; ib < 8; ib++)
                            {
                                int subStart = baseIdx + ib * 32;
                                if (subStart >= cols)
                                {
                                    break; // zero-padded tail block: no elements left to consume.
                                }

                                float scale = d * (GetIQ4XScale(ib, block + 4, scalesH) - 32);
                                byte* q = block + 8 + 16 * ib; // sub-block window: bytes [q, q+16) always inside the block
                                int limit = Math.Min(32, cols - subStart); // padded nibbles are zero: stop at the real column count.
                                for (int l = 0; l < limit; l++)
                                {
                                    pOut[subStart + l] = scale * KValueIQ4(((q[l & 15] >> (4 * (l >> 4))) & 0xF));
                                }
                            }
                        }
                    }

                    break;
                case QuantFormat.Q2_0:
                    if (_useAvx2)
                    {
                        DequantQ20Avx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int baseIdx = 0; baseIdx < cols; baseIdx += Qk20)
                        {
                            byte* block = rowPtr + (long)(baseIdx / Qk20) * Q20BlockBytes;
                            float d = ReadHalfLE(block);

                            int limit = Math.Min(Qk20, cols - baseIdx); // padded quants are zero: stop at the real column count.
                            for (int l = 0; l < limit; l++)
                            {
                                int two = (block[2 + (l >> 2)] >> (2 * (l & 3))) & 0x3;
                                pOut[baseIdx + l] = (two - 1) * d;
                            }
                        }
                    }

                    break;
                case QuantFormat.BF16:
                    if (_useAvx2)
                    {
                        DequantBF16Avx2(rowPtr, pOut, cols);
                    }
                    else
                    {
                        for (int i = 0; i < cols; i++)
                        {
                            pOut[i] = ReadBf16LE(rowPtr + 2 * i);
                        }
                    }

                    break;
                default:
                    throw new ArgumentOutOfRangeException(nameof(w), w.Format, "Unknown quant format.");
            }
        }
    }

    public float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException("Dot operands must have the same length.", nameof(b));
        }

        fixed (float* pa = a)
        fixed (float* pb = b)
        {
            return _useAvx2 ? DotCore(pa, pb, a.Length) : DotScalar(pa, pb, a.Length);
        }
    }

    public void Axpy(float alpha, ReadOnlySpan<float> x, Span<float> y)
    {
        if (x.Length != y.Length)
        {
            throw new ArgumentException("Axpy operands must have the same length.", nameof(y));
        }

        fixed (float* px = x)
        fixed (float* py = y)
        {
            if (_useAvx2)
            {
                AxpyCore(px, py, alpha, x.Length);
            }
            else
            {
                for (int i = 0; i < x.Length; i++)
                {
                    py[i] += alpha * px[i];
                }
            }
        }
    }

    public void Fill(Span<float> y, float v)
    {
        y.Fill(v);
    }

    public void Scale(Span<float> y, float s)
    {
        fixed (float* py = y)
        {
            if (_useAvx2)
            {
                ScaleCore(py, s, y.Length);
            }
            else
            {
                for (int i = 0; i < y.Length; i++)
                {
                    py[i] *= s;
                }
            }
        }
    }

    public void Dispose()
    {
        DisposeQ4KMeasurementResidency(); // every repacked copy prepared through this backend ends with it, including engine-open measurement arms.
        _pool?.Dispose();
        _pool = null;
    }

    private WorkerPool GetOrCreatePool()
    {
        lock (_poolGate)
        {
            int workersNeeded = Math.Max(_effectiveThreads - 1, 0);

            WorkerPool? pool = _pool;
            if (pool is not null && pool.WorkerCapacity >= workersNeeded)
            {
                return pool;
            }

            // A quota raised after the first threaded call may want more participants than the existing pool hosts:
            // grow it once. Safe because forward consumers of one backend are serialized by the scheduler's gate, so
            // no job can be mid-Run on the old pool — every Run returns only after all its blocks finished.
            pool?.Dispose();

            WorkerPool grown = new WorkerPool(workersNeeded, _coreSetMask);

            if (_samplingRequested)
            {
                // sampling can be armed before the first threaded call ever builds the pool
                grown.EnableSampling();
            }

            return _pool = grown;
        }
    }

    /// <summary>
    /// The static contiguous row partition's schedule math, shared by the worker pool and exposed for measurement/tests: participant
    /// <paramref name="participant"/> of <paramref name="participants"/> owns scheduling blocks [from, to) computed llama-style as floor
    /// divisions over canonical block order — every range is one uninterrupted run of consecutive blocks, each block belongs to exactly
    /// one participant, and the ranges together cover the call's whole row span with no gap or overlap. Ragged splits land on whichever
    /// participants their rows fall to instead of being shared: a wider quota gives more (possibly empty) contiguous pieces rather than a
    /// different order. The calling thread is always participant 0; pool worker i hosts participant i+1. Internal seam visibility only —
    /// no host knob reaches it, and every resolved posture keeps the dynamic claim loop instead.
    /// </summary>
    internal static (int FromBlock, int ToBlock) StaticPartitionRange(int participant, int participants, int totalBlocks)
    {
        if (participants < 2 || (uint)participant >= (uint)participants)
        {
            throw new ArgumentOutOfRangeException(
                nameof(participant), participant, $"A static row partition needs at least two participants and a participant index inside them; got participant {participant} of {participants}.");
        }

        ArgumentOutOfRangeException.ThrowIfNegative(totalBlocks); // zero blocks is nothing to schedule: every threaded dispatch has at least one.

        return ((int)((long)participant * totalBlocks / participants), (int)((long)(participant + 1) * totalBlocks / participants));
    }

    /// <summary>
    /// Runs one threaded dense dispatch on the partition its call's tuning snapshot selected: today's dynamic block claiming, or — only when
    /// a stated static-partition width covers this call's batch count — contiguous per-participant ranges over canonical row order. Same job,
    /// same rows, same bytes either way; which participant walks each independent row is the whole difference (see CpuKernelTuning).
    /// </summary>
    private void RunThreadedDispatch(WorkerPool pool, int blockCount, int participants, bool staticRowPartition, IGemvJob job)
    {
        if (!staticRowPartition)
        {
            pool.Run(blockCount, job); // the posture-resolved default at every width: dynamic claiming.
            return;
        }

        Interlocked.Increment(ref _staticPartitionDispatches); // test-only tally of dispatches that actually ran on stated contiguous ranges.
        pool.RunStatic(participants, blockCount, job);
    }

    /// <summary>Whether this backend pins its pool workers (a core set was configured, or Linux auto placement derived one) or leaves them unpinned.</summary>
    internal bool IsPinningConfigured => _coreSetMask is not null;

    /// <summary>The processor ids Linux auto placement selected for this open's uncapped thread choice when it pinned an otherwise-unpinned model (null when nothing was derived). Internal measurement/reporting visibility only — no knob reaches it and no host config reads it.</summary>
    internal PlacementSelection? ResolvedAutoPlacement => _autoPlacement;

    private static float RowDot(byte* row, float* x, int cols, QuantFormat format, bool avx2)
    {
        return format switch
        {
            QuantFormat.F32 => avx2 ? DotCore((float*)row, x, cols) : DotScalar((float*)row, x, cols),
            QuantFormat.F16 => avx2 ? RowDotF16Avx2(row, x, cols) : RowDotF16Scalar(row, x, cols),
            QuantFormat.Q8_0 => avx2 ? RowDotQ8Avx2(row, x, cols) : RowDotQ8Scalar(row, x, cols),
            QuantFormat.Q4_K => avx2 ? RowDotQ4KAvx2(row, x, cols) : RowDotQ4KScalar(row, x, cols),
            QuantFormat.Q5_0 => avx2 ? RowDotQ5_0Avx2(row, x, cols) : RowDotQ5_0Scalar(row, x, cols),
            QuantFormat.Q5_K => avx2 ? RowDotQ5KAvx2(row, x, cols) : RowDotQ5KScalar(row, x, cols),
            QuantFormat.Q6_K => avx2 ? RowDotQ6KAvx2(row, x, cols) : RowDotQ6KScalar(row, x, cols),
            QuantFormat.Q2_K => avx2 ? RowDotQ2KAvx2(row, x, cols) : RowDotQ2KScalar(row, x, cols),
            QuantFormat.Q3_K => avx2 ? RowDotQ3KAvx2(row, x, cols) : RowDotQ3KScalar(row, x, cols),
            // The five sub-4-bit i-quants are absent here on purpose: Gemv routes them to RowDotQ8K against a Q8_K
            // quantization of the activation, and reaching this evaluator with one of those formats is a wiring bug.
            QuantFormat.IQ4_NL => avx2 ? RowDotIQ4NAvx2(row, x, cols) : RowDotIQ4NScalar(row, x, cols),
            QuantFormat.IQ4_XS => avx2 ? RowDotIQ4XAvx2(row, x, cols) : RowDotIQ4XScalar(row, x, cols),
            QuantFormat.Q2_0 => avx2 ? RowDotQ20Avx2(row, x, cols) : RowDotQ20Scalar(row, x, cols),
            QuantFormat.BF16 => avx2 ? RowDotBF16Avx2(row, x, cols) : RowDotBF16Scalar(row, x, cols),
            _ => throw new ArgumentOutOfRangeException(nameof(format), format, "Unknown quant format."),
        };
    }

    /// <summary>
    /// Row-block executor for one GEMV call. Raw pointers are valid only while the pinned spans in Gemv's fixed
    /// scope stay alive; WorkerPool.Run guarantees every claimed block finishes before it returns. Each row is a
    /// pure function of its own weight bytes and x, so any partition of blocks yields bit-identical output.
    /// </summary>
    private sealed unsafe class RowBlockJob : IGemvJob
    {
        private readonly byte* _bytes;
        private readonly float* _x;
        private readonly byte* _qa;
        private readonly float* _da;
        private readonly int _q8k; // 1 when this format dots against the shared Q8_K activation instead of _x
        private readonly float* _out;
        private readonly int _stride;
        private readonly int _rows;
        private readonly int _cols;
        private readonly QuantFormat _format;
        private readonly bool _avx2;
        private readonly Q8KKernelOptions _opts; // this backend's resolved sub-4-bit posture: identical for every block of the call, whatever partition claims them
        private readonly int _rowBlock; // captured from the dispatch snapshot so every claimed block uses the same width as Run's block count

        public RowBlockJob(byte* bytes, float* x, byte* qa, float* da, int q8k, float* outPtr, int stride, int rows, int cols, QuantFormat format, bool avx2, Q8KKernelOptions opts, CpuKernelTuning tuning)
        {
            _bytes = bytes;
            _x = x;
            _qa = qa;
            _da = da;
            _q8k = q8k;
            _out = outPtr;
            _stride = stride;
            _rows = rows;
            _cols = cols;
            _format = format;
            _avx2 = avx2;
                        _opts = opts;
            _rowBlock = tuning.RowBlock;
        }

        public void ProcessBlock(int block)
        {
            int firstRow = block * _rowBlock;
            int lastRow = Math.Min(firstRow + _rowBlock, _rows);
            for (int row = firstRow; row < lastRow; row++)
            {
                byte* rowBytes = _bytes + (long)row * _stride;

                // Pure hint over this call's own row region: future rows streamed ahead, for every dense format.
                PrefetchRowWindow(_bytes, _stride, _rows, row, _opts.Prefetch);

                if (_q8k != 0)
                {
                    _out[row] = RowDotQ8K(rowBytes, _qa, _da, _cols, _format, _opts);
                }
                else
                {
                    _out[row] = RowDot(rowBytes, _x, _cols, _format, _avx2);
                }
            }
        }
    }

    internal interface IGemvJob
    {
        void ProcessBlock(int block);
    }

    /// <summary>
    /// Row-block executor for one batched GEMV call. Each row computes its batch vector dots independently, so
    /// any partition of blocks yields bit-identical output; batch vectors are never split across workers.
    /// </summary>
    private sealed unsafe class BatchRowJob : IGemvJob
    {
        private readonly byte* _bytes;
        private readonly float* _inputs;
        private readonly float* _rowSlab; // this call's staged activation block for the row-tile arm (null when no participant walks from it)
        private readonly byte* _qa;
        private readonly float* _da;
        private readonly short* _groupSums; // this call's shared per-chain activation group sums for the integer-domain Q4_K executor (null when no route uses them)
        private readonly int _q8k; // 1 when this format dots against the shared Q8_K activations instead of _inputs
        private readonly int _blocks; // Q8_K super-blocks per batch vector
        private readonly float* _out;
        private readonly int _stride;
        private readonly int _rows;
        private readonly int _cols;
        private readonly int _count;
        private readonly QuantFormat _format;
        private readonly bool _avx2;
        private readonly Q8KKernelOptions _opts; // this backend's resolved sub-4-bit posture: identical for every block and batch vector of the call
        private readonly int _rowBlock; // captured from the dispatch snapshot so every claimed block uses the same width as Run's block count
        private readonly int _chainGroup; // scratch batch-dot grouping of the same snapshot, held across every row of this job
        private readonly int _maxScratchCols;
        private readonly int _q4kInteger; // 1 when this call's rows run through the unpromoted integer-domain Q4_K executor over _qa/_da instead of any float batched-row kernel

        public BatchRowJob(byte* bytes, float* inputs, float* rowSlab, byte* qa, float* da, short* groupSums, int q8k, int blocks, float* outPtr, int stride, int rows, int cols, int count, QuantFormat format, bool avx2, Q8KKernelOptions opts, CpuKernelTuning tuning, int q4kInteger)
        {
            _bytes = bytes;
            _inputs = inputs;
            _rowSlab = rowSlab; // staged once in the dispatch scope for the whole call: every claimed block reads the same values from it.
            _qa = qa;
            _da = da;
            _groupSums = groupSums; // built once for the whole call, so every worker's chains read identical table values.
            _q8k = q8k;
            _blocks = blocks;
            _out = outPtr;
            _stride = stride;
            _rows = rows;
            _cols = cols;
            _count = count;
            _format = format;
            _avx2 = avx2;
                        _opts = opts;
            _rowBlock = tuning.RowBlock;
            _chainGroup = tuning.ChainGroup;
            _maxScratchCols = tuning.MaxScratchCols;
            _q4kInteger = q4kInteger; // captured from the same dispatch snapshot that claimed this job's rows.
        }

        public void ProcessBlock(int block)
        {
            int firstRow = block * _rowBlock;
            int lastRow = Math.Min(firstRow + _rowBlock, _rows);
            for (int row = firstRow; row < lastRow; row++)
            {
                byte* rowBytes = _bytes + (long)row * _stride;

                // Pure hint over this call's own row region: future rows streamed ahead, for every dense format.
                PrefetchRowWindow(_bytes, _stride, _rows, row, _opts.Prefetch);

                if (_q8k != 0)
                {
                    RowBatchDotQ8K(rowBytes, _qa, _da, _blocks, _count, _rows, _format, _opts, _out + row);
                }
                else if (_q4kInteger != 0)
                {
                    RowBatchDotQ4KInteger(rowBytes, _qa, _da, _groupSums, _blocks, _count, _rows, _chainGroup, _out + row); // the same staged operands and group sums every block's chains read: partition never moves a value.
                }
                else if (_rowSlab != null)
                {
                    RowBatchDotQ4KRowTile(rowBytes, _rowSlab, _cols, _count, _rows, _out + row); // the same staged activation block every claimed block walks from: partition never moves a value.
                }
                else
                {
                    RowBatchDot(rowBytes, _inputs, _count, _rows, _cols, _format, _avx2, _chainGroup, _maxScratchCols, _out + row);
                }
            }
        }
    }

    // Batched row evaluator for one row: outBase points at column `row` of the flat batch output buffer and
    // receives outBase[b * rows] = dot(row, inputs[b]), i.e. absolute position b*rows + row per
    // IBackend.GemvBatch's layout. The row's packed bytes are traversed exactly once: every dequantized chunk
    // is materialized one time into a stack scratch buffer and fed to all count accumulator chains. Each chain
    // advances exactly like the single-vector kernel's - eight-lane FMAs over successive chunks in the same
    // element order, then scalar tail accumulation, then a lane reduction identical to HSum - so every output
    // is bit-identical to a single-vector GEMV row. The scratch route's grouping (chainGroup) and width ceiling
    // (maxScratchCols) arrive from the call's resolved tuning snapshot; they choose which batch vectors share one
    // materialized-row pass, never how any chain advances, so outputs are identical at every posture.
    private static void RowBatchDot(byte* rowBytes, float* inputs, int count, int rows, int cols, QuantFormat format, bool avx2, int chainGroup, int maxScratchCols, float* outBase)
    {
        switch (format)
        {
            case QuantFormat.F32:
                if (avx2)
                {
                    BatchF32Avx2((float*)rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = DotScalar((float*)rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.F16:
                if (avx2)
                {
                    BatchF16Avx2(rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotF16Scalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.Q8_0:
                if (avx2)
                {
                    BatchQ8Avx2(rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotQ8Scalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.Q4_K:
                if (avx2)
                {
                    // Block-aligned Q4_K rows take the scratch route: one dequant pass materializes the row once and each group's chains keep their accumulators in registers across it. Unaligned or oversized postures keep the streaming kernel.
                    if (!ScratchRowDot(rowBytes, format, cols, inputs, count, rows, chainGroup, maxScratchCols, outBase))
                    {
                        BatchQ4KAvx2(rowBytes, inputs, count, rows, cols, outBase);
                    }
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotQ4KScalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.Q5_0:
                if (avx2)
                {
                    BatchQ5_0Avx2(rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotQ5_0Scalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.Q5_K:
                if (avx2)
                {
                    BatchQ5KAvx2(rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotQ5KScalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.Q6_K:
                if (avx2)
                {
                    // Same scratch route as Q4_K for block-aligned rows; unaligned or oversized postures keep the streaming kernel.
                    if (!ScratchRowDot(rowBytes, format, cols, inputs, count, rows, chainGroup, maxScratchCols, outBase))
                    {
                        BatchQ6KAvx2(rowBytes, inputs, count, rows, cols, outBase);
                    }
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotQ6KScalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.Q2_K:
                if (avx2)
                {
                    BatchQ2KAvx2(rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotQ2KScalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.Q3_K:
                if (avx2)
                {
                    BatchQ3KAvx2(rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotQ3KScalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            // The five sub-4-bit i-quants are absent here on purpose: GemvBatch routes them to RowBatchDotQ8K against
            // per-vector Q8_K activations, and reaching this evaluator with one of those formats is a wiring bug.
            case QuantFormat.IQ4_NL:
                if (avx2)
                {
                    BatchIQ4N_Avx2(rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotIQ4NScalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.IQ4_XS:
                if (avx2)
                {
                    BatchIQ4X_Avx2(rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotIQ4XScalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.Q2_0:
                if (avx2)
                {
                    BatchQ20Avx2(rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotQ20Scalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            case QuantFormat.BF16:
                if (avx2)
                {
                    BatchBF16Avx2(rowBytes, inputs, count, rows, cols, outBase);
                }
                else
                {
                    for (int b = 0; b < count; b++)
                    {
                        outBase[b * rows] = RowDotBF16Scalar(rowBytes, inputs + (long)b * cols, cols);
                    }
                }

                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(format), format, "Unknown quant format.");
        }
    }

    // Batched F32 row: one weight window load per chunk feeds all accumulator chains, so the row is streamed
    // once for the whole batch. Accumulator lanes live in stack scratch (count x eight slots, reused per row)
    // and each chain's FMA operand order matches DotCore exactly.
    private static void BatchF32Avx2(float* row, float* inputs, int count, int rows, int cols, float* outBase)
    {
        Span<float> acc = stackalloc float[MaxBatch * 8];
        Span<float> tail = stackalloc float[MaxBatch];
        BatchInit(acc, tail, count);

        fixed (float* pAcc = acc)
        {
            int i = 0;
            for (; i + 8 <= cols; i += 8)
            {
                Vector256<float> wv = Avx.LoadVector256(row + i);
                for (int b = 0; b < count; b++)
                {
                    float* chain = pAcc + b * 8;
                    Avx.Store(chain, Fma.MultiplyAdd(wv, Avx.LoadVector256(inputs + (long)b * cols + i), Avx.LoadVector256(chain)));
                }
            }

            for (; i < cols; i++)
            {
                float w = row[i];
                for (int b = 0; b < count; b++)
                {
                    tail[b] += w * inputs[(long)b * cols + i];
                }
            }

            BatchFinish(pAcc, tail, count, rows, outBase);
        }
    }

    // Batch scratch plumbing: zero the per-chain lanes and tails for one row. stackalloc scratch is reused for
    // every row and call; nothing here allocates.
    private static void BatchInit(Span<float> acc, Span<float> tail, int count)
    {
        acc.Clear();
        tail.Clear();
    }

    // Batch scratch plumbing: fold each chain's eight lanes with the same reduction the single kernels use and
    // write outBase[b * rows]. Scalar tails are added afterwards (F32/F16) or are already folded in (Q8_0/Q4_K,
    // whose chains end with an empty tail).
    private static void BatchFinish(float* pAcc, Span<float> tail, int count, int rows, float* outBase)
    {
        for (int b = 0; b < count; b++)
        {
            outBase[b * rows] = HSum(Avx.LoadVector256(pAcc + b * 8)) + tail[b];
        }
    }

    // Little-endian half-float load from raw memory.
    private static float ReadHalfLE(byte* p) => (float)BitConverter.Int16BitsToHalf((short)(*p | (p[1] << 8)));

    // Unpack the 6-bit scale/min pair for Q4_K group j (groups 4-7 split their high bits across bytes).
    private static void GetScaleMinK4(int j, byte* scales, out byte sc, out byte m)
    {
        if (j < 4)
        {
            sc = (byte)(scales[j] & 0x3F);
            m = (byte)(scales[j + 4] & 0x3F);
        }
        else
        {
            sc = (byte)((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
            m = (byte)((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
        }
    }

    // Load the sixteen bytes starting at window offset c inside [q, q+32). For offsets whose wide load would pass
    // the end of the block (only possible for the last group pair of a row), load from offset 16 instead and slide
    // the needed eight bytes down with pshufb; both variants stay strictly inside the 144-byte block.
    private static Vector128<byte> LoadGroupBytes(byte* q, byte* blockEnd, int c)
    {
        if (q + c + 16 <= blockEnd)
        {
            return Sse2.LoadVector128(q + c); // full window read stays inside the block for c in {0, 8, 16}
        }

        Vector128<byte> tailWindow = Sse2.LoadVector128(q + 16); // reads [q+16, q+31], always inside the group-pair window
        return Ssse3.Shuffle(tailWindow, GetSlideHighBytesShuffle()); // window bytes c..c+7 (only reachable for c == 24) land in lanes 0..7
    }

    // Expand eight half-bit patterns (already widened to dwords) into floats with integer bit math; .NET exposes
    // no F16C vcvtph2ps intrinsic, so the expansion is done by hand. Infinities/NaNs in weights are not expected;
    // they decode to finite values here.
    private static Vector256<float> HalfBitsToFloat(Vector256<int> i)
    {
        Vector256<int> signBit = Avx2.And(i, Vector256.Create(0x8000));
        Vector256<int> payload = Avx2.And(i, Vector256.Create(0x7FFF));
        Vector256<int> exp = Avx2.ShiftRightLogical(payload, 10);
        Vector256<int> mant = Avx2.And(payload, Vector256.Create(0x3FF));

        // Normal values: rebias the exponent (half bias 15 to float bias 127 is +112) and left-shift the mantissa,
        // then reinterpret the assembled bits - no conversion instruction here.
        Vector256<float> normalF = Avx2.Or(
            Avx2.ShiftLeftLogical(Avx2.Add(exp, Vector256.Create(112)), 23),
            Avx2.ShiftLeftLogical(mant, 13)).AsSingle();

        // Subnormals and zero: mant * 2^-24. Infinities/NaNs in weights are not expected; they decode to finite values here.
        Vector256<float> subF = Avx.Multiply(Avx.ConvertToVector256Single(mant), Vector256.Create(1f / (1 << 24))); // genuine integer-to-float conversion

        Vector256<int> normalMask = Avx2.CompareGreaterThan(exp, Vector256<int>.Zero);
        Vector256<float> selected = Avx2.Or(
            Avx2.And(normalF.AsInt32(), normalMask),
            Avx2.AndNot(normalMask, subF.AsInt32())).AsSingle();

        return Avx2.Xor(selected.AsInt32(), Avx2.ShiftLeftLogical(signBit, 16)).AsSingle(); // apply the sign bit (0x8000 << 16)
    }

    private static Vector128<byte> GetNibbleMask() => Vector128.Create((byte)0xF);

    private static Vector128<byte> GetTwoBitMask() => Vector128.Create((byte)3);

    // pshufb selector: vector byte lane i = source byte 4+i (bytes 4..7 down to lanes 0..3).
    private static Vector128<byte> GetUpperBytesShuffle() => Vector128.Create((byte)4, (byte)5, (byte)6, (byte)7, (byte)4, (byte)5, (byte)6, (byte)7, (byte)4, (byte)5, (byte)6, (byte)7, (byte)4, (byte)5, (byte)6, (byte)7);

    // pshufb selector: vector byte lane i = source byte 8+i (high half of the window down to lanes 0..7).
    private static Vector128<byte> GetSlideHighBytesShuffle() => Vector128.Create((byte)8, (byte)9, (byte)10, (byte)11, (byte)12, (byte)13, (byte)14, (byte)15, (byte)8, (byte)9, (byte)10, (byte)11, (byte)12, (byte)13, (byte)14, (byte)15);

    private static float DotCore(float* a, float* b, int count)
    {
        Vector256<float> acc = Vector256<float>.Zero;

        int i = 0;
        for (; i + 8 <= count; i += 8)
        {
            acc = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), acc);
        }

        float tail = 0f;
        for (; i < count; i++)
        {
            tail += a[i] * b[i];
        }

        return HSum(acc) + tail;
    }

    private static float DotScalar(float* a, float* b, int count)
    {
        float acc = 0f;
        for (int i = 0; i < count; i++)
        {
            acc += a[i] * b[i];
        }

        return acc;
    }

    private static void AxpyCore(float* x, float* y, float alpha, int count)
    {
        Vector256<float> av = Avx.BroadcastScalarToVector256(&alpha);

        int i = 0;
        for (; i + 8 <= count; i += 8)
        {
            Avx.Store(y + i, Fma.MultiplyAdd(av, Avx.LoadVector256(x + i), Avx.LoadVector256(y + i)));
        }

        for (; i < count; i++)
        {
            y[i] += alpha * x[i];
        }
    }

    private static void ScaleCore(float* y, float s, int count)
    {
        Vector256<float> sv = Avx.BroadcastScalarToVector256(&s);

        int i = 0;
        for (; i + 8 <= count; i += 8)
        {
            Avx.Store(y + i, Avx.Multiply(Avx.LoadVector256(y + i), sv));
        }

        for (; i < count; i++)
        {
            y[i] *= s;
        }
    }

    private static float HSum(Vector256<float> v)
    {
        Vector128<float> sum = Sse.Add(v.GetLower(), v.GetUpper());

        sum = Sse.Add(sum, Sse.Shuffle(sum, sum, 0x4E)); // swap the two 64-bit halves
        sum = Sse.Add(sum, Sse.Shuffle(sum, sum, 0xB1)); // swap adjacent dword lanes
        return Sse.UnpackLow(sum, sum).GetElement(0);
    }

    /// <summary>
    /// Persistent worker pool: workers park on a monitor and are woken per job; the dispatcher thread joins the
    /// claim loop so small jobs pay no wake-up cost. All block claims happen under one lock, which is negligible
    /// next to a row-block of kernel work. Workers outlive individual GEMV calls until Dispose. Each worker pins
    /// itself to <c>_workerMask</c> (when configured) at loop start and re-pins defensively after any wake-up gap —
    /// pinning lives in the thread body so pool bookkeeping can never undo it — and records the logical processor of
    /// every block it executes while execution sampling is enabled on the owning backend. The dispatcher's own blocks
    /// are deliberately neither pinned nor sampled: that thread belongs to the caller, not to the pool.
    /// <para>
    /// Two schedules share this pool. <see cref="Run"/> hands scheduling blocks to whichever participant claims one next — today's posture at
    /// every resolved value. <see cref="RunStatic"/> instead gives each participant one contiguous range of canonical blocks computed from the
    /// call's own participant count (<see cref="StaticPartitionRange"/>) with no shared claim counter at all: worker i owns participant i+1's
    /// range for that job and nothing else, ranges are cleared as they are claimed so a wake-up cannot re-run one, and Run returns only after
    /// every non-empty range finished. Both schedules process the identical blocks of the same job; which schedule a call runs is decided by its
    /// tuning snapshot upstream (see CpuKernelTuning), never here.
    /// </para>
    /// </summary>
    private sealed class WorkerPool : IDisposable
    {
        // Sampling stays bounded so a long run cannot grow memory without limit; 4096 covers any test workload.
        private const int MaxSamples = 4096;

        private readonly object _gate = new();
        private readonly Thread[]? _workers;
        private readonly IReadOnlyList<ulong>? _workerMask; // processor set for every pool worker, as mask words, or null when the model is unpinned
        private ConcurrentQueue<int>? _samples; // armed lazily via Interlocked so volatile-field type rules hold
        private int _sampleCount;

        private IGemvJob? _job;
        private int _totalBlocks;
        private int _nextBlock;
        private int _pendingBlocks;
        private bool _disposed;

        // Static-partition job state (RunStatic only): each worker's contiguous block range for the current job, cleared as it is claimed so a
        // later wake-up cannot re-run it, plus how many non-empty ranges still have to finish. Both arrays exist exactly when _workers does — every
        // dereference below lives in code that runs only for a pool with workers. Sized once with the pool; every value lives under _gate.
        private readonly int[]? _staticFrom;
        private readonly int[]? _staticTo;
        private bool _staticMode;
        private int _pendingWorkers;

        public WorkerPool(int workerCount, IReadOnlyList<ulong>? maskWords)
        {
            _workerMask = maskWords is null or { Count: 0 } ? null : maskWords;

            if (workerCount == 0)
            {
                return; // pool exists only to satisfy GetOrCreatePool; Run and RunStatic are never called for it
            }

            _workers = new Thread[workerCount];
            _staticFrom = new int[workerCount];
            _staticTo = new int[workerCount];
            for (int i = 0; i < workerCount; i++)
            {
                int index = i; // captured loop variable per worker name and per static-participant slot: worker i hosts participant i+1.
                Thread thread = new(() => WorkerLoop(index))
                {
                    IsBackground = true,
                    Name = $"lair-gemv-worker-{index}",
                };

                _workers[i] = thread;
                thread.Start();
            }
        }

        public int WorkerCapacity => _workers?.Length ?? 0;

        public void Run(int blockCount, IGemvJob job)
        {
            lock (_gate)
            {
                _job = job;
                _staticMode = false; // a dynamic dispatch always re-arms claiming, so no stale static range can wake anyone.
                _totalBlocks = blockCount;
                _nextBlock = 0;
                _pendingBlocks = blockCount;
                Monitor.PulseAll(_gate);
            }

            while (true)
            {
                int block;
                lock (_gate)
                {
                    if (_disposed || _nextBlock >= _totalBlocks)
                    {
                        break;
                    }

                    block = _nextBlock++;
                }

                job.ProcessBlock(block);

                lock (_gate)
                {
                    if (--_pendingBlocks == 0)
                    {
                        Monitor.PulseAll(_gate);
                    }
                }
            }

            lock (_gate)
            {
                while (_pendingBlocks != 0 && !_disposed)
                {
                    Monitor.Wait(_gate);
                }
            }
        }

        /// <summary>
        /// Runs one job on contiguous per-participant ranges instead of dynamic claiming: participant 0 is the calling thread, pool worker i hosts
        /// participant i+1's range for this whole job, and capacity beyond this call's participation stays parked at an empty range. Ranges come from
        /// <see cref="StaticPartitionRange"/> over canonical block order, so every scheduling block runs exactly once with no shared claim counter: a
        /// worker checks its own range under the same lock hold that clears it (the same discipline claiming uses above), and Run returns only after every
        /// non-empty range has finished. Refused naming both counts when this pool cannot host the participant count asked for — an internal seam misuse,
        /// never a silently narrowed schedule.
        /// </summary>
        public void RunStatic(int participants, int totalBlocks, IGemvJob job)
        {
            if (participants < 2 || _workers is null || WorkerCapacity < participants - 1)
            {
                throw new InvalidOperationException(
                    $"A static row partition of {participants} participants needs a worker pool hosting at least {participants - 1} workers; this pool hosts {WorkerCapacity}.");
            }

            lock (_gate)
            {
                _job = job;
                _staticMode = true;
                _totalBlocks = totalBlocks; // published for the wait predicate's symmetry only: static claiming reads no shared counter.
                int pending = 0;

                for (int i = 0; i < _workers.Length; i++)
                {
                    if (i + 1 < participants)
                    {
                        (int from, int to) = StaticPartitionRange(i + 1, participants, totalBlocks);
                        _staticFrom![i] = from;
                        _staticTo![i] = to;

                        if (from < to)
                        {
                            pending++; // only a non-empty range has something left to finish.
                        }
                    }
                    else
                    {
                        _staticFrom![i] = 0;
                        _staticTo![i] = 0; // parked capacity beyond this call's participation claims nothing and counts nothing.
                    }
                }

                _pendingWorkers = pending;
                Monitor.PulseAll(_gate);
            }

            (int ownFrom, int ownTo) = StaticPartitionRange(0, participants, totalBlocks); // the calling thread is participant 0: it owns this call's contiguous head of canonical order.
            for (int block = ownFrom; block < ownTo; block++)
            {
                job.ProcessBlock(block); // neither pinned nor sampled, exactly like a dispatcher-claimed block above: this thread belongs to the caller.
            }

            lock (_gate)
            {
                while (_pendingWorkers != 0 && !_disposed)
                {
                    Monitor.Wait(_gate);
                }
            }
        }

        public void Dispose()
        {
            lock (_gate)
            {
                _disposed = true;
                Monitor.PulseAll(_gate);
            }

            if (_workers is null)
            {
                return;
            }

            foreach (Thread worker in _workers)
            {
                worker.Join();
            }
        }

        /// <summary>Arms per-block processor sampling; the interlocked store publishes the queue to every worker thread.</summary>
        internal void EnableSampling()
        {
            if (_samples is null)
            {
                Interlocked.CompareExchange(ref _samples, [], null); // a racing second arming keeps the first queue and drops its own
            }
        }

        /// <summary>Snapshots the processor number recorded by each sampled worker-block execution so far.</summary>
        internal IReadOnlyList<int> SampleSnapshot() => Volatile.Read(ref _samples) is ConcurrentQueue<int> queue ? [.. queue] : [];

        private void WorkerLoop(int index)
        {
            // Pin at thread start: affinity is process-lifetime state of this thread, so one call covers the whole loop. Unpinned models carry no mask and pin nothing; Windows applies its group word through SetThreadAffinityMask and Linux hands the cpu_set_t to sched_setaffinity — multi-word masks included. The pin re-asserts itself below on every wake-up for defense in depth.
            if (_workerMask is not null)
            {
                ThreadAffinity.ApplyProcessorMask(_workerMask);
            }

            while (true)
            {
                if (_workerMask is not null)
                {
                    // Defensive re-pin at each wake-up: cheap next to kernel work, and it keeps the pin even if an external tool or a thread-pool reuse ever reset this worker's affinity.
                    ThreadAffinity.ApplyProcessorMask(_workerMask);
                }

                IGemvJob job;
                int block = 0;
                bool claimedDynamic = false;
                bool staticJob = false;
                bool claimedStatic = false;
                int fromBlock = 0;
                int toBlock = 0;
                lock (_gate)
                {
                    while (!_disposed && !HasWorkFor(index))
                    {
                        Monitor.Wait(_gate);
                    }

                    if (_disposed)
                    {
                        return;
                    }

                    job = _job!;
                    staticJob = _staticMode;

                    if (staticJob)
                    {
                        // This worker's own contiguous range for the current job, checked and claimed under one lock hold: claiming clears the high edge, so a later
                        // wake-up — or a call whose participation excluded this index — finds an empty range and parks again instead of re-walking rows.
                        fromBlock = _staticFrom![index];
                        toBlock = _staticTo![index];

                        if (fromBlock < toBlock)
                        {
                            claimedStatic = true;
                            _staticTo![index] = fromBlock;
                        }
                    }
                    else
                    {
                        // A woken worker may find all blocks already claimed: claim fails, so loop back to sleep.
                        block = _nextBlock++;
                        claimedDynamic = block < _totalBlocks;
                    }
                }

                if (_workerMask is not null)
                {
                    // Defensive re-pin on every wake-up: cheap next to kernel work, and it keeps the pin even if an external tool or a thread-pool reuse ever reset this worker's affinity.
                    ThreadAffinity.ApplyProcessorMask(_workerMask);
                }

                ConcurrentQueue<int>? samples = Volatile.Read(ref _samples);

                if (staticJob)
                {
                    if (!claimedStatic)
                    {
                        continue; // nothing to walk for this job: park again, claiming and counting nothing.
                    }

                    for (int claimedBlock = fromBlock; claimedBlock < toBlock; claimedBlock++)
                    {
                        if (samples is not null && _sampleCount < MaxSamples)
                        {
                            // Same bounded per-block sampling the dynamic path records below: one processor number per block this participant walked.
                            _sampleCount++;
                            samples.Enqueue(ThreadAffinity.CurrentProcessorNumber());
                        }

                        job.ProcessBlock(claimedBlock); // identical block numbers and per-row walks to a dynamic claim — only who claims them differs.
                    }

                    lock (_gate)
                    {
                        if (--_pendingWorkers == 0)
                        {
                            Monitor.PulseAll(_gate);
                        }
                    }

                    continue; // this participant's whole contiguous range is done: park until the next dispatch.
                }

                if (claimedDynamic && samples is not null && _sampleCount < MaxSamples)
                {
                    // Approximate cap under concurrent workers: a few blocks may race past it, which is fine for an
                    // unbounded-memory guard on a test-only hook. The number records where this block executes; the
                    // pin above guarantees a pinned worker answers from inside its core set.
                    _sampleCount++;
                    samples.Enqueue(ThreadAffinity.CurrentProcessorNumber());
                }

                job.ProcessBlock(block);

                lock (_gate)
                {
                    if (--_pendingBlocks == 0)
                    {
                        Monitor.PulseAll(_gate);
                    }
                }
            }
        }

        /// <summary>What a worker may claim right now: under static partitioning, only its own still-open contiguous range; otherwise any unclaimed scheduling block.</summary>
        private bool HasWorkFor(int index) => _staticMode ? _staticFrom![index] < _staticTo![index] : _nextBlock < _totalBlocks;
    }
}
