using Lair.Backends.Cpu;
using Lair.Contracts;

namespace Lair.Tests;

/// <summary>
/// The placement gate beside the unpromoted repacked Q4_K residency seam (internal, measurement-only): what a prepared copy records about its own
/// page locality, and exactly which claims it refuses. On Linux measurement lanes an ask can bind the preparing thread to a node's cpulist, attempt
/// <c>MPOL_BIND</c>, first-touch every page window of the resident block from that thread, and read per-node page counts back off the host's own maps
/// file; on any other host family none of those primitives exist, so facts record "no proof" with the reason beside them rather than pretending
/// locality. Nothing here changes what a kernel reads: these tests also assert that a copy prepared under a placement ask answers byte-for-byte what
/// the same copy prepared without one answers — batched equals per-vector-solo equals threaded exactly as the landed integer-domain route's own
/// determinism contract states, and bit-identity against the float kernels is not claimed anywhere (that stays an open parity classification).
/// No resolved posture prepares a copy or asks for placement; every case here opens the seam explicitly. Host-map assertions are OS-guarded so this
/// suite never fails merely because <c>/proc/self/numa_maps</c> does not exist on the dev box.
/// </summary>
[Trait("Category", "Kernel")]
[Trait("Category", "CpuTuning")]
public sealed class Q4KRepackedResidencyPlacementTests
{
    // Small feed-forward-shaped geometries plus one width whose resident block spans many page windows (512x1024 repacks to 557,056 bytes).
    private static readonly (int Rows, int Cols)[] MatrixSizes = [(9, 264), (130, 300), (512, 1_024)];

    // AVX2-only posture: the one resolution this route is stated for. (This machine's auto lands on Vnni.)
    private static CpuFeaturePosture Avx2Only => new(Avx2Available: true, AvxVnniAvailable: false);

    private static bool LinuxPlacementLane => OperatingSystem.IsLinux();

    private static CpuBackend OpenAvx2Only(int threads = 1, int statedWidth = 8) =>
        new(threads: threads, cpuFeatures: Avx2Only, tuning: new CpuKernelTuningOverrides { Q4KRepackedResidencyBatchWidth = statedWidth });

    // ---------------------------------------------------------------- the strict gate: no proof means no promotion claim, on every host family

    [Fact]
    public void StrictProof_WithoutLinuxPlacementLane_RefusesNamingWhyNoPromotionClaimIsPossible_AndAllocatesNothing()
    {
        if (LinuxPlacementLane)
        {
            return; // the strict gate's Linux answers are asserted by the host-gated cases below; here this is the refusal path being proven.
        }

        const int rows = 300;
        const int cols = 1_024;

        (_, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 210_000, vectors: 8);

        using CpuBackend backend = OpenAvx2Only();

        Q4KRepackedResidencyException error = Assert.IsType<Q4KRepackedResidencyException>(Record.Exception(() =>
            backend.PrepareDenseQ4KResidency(new WeightRef(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K), weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.HostAuto(requireProof: true))));

        Assert.Contains("no promotion claim", error.Message); // the refusal says what it withholds...
        Assert.Contains("Linux placement primitives", error.Message); // ...and why: this host family has no affinity/policy/maps lane to prove locality with.
        Assert.Equal(0, backend.PreparedQ4KResidencyBytes); // nothing is admitted behind a gate that cannot be answered.
    }

    [Fact]
    public void StrictProof_BesideAPassiveAsk_RefusesAsAnImpossibleCombination()
    {
        const int rows = 300;
        const int cols = 1_024;

        (_, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 211_000, vectors: 8);

        using CpuBackend backend = OpenAvx2Only();

        Q4KRepackedResidencyException error = Assert.IsType<Q4KRepackedResidencyException>(Record.Exception(() =>
            backend.PrepareDenseQ4KResidency(
                new WeightRef(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K),
                weightsBudgetCapMegabytes: 1024,
                new Q4KResidencyPlacementRequest(Q4KResidencyNodeAskMode.Passive, Node: -1, RequireProof: true))));

        Assert.Contains("strict placement proof refused", error.Message); // locality never asked for cannot be proven afterwards...
        Assert.Contains("record passive facts instead, which carry no promotion claim", error.Message); // ...and the honest alternative is stated beside the refusal.
        Assert.Equal(0, backend.PreparedQ4KResidencyBytes);
    }

    [Fact]
    public void PromotionClaim_WhenNothingWasAskedUnderAPlacementAsk_ReportsUnclaimableNamingThat()
    {
        const int rows = 128;
        const int cols = 512;

        (_, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 212_000, vectors: 8);

        using CpuBackend backend = OpenAvx2Only();
        using Q4KRepackedMatrix copy = backend.PrepareDenseQ4KResidency(new WeightRef(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K), weightsBudgetCapMegabytes: 1024);

        Assert.Null(copy.PlacementFacts); // today's preparation records nothing: no ask was made.
        Assert.Empty(backend.PreparedQ4KPlacementFacts);

        Q4KPlacementPromotionClaim claim = backend.EvaluateRepackedPlacementPromotion();
        Assert.False(claim.Claimable);
        Assert.Contains("no repacked Q4_K residency was prepared under a placement ask", claim.Reason); // an unasked copy is not evidence of anything.
    }

    [Fact]
    public void PromotionClaim_OnANonLinuxHost_AlwaysRefusesNamingTheMissingLane()
    {
        if (LinuxPlacementLane)
        {
            return; // on a Linux runner the claim depends on what that host actually honored; its shape is asserted in the host-gated cases below.
        }

        const int rows = 128;
        const int cols = 512;

        (_, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 213_000, vectors: 8);

        using CpuBackend backend = OpenAvx2Only();
        using Q4KRepackedMatrix copy = backend.PrepareDenseQ4KResidency(
            new WeightRef(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K), weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.Passive);

        Assert.NotNull(copy.PlacementFacts); // facts exist even where nothing can be proven — as an explicit no-proof record.
        Q4KPlacementPromotionClaim claim = backend.EvaluateRepackedPlacementPromotion();
        Assert.False(claim.Claimable);
        Assert.Contains("no Linux placement primitives on this host family", claim.Reason);
    }

    // ---------------------------------------------------------------- requested-node validation and refusal semantics

    [Fact]
    public void StatedNode_OnAHostThatStatesNoNodes_RefusesBeforeAllocatingAnything()
    {
        if (LinuxPlacementLane)
        {
            return; // a Linux host states real node ids; its unknown-id refusal is asserted by the next case.
        }

        const int rows = 128;
        const int cols = 512;

        (_, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 214_000, vectors: 8);

        using CpuBackend backend = OpenAvx2Only();

        Q4KRepackedResidencyException error = Assert.IsType<Q4KRepackedResidencyException>(Record.Exception(() =>
            backend.PrepareDenseQ4KResidency(
                new WeightRef(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K), weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.Stated(node: 3, requireProof: false))));

        Assert.Contains("placement refused for the stated node", error.Message);
        Assert.Contains("this host family states no NUMA nodes", error.Message); // an explicit ask this host cannot honor is refused rather than measured unbound.
        Assert.Equal(0, backend.PreparedQ4KResidencyBytes);
    }

    [Fact]
    public void StatedNode_UnknownId_OnLinuxHost_RefusesNamingTheNodesThisHostStates()
    {
        if (!LinuxPlacementLane)
        {
            return; // the known-node list only exists where sysfs states nodes.
        }

        const int rows = 128;
        const int cols = 512;

        (_, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 215_000, vectors: 8);

        List<(int Node, SortedSet<int> Processors)> stated = Q4KResidencyPlacementInterop.DetectNodeProcessorSets();
        if (stated.Count == 0)
        {
            return; // a container whose sysfs cannot be enumerated states no nodes at all: that refusal shape is the previous case's.
        }

        int unknownId = stated.Select(pair => pair.Node).Max() + 4_096;

        using CpuBackend backend = OpenAvx2Only();

        Q4KRepackedResidencyException error = Assert.IsType<Q4KRepackedResidencyException>(Record.Exception(() =>
            backend.PrepareDenseQ4KResidency(
                new WeightRef(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K), weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.Stated(unknownId, requireProof: false))));

        Assert.Contains($"node {unknownId} is not a node this host states", error.Message); // the refusal names what the host does state instead of guessing.
        foreach ((int node, SortedSet<int> _) in stated)
        {
            Assert.Contains(node.ToString(System.Globalization.CultureInfo.InvariantCulture), error.Message);
        }

        Assert.Equal(0, backend.PreparedQ4KResidencyBytes);
    }

    [Fact]
    public void HostAutoAsk_OnANonLinuxHost_RecordsItsRefusal_AndStillMeasuresWithoutAProofClaim()
    {
        if (LinuxPlacementLane)
        {
            return; // the resolved-node posture belongs to Linux runners.
        }

        const int rows = 300;
        const int cols = 1_024;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 216_000, vectors: 8);
        WeightRef weight = new(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K);

        using CpuBackend backend = OpenAvx2Only();
        using Q4KRepackedMatrix copy = backend.PrepareDenseQ4KResidency(weight, weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.HostAuto(requireProof: false));

        Assert.NotNull(copy.PlacementFacts); // an unresolved auto ask records its refusal and keeps measuring — the passive posture it degrades to.
        Q4KResidencyPlacementFacts facts = copy.PlacementFacts!;
        Assert.Equal(Q4KResidencyNodeAskMode.HostAuto, facts.Mode);
        Assert.Null(facts.RequestedNode);
        Assert.Contains("no Linux placement lane", facts.NodeResolution);
        Assert.False(facts.AffinityAttempt.Applied);
        Assert.False(facts.MemoryPolicyAttempt.Applied);
        Assert.Equal(0, facts.FirstTouchPages); // no policy-placement lane: the fact says so rather than reporting invented traffic.
        Assert.False(facts.LinuxPrimitivesSupported);
        Assert.False(facts.PromotionProofAvailable);
        Assert.Contains("no promotion claim", facts.ProofReason);

        float[] outputs = new float[8 * rows];
        backend.GemvBatch(inputs, 8, weight, copy, outputs); // the arm still measures: refusal of a proof is not refusal of measurement.
        Assert.False(float.IsNaN(outputs[0]));
        Assert.Equal(copy.RepackedBytes, backend.PreparedQ4KResidencyBytes);
    }

    [Fact]
    public void PassiveAsk_RecordsExplicitNoProofFacts_AndNeverClaimsLocality()
    {
        const int rows = 300;
        const int cols = 1_024;

        (_, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 217_000, vectors: 8);

        using CpuBackend backend = OpenAvx2Only();
        using Q4KRepackedMatrix copy = backend.PrepareDenseQ4KResidency(
            new WeightRef(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K), weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.Passive);

        Assert.NotNull(copy.PlacementFacts); // facts exist even where nothing can be proven — as an explicit no-proof record.
        Q4KResidencyPlacementFacts facts = copy.PlacementFacts!;
        Assert.Equal(Q4KResidencyNodeAskMode.Passive, facts.Mode);
        Assert.Null(facts.RequestedNode);
        Assert.False(facts.AffinityAttempt.Applied); // passive asks the kernel for nothing...
        Assert.Contains("no affinity or memory-policy ask made", facts.NodeResolution); // ...and says so in its own wording.
        Assert.False(facts.PromotionProofAvailable);
        Assert.Contains("no node was asked for", facts.ProofReason);

        if (!LinuxPlacementLane)
        {
            Assert.Equal(0, facts.FirstTouchPages);
            Assert.Equal(0, facts.FirstTouchBytes);
            Assert.False(facts.NumaMapsReadable); // no host maps lane on this family: pages_by_node reads as unreadable, never as zero locality.
            Assert.Contains("pages_by_node=unreadable", facts.Describe());
        }

        Q4KPlacementPromotionClaim claim = backend.EvaluateRepackedPlacementPromotion();
        Assert.False(claim.Claimable); // a passive copy can only refuse the claim — that is its contract, not an oversight.
    }

    [Fact]
    public void PlacementGateRule_WithoutTheLinuxLane_NeverClaimsProofEvenBesideAppliedLookingAttempts()
    {
        if (LinuxPlacementLane)
        {
            return; // this case proves the gate's host-family rule specifically: attempts that merely look applied cannot substitute for a lane that does not exist.
        }

        Dictionary<string, long> pagesByNode = new(StringComparer.Ordinal) { ["N0"] = 136L };

        (bool proof, string reason) = Q4KResidencyPlacementInterop.EvaluateProof(
            requestedNodeIsStated: true,
            node: 0,
            affinityAttempt: new Q4KPlacementAttempt(true, "pretend binding"),
            memoryPolicyAttempt: new Q4KPlacementAttempt(true, "pretend policy"),
            firstTouchPages: 136L,
            repackedBytes: 557_056L,
            numaMapsReadable: true,
            pagesByNode: pagesByNode);

        Assert.False(proof); // the lane itself is missing on this host family.
        Assert.Contains("no Linux placement primitives", reason);
        Assert.Contains("no promotion claim is possible", reason);
    }

    [Fact]
    public void PlacementGateRule_RequiresEveryCountedPageOnTheRequestedNode_OnLinuxHosts()
    {
        if (!LinuxPlacementLane)
        {
            return; // the gate's arithmetic against real counts runs where numa_maps exists.
        }

        Dictionary<string, long> split = new(StringComparer.Ordinal) { ["N0"] = 100L, ["N1"] = 36L };

        (bool splitProof, string splitReason) = Q4KResidencyPlacementInterop.EvaluateProof(
            requestedNodeIsStated: true, node: 0,
            affinityAttempt: new Q4KPlacementAttempt(true, "bound"), memoryPolicyAttempt: new Q4KPlacementAttempt(true, "MPOL_BIND"),
            firstTouchPages: 136L, repackedBytes: 557_056L, numaMapsReadable: true, pagesByNode: split);

        Assert.False(splitProof); // cross-node residency is exactly what candidate D measured and what this gate refuses.
        Assert.Contains("other than node 0", splitReason);

        Dictionary<string, long> local = new(StringComparer.Ordinal) { ["N0"] = 136L };

        (bool localProof, string localReason) = Q4KResidencyPlacementInterop.EvaluateProof(
            requestedNodeIsStated: true, node: 0,
            affinityAttempt: new Q4KPlacementAttempt(true, "bound"), memoryPolicyAttempt: new Q4KPlacementAttempt(true, "MPOL_BIND"),
            firstTouchPages: 136L, repackedBytes: 557_056L, numaMapsReadable: true, pagesByNode: local);

        Assert.True(localProof); // full attribution to the asked node is what a strict arm demands...
        Assert.Contains("attributes all 136 counted pages", localReason); // ...and the reason states the numbers it checked.

        Dictionary<string, long> shortFirstTouch = new(StringComparer.Ordinal) { ["N0"] = 2L };

        (bool shortProof, string shortReason) = Q4KResidencyPlacementInterop.EvaluateProof(
            requestedNodeIsStated: true, node: 0,
            affinityAttempt: new Q4KPlacementAttempt(true, "bound"), memoryPolicyAttempt: new Q4KPlacementAttempt(true, "MPOL_BIND"),
            firstTouchPages: 8L, repackedBytes: 557_056L, numaMapsReadable: true, pagesByNode: shortFirstTouch);

        Assert.False(shortProof); // a copy whose block was not fully faulted from the preparing thread is not proven placed, whatever its counts look like.
        Assert.Contains("page windows", shortReason);
    }

    // ---------------------------------------------------------------- placement recording changes no byte of any output

    [Theory]
    [MemberData(nameof(MatrixSizesData))]
    public void PlacementRecordedCopy_AnswersExactlyWhatAnUnaskedCopyAnswers_AcrossPostures(int rows, int cols)
    {
        foreach (int count in new[] { 8, 16 })
        {
            (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 220_000 + count * rows, vectors: count);
            WeightRef weight = new(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K);

            // Reference arm: today's preparation (no ask) at the route's default chain grouping.
            using CpuBackend reference = OpenAvx2Only();
            Assert.Equal(IntegerDotPath.Avx2, reference.ResolvedIntegerDotPath); // the rung this route is stated for, forced so it holds on any machine

            using Q4KRepackedMatrix plainCopy = reference.PrepareDenseQ4KResidency(weight, weightsBudgetCapMegabytes: 1024);
            float[] expectedBatched = new float[count * rows];
            reference.GemvBatch(inputs, count, weight, plainCopy, expectedBatched);

            // Solo posture of the same route at its own stated crossover (width 1): one vector per call over a copy that backend prepared — batched equals per-vector-solo inside the route.
            using CpuBackend soloReference = OpenAvx2Only(statedWidth: 1);
            Assert.Equal(IntegerDotPath.Avx2, soloReference.ResolvedIntegerDotPath);

            using Q4KRepackedMatrix soloCopy = soloReference.PrepareDenseQ4KResidency(weight, weightsBudgetCapMegabytes: 1024);

            for (int v = 0; v < count; v++)
            {
                float[] expectedSlice = new float[rows];
                Array.Copy(expectedBatched, v * rows, expectedSlice, 0, rows);

                float[] solo = new float[rows];
                soloReference.GemvBatch(inputs.AsSpan(v * cols, cols), 1, weight, soloCopy, solo);

                BatchKernelTests.AssertBitsEqual(expectedSlice, solo, $"solo repacked read at {rows}x{cols} vector {count - v - 1}");
            }

            // Placement-recorded arm: same posture, ask attached — and its facts may not move a single output bit.
            using CpuBackend placed = OpenAvx2Only();
            using Q4KRepackedMatrix placedCopy = placed.PrepareDenseQ4KResidency(weight, weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.Passive);

            Assert.NotNull(placedCopy.PlacementFacts); // facts were recorded...
            BatchKernelTests.AssertBitsEqual(expectedBatched, RunAndReturn(placed, placedCopy, weight, inputs, count, rows), $"a placement-recorded repacked read at {rows}x{cols} count {count} must answer what an unasked copy answers");

            // Threaded posture of the recorded copy: forced tiny row blocks hand every row to a worker — same per-row walks of one shared block.
            using CpuBackend threaded = new(threads: 8, cpuFeatures: Avx2Only, tuning: new CpuKernelTuningOverrides { Q4KRepackedResidencyBatchWidth = 8, RowBlock = 1, ParallelRowThreshold = 1 });
            using Q4KRepackedMatrix threadedCopy = threaded.PrepareDenseQ4KResidency(weight, weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.HostAuto(requireProof: false));

            float[] actualThreaded = new float[count * rows];
            threaded.GemvBatch(inputs, count, weight, threadedCopy, actualThreaded);

            BatchKernelTests.AssertBitsEqual(expectedBatched, actualThreaded, $"threaded repacked read at {rows}x{cols} count {count} under a placement ask");
        }
    }

    // An engaged engine arm reads its recorded copy exactly as its explicit seam answers: the gate records facts without selecting anything.
    [Fact]
    public void PlacementRecordedCopy_InAnEngagedEngineArm_StillAnswersBitIdenticallyToTheExplicitRead()
    {
        const int rows = 300;
        const int cols = 1_024;
        const int count = 16;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 221_000, vectors: count);
        WeightRef weight = new(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K);

        using CpuBackend backend = OpenAvx2Only();
        using Q4KRepackedMatrix copy = backend.PrepareDenseQ4KResidency(weight, weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.Passive);

        float[] explicitRead = new float[count * rows];
        backend.GemvBatch(inputs, count, weight, copy, explicitRead);

        backend.EnableQ4KRepackedResidencyMeasurements(1024);

        float[] engagedOrdinary = new float[count * rows];
        backend.GemvBatch(inputs, count, weight, engagedOrdinary); // the ordinary overload resolves to that same recorded copy.

        BatchKernelTests.AssertBitsEqual(explicitRead, engagedOrdinary, "placement facts must not change what an engaged resident read answers");
    }

    [Fact]
    public void PlacementAsk_KeepsEveryExistingResidencyRefusalSemantics_Intact()
    {
        const int rows = 3_000; // over a one-megabyte ceiling by its own repacked cost: the budget refusal must still win, ask or no ask.
        const int cols = 1_024;

        (_, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q6_K, seed: 222_000, vectors: 8);

        using CpuBackend backend = OpenAvx2Only();

        Q4KRepackedResidencyException formatError = Assert.IsType<Q4KRepackedResidencyException>(Record.Exception(() =>
            backend.PrepareDenseQ4KResidency(new WeightRef(weights, new TensorShape([rows, cols]), QuantFormat.Q6_K), weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.HostAuto(requireProof: true))));

        Assert.Contains("stated for format Q4_K only", formatError.Message); // the ask changes nothing about which refusal answers first.
        Assert.Equal(0, backend.PreparedQ4KResidencyBytes);

        (_, byte[] q4kWeights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 223_000, vectors: 8);

        Q4KRepackedResidencyException overCapError = Assert.IsType<Q4KRepackedResidencyException>(Record.Exception(() =>
            backend.PrepareDenseQ4KResidency(new WeightRef(q4kWeights, new TensorShape([rows, cols]), QuantFormat.Q4_K), weightsBudgetCapMegabytes: 1, Q4KResidencyPlacementRequest.Stated(node: LinuxPlacementLane ? 0 : 5, requireProof: false))));

        Assert.Contains("repacked Q4_K residency refused", overCapError.Message); // budget arithmetic still names itself ahead of any placement wording.
        Assert.Contains("'weights.caps.dram_mb' ceiling of 1 megabytes", overCapError.Message);
        Assert.Equal(0, backend.PreparedQ4KResidencyBytes);

        using CpuBackend vnni = new(threads: 1, cpuFeatures: new CpuFeaturePosture(Avx2Available: true, AvxVnniAvailable: true));

        Q4KRepackedResidencyException rungError = Assert.IsType<Q4KRepackedResidencyException>(Record.Exception(() =>
            vnni.PrepareDenseQ4KResidency(new WeightRef(q4kWeights, new TensorShape([rows, cols]), QuantFormat.Q4_K), weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.HostAuto(requireProof: true))));

        Assert.Contains("AVX2 integer-dot rung only", rungError.Message); // a posture that cannot read the copy refuses before any placement ask is made.
        Assert.Equal(0, vnni.PreparedQ4KResidencyBytes);
    }

    [Fact]
    public void DisposedPlacementRecordedCopy_ReleasesItsBlock_AndFurtherReadsRefuse()
    {
        const int rows = 128;
        const int cols = 512;

        (float[] inputs, byte[] weights) = BatchKernelTests.CreateCase(rows, cols, QuantFormat.Q4_K, seed: 224_000, vectors: 8);
        WeightRef weight = new(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K);

        using CpuBackend backend = OpenAvx2Only();
        Q4KRepackedMatrix copy = backend.PrepareDenseQ4KResidency(weight, weightsBudgetCapMegabytes: 1024, Q4KResidencyPlacementRequest.Passive); // the anonymous-mapping path releases through munmap on Linux; this asserts both paths refuse after release.

        float[] outputs = new float[8 * rows];
        backend.GemvBatch(inputs, 8, weight, copy, outputs);

        copy.Dispose();
        Assert.False(copy.IsPrepared);

        Assert.IsType<ObjectDisposedException>(Record.Exception(() =>
            backend.GemvBatch(inputs, 8, new WeightRef(weights, new TensorShape([rows, cols]), QuantFormat.Q4_K), copy, outputs))); // a released block never reads freed or unmapped memory.
    }

    private static float[] RunAndReturn(CpuBackend backend, Q4KRepackedMatrix copy, WeightRef weight, float[] inputs, int count, int rows)
    {
        float[] outputs = new float[count * rows];
        backend.GemvBatch(inputs, count, weight, copy, outputs);
        return outputs;
    }

    public static TheoryData<int, int> MatrixSizesData()
    {
        TheoryData<int, int> data = [];
        foreach ((int rows, int cols) in MatrixSizes)
        {
            data.Add(rows, cols);
        }

        return data;
    }
}
