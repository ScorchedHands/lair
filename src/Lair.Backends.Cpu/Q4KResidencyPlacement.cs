using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Lair.Backends.Cpu;

/// <summary>
/// How a prepared repacked Q4_K copy was asked to be placed. This vocabulary is internal on purpose: nothing in any resolved posture, config
/// file, or host path states it — only an explicit measurement call (bench arm or test) names one of these modes when it prepares a copy through
/// <see cref="CpuBackend.PrepareDenseQ4KResidency(Lair.Contracts.WeightRef, long, Q4KResidencyPlacementRequest)"/>.
/// </summary>
internal enum Q4KResidencyNodeAskMode
{
    /// <summary>No placement measurement at all: today's preparation path, which records no facts and asks the kernel for nothing.</summary>
    None,

    /// <summary>Record what this host states about locality without asking it for any — no affinity ask, no memory-policy ask; first-touch traffic and host map page counts are read where they exist. Never carries a promotion claim.</summary>
    Passive,

    /// <summary>Ask for the node carrying this backend's resolved worker execution when sysfs states one: affinity plus an <c>MPOL_BIND</c> attempt beside first-touch discipline. A host that states no node records the refusal and measurement continues without proof.</summary>
    HostAuto,

    /// <summary>An explicit node id. A host whose per-node cpulists do not state that id refuses rather than measuring an unbound copy under a claimed ask.</summary>
    Stated,
}

/// <summary>
/// One placement ask handed to residency preparation: the mode above, the node id when the mode states one (-1 otherwise), and whether the caller
/// demands promotion proof. A strict demand beside a passive posture is refused as an impossible combination — locality that was never asked for
/// cannot be proven after the fact, so <see cref="RequireProof"/> only means something with a node ask attached to it.
/// </summary>
internal sealed record Q4KResidencyPlacementRequest(Q4KResidencyNodeAskMode Mode, int Node, bool RequireProof)
{
    public static Q4KResidencyPlacementRequest None { get; } = new(Q4KResidencyNodeAskMode.None, -1, false);

    public static Q4KResidencyPlacementRequest Passive { get; } = new(Q4KResidencyNodeAskMode.Passive, -1, false);

    public static Q4KResidencyPlacementRequest HostAuto(bool requireProof) => new(Q4KResidencyNodeAskMode.HostAuto, -1, requireProof);

    public static Q4KResidencyPlacementRequest Stated(int node, bool requireProof) => new(Q4KResidencyNodeAskMode.Stated, node, requireProof);
}

/// <summary>One placement ask and what the kernel actually did about it: applied plus its wording, or refused naming the errno. A measurement lane never claims locality this seam could not bind.</summary>
internal sealed record Q4KPlacementAttempt(bool Applied, string Description)
{
    public static Q4KPlacementAttempt NotRequested(string description) => new(false, description);

    /// <summary>The compact bench/report token for one attempt: <c>[applied:&lt;what&gt;]</c> or <c>[refused:&lt;why&gt;]</c>, with the not-requested posture spelled out.</summary>
    public string Describe() => Applied ? $"[applied:{Description}]" : Description.StartsWith("not requested", StringComparison.Ordinal) ? $"[{Description}]" : $"[refused:{Description}]";
}

/// <summary>
/// Everything a prepared repacked copy knows about its own page placement: what was asked for, whether the affinity and memory-policy attempts
/// landed (with the kernel's wording or errno beside each refusal), how many pages this lane first-touched across the resident block and how many
/// bytes that covers, what <c>/proc/self/numa_maps</c> attributes those addresses to — and the gate's own answer about whether any of it can carry
/// a promotion claim. Non-Linux hosts record <see cref="LinuxPrimitivesSupported"/> false with every attempt refused as unsupported and proof
/// unavailable: this seam reports no locality rather than pretending one.
/// </summary>
internal sealed record Q4KResidencyPlacementFacts(
    bool LinuxPrimitivesSupported,
    Q4KResidencyNodeAskMode Mode,
    int? RequestedNode,
    string NodeResolution,
    Q4KPlacementAttempt AffinityAttempt,
    Q4KPlacementAttempt MemoryPolicyAttempt,
    long FirstTouchBytes,
    int FirstTouchPages,
    bool NumaMapsReadable,
    IReadOnlyDictionary<string, long> PagesByNode,
    bool PromotionProofAvailable,
    string ProofReason)
{
    /// <summary>Compact fact tokens beside a repacked arm's tuning facts: node ask/apply state, both attempt statuses with errno where the kernel gave one, first-touch traffic, per-node page counts or the explicit unreadable posture, and the proof verdict.</summary>
    public string Describe() =>
        $"placement=[mode={Mode.ToString().ToLowerInvariant()} node_asked={(RequestedNode is int asked ? asked.ToString(CultureInfo.InvariantCulture) : "none")} node_resolution=[{NodeResolution}] affinity={AffinityAttempt.Describe()} mempolicy={MemoryPolicyAttempt.Describe()} first_touch_pages={FirstTouchPages} first_touch_bytes={FirstTouchBytes} pages_by_node={(NumaMapsReadable ? (PagesByNode.Count == 0 ? "none_counted" : string.Join(",", PagesByNode.OrderBy(pair => pair.Key, StringComparer.Ordinal).Select(pair => $"{pair.Key}={pair.Value.ToString(CultureInfo.InvariantCulture)}"))) : "unreadable")} promotion_proof={(PromotionProofAvailable ? "[yes:" : "[no:")}{ProofReason}]";
}

/// <summary>The placement gate's answer for a set of prepared copies: whether any resident-read promotion claim is available, and the exact reason it is not. Reporting only — this record never enables a route or changes what a pass runs.</summary>
internal sealed record Q4KPlacementPromotionClaim(bool Claimable, string Reason);

/// <summary>
/// The residency lane's own view of the Linux placement primitives: node cpulists read from sysfs (parsed through the same
/// <see cref="WorkerPlacement.ParseCpuList"/> seam auto worker placement uses), a calling-thread affinity ask that reports its errno, an optional
/// first-touch memory policy through the raw <c>set_mempolicy</c> syscall, a page-window first-touch pass over one resident block, and per-node page
/// counts read back off <c>/proc/self/numa_maps</c>. It is deliberately CPU-assembly-local: this assembly references only Contracts, so reaching
/// the loader's measurement interop from here would invert the dependency graph, and unlike that lane these calls report errno because a placement
/// fact without its refusal reason is not a fact. Nothing here emulates a platform — non-Linux hosts see <see cref="Supported"/> false, every ask
/// refused as unsupported, and no proof claim; nothing reserves huge pages, lowers a sysctl, or moves an already-faulted page.
/// </summary>
internal static unsafe class Q4KResidencyPlacementInterop
{
    /// <summary>The page granularity this seam first-touches and counts: the kernel's own base page size on x86-64.</summary>
    public const int PageSize = 4096;

    private const long SysSetMempolicy = 238; // x86-64 asm/unistd_64.h value for set_mempolicy (get_mempolicy is 239) — glibc carries no wrapper for the NUMA policy calls, so this lane reaches them through libc's own syscall(), exactly as the loader's measurement lane does.
    private const int MemPolicyDefault = 0;
    private const int MemPolicyBind = 2;

    /// <summary>Whether these primitives exist on this host at all.</summary>
    public static bool Supported => OperatingSystem.IsLinux();

    /// <summary>The NUMA nodes this host states, each with the processor ids its own cpulist names — read from sysfs, empty when the tree cannot be enumerated (which reads as "this host states no topology", never as a single-node claim).</summary>
    public static List<(int Node, SortedSet<int> Processors)> DetectNodeProcessorSets()
    {
        List<(int Node, SortedSet<int> Processors)> nodes = [];

        const string nodeRoot = "/sys/devices/system/node";
        if (!Supported || !Directory.Exists(nodeRoot))
        {
            return nodes;
        }

        foreach (string directory in Directory.GetDirectories(nodeRoot, "node*").OrderBy(path => path, StringComparer.Ordinal))
        {
            string name = Path.GetFileName(directory);

            if (!int.TryParse(name["node".Length..], NumberStyles.Integer, CultureInfo.InvariantCulture, out int nodeIndex) || nodeIndex < 0)
            {
                continue; // "possible", "online" and friends describe topology files, not a node directory with a cpulist
            }

            SortedSet<int>? processors = WorkerPlacement.ParseCpuList(ReadSysfsText(Path.Combine(directory, "cpulist")));
            if (processors is null or { Count: 0 })
            {
                continue; // this node's list unreadable or empty: it states no membership rather than claiming a wrong one
            }

            nodes.Add((nodeIndex, processors));
        }

        return nodes;
    }

    /// <summary>
    /// The node carrying this backend's resolved worker execution: the lowest NUMA index among the physical cores
    /// <see cref="WorkerPlacement.Select"/> would place this quota onto (the same node-local-first rule auto placement applies). Null when the host
    /// states no topology or no selected core carries a stated node — callers record that as an unresolved ask rather than guessing node 0.
    /// </summary>
    public static (int? Node, string Resolution) ResolveHostAutoNode(int workerQuota)
    {
        if (!Supported)
        {
            return (null, "no Linux placement lane on this host family");
        }

        CpuPlacementTopology? posture = WorkerPlacement.DetectLinuxPosture();
        if (posture is null || !posture.IsResolvable)
        {
            return (null, "sysfs stated no worker topology to resolve a node from");
        }

        PlacementSelection selection = WorkerPlacement.Select(posture.Cores, posture.AllowedProcessorIds, workerQuota);
        if (!selection.IsResolved)
        {
            return (null, $"this host's cores cannot express a quota of {workerQuota.ToString(CultureInfo.InvariantCulture)} inside its allowed processor set");
        }

        int? lowestNode = null;
        foreach (PhysicalCore core in posture.Cores)
        {
            if (core.NodeIndex < 0 || !selection.ProcessorIds.Contains(core.PrimaryId))
            {
                continue; // an unattributed core states no node, and a core whose primary was not selected says nothing about where workers run
            }

            if (lowestNode is null || core.NodeIndex < lowestNode)
            {
                lowestNode = core.NodeIndex;
            }
        }

        return lowestNode is int node
            ? (node, $"resolved from worker placement: quota {workerQuota.ToString(CultureInfo.InvariantCulture)} onto node {node.ToString(CultureInfo.InvariantCulture)} cores")
            : (null, "the selected cores carry no sysfs-stated NUMA node");
    }

    /// <summary>Bind the calling thread to one node's processor set through libc sched_setaffinity (pid 0 — the calling thread exactly as sched_setaffinity(2) documents it). The kernel's errno is reported on refusal rather than guessed away.</summary>
    public static Q4KPlacementAttempt BindCurrentThreadToNode(SortedSet<int> processors, int node)
    {
        if (!Supported)
        {
            return Q4KPlacementAttempt.NotRequested("affinity placement exists on Linux hosts only");
        }

        if (processors.Count == 0)
        {
            return new Q4KPlacementAttempt(false, $"node {node.ToString(CultureInfo.InvariantCulture)} states no processor ids to bind this thread to");
        }

        // Multi-word cpu_set_t sized for this host's possible cpus, not merely the node list it binds to: a node cpulist can name ids past group zero (the lab host's do), and a mask narrower than the kernel's own cpumask is refused rather than accepted. This lane hands that exact layout to sched_setaffinity and keeps the errno.
        int bytes = AffinityCpuSetByteLength(processors.Max);

        byte[] cpuSet = new byte[bytes];
        foreach (int id in processors)
        {
            cpuSet[id / 8] |= (byte)(1 << (id % 8)); // little-endian bit placement: bit i of byte b names processor id b*8+i, the exact cpu_set_t layout.
        }

        if (SchedSetAffinity(0, (nuint)bytes, cpuSet) != 0)
        {
            return new Q4KPlacementAttempt(false, $"sched_setaffinity to node {node.ToString(CultureInfo.InvariantCulture)} processor set '{FormatIdRange(processors)}' failed: errno={Marshal.GetLastPInvokeError().ToString(CultureInfo.InvariantCulture)}");
        }

        return new Q4KPlacementAttempt(true, $"calling thread bound to node {node.ToString(CultureInfo.InvariantCulture)} processor set '{FormatIdRange(processors)}'");
    }

    /// <summary>Ask the kernel to place this thread's future anonymous pages on one node (<c>MPOL_BIND</c>). A refused ask is reported with its errno: first-touch discipline beside an affinity binding stays the fallback either way.</summary>
    public static Q4KPlacementAttempt TryBindMemoryPolicyToNode(int node)
    {
        if (!Supported)
        {
            return Q4KPlacementAttempt.NotRequested("memory policy placement exists on Linux hosts only");
        }

        nuint[] nodemask = new nuint[Math.Max(1, node / 64 + 1)]; // one 64-bit word per eight nodes: this lane binds a single id it read out of sysfs.
        nodemask[node / 64] |= (nuint)1 << (node % 64);

        if (SyscallBindPolicy(SysSetMempolicy, MemPolicyBind, nodemask, node + 2) != 0) // maxnode is one past the highest bit set: exactly what set_mempolicy(2) documents.
        {
            return new Q4KPlacementAttempt(false, $"set_mempolicy(MPOL_BIND) to node {node.ToString(CultureInfo.InvariantCulture)} failed: errno={Marshal.GetLastPInvokeError().ToString(CultureInfo.InvariantCulture)}");
        }

        return new Q4KPlacementAttempt(true, $"memory policy bound to node {node.ToString(CultureInfo.InvariantCulture)}: this thread's future anonymous pages land there first");
    }

    /// <summary>Reset the calling thread's memory policy so a later arm starts from the kernel default rather than inheriting an earlier binding.</summary>
    public static Q4KPlacementAttempt ClearMemoryPolicy()
    {
        if (!Supported)
        {
            return Q4KPlacementAttempt.NotRequested("memory policy placement exists on Linux hosts only");
        }

        return SyscallDefaultPolicy(SysSetMempolicy, MemPolicyDefault, nint.Zero, 0) == 0
            ? new Q4KPlacementAttempt(true, "memory policy reset to the kernel default")
            : new Q4KPlacementAttempt(false, $"set_mempolicy(MPOL_DEFAULT) failed: errno={Marshal.GetLastPInvokeError().ToString(CultureInfo.InvariantCulture)}");
    }

    /// <summary>Read the calling thread's current processor mask before a placement ask binds it. The returned bytes are exactly what RestoreCurrentThreadProcessorMask hands back to sched_setaffinity(2), so worker threads created after preparation inherit the host posture rather than this seam's temporary bind.</summary>
    public static (byte[] Mask, int ByteLength)? GetCurrentThreadProcessorMask(int maxKnownProcessorId)
    {
        if (!Supported)
        {
            return null;
        }

        int bytes = AffinityCpuSetByteLength(maxKnownProcessorId); // a cpu_set_t must cover every id this host can name: node cpulists, logical ids above Environment.ProcessorCount, and the kernel's own possible-cpu width all matter here.
        byte[] mask = new byte[bytes];

        return SchedGetAffinity(0, (nuint)bytes, mask) >= 0 ? (mask, bytes) : null; // unreadable affinity is reported by the caller as a missing restore rather than guessed from an empty mask.
    }

    /// <summary>Restore a saved calling-thread processor mask after first-touch placement has already faulted the resident block.</summary>
    public static Q4KPlacementAttempt RestoreCurrentThreadProcessorMask(byte[] mask, int byteLength)
    {
        if (!Supported)
        {
            return Q4KPlacementAttempt.NotRequested("affinity restoration exists on Linux hosts only");
        }

        if (SchedSetAffinity(0, checked((nuint)byteLength), mask) != 0)
        {
            return new Q4KPlacementAttempt(false, $"sched_setaffinity restore failed: errno={Marshal.GetLastPInvokeError().ToString(CultureInfo.InvariantCulture)}");
        }

        return new Q4KPlacementAttempt(true, "preparing-thread affinity restored to the host's prior mask after first-touch placement");
    }

    /// <summary>Map an anonymous private range for a placement-proven resident block. A dedicated VMA is what makes per-node attribution honest: a block allocated through libc's heap shares its mapping with unrelated data, and numa_maps counts would then describe that whole region rather than this copy. MAP_FAILED comes back as 0 beside the errno the kernel reported.</summary>
    public static (nint Base, string Error) MapAnonymousResidency(long bytes)
    {
        if (!Supported)
        {
            return (0, "anonymous mapping placement exists on Linux hosts only");
        }

        nint baseAddress = Mmap(nint.Zero, checked((nuint)bytes), ProtRead | ProtWrite, MapPrivate | MapAnonymous, -1, 0);

        // MAP_FAILED is (void*)-1: reported as no block plus the kernel's reason rather than retried through some other allocator by this seam.
        return baseAddress == 0 || baseAddress == -1
            ? (0, $"mmap(MAP_PRIVATE|MAP_ANONYMOUS {bytes.ToString(CultureInfo.InvariantCulture)} bytes) failed: errno={Marshal.GetLastPInvokeError().ToString(CultureInfo.InvariantCulture)}")
            : (baseAddress, string.Empty);
    }

    /// <summary>Release a residency range this seam mapped. A failed unmap is reported rather than thrown out of a dispose path.</summary>
    public static bool Unmap(nint baseAddress, nuint length) => MunmapCall(baseAddress, length) == 0;

    /// <summary>Touch one byte per page window across the resident block from the calling thread: first-touch placement decides which node each faulted page lands on. Returns 0 (and touches nothing) where this host family has no NUMA policy lane.</summary>
    public static long FirstTouchPages(byte* baseAddress, long length)
    {
        if (!Supported || length <= 0 || baseAddress is null)
        {
            return 0L;
        }

        long touched = 0;

        for (long offset = 0; offset < length; offset += PageSize)
        {
            byte* address = baseAddress + offset; // the read-then-write is the fault: an untouched anonymous page has no physical frame and no home node yet, so the store must stay visible to the JIT or first-touch attribution would describe pages this lane never touched.
            byte landing = *address; // read what the fault would land, then store it back through a volatile write so no JIT pass can drop the touch.

            System.Threading.Volatile.Write(ref Unsafe.AsRef<byte>(address), landing);
            touched++;
        }

        return touched;
    }

    /// <summary>Per-node kernel page counts for one address range, read off <c>/proc/self/numa_maps</c>. The readable flag distinguishes "this host reported none" from "this host could not be asked", and only entries that begin inside the range are attributed.</summary>
    public static (bool Readable, int EntryCount, Dictionary<string, long> PagesByNode) ReadPageMaps(nint baseAddress, long length)
    {
        Dictionary<string, long> pagesByNode = new(StringComparer.Ordinal);

        if (!Supported || length <= 0 || baseAddress == 0)
        {
            return (false, 0, pagesByNode); // no host maps lane here: the caller records pages_by_node=unreadable rather than an empty-but-read posture.
        }

        ulong start = (ulong)(nuint)baseAddress;
        ulong end = start + checked((ulong)length);
        int entries = 0;

        try
        {
            foreach (string line in File.ReadLines("/proc/self/numa_maps"))
            {
                int space = line.IndexOf(' ');

                if (space <= 0 || !ulong.TryParse(line.AsSpan(0, space), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out ulong entryStart))
                {
                    continue; // numa_maps lines carry only the VMA start address: attribution matches entries that begin inside this block.
                }

                if (entryStart >= end)
                {
                    break; // entries are ascending by address: everything after is past this copy.
                }

                if (entryStart < start)
                {
                    continue;
                }

                entries++;

                foreach (string field in line.Substring(space + 1).Split(' ', StringSplitOptions.RemoveEmptyEntries))
                {
                    int equals = field.IndexOf('=');

                    // Skip the VMA's own policy/mode fields ("mapped=", "anon=", "dirty=", "prefer", …) and count only per-node page attributions.
                    if (field.Length < 2 || field[0] != 'N' || !char.IsDigit(field[1]) || equals <= 0 ||
                        !long.TryParse(field.AsSpan(equals + 1), NumberStyles.Integer, CultureInfo.InvariantCulture, out long pages))
                    {
                        continue; // a non-node field carries no page attribution for this copy.
                    }

                    string nodeName = field[..equals]; // N0=…, N1=…: kernel page counts per node for this range piece.
                    pagesByNode.TryGetValue(nodeName, out long seen);
                    pagesByNode[nodeName] = seen + pages;
                }
            }
        }
        catch (IOException)
        {
            return (false, 0, new Dictionary<string, long>(StringComparer.Ordinal)); // unreadable maps: the caller reports the absence explicitly rather than claiming zero locality.
        }

        return (true, entries, pagesByNode);
    }

    /// <summary>
    /// The gate's own rule for whether a prepared copy can carry a promotion claim, stated in one place so preparation-time strict refusal and the
    /// reporting surface never disagree: Linux primitives present, a node actually asked for, both placement attempts applied, this lane having
    /// faulted every page window of the resident block from that thread, and <c>numa_maps</c> attributing counted pages to that node alone. Every
    /// unmet condition is named in the answer — a refusal that hides half its reasons would read as a partial proof. Nothing here claims throughput:
    /// proven locality still waits for committed target-host evidence before it can promote anything.
    /// </summary>
    public static (bool Proof, string Reason) EvaluateProof(
        bool requestedNodeIsStated,
        int? node,
        Q4KPlacementAttempt affinityAttempt,
        Q4KPlacementAttempt memoryPolicyAttempt,
        long firstTouchPages,
        long repackedBytes,
        bool numaMapsReadable,
        IReadOnlyDictionary<string, long> pagesByNode)
    {
        List<string> unmet = [];

        if (!Supported)
        {
            unmet.Add("no Linux placement primitives on this host family: sched_setaffinity, set_mempolicy, first-touch policy placement and /proc/self/numa_maps exist on Linux measurement lanes only, so node-local residency cannot be proven here and no promotion claim is possible");
        }

        int? requested = node;

        if (!requestedNodeIsStated || requested is null)
        {
            unmet.Add("no node was asked for: passive facts record what a host stated without asking it to place anything, which carries no locality proof");
        }
        else
        {
            string nodeName = $"N{requested.Value.ToString(CultureInfo.InvariantCulture)}";

            if (!affinityAttempt.Applied)
            {
                unmet.Add($"worker-execution affinity onto node {requested.Value.ToString(CultureInfo.InvariantCulture)} was refused: {affinityAttempt.Description}");
            }

            if (!memoryPolicyAttempt.Applied)
            {
                unmet.Add($"first-touch memory policy for node {requested.Value.ToString(CultureInfo.InvariantCulture)} was refused: {memoryPolicyAttempt.Description}");
            }

            long neededPages = (repackedBytes + PageSize - 1) / PageSize;
            if (firstTouchPages < neededPages)
            {
                unmet.Add($"this lane faulted {firstTouchPages.ToString(CultureInfo.InvariantCulture)} page windows against the {neededPages.ToString(CultureInfo.InvariantCulture)} this resident block needs, so its pages are not all placed by a first-touch under this thread's policy");
            }

            if (!numaMapsReadable)
            {
                unmet.Add("pages_by_node=unreadable: /proc/self/numa_maps could not be read on this host, so per-node page locality stays unproven rather than assumed from the asks alone");
            }
            else
            {
                long counted = 0;
                foreach (long pages in pagesByNode.Values)
                {
                    counted += pages;
                }

                if (counted == 0)
                {
                    unmet.Add("/proc/self/numa_maps reported no pages for this copy's address range, so its placement is unattributed");
                }
                else
                {
                    long elsewhere = 0;
                    foreach ((string name, long pages) in pagesByNode)
                    {
                        if (!string.Equals(name, nodeName, StringComparison.Ordinal))
                        {
                            elsewhere += pages;
                        }
                    }

                    if (elsewhere > 0)
                    {
                        unmet.Add($"/proc/self/numa_maps attributes {elsewhere.ToString(CultureInfo.InvariantCulture)} of the {counted.ToString(CultureInfo.InvariantCulture)} counted pages to nodes other than node {requested.Value.ToString(CultureInfo.InvariantCulture)}, so this copy is not node-local");
                    }
                }
            }
        }

        if (unmet.Count > 0)
        {
            return (false, string.Join("; ", unmet));
        }

        long onNode = pagesByNode.TryGetValue($"N{requested!.Value.ToString(CultureInfo.InvariantCulture)}", out long own) ? own : 0;
        return (true, $"/proc/self/numa_maps attributes all {onNode.ToString(CultureInfo.InvariantCulture)} counted pages of this resident block to node {requested.Value.ToString(CultureInfo.InvariantCulture)}, bound by affinity and MPOL_BIND with first-touch from the preparing thread");
    }

    private const int ProtRead = 0x1;
    private const int ProtWrite = 0x2;
    private const int MapPrivate = 0x2;
    private const int MapAnonymous = 0x20; // MAP_ANONYMOUS on Linux/x86-64: bytes come from the process, not a file.

    private static string FormatIdRange(SortedSet<int> processors) =>
        processors.Count == 0 ? "empty" : $"{processors.Min.ToString(CultureInfo.InvariantCulture)}-{processors.Max.ToString(CultureInfo.InvariantCulture)} ({processors.Count.ToString(CultureInfo.InvariantCulture)} ids)";

    /// <summary>cpu_set_t byte length for an affinity ask on this host: at least 1024 bytes and wide enough for every id /sys/devices/system/cpu/possible names, falling back to Environment.ProcessorCount when that file is unreadable. A mask narrower than the kernel's own cpumask makes sched_getaffinity refuse, which would cost a preparing-thread restore without any errno reaching the caller, so a node cpulist max alone is never trusted.</summary>
    private static int AffinityCpuSetByteLength(int knownProcessorId)
    {
        SortedSet<int>? possible = WorkerPlacement.ParseCpuList(ReadSysfsText("/sys/devices/system/cpu/possible"));
        int highest = Math.Max(Math.Max(knownProcessorId, Environment.ProcessorCount - 1), possible is not null && possible.Count > 0 ? possible.Max : 0);

        return Math.Max(1024, (highest / 8) + 1);
    }

    private static string? ReadSysfsText(string path)
    {
        try
        {
            if (!File.Exists(path))
            {
                return null;
            }

            foreach (string line in File.ReadLines(path))
            {
                return line.Trim(); // sysfs carries these facts on one short line
            }

            return null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return null; // a container that cannot read topology files reads as unreadable, never as an error a measurement lane crashes on
        }
    }

    [DllImport("libc", EntryPoint = "mmap", SetLastError = true)]
    private static extern nint Mmap(nint addr, nuint length, int prot, int flags, int fd, long offset);

    [DllImport("libc", EntryPoint = "munmap", SetLastError = true)]
    private static extern int MunmapCall(nint addr, nuint length);

    // syscall(2) has no fixed signature; these two call shapes are what this seam ever asks of it.
    [DllImport("libc", EntryPoint = "syscall", SetLastError = true)]
    private static extern long SyscallBindPolicy(long number, int mode, nuint[] nodemask, int maxnode);

    [DllImport("libc", EntryPoint = "syscall", SetLastError = true)]
    private static extern long SyscallDefaultPolicy(long number, int mode, nint nodemask, int maxnode);

    // The residency lane's own affinity ask: the same libc call ThreadAffinity applies for worker pinning, but reporting its errno because a placement fact without its refusal reason is not a fact.
    [DllImport("libc", EntryPoint = "sched_setaffinity", SetLastError = true)]
    private static extern int SchedSetAffinity(int pid, nuint cpusetsize, byte[] cpuSet);

    [DllImport("libc", EntryPoint = "sched_getaffinity", SetLastError = true)]
    private static extern int SchedGetAffinity(int pid, nuint cpusetsize, byte[] cpuSet);
}
