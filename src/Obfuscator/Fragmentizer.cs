// fragmentize subcommand — IL fragment extractor (thesis §2.2).
//
// For each method of a .NET assembly it builds the method CFG (basic blocks,
// edges, back-edges), segments the method into fragments per Algorithm 2.1
// (§2.2.2), and for every fragment emits a JSON descriptor carrying:
//   - the raw feature vector f1..f12 of Table 2.1 (§2.2.3), NOT normalized:
//     formula 2.17 needs a training-set max/mu/sigma that does not exist at
//     single-assembly extraction time, so normalization is deferred to training;
//   - the block indices the fragment spans (its slice of the method CFG);
//   - the token sequence over the 3-level IL vocabulary (§2.2.5), with the true
//     length and a truncation flag (L_max is a parameter, not a frozen constant);
//   - the segmentation type (one of six, §2.2.2) AND, separately, the template
//     label tau in Lambda (one of seven, formula 2.18) — different taxonomies.
//
// Output: one JSON document { assembly, params, methods:[ { cfg, fragments } ] }.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using Mono.Cecil;
using Mono.Cecil.Cil;

static class Fragmentizer
{
    // ---- tunables (mirror the thesis defaults) ----
    const int DefaultK = 8;         // short-method threshold (§2.2.2)
    const int DefaultLMax = 128;    // token sequence length (§2.2.5) — parameter, not final
    const int ThetaCall = 2;        // API-call template threshold (formula 2.18)

    public static int Run(string input, string output, bool aggressive, int k, int lmax)
    {
        using var asm = AssemblyDefinition.ReadAssembly(input);
        var methods = new List<MethodDesc>();

        foreach (var type in AllTypes(asm.MainModule))
            foreach (var m in type.Methods)
            {
                if (!m.HasBody || m.Body.Instructions.Count == 0) continue;
                methods.Add(BuildMethod(m, aggressive, k, lmax));
            }

        var doc = new
        {
            assembly = Path.GetFileName(input),
            @params = new { k, lmax, aggressive, thetaCall = ThetaCall },
            methodCount = methods.Count,
            fragmentCount = methods.Sum(mm => mm.fragments.Count),
            methods
        };

        var opts = new JsonSerializerOptions
        {
            WriteIndented = true,
            DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        };
        File.WriteAllText(output, JsonSerializer.Serialize(doc, opts));
        Console.WriteLine($"FRAGMENTIZE methods={doc.methodCount} fragments={doc.fragmentCount} out={Path.GetFileName(output)}");
        return 0;
    }

    // ---- per-method: CFG + segmentation + descriptors ----

    static MethodDesc BuildMethod(MethodDefinition m, bool aggressive, int k, int lmax)
    {
        var body = m.Body;
        var instrs = body.Instructions.ToList();
        var blocks = Cfg.BuildBlocks(instrs);
        var offsetToBlock = new Dictionary<int, int>();
        foreach (var b in blocks)
            foreach (var ins in b.Instrs) offsetToBlock[ins.Offset] = b.Index;

        var (edges, backEdges) = BuildEdges(blocks, offsetToBlock);
        var loopDepth = LoopDepth(blocks, backEdges);      // per-block loop nesting
        bool methodHasEh = body.HasExceptionHandlers;

        // segmentation (Algorithm 2.1)
        var fragments = new List<FragmentDesc>();
        var ehBlocks = ExceptionBlocks(body, offsetToBlock); // block index -> region kind

        if (instrs.Count <= k && !methodHasEh)
        {
            // rule 3: whole method as one fragment
            fragments.Add(MakeFragment(m, "method", blocks, loopDepth, ehBlocks, lmax, 0));
        }
        else
        {
            if (aggressive)
            {
                // aggressive mode: merge blocks of the same natural loop into a loop-region
                // fragment; the rest stay as basic blocks. Exception blocks handled below.
                var claimed = new HashSet<int>();
                int fi = 0;
                foreach (var be in backEdges)
                {
                    var loopBlocks = NaturalLoop(blocks, be).Where(bi => !ehBlocks.ContainsKey(bi)).ToList();
                    if (loopBlocks.Count == 0) continue;
                    foreach (var bi in loopBlocks) claimed.Add(bi);
                    fragments.Add(MakeFragment(m, "loop-region", blocks, loopDepth, ehBlocks, lmax, fi++, loopBlocks));
                }
                foreach (var b in blocks)
                {
                    if (claimed.Contains(b.Index) || ehBlocks.ContainsKey(b.Index)) continue;
                    fragments.Add(MakeFragment(m, SegTypeOf(b, ehBlocks), blocks, loopDepth, ehBlocks, lmax, fi++, new List<int> { b.Index }));
                }
            }
            else
            {
                // default mode: one fragment per basic block
                int fi = 0;
                foreach (var b in blocks)
                {
                    if (ehBlocks.ContainsKey(b.Index)) continue; // emitted below as exception fragments
                    fragments.Add(MakeFragment(m, SegTypeOf(b, ehBlocks), blocks, loopDepth, ehBlocks, lmax, fi++, new List<int> { b.Index }));
                }
            }

            // exception regions: group blocks of each try/handler/filter into one fragment
            foreach (var grp in ehBlocks.GroupBy(kv => kv.Value).OrderBy(g => g.Key))
            {
                var idxs = grp.Select(kv => kv.Key).OrderBy(i => i).ToList();
                fragments.Add(MakeFragment(m, "exception-region", blocks, loopDepth, ehBlocks, lmax, fragments.Count, idxs));
            }
        }

        return new MethodDesc
        {
            method = FullMethodName(m),
            instructionCount = instrs.Count,
            hasExceptionHandling = methodHasEh,
            cfg = new CfgDesc
            {
                blocks = blocks.Select(b => new BlockDesc
                {
                    index = b.Index,
                    ilStart = b.IlStart,
                    ilEnd = b.IlEnd,
                    instrCount = b.Instrs.Count,
                    loopDepth = loopDepth[b.Index]
                }).ToList(),
                edges = edges.Select(e => new[] { e.Item1, e.Item2 }).ToList(),
                backEdges = backEdges.Select(e => new[] { e.Item1, e.Item2 }).ToList(),
                dfgEdges = ComputeDfgEdges(m, blocks, edges, backEdges)
            },
            fragments = fragments
        };
    }

    // ---- CFG edges + back-edge detection (Algorithm 2.1 step 1) ----

    static (List<(int, int)> edges, List<(int, int)> back) BuildEdges(
        List<Cfg.Block> blocks, Dictionary<int, int> offsetToBlock)
    {
        var edges = new List<(int, int)>();
        var back = new List<(int, int)>();
        for (int bi = 0; bi < blocks.Count; bi++)
        {
            var b = blocks[bi];
            var last = b.Instrs[^1];
            var fc = last.OpCode.FlowControl;

            void AddEdge(int from, Instruction target)
            {
                if (!offsetToBlock.TryGetValue(target.Offset, out int to)) return;
                edges.Add((from, to));
                // backward branch: target lies at or before the branching instruction
                if (target.Offset <= last.Offset) back.Add((from, to));
            }

            if (fc == FlowControl.Branch)
            {
                foreach (var t in Cfg.Targets(last)) AddEdge(bi, t);
            }
            else if (fc == FlowControl.Cond_Branch)
            {
                foreach (var t in Cfg.Targets(last)) AddEdge(bi, t);
                if (bi + 1 < blocks.Count) edges.Add((bi, bi + 1)); // fallthrough (not back)
            }
            else if (fc == FlowControl.Return || fc == FlowControl.Throw)
            {
                // no successor
            }
            else
            {
                if (bi + 1 < blocks.Count) edges.Add((bi, bi + 1)); // fallthrough
            }
        }
        return (edges, back);
    }

    // ---- block-level reachable def-use over locals + arguments (spec §2, additive) ----
    // Slot key = (kind, physicalIndex): kind 0 = local, kind 1 = argument (this-inclusive physical
    // index). Fields are EXCLUDED (block-level field def-use is unsound under aliasing).
    static List<int[]> ComputeDfgEdges(MethodDefinition m, List<Cfg.Block> blocks,
        List<(int, int)> edges, List<(int, int)> back)
    {
        int n = blocks.Count;
        int argBase = m.HasThis ? 1 : 0;
        var defs = new List<HashSet<(int, int)>>(n);
        var uses = new List<HashSet<(int, int)>>(n);
        foreach (var b in blocks)
        {
            var d = new HashSet<(int, int)>();
            var u = new HashSet<(int, int)>();
            foreach (var ins in b.Instrs) ClassifySlot(ins, argBase, d, u);
            defs.Add(d); uses.Add(u);
        }
        // synthetic def at entry (block 0) of every ARG slot used anywhere (args defined at method entry)
        if (n > 0)
            foreach (var uset in uses)
                foreach (var s in uset)
                    if (s.Item1 == 1) defs[0].Add(s);

        var reach = Reachability(n, edges, back);   // reach[a] includes a
        var result = new HashSet<(int, int)>();
        for (int a = 0; a < n; a++)
            foreach (var b in reach[a])
                foreach (var s in defs[a])
                    if (uses[b].Contains(s)) { result.Add((a, b)); break; }
        return result.OrderBy(e => e.Item1).ThenBy(e => e.Item2)
                     .Select(e => new[] { e.Item1, e.Item2 }).ToList();
    }

    // Directed reachability over edges ∪ backEdges; reach[a] includes a (a block reaches itself, so a
    // slot defined and used in the same block surfaces as a self-edge — a known block-granularity
    // simplification for use-before-def / loop-carried slots).
    static List<HashSet<int>> Reachability(int n, List<(int, int)> edges, List<(int, int)> back)
    {
        var succ = new List<HashSet<int>>(n);
        for (int i = 0; i < n; i++) succ.Add(new HashSet<int>());
        foreach (var (f, t) in edges) succ[f].Add(t);
        foreach (var (f, t) in back) succ[f].Add(t);
        var reach = new List<HashSet<int>>(n);
        for (int s = 0; s < n; s++)
        {
            var seen = new HashSet<int> { s };
            var stack = new Stack<int>();
            stack.Push(s);
            while (stack.Count > 0)
            {
                int u = stack.Pop();
                foreach (var v in succ[u]) if (seen.Add(v)) stack.Push(v);
            }
            reach.Add(seen);
        }
        return reach;
    }

    // classify one instruction's slot def/use. argBase = (HasThis ? 1 : 0), so operand-form arg
    // indices become this-inclusive physical indices matching the ldarg.0..3 short forms.
    static void ClassifySlot(Instruction ins, int argBase,
        HashSet<(int, int)> defs, HashSet<(int, int)> uses)
    {
        switch (ins.OpCode.Code)
        {
            // ---- locals ----
            case Code.Stloc_0: defs.Add((0, 0)); break;
            case Code.Stloc_1: defs.Add((0, 1)); break;
            case Code.Stloc_2: defs.Add((0, 2)); break;
            case Code.Stloc_3: defs.Add((0, 3)); break;
            case Code.Stloc:
            case Code.Stloc_S: defs.Add((0, ((VariableDefinition)ins.Operand).Index)); break;

            case Code.Ldloc_0: uses.Add((0, 0)); break;
            case Code.Ldloc_1: uses.Add((0, 1)); break;
            case Code.Ldloc_2: uses.Add((0, 2)); break;
            case Code.Ldloc_3: uses.Add((0, 3)); break;
            case Code.Ldloc:
            case Code.Ldloc_S: uses.Add((0, ((VariableDefinition)ins.Operand).Index)); break;

            case Code.Ldloca:
            case Code.Ldloca_S:
            {
                int i = ((VariableDefinition)ins.Operand).Index;
                defs.Add((0, i)); uses.Add((0, i)); break;   // address-taken: conservative def+use
            }

            // ---- arguments (physical, this-inclusive index) ----
            case Code.Ldarg_0: uses.Add((1, 0)); break;
            case Code.Ldarg_1: uses.Add((1, 1)); break;
            case Code.Ldarg_2: uses.Add((1, 2)); break;
            case Code.Ldarg_3: uses.Add((1, 3)); break;
            case Code.Ldarg:
            case Code.Ldarg_S: uses.Add((1, ((ParameterDefinition)ins.Operand).Index + argBase)); break;

            case Code.Starg:
            case Code.Starg_S: defs.Add((1, ((ParameterDefinition)ins.Operand).Index + argBase)); break;

            case Code.Ldarga:
            case Code.Ldarga_S:
            {
                int i = ((ParameterDefinition)ins.Operand).Index + argBase;
                defs.Add((1, i)); uses.Add((1, i)); break;   // address-taken: conservative def+use
            }
        }
    }

    // natural loop of a back-edge (from -> to): blocks whose IL range lies within
    // [to.IlStart, from.IlEnd] — sufficient for the reducible CFGs the C# compiler emits.
    static List<int> NaturalLoop(List<Cfg.Block> blocks, (int from, int to) be)
    {
        int lo = blocks[be.to].IlStart, hi = blocks[be.from].IlEnd;
        return blocks.Where(b => b.IlStart >= lo && b.IlStart <= hi).Select(b => b.Index).ToList();
    }

    static int[] LoopDepth(List<Cfg.Block> blocks, List<(int, int)> back)
    {
        var depth = new int[blocks.Count];
        foreach (var be in back)
            foreach (var bi in NaturalLoop(blocks, be)) depth[bi]++;
        return depth;
    }

    // ---- exception regions: block index -> region id (§2.2.2 step 2) ----

    static Dictionary<int, int> ExceptionBlocks(MethodBody body, Dictionary<int, int> offsetToBlock)
    {
        var map = new Dictionary<int, int>();
        int region = 0;
        foreach (var eh in body.ExceptionHandlers)
        {
            void Mark(Instruction? start, Instruction? end)
            {
                if (start == null) return;
                int lo = start.Offset, hi = end?.Offset ?? int.MaxValue;
                foreach (var kv in offsetToBlock)
                    if (kv.Key >= lo && kv.Key < hi) map[kv.Value] = region;
            }
            Mark(eh.TryStart, eh.TryEnd);
            Mark(eh.HandlerStart, eh.HandlerEnd);
            Mark(eh.FilterStart, eh.HandlerStart);
            region++;
        }
        return map;
    }

    // ---- fragment descriptor: features + tokens + template ----

    static FragmentDesc MakeFragment(MethodDefinition m, string segType, List<Cfg.Block> blocks,
        int[] loopDepth, Dictionary<int, int> ehBlocks, int lmax, int fi, List<int>? blockIdxs = null)
    {
        blockIdxs ??= blocks.Select(b => b.Index).ToList();
        var frag = blockIdxs.OrderBy(i => i).SelectMany(i => blocks[i].Instrs).ToList();
        var feats = ComputeFeatures(frag, blockIdxs, blocks, loopDepth, ehBlocks);
        var (tokens, trueLen, truncated) = Tokenize(frag, lmax);

        return new FragmentDesc
        {
            id = $"{FullMethodName(m)}#f{fi}",
            // stable address consumed by `--fragment`: method + sorted block-index span (NOT the fi
            // ordinal, which shifts with segmentation params). Resolves via the shared Cfg.BuildBlocks.
            address = $"{FullMethodName(m)}#b{string.Join(",", blockIdxs.OrderBy(i => i))}",
            segmentType = segType,
            template = Template(feats),
            blocks = blockIdxs.OrderBy(i => i).ToList(),
            features = feats,
            tokens = tokens,
            tokenLength = trueLen,
            truncated = truncated
        };
    }

    // Table 2.1 — raw feature vector f1..f12 (§2.2.3)
    static Features ComputeFeatures(List<Instruction> frag, List<int> blockIdxs,
        List<Cfg.Block> blocks, int[] loopDepth, Dictionary<int, int> ehBlocks)
    {
        int f1 = frag.Count;
        int f2 = frag.Count(i => CondBranchOps.Contains(i.OpCode.Code));
        int f4 = frag.Count(i => CallOps.Contains(i.OpCode.Code));
        int f5 = frag.Count(i => i.OpCode.Code == Code.Ldstr);
        int f6 = frag.Count(i => FieldOps.Contains(i.OpCode.Code));
        int f7 = frag.Count(i => ArithOps.Contains(i.OpCode.Code));
        int f8 = blockIdxs.Count == 0 ? 0 : blockIdxs.Max(bi => loopDepth[bi]);
        int f9 = blockIdxs.Any(ehBlocks.ContainsKey) ? 1 : 0;
        int f10 = frag.Count(i => i.OpCode.Code == Code.Ldtoken);

        // f3 cyclomatic V(G)=E-N+2 over the fragment's induced sub-CFG
        int nNodes = blockIdxs.Count;
        var idxSet = blockIdxs.ToHashSet();
        int nEdges = InternalEdgeCount(blocks, idxSet);
        int f3 = nNodes == 0 ? 0 : nEdges - nNodes + 2;

        var opNames = frag.Select(i => i.OpCode.Name).ToList();
        double f11 = opNames.Count == 0 ? 0.0 : (double)opNames.Distinct().Count() / opNames.Count;
        double f12 = OpcodeEntropy(opNames);

        return new Features
        {
            f1_instructions = f1,
            f2_conditionalBranches = f2,
            f3_cyclomatic = f3,
            f4_calls = f4,
            f5_strings = f5,
            f6_fieldAccess = f6,
            f7_arithmetic = f7,
            f8_loopDepth = f8,
            f9_exception = f9,
            f10_metadataRefs = f10,
            f11_uniqueOpcodeRatio = Math.Round(f11, 4),
            f12_opcodeEntropy = Math.Round(f12, 4)
        };
    }

    // count edges whose both endpoints are inside the fragment's block set
    static int InternalEdgeCount(List<Cfg.Block> blocks, HashSet<int> idxSet)
    {
        // rebuild edges cheaply from the same rules used in BuildEdges, but only
        // count those internal to the fragment; single-block fragments -> 0.
        var offsetToBlock = new Dictionary<int, int>();
        foreach (var b in blocks) foreach (var ins in b.Instrs) offsetToBlock[ins.Offset] = b.Index;
        int count = 0;
        foreach (var bi in idxSet)
        {
            var b = blocks[bi];
            var last = b.Instrs[^1];
            var fc = last.OpCode.FlowControl;
            if (fc == FlowControl.Branch || fc == FlowControl.Cond_Branch)
            {
                foreach (var t in Cfg.Targets(last))
                    if (offsetToBlock.TryGetValue(t.Offset, out int to) && idxSet.Contains(to)) count++;
                if (fc == FlowControl.Cond_Branch && idxSet.Contains(bi + 1)) count++;
            }
            else if (fc != FlowControl.Return && fc != FlowControl.Throw)
            {
                if (idxSet.Contains(bi + 1)) count++;
            }
        }
        return count;
    }

    static double OpcodeEntropy(List<string> ops)
    {
        if (ops.Count == 0) return 0.0;
        double h = 0.0, n = ops.Count;
        foreach (var g in ops.GroupBy(o => o))
        {
            double p = g.Count() / n;
            h -= p * Math.Log2(p);
        }
        return h;
    }

    // Formula 2.18 — deterministic template assignment; first satisfied rule wins.
    static string Template(Features f)
    {
        if (f.f8_loopDepth >= 1) return "iterative";
        if (f.f2_conditionalBranches >= 1 && f.f8_loopDepth == 0) return "conditional";
        if (f.f4_calls >= ThetaCall) return "api-calls";
        if (f.f7_arithmetic > 0 && f.f2_conditionalBranches == 0 && f.f4_calls == 0 && f.f6_fieldAccess == 0)
            return "computational";
        if (f.f9_exception == 1) return "exceptions";
        if (f.f6_fieldAccess > Math.Max(Math.Max(f.f2_conditionalBranches, f.f4_calls), Math.Max(f.f5_strings, f.f7_arithmetic)))
            return "data";
        return "service";
    }

    // ---- tokenization over the 3-level IL vocabulary (§2.2.5) ----

    static (List<string> tokens, int trueLen, bool truncated) Tokenize(List<Instruction> frag, int lmax)
    {
        var content = new List<string>();
        foreach (var ins in frag)
        {
            content.Add(ins.OpCode.Name);                 // level 1: opcode token
            var opnd = OperandToken(ins.Operand);          // level 2: classified operand
            if (opnd != null) content.Add(opnd);
        }

        var seq = new List<string> { "<BOS>" };
        int budget = lmax - 2;                             // reserve BOS/EOS
        bool truncated = content.Count > budget;
        seq.AddRange(truncated ? content.Take(budget) : content);
        seq.Add("<EOS>");
        int trueLen = seq.Count;                           // length before padding
        while (seq.Count < lmax) seq.Add("<PAD>");
        return (seq, trueLen, truncated);
    }

    static string? OperandToken(object? operand) => operand switch
    {
        string => "<STR>",
        MethodReference => "<METHOD_REF>",
        FieldReference => "<FIELD_REF>",
        TypeReference => "<TYPE_REF>",
        sbyte or byte or short or ushort or int or uint or long or ulong or float or double => "<NUM>",
        _ => null,   // branch targets / variables / parameters: structural, omitted
    };

    static readonly HashSet<Code> CondBranchOps = new()
    {
        Code.Brfalse, Code.Brfalse_S, Code.Brtrue, Code.Brtrue_S,
        Code.Beq, Code.Beq_S, Code.Bge, Code.Bge_S, Code.Bge_Un, Code.Bge_Un_S,
        Code.Bgt, Code.Bgt_S, Code.Bgt_Un, Code.Bgt_Un_S,
        Code.Ble, Code.Ble_S, Code.Ble_Un, Code.Ble_Un_S,
        Code.Blt, Code.Blt_S, Code.Blt_Un, Code.Blt_Un_S,
        Code.Bne_Un, Code.Bne_Un_S, Code.Switch,
    };

    static readonly HashSet<Code> CallOps = new() { Code.Call, Code.Callvirt, Code.Calli };

    static readonly HashSet<Code> FieldOps = new()
    {
        Code.Ldfld, Code.Stfld, Code.Ldsfld, Code.Stsfld, Code.Ldflda, Code.Ldsflda,
    };

    static readonly HashSet<Code> ArithOps = new()
    {
        Code.Add, Code.Add_Ovf, Code.Add_Ovf_Un, Code.Sub, Code.Sub_Ovf, Code.Sub_Ovf_Un,
        Code.Mul, Code.Mul_Ovf, Code.Mul_Ovf_Un, Code.Div, Code.Div_Un,
        Code.Rem, Code.Rem_Un, Code.And, Code.Or, Code.Xor, Code.Not, Code.Neg,
        Code.Shl, Code.Shr, Code.Shr_Un,
    };

    static string SegTypeOf(Cfg.Block b, Dictionary<int, int> ehBlocks)
    {
        if (ehBlocks.ContainsKey(b.Index)) return "exception-region";
        if (b.Instrs.Any(i => CallOps.Contains(i.OpCode.Code))) return "call-slice";
        return "basic-block";
    }

    // ---- helpers shared with Program ----

    static string FullMethodName(MethodDefinition m) => Cfg.MethodName(m);

    static IEnumerable<TypeDefinition> AllTypes(ModuleDefinition module)
    {
        foreach (var t in module.Types)
        {
            yield return t;
            foreach (var n in Nested(t)) yield return n;
        }
        static IEnumerable<TypeDefinition> Nested(TypeDefinition t)
        {
            foreach (var nt in t.NestedTypes)
            {
                yield return nt;
                foreach (var d in Nested(nt)) yield return d;
            }
        }
    }

    // ---- DTOs (System.Text.Json) ----


    class MethodDesc
    {
        public string method { get; set; } = "";
        public int instructionCount { get; set; }
        public bool hasExceptionHandling { get; set; }
        public CfgDesc cfg { get; set; } = new();
        public List<FragmentDesc> fragments { get; set; } = new();
    }

    class CfgDesc
    {
        public List<BlockDesc> blocks { get; set; } = new();
        public List<int[]> edges { get; set; } = new();
        public List<int[]> backEdges { get; set; } = new();
        public List<int[]> dfgEdges { get; set; } = new();
    }

    class BlockDesc
    {
        public int index { get; set; }
        public int ilStart { get; set; }
        public int ilEnd { get; set; }
        public int instrCount { get; set; }
        public int loopDepth { get; set; }
    }

    class FragmentDesc
    {
        public string id { get; set; } = "";
        public string address { get; set; } = "";
        public string segmentType { get; set; } = "";
        public string template { get; set; } = "";
        public List<int> blocks { get; set; } = new();
        public Features features { get; set; } = new();
        public List<string> tokens { get; set; } = new();
        public int tokenLength { get; set; }
        public bool truncated { get; set; }
    }

    class Features
    {
        public int f1_instructions { get; set; }
        public int f2_conditionalBranches { get; set; }
        public int f3_cyclomatic { get; set; }
        public int f4_calls { get; set; }
        public int f5_strings { get; set; }
        public int f6_fieldAccess { get; set; }
        public int f7_arithmetic { get; set; }
        public int f8_loopDepth { get; set; }
        public int f9_exception { get; set; }
        public int f10_metadataRefs { get; set; }
        public double f11_uniqueOpcodeRatio { get; set; }
        public double f12_opcodeEntropy { get; set; }
    }
}
