// Shared control-flow block computation — the SINGLE source of basic-block partitioning used by the
// fragment extractor (Fragmentizer), the control-flow transform (ControlFlow), and fragment-scoped
// application. One definition prevents the extractor and a transform from disagreeing on what "block N"
// is, which would silently mis-target every oracle label. Keyed by Instruction identity, so a fragment's
// instruction set stays valid across SimplifyMacros (which mutates opcodes in place, preserving objects).

using System.Collections.Generic;
using System.Linq;
using Mono.Cecil;
using Mono.Cecil.Cil;

static class Cfg
{
    public sealed class Block
    {
        public int Index { get; }
        public IReadOnlyList<Instruction> Instrs { get; }
        public int IlStart => Instrs[0].Offset;
        public int IlEnd => Instrs[^1].Offset;
        public Block(int index, IReadOnlyList<Instruction> instrs) { Index = index; Instrs = instrs; }
    }

    // Leaders (Algorithm 2.1 step 1): the first instruction; every branch/cond-branch target and its
    // fall-through successor; the successor after ret/throw. Blocks are the maximal runs between leaders,
    // Index sequential from 0.
    public static List<Block> BuildBlocks(IList<Instruction> instrs)
    {
        var leaders = new HashSet<Instruction> { instrs[0] };
        for (int i = 0; i < instrs.Count; i++)
        {
            var ins = instrs[i];
            var fc = ins.OpCode.FlowControl;
            if (fc == FlowControl.Branch || fc == FlowControl.Cond_Branch)
            {
                foreach (var t in Targets(ins)) leaders.Add(t);
                if (i + 1 < instrs.Count) leaders.Add(instrs[i + 1]);
            }
            else if (fc == FlowControl.Return || fc == FlowControl.Throw)
            {
                if (i + 1 < instrs.Count) leaders.Add(instrs[i + 1]);
            }
        }

        var blocks = new List<Block>();
        List<Instruction>? cur = null;
        foreach (var ins in instrs)
        {
            if (leaders.Contains(ins)) { if (cur != null) blocks.Add(new Block(blocks.Count, cur)); cur = new List<Instruction>(); }
            cur!.Add(ins);
        }
        if (cur is { Count: > 0 }) blocks.Add(new Block(blocks.Count, cur));
        return blocks;
    }

    // instruction set spanned by the given block indices of a method (blocks built on the method's
    // CURRENT instruction list — callers that later SimplifyMacros must call this BEFORE widening so the
    // returned Instruction objects match the extractor's original-IL block partition).
    public static HashSet<Instruction> FragmentInstructions(MethodDefinition m, IEnumerable<int> blockIndices)
    {
        var blocks = BuildBlocks(m.Body.Instructions.ToList());
        var want = new HashSet<int>(blockIndices);
        var set = new HashSet<Instruction>();
        foreach (var b in blocks) if (want.Contains(b.Index)) foreach (var ins in b.Instrs) set.Add(ins);
        return set;
    }

    public static IEnumerable<Instruction> Targets(Instruction ins)
    {
        if (ins.Operand is Instruction one) yield return one;
        else if (ins.Operand is Instruction[] many) foreach (var t in many) yield return t;
    }

    // canonical method identity used in fragment addresses — the SAME string the extractor emits and a
    // scoped transform matches against, so `--fragment` resolves to exactly the intended method.
    public static string MethodName(MethodDefinition m) =>
        $"{m.DeclaringType.FullName}::{m.Name}({string.Join(",", m.Parameters.Select(p => p.ParameterType.Name))})";
}
