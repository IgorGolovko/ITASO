// obfuscate subcommand — omega_2 control-flow obfuscation (thesis b_cf, section 2.1/2.4).
//
//   obfuscate --transform opaque --in <dll> --out <dll>
//       Inserts an always-true opaque predicate p_top(x) = x^2 >= 0 (evaluated in 64-bit to
//       avoid overflow) at every method entry, guarding a never-executed dead block. The
//       predicate reads a MUTABLE static field, so a decompiler cannot constant-fold it. Raises
//       V(G) by one per method; stack-neutral; safe with exception handlers.
//
//   obfuscate --transform cff --in <dll> --out <dll>
//       Control-flow flattening: eligible methods (exception-handler-free AND stack-empty at every
//       basic-block boundary, no switch) are rewritten into a while(true){ switch(state) } dispatch
//       loop; every other method falls back to the opaque-predicate transform. So every method is
//       transformed and V(G) rises assembly-wide, while semantics are preserved (the gate re-runs
//       xUnit against the result).
//
// Both transforms SimplifyMacros() first so all branches are long-form (no short-branch range
// hazards after re-layout) and OptimizeMacros() at the end.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Mono.Cecil;
using Mono.Cecil.Cil;
using Mono.Cecil.Rocks;   // SimplifyMacros / OptimizeMacros

static class ControlFlow
{
    const string HolderType = "__CffRuntime";
    const string OpaqueField = "__opq";

    public static int Run(string transform, string input, string output, string? fragment = null)
    {
        var frag = FragmentArg.Parse(fragment);
        using var asm = AssemblyDefinition.ReadAssembly(input);
        var module = asm.MainModule;
        var opaqueField = EnsureOpaqueField(module);

        int flattened = 0, opaqued = 0;
        foreach (var type in AllTypes(module).ToList())
        {
            if (type.Name == HolderType) continue;                 // never touch our own runtime
            foreach (var m in type.Methods.ToList())
            {
                if (!m.HasBody || m.Body.Instructions.Count == 0) continue;
                if (m.IsConstructor) continue;                     // avoid code before base-ctor call
                if (IsHolderCctor(m)) continue;
                if (frag != null && Cfg.MethodName(m) != frag.Value.method) continue; // scoped: this method only

                // fragment entry (first instruction of the lowest addressed block) — captured on the
                // ORIGINAL IL by identity, BEFORE SimplifyMacros widens branches (the object persists).
                Instruction? entry = null;
                if (frag != null)
                {
                    var fragInstrs = Cfg.FragmentInstructions(m, frag.Value.blocks);
                    entry = m.Body.Instructions.FirstOrDefault(fragInstrs.Contains);
                    if (entry == null) continue;                   // fragment not in this method body
                }

                m.Body.SimplifyMacros();
                bool didFlatten = false;
                // cff is deferred at fragment scope (a CFG slice is not generally SESE) — fall back to a
                // fragment-scoped opaque insert; assembly-global cff is unchanged.
                if (frag == null && transform == "cff" && TryFlatten(m))
                { didFlatten = true; flattened++; }
                if (!didFlatten)
                { InsertOpaquePredicateAt(m, opaqueField, entry ?? m.Body.Instructions[0]); opaqued++; }
                m.Body.OptimizeMacros();
                m.Body.MaxStackSize += 8;                          // over-estimate is always valid
            }
        }

        asm.Write(output);
        Console.WriteLine($"OBFUSCATE transform={transform} flattened={flattened} opaque={opaqued} " +
                          $"scope={(frag == null ? "assembly" : frag.Value.method)} out={Path.GetFileName(output)}");
        return 0;
    }

    // ---- opaque-predicate transform (robust, EH-safe) ----

    // insert the opaque predicate immediately before `target` (the method entry for assembly-global use,
    // or the fragment's entry instruction for --fragment scope). Stack-neutral, so it is valid at any
    // block boundary — `target` is always a block leader (fragment entry) or the method's first instruction.
    static void InsertOpaquePredicateAt(MethodDefinition m, FieldReference opq, Instruction target)
    {
        var body = m.Body;
        var il = body.GetILProcessor();

        // p_top(x) = (long)x * (long)x >= 0  — always true, never constant-foldable (mutable field).
        var real = target;                                  // branch target: entry of scope
        var seq = new[]
        {
            il.Create(OpCodes.Ldsfld, opq),
            il.Create(OpCodes.Conv_I8),
            il.Create(OpCodes.Dup),
            il.Create(OpCodes.Mul),
            il.Create(OpCodes.Ldc_I4_0),
            il.Create(OpCodes.Conv_I8),
            il.Create(OpCodes.Bge, real),                   // always taken -> real body
            il.Create(OpCodes.Ldnull),                      // dead block (never reached)
            il.Create(OpCodes.Throw),
        };
        foreach (var ins in seq) il.InsertBefore(real, ins);
    }

    // ---- control-flow flattening (guarded) ----

    static bool TryFlatten(MethodDefinition m)
    {
        var body = m.Body;
        if (body.HasExceptionHandlers) return false;
        var instrs = body.Instructions.ToList();

        var blocks = Cfg.BuildBlocks(instrs);
        if (blocks.Count < 3) return false;                 // not worth flattening tiny methods
        if (blocks.Any(b => b.Instrs[^1].OpCode.Code == Code.Switch)) return false; // switch: out of scope

        // Eligibility: every basic-block boundary must have an empty evaluation stack, and stack
        // depth entering each block must be consistent across all predecessors. If not, reordering
        // blocks into a dispatch loop would corrupt the stack -> refuse (caller falls back to opaque).
        if (!BoundariesStackEmpty(m, instrs, blocks)) return false;

        var idOf = new Dictionary<Cfg.Block, int>();
        for (int i = 0; i < blocks.Count; i++) idOf[blocks[i]] = i;
        var byLeader = new Dictionary<Instruction, Cfg.Block>();
        foreach (var b in blocks) byLeader[b.Instrs[0]] = b;

        var il = body.GetILProcessor();
        var state = new VariableDefinition(m.Module.TypeSystem.Int32);
        body.Variables.Add(state);

        var dispatch = Instruction.Create(OpCodes.Ldloc, state);   // L_dispatch: ldloc state
        var caseTargets = new Instruction[blocks.Count];           // switch jump table (filled below)
        var switchIns = Instruction.Create(OpCodes.Switch, caseTargets);

        var outp = new List<Instruction>();
        // prologue: state = entryId; goto dispatch
        outp.Add(Instruction.Create(OpCodes.Ldc_I4, idOf[byLeader[instrs[0]]]));
        outp.Add(Instruction.Create(OpCodes.Stloc, state));
        outp.Add(Instruction.Create(OpCodes.Br, dispatch));
        // dispatch: switch(state) { caseTargets }; fall through loops back (unreachable default)
        outp.Add(dispatch);
        outp.Add(switchIns);
        outp.Add(Instruction.Create(OpCodes.Br, dispatch));        // default: never hit (valid state)

        // emit each block's body with its terminal control-flow rewritten to state-sets
        foreach (var b in blocks)
        {
            var caseLabel = b.Instrs[0];                           // reuse the block's first instr as label
            caseTargets[idOf[b]] = caseLabel;

            var last = b.Instrs[^1];
            var fc = last.OpCode.FlowControl;

            if (fc == FlowControl.Return || fc == FlowControl.Throw)
            {
                outp.AddRange(b.Instrs);                           // terminal — leaves the loop
            }
            else if (fc == FlowControl.Branch)
            {
                // unconditional br target -> state = targetId; goto dispatch
                outp.AddRange(b.Instrs.Take(b.Instrs.Count - 1));
                int targetId = idOf[byLeader[(Instruction)last.Operand]];
                outp.Add(Instruction.Create(OpCodes.Ldc_I4, targetId));
                outp.Add(Instruction.Create(OpCodes.Stloc, state));
                outp.Add(Instruction.Create(OpCodes.Br, dispatch));
            }
            else if (fc == FlowControl.Cond_Branch)
            {
                // two-way: keep the comparison, redirect both arms through the dispatcher
                int targetId = idOf[byLeader[(Instruction)last.Operand]];
                int fallId = idOf[NextBlock(blocks, b)];
                var setTrue = Instruction.Create(OpCodes.Ldc_I4, targetId);
                outp.AddRange(b.Instrs.Take(b.Instrs.Count - 1));
                outp.Add(Instruction.Create(last.OpCode, setTrue));   // cond -> setTrue
                // false arm: state = fallId; goto dispatch
                outp.Add(Instruction.Create(OpCodes.Ldc_I4, fallId));
                outp.Add(Instruction.Create(OpCodes.Stloc, state));
                outp.Add(Instruction.Create(OpCodes.Br, dispatch));
                // true arm
                outp.Add(setTrue);
                outp.Add(Instruction.Create(OpCodes.Stloc, state));
                outp.Add(Instruction.Create(OpCodes.Br, dispatch));
            }
            else
            {
                // fallthrough block: state = nextId; goto dispatch
                outp.AddRange(b.Instrs);
                int fallId = idOf[NextBlock(blocks, b)];
                outp.Add(Instruction.Create(OpCodes.Ldc_I4, fallId));
                outp.Add(Instruction.Create(OpCodes.Stloc, state));
                outp.Add(Instruction.Create(OpCodes.Br, dispatch));
            }
        }

        body.Instructions.Clear();
        foreach (var ins in outp) body.Instructions.Add(ins);
        return true;
    }

    static Cfg.Block NextBlock(List<Cfg.Block> blocks, Cfg.Block b)
    {
        int i = blocks.IndexOf(b);
        return blocks[i + 1];        // eligibility guarantees a fallthrough/cond block is not the last
    }

    // ---- basic blocks (shared Cfg.BuildBlocks) ----

    // ---- stack-depth eligibility check ----
    // Propagates evaluation-stack depth over the CFG (single-entry, depth 0). Returns true iff every
    // block boundary (leader) is reached with depth 0 and predecessors agree. Any inconsistency or
    // nonzero-depth leader makes flattening unsafe.

    static bool BoundariesStackEmpty(MethodDefinition m, List<Instruction> instrs, List<Cfg.Block> blocks)
    {
        var byLeader = new Dictionary<Instruction, Cfg.Block>();
        foreach (var b in blocks) byLeader[b.Instrs[0]] = b;

        var entryDepth = new Dictionary<Cfg.Block, int>();
        var work = new Queue<Cfg.Block>();
        entryDepth[blocks[0]] = 0;
        work.Enqueue(blocks[0]);

        while (work.Count > 0)
        {
            var b = work.Dequeue();
            int depth = entryDepth[b];
            foreach (var ins in b.Instrs)
            {
                depth += StackDelta(ins, m);
                if (depth < 0) return false;                       // stack underflow -> bail
            }
            // successors
            var last = b.Instrs[^1];
            var fc = last.OpCode.FlowControl;
            var succs = new List<Cfg.Block>();
            if (fc == FlowControl.Branch) { if (last.Operand is Instruction t) succs.Add(byLeader[t]); }
            else if (fc == FlowControl.Cond_Branch)
            {
                if (last.Operand is Instruction t) succs.Add(byLeader[t]);
                var nb = NextOrNull(blocks, b); if (nb != null) succs.Add(nb);
            }
            else if (fc == FlowControl.Return || fc == FlowControl.Throw) { /* no successor */ }
            else { var nb = NextOrNull(blocks, b); if (nb != null) succs.Add(nb); }

            foreach (var s in succs)
            {
                if (entryDepth.TryGetValue(s, out int known))
                { if (known != depth) return false; }              // predecessors disagree
                else { entryDepth[s] = depth; work.Enqueue(s); }
            }
        }

        // every reordered boundary must be empty
        return blocks.All(b => entryDepth.TryGetValue(b, out int d) && d == 0);
    }

    static Cfg.Block? NextOrNull(List<Cfg.Block> blocks, Cfg.Block b)
    {
        int i = blocks.IndexOf(b);
        return i + 1 < blocks.Count ? blocks[i + 1] : null;
    }

    // per-instruction evaluation-stack delta (push - pop)
    static int StackDelta(Instruction ins, MethodDefinition self)
    {
        var op = ins.OpCode;
        int pop, push;

        switch (op.Code)
        {
            case Code.Call:
            case Code.Callvirt:
            {
                var mr = (IMethodSignature)ins.Operand;
                pop = mr.Parameters.Count + (mr.HasThis && op.Code != Code.Newobj ? 1 : 0);
                push = mr.ReturnType.FullName == "System.Void" ? 0 : 1;
                return push - pop;
            }
            case Code.Newobj:
            {
                var mr = (IMethodSignature)ins.Operand;
                return 1 - mr.Parameters.Count;
            }
            case Code.Calli:
            {
                var mr = (IMethodSignature)ins.Operand;
                pop = mr.Parameters.Count + (mr.HasThis ? 1 : 0) + 1;   // +1 function pointer
                push = mr.ReturnType.FullName == "System.Void" ? 0 : 1;
                return push - pop;
            }
            case Code.Ret:
                return self.ReturnType.FullName == "System.Void" ? 0 : -1;
        }

        pop = PopCount(op.StackBehaviourPop);
        push = PushCount(op.StackBehaviourPush);
        return push - pop;
    }

    static int PopCount(StackBehaviour b) => b switch
    {
        StackBehaviour.Pop0 => 0,
        StackBehaviour.Varpop => 0,                 // only ret/call use varpop, handled above
        StackBehaviour.Pop1 or StackBehaviour.Popi or StackBehaviour.Popref => 1,
        StackBehaviour.Pop1_pop1 or StackBehaviour.Popi_pop1 or StackBehaviour.Popi_popi
            or StackBehaviour.Popi_popi8 or StackBehaviour.Popi_popr4 or StackBehaviour.Popi_popr8
            or StackBehaviour.Popref_pop1 or StackBehaviour.Popref_popi => 2,
        StackBehaviour.Popi_popi_popi or StackBehaviour.Popref_popi_popi
            or StackBehaviour.Popref_popi_popi8 or StackBehaviour.Popref_popi_popr4
            or StackBehaviour.Popref_popi_popr8 or StackBehaviour.Popref_popi_popref => 3,
        StackBehaviour.PopAll => 0,                 // only in leave/EH — excluded from flattening
        _ => 0,
    };

    static int PushCount(StackBehaviour b) => b switch
    {
        StackBehaviour.Push0 => 0,
        StackBehaviour.Push1 or StackBehaviour.Pushi or StackBehaviour.Pushi8
            or StackBehaviour.Pushr4 or StackBehaviour.Pushr8 or StackBehaviour.Pushref => 1,
        StackBehaviour.Push1_push1 => 2,
        StackBehaviour.Varpush => 0,                // call family, handled above
        _ => 0,
    };

    // ---- runtime holder: mutable static field backing the opaque predicate ----

    static FieldReference EnsureOpaqueField(ModuleDefinition module)
    {
        var holder = module.Types.FirstOrDefault(t => t.Name == HolderType);
        if (holder == null)
        {
            holder = new TypeDefinition("", HolderType,
                Mono.Cecil.TypeAttributes.NotPublic | Mono.Cecil.TypeAttributes.Sealed |
                Mono.Cecil.TypeAttributes.Class | Mono.Cecil.TypeAttributes.BeforeFieldInit,
                module.TypeSystem.Object);
            module.Types.Add(holder);

            // assembly-internal, not private: it is read from every type's methods, and the CLR
            // rejects cross-type access to a private field at JIT time (FieldAccessException).
            var field = new FieldDefinition(OpaqueField,
                Mono.Cecil.FieldAttributes.Assembly | Mono.Cecil.FieldAttributes.Static,
                module.TypeSystem.Int32);
            holder.Fields.Add(field);

            // static cctor: __opq = 1103515245;  (value irrelevant — x^2 >= 0 for any x)
            var cctor = new MethodDefinition(".cctor",
                Mono.Cecil.MethodAttributes.Private | Mono.Cecil.MethodAttributes.Static |
                Mono.Cecil.MethodAttributes.HideBySig | Mono.Cecil.MethodAttributes.SpecialName |
                Mono.Cecil.MethodAttributes.RTSpecialName,
                module.TypeSystem.Void);
            var il = cctor.Body.GetILProcessor();
            il.Emit(OpCodes.Ldc_I4, 1103515245);
            il.Emit(OpCodes.Stsfld, field);
            il.Emit(OpCodes.Ret);
            holder.Methods.Add(cctor);
            return field;
        }
        return holder.Fields.First(f => f.Name == OpaqueField);
    }

    static bool IsHolderCctor(MethodDefinition m) =>
        m.DeclaringType.Name == HolderType && m.Name == ".cctor";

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

}
