// obfuscate --transform meta — omega_4 metadata/reflection obfuscation (thesis 2.1/2.4, feature f10).
//
//   obfuscate --transform meta --in <dll> --out <dll>
//       Converts direct `call`/`callvirt` edges to user-defined STATIC methods into reflective
//       dispatch: the direct call token is removed from the IL and replaced by a name-based lookup
//       resolved at runtime, so a static call-graph no longer sees the edge (the ω4 REFLECT signal).
//       Semantics-preserving: arguments are boxed into an object[], the callee is invoked via
//       reflection, and the return value is unboxed/cast back.
//
// All the reflection machinery (Type/GetMethod resolution + Invoke + exception unwrap) lives in a
// single assembly-internal runtime helper `__Meta.Call`, built once. The per-call-site surgery is
// therefore stack-simple and carries no exception handlers of its own.
//
// Exception transparency: MethodInfo.Invoke wraps a callee exception in TargetInvocationException;
// `__Meta.Call` catches it and rethrows the InnerException via ExceptionDispatchInfo (original stack
// preserved), so a converted call-site is exception-transparent, not merely result-transparent.
//
// Scope (deliberately conservative so staticgate + xUnit stay green): only user-defined, static,
// non-generic, unique-named methods with simple signatures (no by-ref/out/pointer params) are
// converted. BCL call-sites (String.Split, LINQ, …) are left as direct calls — converting them would
// dilute the metric denominator and is where breakage lives. Instance/virtual conversion is deferred.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.ExceptionServices;
using Mono.Cecil;
using Mono.Cecil.Cil;
using Mono.Cecil.Rocks;   // SimplifyMacros / OptimizeMacros

static class MetadataObf
{
    const string HolderType = "__Meta";
    const string CallMethod = "Call";
    static readonly HashSet<string> Infra = new() { "__Meta", "__StrEnc", "__CffRuntime" };

    public static int Run(string input, string output, string? fragment = null)
    {
        var frag = FragmentArg.Parse(fragment);
        using var asm = AssemblyDefinition.ReadAssembly(input);
        var module = asm.MainModule;
        var call = EnsureRuntime(module);

        int converted = 0, methods = 0;
        foreach (var type in AllTypes(module).ToList())
        {
            if (Infra.Contains(type.Name)) continue;               // never rewrite our own runtime
            foreach (var m in type.Methods.ToList())
            {
                if (!m.HasBody || m.Body.Instructions.Count == 0) continue;
                if (frag != null && Cfg.MethodName(m) != frag.Value.method) continue; // scoped: this method only

                // fragment call-site set captured on ORIGINAL IL by identity, before SimplifyMacros (the
                // call instruction objects persist across widening).
                var fragInstrs = frag == null ? null : Cfg.FragmentInstructions(m, frag.Value.blocks);

                m.Body.SimplifyMacros();                           // widen short branches before insertion
                // snapshot the convertible sites BEFORE rewriting (anti re-entrancy: the injected
                // `call __Meta::Call` must never itself be reconsidered — it is excluded anyway by
                // declaring-type name, but the snapshot keeps the iteration stable).
                var sites = m.Body.Instructions
                    .Where(i => (i.OpCode.Code == Code.Call || i.OpCode.Code == Code.Callvirt)
                                && IsConvertible(i, module)
                                && (fragInstrs == null || fragInstrs.Contains(i)))
                    .ToList();

                if (sites.Count > 0)
                {
                    foreach (var site in sites) { Convert(m, site, call); converted++; }
                    m.Body.InitLocals = true;
                    m.Body.MaxStackSize += 8;                      // over-estimate is always valid
                    methods++;
                }
                m.Body.OptimizeMacros();
            }
        }

        asm.Write(output);
        Console.WriteLine($"META converted={converted} methods={methods} " +
                          $"scope={(frag == null ? "assembly" : frag.Value.method)} out={Path.GetFileName(output)}");
        return 0;
    }

    // ---- eligibility ----

    static bool IsConvertible(Instruction ins, ModuleDefinition module)
    {
        // a call/constrained/tail prefix directly before would be orphaned by the rewrite -> skip
        if (ins.Previous is { } prev && prev.OpCode.OpCodeType == OpCodeType.Prefix) return false;
        if (ins.Operand is not MethodReference mr) return false;

        MethodDefinition? def;
        try { def = mr.Resolve(); } catch { return false; }
        if (def == null || def.Module != module) return false;     // must be user-defined (this module)
        if (Infra.Contains(def.DeclaringType.Name)) return false;   // never target the runtime helpers
        if (!def.IsStatic) return false;                            // instance/virtual conversion deferred
        if (def.IsConstructor || def.IsGetter || def.IsSetter || def.IsRuntimeSpecialName) return false;
        if (def.HasGenericParameters || def.DeclaringType.HasGenericParameters) return false;

        // simple signature: no by-ref/out/pointer params, no by-ref/pointer return
        foreach (var p in def.Parameters)
        {
            var pt = p.ParameterType;
            if (pt.IsByReference || pt.IsPointer || pt.IsPinned || p.IsOut) return false;
        }
        if (def.ReturnType.IsByReference || def.ReturnType.IsPointer) return false;

        // unique static name in the declaring type -> single-shot GetMethod(name, flags) is unambiguous
        if (def.DeclaringType.Methods.Count(x => x.IsStatic && x.Name == def.Name) != 1) return false;

        return true;
    }

    // ---- per-call-site surgery (mutate-in-place so branch/EH targets that point at the call survive) ----

    static void Convert(MethodDefinition m, Instruction site, MethodReference call)
    {
        var module = m.Module;
        var def = ((MethodReference)site.Operand).Resolve();
        int n = def.Parameters.Count;
        var il = m.Body.GetILProcessor();

        // typed spill locals (one per argument) + the object[] holder
        var argLocals = new VariableDefinition[n];
        for (int i = 0; i < n; i++)
        {
            argLocals[i] = new VariableDefinition(module.ImportReference(def.Parameters[i].ParameterType));
            m.Body.Variables.Add(argLocals[i]);
        }
        var arr = new VariableDefinition(new ArrayType(module.TypeSystem.Object));
        m.Body.Variables.Add(arr);

        var repl = new List<Instruction>();
        // stack in: [arg0 .. arg_{n-1}] (top = last). Spill in reverse so arg_i -> argLocals[i].
        for (int i = n - 1; i >= 0; i--) repl.Add(il.Create(OpCodes.Stloc, argLocals[i]));
        // object[] args = new object[n]
        repl.Add(il.Create(OpCodes.Ldc_I4, n));
        repl.Add(il.Create(OpCodes.Newarr, module.TypeSystem.Object));
        repl.Add(il.Create(OpCodes.Stloc, arr));
        // args[i] = box-if-value(argLocals[i])
        for (int i = 0; i < n; i++)
        {
            var pt = def.Parameters[i].ParameterType;
            repl.Add(il.Create(OpCodes.Ldloc, arr));
            repl.Add(il.Create(OpCodes.Ldc_I4, i));
            repl.Add(il.Create(OpCodes.Ldloc, argLocals[i]));
            if (pt.IsValueType || pt.IsGenericParameter)
                repl.Add(il.Create(OpCodes.Box, module.ImportReference(pt)));
            repl.Add(il.Create(OpCodes.Stelem_Ref));
        }
        // __Meta.Call("<Type>", "<Method>", args)
        repl.Add(il.Create(OpCodes.Ldstr, ReflectionTypeName(def.DeclaringType)));
        repl.Add(il.Create(OpCodes.Ldstr, def.Name));
        repl.Add(il.Create(OpCodes.Ldloc, arr));
        repl.Add(il.Create(OpCodes.Call, call));
        // return handling: void -> discard the object; else unbox.any back to the declared return type
        if (def.ReturnType.FullName == "System.Void")
            repl.Add(il.Create(OpCodes.Pop));
        else
            repl.Add(il.Create(OpCodes.Unbox_Any, module.ImportReference(def.ReturnType)));

        // splice: reuse `site` as the first replacement instruction (preserves inbound branch targets)
        var first = repl[0];
        site.OpCode = first.OpCode;
        site.Operand = first.Operand;
        var cursor = site;
        for (int i = 1; i < repl.Count; i++) { il.InsertAfter(cursor, repl[i]); cursor = repl[i]; }
    }

    // Cecil FullName uses '/' for nested types; reflection's Type.GetType expects '+'.
    static string ReflectionTypeName(TypeReference t) => t.FullName.Replace('/', '+');

    // ---- runtime helper: assembly-internal reflective dispatcher with exception unwrap ----
    //
    // internal static object Call(string typeName, string methodName, object[] args) {
    //     MethodInfo mi = Type.GetType(typeName).GetMethod(methodName,
    //                          BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic);
    //     try { return mi.Invoke(null, args); }
    //     catch (TargetInvocationException tie) {
    //         ExceptionDispatchInfo.Capture(tie.InnerException).Throw();
    //         return null; // unreachable
    //     }
    // }
    //
    // Assembly-internal (not private): it is called from every rewritten type's methods, and the CLR
    // rejects cross-type access to a private member at JIT time (MethodAccessException) — which
    // staticgate does NOT catch (it only forces metadata resolution, not JIT). This is the A3 ω2 lesson.

    const BindingFlags ResolveFlags = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;

    static MethodReference EnsureRuntime(ModuleDefinition module)
    {
        var existing = module.Types.FirstOrDefault(t => t.Name == HolderType);
        if (existing != null) return existing.Methods.First(m => m.Name == CallMethod);

        var holder = new TypeDefinition("", HolderType,
            Mono.Cecil.TypeAttributes.NotPublic | Mono.Cecil.TypeAttributes.Sealed |
            Mono.Cecil.TypeAttributes.Class | Mono.Cecil.TypeAttributes.BeforeFieldInit,
            module.TypeSystem.Object);
        module.Types.Add(holder);

        var mGetType = module.ImportReference(
            typeof(Type).GetMethod(nameof(Type.GetType), new[] { typeof(string) }));
        var mGetMethod = module.ImportReference(
            typeof(Type).GetMethod(nameof(Type.GetMethod), new[] { typeof(string), typeof(BindingFlags) }));
        var mInvoke = module.ImportReference(
            typeof(MethodBase).GetMethod(nameof(MethodBase.Invoke), new[] { typeof(object), typeof(object[]) }));
        var mInner = module.ImportReference(
            typeof(Exception).GetProperty(nameof(Exception.InnerException))!.GetGetMethod());
        var mCapture = module.ImportReference(
            typeof(ExceptionDispatchInfo).GetMethod(nameof(ExceptionDispatchInfo.Capture),
                                                    new[] { typeof(Exception) }));
        var mThrow = module.ImportReference(
            typeof(ExceptionDispatchInfo).GetMethod(nameof(ExceptionDispatchInfo.Throw), Type.EmptyTypes));
        var tTie = module.ImportReference(typeof(TargetInvocationException));
        var tMethodInfo = module.ImportReference(typeof(MethodInfo));

        var call = new MethodDefinition(CallMethod,
            Mono.Cecil.MethodAttributes.Assembly | Mono.Cecil.MethodAttributes.Static |
            Mono.Cecil.MethodAttributes.HideBySig,
            module.TypeSystem.Object);
        call.Parameters.Add(new ParameterDefinition("typeName", Mono.Cecil.ParameterAttributes.None,
                                                    module.TypeSystem.String));
        call.Parameters.Add(new ParameterDefinition("methodName", Mono.Cecil.ParameterAttributes.None,
                                                    module.TypeSystem.String));
        call.Parameters.Add(new ParameterDefinition("args", Mono.Cecil.ParameterAttributes.None,
                                                    new ArrayType(module.TypeSystem.Object)));
        var body = call.Body;
        body.InitLocals = true;
        var mi = new VariableDefinition(tMethodInfo);      // [0]
        var ret = new VariableDefinition(module.TypeSystem.Object); // [1]
        body.Variables.Add(mi);
        body.Variables.Add(ret);
        var il = body.GetILProcessor();

        // mi = Type.GetType(typeName).GetMethod(methodName, ResolveFlags)
        il.Emit(OpCodes.Ldarg_0);
        il.Emit(OpCodes.Call, mGetType);
        il.Emit(OpCodes.Ldarg_1);
        il.Emit(OpCodes.Ldc_I4, (int)ResolveFlags);
        il.Emit(OpCodes.Callvirt, mGetMethod);
        il.Emit(OpCodes.Stloc, mi);

        // return label (handler end): ldloc ret; ret
        var retLabel = il.Create(OpCodes.Ldloc, ret);

        // try { ret = mi.Invoke(null, args); leave RET; }
        var tryStart = il.Create(OpCodes.Ldloc, mi);
        il.Append(tryStart);
        il.Emit(OpCodes.Ldnull);
        il.Emit(OpCodes.Ldarg_2);
        il.Emit(OpCodes.Callvirt, mInvoke);
        il.Emit(OpCodes.Stloc, ret);
        il.Emit(OpCodes.Leave, retLabel);

        // catch (TargetInvocationException tie) { EDI.Capture(tie.InnerException).Throw(); leave RET; }
        var handlerStart = il.Create(OpCodes.Callvirt, mInner);  // stack: [tie] -> [inner]
        il.Append(handlerStart);
        il.Emit(OpCodes.Call, mCapture);
        il.Emit(OpCodes.Callvirt, mThrow);
        il.Emit(OpCodes.Leave, retLabel);                        // unreachable (Throw() does not return)

        il.Append(retLabel);
        il.Emit(OpCodes.Ret);

        body.ExceptionHandlers.Add(new ExceptionHandler(ExceptionHandlerType.Catch)
        {
            TryStart = tryStart,
            TryEnd = handlerStart,
            HandlerStart = handlerStart,
            HandlerEnd = retLabel,
            CatchType = tTie,
        });
        body.MaxStackSize = 8;

        holder.Methods.Add(call);
        return call;
    }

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
