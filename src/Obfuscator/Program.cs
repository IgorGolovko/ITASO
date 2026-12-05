// DESSERT'2026 real micro-experiment — transform engine + component meters.
//
// Subcommands (all operate on real .NET assemblies):
//   rename   --mode private|public --in <dll> --out <dll>
//            private  : renames non-public methods/fields/nested types to opaque names
//                       (structure-preserving; public API intact -> gate should COMMIT).
//            public   : additionally renames the public API methods the tests call
//                       (breaks the binding -> dynamic gate should REJECT).
//   staticgate --in <dll>
//            real CLR static check: loads the assembly and forces metadata resolution
//            of every type. Exit 0 = passes static level (4.1); non-zero = fails.
//   resilience --orig <dll> --obf <dll>
//            R approximated per eq. (2): fraction of the original assembly's meaningful
//            identifiers that a decompiler can no longer recover from <obf>.
//   size     --orig <dll> --obf <dll>
//            prints the size overhead delta_s = (|obf| - |orig|) / |orig| and raw bytes.
//
// Output is single-line, machine-readable, so the Python harness can capture it.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;
using System.Text.RegularExpressions;
using ICSharpCode.Decompiler;
using ICSharpCode.Decompiler.CSharp;
using ICSharpCode.Decompiler.Metadata;
using Mono.Cecil;
using Mono.Cecil.Cil;

static class Program
{
    // injected scaffold types excluded from user-metric populations (V(G), call-edges): the ω2/ω3/ω4
    // runtime holders and the ω5 dead-code type. Counting them would inflate P (each carries method
    // bodies — __dead up to thousands) with obfuscator infrastructure, not user complexity.
    static readonly HashSet<string> InfraTypes = new() { "__Meta", "__StrEnc", "__CffRuntime", "__dead" };

    static double R4(double x) => Math.Round(x, 4);

    static int Main(string[] args)
    {
        if (args.Length == 0) { Console.Error.WriteLine("no subcommand"); return 2; }
        try
        {
            return args[0] switch
            {
                "rename"     => Rename(Opt(args, "--mode"), Opt(args, "--in"), Opt(args, "--out")),
                "obfuscate"  => Obfuscate(Opt(args, "--transform"), Opt(args, "--in"), Opt(args, "--out"),
                                          OptOrNull(args, "--fragment")),
                "bloat"      => Bloat(Opt(args, "--in"), Opt(args, "--out"), int.Parse(Opt(args, "--count"))),
                "fragmentize"=> Fragmentizer.Run(Opt(args, "--in"), Opt(args, "--out"),
                                    HasFlag(args, "--aggressive"),
                                    int.Parse(OptOr(args, "--k", "8")),
                                    int.Parse(OptOr(args, "--lmax", "128"))),
                "staticgate" => StaticGate(Opt(args, "--in")),
                "resilience" => Resilience(Opt(args, "--orig"), Opt(args, "--obf"), HasFlag(args, "--json"),
                                           OptOrNull(args, "--fragment")),
                "resilience-textcorpus" => ResilienceTextCorpus(
                                              Opt(args, "--orig"), Opt(args, "--text-orig"),
                                              Opt(args, "--text-obf"), HasFlag(args, "--json")),
                "size"       => Size(Opt(args, "--orig"), Opt(args, "--obf"), HasFlag(args, "--json")),
                _            => Fail($"unknown subcommand '{args[0]}'"),
            };
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"ERROR {ex.GetType().Name}: {ex.Message}");
            return 3;
        }
    }

    // ---- obfuscate dispatcher: ω2 (control-flow) via ControlFlow, ω3 (string enc) via StringEncrypt,
    //      ω4 (metadata/reflection) via MetadataObf ----

    static int Obfuscate(string transform, string input, string output, string? fragment)
        => transform switch
        {
            "strenc" => StringEncrypt.Run(input, output, fragment),
            "meta"   => MetadataObf.Run(input, output, fragment),
            _        => ControlFlow.Run(transform, input, output, fragment),
        };

    // ---- rename transform (Mono.Cecil) ----

    static int Rename(string mode, string input, string output)
    {
        bool renamePublic = mode == "public";
        using var asm = AssemblyDefinition.ReadAssembly(input);
        int renamed = 0, counter = 0;

        foreach (var type in AllTypes(asm.MainModule))
        {
            // rename non-public nested types
            if (type.IsNested && !type.IsNestedPublic && !type.IsNestedFamily)
            { type.Name = OpaqueName(ref counter); renamed++; }

            foreach (var m in type.Methods)
            {
                if (m.IsConstructor || m.IsGetter || m.IsSetter || m.IsRuntimeSpecialName) continue;
                bool isPublicApi = type.IsPublic && m.IsPublic;
                if (isPublicApi && !renamePublic) continue;     // keep API in private mode
                if (!isPublicApi || renamePublic)
                { m.Name = OpaqueName(ref counter); renamed++; }
            }

            foreach (var f in type.Fields)
            {
                if (f.IsPublic && !renamePublic) continue;
                if (f.IsRuntimeSpecialName) continue;
                f.Name = OpaqueName(ref counter); renamed++;
            }
        }

        asm.Write(output);
        Console.WriteLine($"RENAMED members={renamed} mode={mode} out={Path.GetFileName(output)}");
        return 0;
    }

    // ---- bloat transform: behaviour-preserving size inflation (dead internal methods) ----
    // Passes the gate (no observable change) but inflates delta_s, so a tight overhead
    // bound rejects it — the real counterpart of cause "overhead".

    static int Bloat(string input, string output, int count)
    {
        using var asm = AssemblyDefinition.ReadAssembly(input);
        var module = asm.MainModule;
        var dead = new TypeDefinition("", "__dead",
                                      Mono.Cecil.TypeAttributes.NotPublic | Mono.Cecil.TypeAttributes.Sealed,
                                      module.TypeSystem.Object);
        module.Types.Add(dead);
        for (int k = 0; k < count; k++)
        {
            var m = new MethodDefinition("d" + k,
                Mono.Cecil.MethodAttributes.Private | Mono.Cecil.MethodAttributes.Static,
                module.TypeSystem.Int32);
            var il = m.Body.GetILProcessor();
            // a non-trivial but constant body so the method carries real IL bytes
            for (int j = 0; j < 16; j++) { il.Emit(Mono.Cecil.Cil.OpCodes.Ldc_I4, k + j); il.Emit(Mono.Cecil.Cil.OpCodes.Pop); }
            il.Emit(Mono.Cecil.Cil.OpCodes.Ldc_I4, k);
            il.Emit(Mono.Cecil.Cil.OpCodes.Ret);
            dead.Methods.Add(m);
        }
        asm.Write(output);
        Console.WriteLine($"BLOAT methods={count} out={Path.GetFileName(output)}");
        return 0;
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

    static string OpaqueName(ref int counter)
    {
        // deterministic opaque identifiers: a, b, ..., z, a0, a1, ...
        int i = counter++;
        return i < 26 ? ((char)('a' + i)).ToString() : "a" + (i - 26);
    }

    // ---- static gate: real CLR load + metadata resolution ----

    static int StaticGate(string input)
    {
        var ctx = new AssemblyLoadContext("gate", isCollectible: true);
        try
        {
            var asm = ctx.LoadFromAssemblyPath(Path.GetFullPath(input));
            // Force metadata resolution of every type (tokens, signatures, base types).
            foreach (var _ in asm.GetTypes()) { }
            Console.WriteLine("STATICGATE pass");
            return 0;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"STATICGATE fail {ex.GetType().Name}");
            return 1;
        }
        finally { ctx.Unload(); }
    }

    // ---- resilience meter (ICSharpCode.Decompiler), eq. (2) ----

    static int Resilience(string orig, string obf, bool json, string? fragment = null)
    {
        // --fragment attributes the IL-pool signals (P/SECRECY/REFLECT) to the fragment's CONTAINING
        // METHOD: block indices renumber after a transform (opaque inserts blocks), so re-resolving the
        // sub-block span on obf is ill-defined — but a fragment-scoped application changes only that
        // fragment inside its method, so the method-level delta IS the fragment's contribution. R/STRUCT
        // stay whole-module (decompiler-based, not cleanly method-scopable).
        // fragment-precise mode (B2): when block indices are addressed, compute R/S/P/REFLECT with the
        // fragment as the denominator (closing the B-entry method-level-attribution debt). Otherwise the
        // whole-module path below runs (method is always null here — FragmentArg requires blocks).
        var fa = FragmentArg.Parse(fragment);
        if (fa is { } f && f.blocks.Length > 0)
            return ResilienceFragment(orig, obf, f.method, f.blocks, json);
        string? method = null;

        // identifier-R (ω1): fraction of orig's meaningful identifiers no longer recoverable from the
        // decompiled obf. Decompiler-based (unlike the IL-pool signals below), so it carries a fixed
        // per-assembly offset even for orig==orig — compare against that baseline, not against 0.
        var originalIdents = MeaningfulIdentifiers(orig);
        string decompiled = DecompileToCSharp(obf);
        var tokens = decompiled.Split(
            new[] { ' ', '\t', '\r', '\n', '.', ',', ';', ':', '(', ')', '{', '}', '<', '>',
                    '[', ']', '=', '+', '-', '*', '/', '!', '&', '|', '"', '\'' },
            StringSplitOptions.RemoveEmptyEntries).ToHashSet(StringComparer.Ordinal);
        int total = originalIdents.Count;
        int recovered = originalIdents.Count(id => tokens.Contains(id));
        double r = total == 0 ? 0.0 : 1.0 - (double)recovered / total;

        // P (ω2) — canonical cyclomatic-complexity increase (formula 2.28); control-flow obfuscation
        // raises V(G) while leaving identifiers (hence R) untouched. Infra scaffold excluded (A6).
        int vgOrig = AssemblyCyclomatic(orig, method);
        int vgObf = AssemblyCyclomatic(obf, method);
        double p = vgOrig == 0 ? 0.0 : (double)(vgObf - vgOrig) / vgOrig;

        // STRUCT (ω2, secondary) — unstructured constructs a decompiler is forced to emit when
        // structured recovery of the (flattened) control flow fails.
        int gotos = Regex.Matches(decompiled, @"\bgoto\b").Count;
        int switches = Regex.Matches(decompiled, @"\bswitch\b").Count;

        // SECRECY (ω3) — fraction of orig's meaningful string literals (ldstr + string const-field
        // metadata) that no longer survive verbatim in obf's literal pool. Measured over the IL pool
        // (not decompiled text) so it is not confounded by identifiers.
        var origLiterals = MeaningfulStrings(orig, method);
        var obfLiterals = MeaningfulStrings(obf, method);
        int sTotal = origLiterals.Count;
        int sRecovered = origLiterals.Count(obfLiterals.Contains);
        double secrecy = sTotal == 0 ? 0.0 : 1.0 - (double)sRecovered / sTotal;

        // ENTROPY — diagnostic ONLY (symbol variety of the literal pool), NOT a randomness claim: XOR
        // with a fixed key is an alphabet relabeling and base64 caps per-char entropy at log2(64)=6.
        double hOrig = MeanStringEntropy(origLiterals);
        double hObf = MeanStringEntropy(obfLiterals);

        // REFLECT (ω4) — fraction of orig's direct call SITES to user-defined methods no longer present
        // as a direct call/callvirt token in obf (converted to reflective dispatch). IL-pool measured.
        // Counts call INSTRUCTIONS, not distinct callee identities, so it is invariant under ω1 renaming
        // (a renamed callee is still a direct user call) and drops only when a site is actually converted.
        // Scoped claim: removal of the static call-graph TOKEN edge, not that the target is unknowable.
        int directOrig = UserDirectCallSites(orig, method);
        int directObf = UserDirectCallSites(obf, method);
        double refl = directOrig == 0 ? 0.0 : 1.0 - (double)directObf / directOrig;

        // REFLECT_DIAG — diagnostic only (raw count of reflective dispatch sites injected), NOT summed
        // into resistance (like ω3 ENTROPY): a site count, not a coverage fraction.
        int sites = ReflectiveSiteCount(obf);

        // S (Stealth 2.29) whole-module: opcode-histogram cosine over user method bodies of orig vs obf.
        double sWhole = 1.0 - Cosine(ModuleOpcodeHist(orig), ModuleOpcodeHist(obf));

        // R_elements (formula 2.28, whole-module): identifier∪string recovery from ILSpy text, with a
        // self-consistent baseline = elements ILSpy recovers from ORIG (the decompiler carries a fixed
        // offset even orig-vs-orig). R_elements = 1 - rec(obf)/rec(orig) ∈ [0,1]. Shared core with the
        // external-decompiler path (resilience-textcorpus) → cross-decompiler apples-to-apples.
        var elemSet = ElementSet(orig);
        string origDecompiled = DecompileToCSharp(orig);
        var (recElemObf, _) = ElementRecovery(elemSet, decompiled);
        var (recElemOrig, _) = ElementRecovery(elemSet, origDecompiled);
        // clamp to the formula-2.28 range [0,1]: obfuscation only removes/renames elements, so
        // recObf ≤ recOrig in practice, but a spurious substring hit on obf-introduced text could
        // otherwise push R below 0 — floor it (no resilience) rather than emit a negative R.
        double rElements = recElemOrig == 0 ? 0.0 : Math.Max(0.0, 1.0 - (double)recElemObf / recElemOrig);

        if (json)
        {
            // resistance signals top-level; ENTROPY / REFLECT_DIAG and raw counts under diagnostics —
            // never summed into a score (A6 computes no weighted Q; that is Phase F). System.Text.Json
            // writes invariant-culture numbers, so this parses on a comma-decimal (uk-UA) host.
            var payload = new
            {
                R = R4(r), S = R4(sWhole), P = R4(p), R_elements = R4(rElements), gotos, switches, SECRECY = R4(secrecy), REFLECT = R4(refl),
                diagnostics = new
                {
                    h_orig = R4(hOrig), h_obf = R4(hObf), reflect_sites = sites,
                    vg_orig = vgOrig, vg_obf = vgObf,
                    direct_calls_orig = directOrig, direct_calls_obf = directObf,
                    idents_recovered = recovered, idents_total = total,
                    secrecy_recovered = sRecovered, secrecy_total = sTotal,
                },
            };
            Console.WriteLine(JsonSerializer.Serialize(payload));
        }
        else
        {
            Console.WriteLine($"RESILIENCE R={r:F4} recovered={recovered} total={total}");
            Console.WriteLine($"COMPLEXITY vg_orig={vgOrig} vg_obf={vgObf} P={p:F4}");
            Console.WriteLine($"STRUCT gotos={gotos} switches={switches}");
            Console.WriteLine($"SECRECY S={secrecy:F4} recovered={sRecovered} total={sTotal}");
            Console.WriteLine($"ENTROPY h_orig={hOrig:F4} h_obf={hObf:F4}");
            Console.WriteLine($"REFLECT O={refl:F4} direct_orig={directOrig} direct_obf={directObf}");
            Console.WriteLine($"REFLECT_DIAG sites={sites}");
        }
        return 0;
    }

    // ---- fragment-precise resistance (B2) ----

    // fragment-precise resistance: R (=SECRECY at fragment scope, faithful 2.28), S (Stealth 2.29),
    // P (2.30, clipped), REFLECT (diagnostic). Denominators are the ORIG fragment (resolved cleanly on
    // untransformed IL); obf-side counts recovered by the scoping invariant (rest byte-identical orig↔obf,
    // proved by verify_scoping) via c_frag(obf) = c_method(obf) − (c_method(orig) − c_frag(orig)). No
    // obf-side block re-resolution (renumbering makes it ill-defined). method-level values are emitted as
    // diagnostics so the debt-closure test can compare fragment-precise vs the diluted attribution in one call.
    static int ResilienceFragment(string orig, string obf, string methodName, int[] blocks, bool json)
    {
        using var origAsm = AssemblyDefinition.ReadAssembly(orig);
        using var obfAsm = AssemblyDefinition.ReadAssembly(obf);
        var origMethod = FindMethodByName(origAsm.MainModule, methodName);
        var obfMethod = FindMethodByName(obfAsm.MainModule, methodName);

        var fragInstrs = Cfg.FragmentInstructions(origMethod, blocks);      // orig IL, matches extractor
        var methodOrigInstrs = origMethod.Body.Instructions;
        var methodObfInstrs = obfMethod.Body.Instructions;

        // R = SECRECY: fraction of the orig fragment's literals no longer present verbatim in obf's pool.
        var fragLits = LiteralsIn(fragInstrs);
        var obfAllLits = MeaningfulStrings(obf, null);
        int litTotal = fragLits.Count;
        int litSurvived = fragLits.Count(obfAllLits.Contains);
        double secrecy = litTotal == 0 ? 0.0 : 1.0 - (double)litSurvived / litTotal;
        double r = secrecy;

        // REFLECT (diagnostic): fraction of the orig fragment's direct user-call sites converted in obf.
        int dcFrag = UserDirectCallsIn(origAsm.MainModule, fragInstrs);
        int dcMethodOrig = UserDirectCallsIn(origAsm.MainModule, methodOrigInstrs);
        int dcMethodObf = UserDirectCallsIn(obfAsm.MainModule, methodObfInstrs);
        int dcFragObf = dcMethodObf - (dcMethodOrig - dcFrag);
        double refl = dcFrag == 0 ? 0.0 : 1.0 - (double)dcFragObf / dcFrag;

        // P: fragment cyclomatic increase, rel-fragment clipped to 1 (formula 2.30 applied at fragment
        // scope). This is a DIAGNOSTIC: the oracle re-normalises the canonical fragment-P to soft-saturation
        // ΔV/(ΔV+k) from the raw V(G) emitted below (vg_frag_*), because the rel-fragment clip saturates on
        // small-V fragments. Both are emitted; downstream chooses. See src/eval/oracle.py:fragment_p.
        int decFrag = DecisionsIn(fragInstrs);
        int decMethodOrig = DecisionsIn(methodOrigInstrs);
        int decMethodObf = DecisionsIn(methodObfInstrs);
        int decFragObf = decMethodObf - (decMethodOrig - decFrag);
        int vgFragOrig = decFrag + 1, vgFragObf = decFragObf + 1;
        double p = Math.Min((double)(vgFragObf - vgFragOrig) / vgFragOrig, 1.0);

        // S (Stealth 2.29): 1 − cos over the fragment opcode histogram (pilot: raw counts, IDF deferred).
        var hFragOrig = OpcodeHist(fragInstrs);
        var hFragObf = FragObfHist(OpcodeHist(methodObfInstrs), OpcodeHist(methodOrigInstrs), hFragOrig);
        double s = 1.0 - Cosine(hFragOrig, hFragObf);

        // method-level counterparts (the diluted attribution B2 replaces) — diagnostics only.
        double reflectMethodLevel = dcMethodOrig == 0 ? 0.0 : 1.0 - (double)dcMethodObf / dcMethodOrig;
        var methodOrigLits = MeaningfulStrings(orig, methodName);
        int mlSurvived = methodOrigLits.Count(obfAllLits.Contains);
        double secrecyMethodLevel = methodOrigLits.Count == 0 ? 0.0 : 1.0 - (double)mlSurvived / methodOrigLits.Count;
        int vgMethodOrig = decMethodOrig + 1, vgMethodObf = decMethodObf + 1;
        double pMethodLevel = Math.Min((double)(vgMethodObf - vgMethodOrig) / vgMethodOrig, 1.0);

        if (json)
        {
            var payload = new
            {
                R = R4(r), S = R4(s), P = R4(p), SECRECY = R4(secrecy), REFLECT = R4(refl),
                diagnostics = new
                {
                    reflect_method_level = R4(reflectMethodLevel),
                    secrecy_method_level = R4(secrecyMethodLevel),
                    p_method_level = R4(pMethodLevel),
                    dc_frag_orig = dcFrag, dc_frag_obf = dcFragObf,
                    dc_method_orig = dcMethodOrig, dc_method_obf = dcMethodObf,
                    vg_frag_orig = vgFragOrig, vg_frag_obf = vgFragObf,
                    vg_method_orig = vgMethodOrig, vg_method_obf = vgMethodObf,
                    lit_frag_total = litTotal, lit_frag_survived = litSurvived,
                    S = R4(s),
                },
            };
            Console.WriteLine(JsonSerializer.Serialize(payload));
        }
        else
        {
            Console.WriteLine($"RESILIENCE R={r:F4} S={s:F4} P={p:F4} SECRECY={secrecy:F4} REFLECT={refl:F4}");
            Console.WriteLine($"METHOD_LEVEL reflect={reflectMethodLevel:F4} secrecy={secrecyMethodLevel:F4} p={pMethodLevel:F4}");
        }
        return 0;
    }

    // ---- fragment-precise meter helpers: count a signal over an arbitrary instruction subset ----

    static MethodDefinition FindMethodByName(ModuleDefinition module, string name)
    {
        foreach (var t in AllTypes(module))
            foreach (var m in t.Methods)
                if (m.HasBody && Cfg.MethodName(m) == name) return m;
        throw new ArgumentException($"method not found: {name}");
    }

    // direct call/callvirt SITES to user-defined methods among the given instructions (same "meaningful"
    // filter UserDirectCallSites uses: callee resolves into this module, not infra/generated/ctor).
    static int UserDirectCallsIn(ModuleDefinition module, IEnumerable<Instruction> instrs)
    {
        int n = 0;
        foreach (var ins in instrs)
        {
            if (ins.OpCode.Code != Code.Call && ins.OpCode.Code != Code.Callvirt) continue;
            if (ins.Operand is not MethodReference mr) continue;
            MethodDefinition? def;
            try { def = mr.Resolve(); } catch { continue; }
            if (def == null || def.Module != module) continue;
            if (InfraTypes.Contains(def.DeclaringType.Name)) continue;
            if (def.IsConstructor || def.IsRuntimeSpecialName) continue;
            if (IsGeneratedType(def.DeclaringType)) continue;
            n++;
        }
        return n;
    }

    static int DecisionsIn(IEnumerable<Instruction> instrs)
    {
        int d = 0;
        foreach (var ins in instrs)
        {
            if (ins.OpCode.Code == Code.Switch) d += ((Instruction[])ins.Operand).Length;
            else if (ins.OpCode.FlowControl == FlowControl.Cond_Branch) d += 1;
        }
        return d;
    }

    static HashSet<string> LiteralsIn(IEnumerable<Instruction> instrs)
    {
        var set = new HashSet<string>(StringComparer.Ordinal);
        foreach (var ins in instrs)
            if (ins.OpCode.Code == Code.Ldstr && ins.Operand is string s && s.Length >= 1) set.Add(s);
        return set;
    }

    static Dictionary<string, int> OpcodeHist(IEnumerable<Instruction> instrs)
    {
        var h = new Dictionary<string, int>();
        foreach (var ins in instrs)
        {
            var k = ins.OpCode.Name;
            h[k] = h.TryGetValue(k, out int v) ? v + 1 : 1;
        }
        return h;
    }

    // fragment's opcode histogram in obf, recovered by the scoping invariant: rest = method(orig) −
    // frag(orig) is byte-identical in obf, so frag(obf) = method(obf) − rest. Counts clamp at 0.
    static Dictionary<string, int> FragObfHist(
        Dictionary<string, int> methodObf, Dictionary<string, int> methodOrig, Dictionary<string, int> fragOrig)
    {
        var rest = new Dictionary<string, int>(methodOrig);
        foreach (var kv in fragOrig) rest[kv.Key] = rest.GetValueOrDefault(kv.Key) - kv.Value;
        var fragObf = new Dictionary<string, int>(methodObf);
        foreach (var kv in rest)
        {
            int v = fragObf.GetValueOrDefault(kv.Key) - kv.Value;
            if (v > 0) fragObf[kv.Key] = v; else fragObf.Remove(kv.Key);
        }
        return fragObf;
    }

    static double Cosine(Dictionary<string, int> a, Dictionary<string, int> b)
    {
        double dot = 0, na = 0, nb = 0;
        foreach (var kv in a) { na += (double)kv.Value * kv.Value; if (b.TryGetValue(kv.Key, out int vb)) dot += (double)kv.Value * vb; }
        foreach (var kv in b) nb += (double)kv.Value * kv.Value;
        if (na == 0 && nb == 0) return 1.0;
        if (na == 0 || nb == 0) return 0.0;
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb));
    }

    // opcode histogram over all user (non-infra, non-generated) method bodies of an assembly.
    static Dictionary<string, int> ModuleOpcodeHist(string path)
    {
        using var asm = AssemblyDefinition.ReadAssembly(path);
        var h = new Dictionary<string, int>();
        foreach (var t in AllTypes(asm.MainModule))
        {
            if (InfraTypes.Contains(t.Name) || IsGeneratedType(t)) continue;
            foreach (var m in t.Methods)
            {
                if (!m.HasBody) continue;
                foreach (var ins in m.Body.Instructions)
                {
                    var k = ins.OpCode.Name;
                    h[k] = h.TryGetValue(k, out int v) ? v + 1 : 1;
                }
            }
        }
        return h;
    }

    // count of direct call/callvirt SITES to user-defined methods, over all user method bodies. Counts
    // call INSTRUCTIONS (not distinct callee identities), so the number is invariant under ω1 renaming —
    // a renamed callee is still a direct user call — and drops only when a site is genuinely converted to
    // reflective dispatch (ω4). "user-defined" = callee resolves to a method in this module; runtime-helper
    // types (InfraTypes) and compiler-generated (<>-named) types/members are excluded on both caller and
    // callee side so injected infrastructure and iterator/lambda plumbing never pollute the population —
    // the same "meaningful" filter identifier-R uses. This is the genuine user call-slice (2.2.2 type 5).
    static int UserDirectCallSites(string path, string? method = null)
    {
        using var asm = AssemblyDefinition.ReadAssembly(path);
        var module = asm.MainModule;
        int n = 0;
        foreach (var t in AllTypes(module))
        {
            if (InfraTypes.Contains(t.Name) || IsGeneratedType(t)) continue;    // caller not infra/generated
            foreach (var m in t.Methods)
            {
                if (!m.HasBody) continue;
                if (method != null && Cfg.MethodName(m) != method) continue;    // --fragment: this method only
                foreach (var ins in m.Body.Instructions)
                {
                    if (ins.OpCode.Code != Code.Call && ins.OpCode.Code != Code.Callvirt) continue;
                    if (ins.Operand is not MethodReference mr) continue;
                    MethodDefinition? def;
                    try { def = mr.Resolve(); } catch { continue; }
                    if (def == null || def.Module != module) continue;          // not user-defined
                    if (InfraTypes.Contains(def.DeclaringType.Name)) continue;
                    if (def.IsConstructor || def.IsRuntimeSpecialName) continue;
                    if (IsGeneratedType(def.DeclaringType)) continue;           // no iterator/lambda plumbing
                    n++;
                }
            }
        }
        return n;
    }

    // compiler-generated types (iterator/async state machines, lambda display classes) — detected by the
    // [CompilerGenerated] attribute FIRST (rename-robust: ω1 changes the type name but not its attributes)
    // with the '<>' name as a fallback for anything unattributed. Their internal calls are plumbing, not
    // the user call-slice ω4 targets; a name-only filter would leak them once ω1 renames <Tokenize>d__N.
    static bool IsGeneratedType(TypeDefinition t) =>
        t.Name.Contains('<') || t.Name.Contains('>') ||
        (t.HasCustomAttributes &&
         t.CustomAttributes.Any(a => a.AttributeType.Name == "CompilerGeneratedAttribute"));

    // count of reflective dispatch sites: direct calls to __Meta::Call in the obfuscated assembly.
    static int ReflectiveSiteCount(string path)
    {
        using var asm = AssemblyDefinition.ReadAssembly(path);
        int n = 0;
        foreach (var t in AllTypes(asm.MainModule))
            foreach (var m in t.Methods)
            {
                if (!m.HasBody) continue;
                foreach (var ins in m.Body.Instructions)
                    if ((ins.OpCode.Code == Code.Call || ins.OpCode.Code == Code.Callvirt)
                        && ins.Operand is MethodReference mr
                        && mr.Name == "Call" && mr.DeclaringType?.Name == "__Meta") n++;
            }
        return n;
    }

    // meaningful string literals of the assembly: ldstr operands across all method bodies plus the
    // string constants of literal fields (what a decompiler prints as `const string X = "..."`).
    static HashSet<string> MeaningfulStrings(string path, string? method = null)
    {
        using var asm = AssemblyDefinition.ReadAssembly(path);
        var set = new HashSet<string>(StringComparer.Ordinal);
        foreach (var t in AllTypes(asm.MainModule))
        {
            // const-field literals are type-level metadata, not a method-body concern — skipped when
            // measuring a single method (--fragment), matching strenc's scoped behaviour.
            if (method == null)
                foreach (var f in t.Fields)
                    if (f.HasConstant && f.Constant is string cs && cs.Length >= 1) set.Add(cs);
            foreach (var m in t.Methods)
            {
                if (!m.HasBody) continue;
                if (method != null && Cfg.MethodName(m) != method) continue; // --fragment: this method only
                foreach (var ins in m.Body.Instructions)
                    if (ins.OpCode.Code == Code.Ldstr && ins.Operand is string s && s.Length >= 1)
                        set.Add(s);
            }
        }
        return set;
    }

    // mean Shannon entropy (bits/char) over a literal pool — diagnostic of symbol variety.
    static double MeanStringEntropy(IEnumerable<string> strings)
    {
        var list = strings.Where(s => s.Length > 0).ToList();
        if (list.Count == 0) return 0.0;
        double sum = 0.0;
        foreach (var s in list)
        {
            var freq = new Dictionary<char, int>();
            foreach (char c in s) freq[c] = freq.TryGetValue(c, out int v) ? v + 1 : 1;
            double len = s.Length, h = 0.0;
            foreach (int count in freq.Values) { double p = count / len; h -= p * Math.Log2(p); }
            sum += h;
        }
        return sum / list.Count;
    }

    // McCabe cyclomatic complexity, decision-count form V(G) = decisions + 1, summed over every
    // method body of the assembly. A conditional branch contributes one decision; a switch with
    // n targets contributes n. Matches the branch-based complexity used by the thesis P/CEDO-C terms
    // and, unlike a decompiler-side count, cannot be inflated by emitting invalid IL (that fails the
    // static/dynamic gates before it is ever measured). Injected scaffold types (InfraTypes: the ω2/ω3/ω4
    // runtime holders + the ω5 __dead type) are excluded so P measures USER control-flow only — otherwise
    // bloat's __dead (up to thousands of methods) and the helper bodies inflate P with infrastructure.
    static int AssemblyCyclomatic(string path, string? method = null)
    {
        using var asm = AssemblyDefinition.ReadAssembly(path);
        int total = 0;
        foreach (var t in AllTypes(asm.MainModule))
        {
            if (InfraTypes.Contains(t.Name)) continue;
            foreach (var m in t.Methods)
            {
                if (!m.HasBody || m.Body.Instructions.Count == 0) continue;
                if (method != null && Cfg.MethodName(m) != method) continue; // --fragment: this method only
                int decisions = 0;
                foreach (var ins in m.Body.Instructions)
                {
                    if (ins.OpCode.Code == Code.Switch)
                        decisions += ((Instruction[])ins.Operand).Length;
                    else if (ins.OpCode.FlowControl == FlowControl.Cond_Branch)
                        decisions += 1;
                }
                total += decisions + 1;
            }
        }
        return total;
    }

    // user-defined, human-meaningful identifiers of the assembly (names a decompiler should reveal)
    static HashSet<string> MeaningfulIdentifiers(string path)
    {
        using var asm = AssemblyDefinition.ReadAssembly(path);
        var set = new HashSet<string>(StringComparer.Ordinal);
        foreach (var t in AllTypes(asm.MainModule))
        {
            AddIfMeaningful(set, t.Name);
            foreach (var m in t.Methods)
                if (!m.IsConstructor && !m.IsRuntimeSpecialName) AddIfMeaningful(set, m.Name);
            foreach (var f in t.Fields)
                if (!f.IsRuntimeSpecialName) AddIfMeaningful(set, f.Name);
        }
        return set;
    }

    static void AddIfMeaningful(HashSet<string> set, string name)
    {
        // skip compiler-generated (<...>) and already-opaque (<=2 chars) names
        if (name.Length > 2 && !name.Contains('<') && !name.Contains('>')) set.Add(name);
    }

    // ---- F2: apples-to-apples element-recovery core (identifiers ∪ strings), shared by the
    //      in-process ILSpy path (R_elements below) and the external-decompiler path
    //      (resilience-textcorpus). Formula 2.28 elements = {identifiers, strings}. ----
    static HashSet<string> ElementSet(string origPath)
    {
        var e = new HashSet<string>(MeaningfulIdentifiers(origPath), StringComparer.Ordinal);
        e.UnionWith(MeaningfulStrings(origPath, null));
        return e;
    }

    // recovered = |{ e ∈ E : e survives verbatim in `text` }|. Identifiers: whole-token match
    // (same delimiter split the ILSpy identifier-R uses). Strings: substring match (a decompiler
    // emits a literal inside quotes with spaces/escapes, so tokenising would fragment it).
    static (int recovered, int total) ElementRecovery(HashSet<string> E, string text)
    {
        var tokens = text.Split(
            new[] { ' ', '\t', '\r', '\n', '.', ',', ';', ':', '(', ')', '{', '}', '<', '>',
                    '[', ']', '=', '+', '-', '*', '/', '!', '&', '|', '"', '\'' },
            StringSplitOptions.RemoveEmptyEntries).ToHashSet(StringComparer.Ordinal);
        int rec = 0;
        foreach (var el in E)
        {
            bool hit = el.IndexOfAny(new[] { ' ', '\t' }) >= 0 ? text.Contains(el) : tokens.Contains(el);
            if (hit) rec++;
        }
        return (rec, E.Count);
    }

    // F2: R_elements from an EXTERNAL decompiler's .cs output (dnSpy). Same ElementSet + ElementRecovery
    // core as the in-process ILSpy path ⇒ cross-decompiler apples-to-apples. Self-consistent baseline
    // (denominator = elements recovered from orig's decompiled text).
    static int ResilienceTextCorpus(string orig, string textOrig, string textObf, bool json)
    {
        var E = ElementSet(orig);
        string ReadCs(string dir) => string.Join("\n",
            Directory.EnumerateFiles(dir, "*.cs", SearchOption.AllDirectories).Select(File.ReadAllText));
        var (recOrig, total) = ElementRecovery(E, ReadCs(textOrig));
        var (recObf, _) = ElementRecovery(E, ReadCs(textObf));
        double r = recOrig == 0 ? 0.0 : Math.Max(0.0, 1.0 - (double)recObf / recOrig);  // clamp to [0,1] (ф.2.28)
        if (json)
            Console.WriteLine(JsonSerializer.Serialize(new {
                R_elements = R4(r), recovered_orig = recOrig, recovered_obf = recObf, n_elements = total }));
        else
            Console.WriteLine($"R_elements={R4(r)} rec_orig={recOrig} rec_obf={recObf} n={total}");
        return 0;
    }

    static string DecompileToCSharp(string path)
    {
        using var file = new PEFile(path);
        var resolver = new UniversalAssemblyResolver(path, false, file.DetectTargetFrameworkId());
        var decompiler = new CSharpDecompiler(path, resolver, new DecompilerSettings());
        return decompiler.DecompileWholeModuleAsString();
    }

    // ---- size overhead, eq. (5) component ----

    static int Size(string orig, string obf, bool json)
    {
        long o = new FileInfo(orig).Length, p = new FileInfo(obf).Length;
        double ds = o == 0 ? 0.0 : (double)(p - o) / o;
        if (json)
            Console.WriteLine(JsonSerializer.Serialize(new { delta_s = R4(ds), orig_bytes = o, obf_bytes = p }));
        else
            Console.WriteLine($"SIZE delta_s={ds:F4} orig_bytes={o} obf_bytes={p}");
        return 0;
    }

    // ---- arg helpers ----

    static string Opt(string[] args, string key)
    {
        for (int i = 0; i < args.Length - 1; i++) if (args[i] == key) return args[i + 1];
        throw new ArgumentException($"missing {key}");
    }

    static string OptOr(string[] args, string key, string dflt)
    {
        for (int i = 0; i < args.Length - 1; i++) if (args[i] == key) return args[i + 1];
        return dflt;
    }

    static string? OptOrNull(string[] args, string key)
    {
        for (int i = 0; i < args.Length - 1; i++) if (args[i] == key) return args[i + 1];
        return null;
    }

    static bool HasFlag(string[] args, string key) => Array.IndexOf(args, key) >= 0;

    static int Fail(string msg) { Console.Error.WriteLine(msg); return 2; }
}
