// obfuscate --transform strenc — omega_3 string/data encryption (thesis b_de, data obfuscation).
//
//   obfuscate --transform strenc --in <dll> --out <dll>
//       Replaces every plaintext string literal with an encrypted form recovered at runtime.
//       Each `ldstr "s"` becomes `ldstr <base64(xor(utf8(s), key))>` followed by
//       `call string __StrEnc::D(string)`, which base64-decodes, XORs against the key, and returns
//       the original string. String const-field metadata (the `Constant` blob a decompiler prints as
//       `const string X = "..."`) is encrypted in place too, so no plaintext literal survives in
//       either the #US heap or the constant table. Stack-neutral (ldstr pushes 1, D pops 1 pushes 1),
//       no block reordering — safe inside exception handlers.
//
// The XOR cipher is a lightweight, dependency-free reversible transform: it removes plaintext (the
// SECRECY signal) but does NOT produce cryptographically random ciphertext, so the entropy delta is a
// diagnostic of symbol variety, not randomness (see the ω3 design spec / methods/string-encryption).

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Mono.Cecil;
using Mono.Cecil.Cil;
using Mono.Cecil.Rocks;   // SimplifyMacros / OptimizeMacros

static class StringEncrypt
{
    const string HolderType = "__StrEnc";
    const string KeyField = "__k";
    const string DecryptMethod = "D";

    // fixed multi-byte XOR key (value irrelevant to correctness — D reverses whatever was used)
    static readonly byte[] Key = { 0x5A, 0xA5, 0x3C, 0xC3, 0x69, 0x96, 0x0F, 0xF0 };

    public static int Run(string input, string output, string? fragment = null)
    {
        var frag = FragmentArg.Parse(fragment);
        using var asm = AssemblyDefinition.ReadAssembly(input);
        var module = asm.MainModule;
        var (keyField, decrypt) = EnsureRuntime(module);

        int literals = 0, consts = 0;
        foreach (var type in AllTypes(module).ToList())
        {
            if (type.Name == HolderType) continue;              // never touch our own runtime

            // encrypt string const-field metadata (inlined at use sites, never read at runtime).
            // Skipped under --fragment: a fragment owns method-body ldstr, not type-level const fields.
            if (frag == null)
                foreach (var f in type.Fields)
                    if (f.HasConstant && f.Constant is string cs && IsMeaningful(cs))
                    { f.Constant = Encode(cs); consts++; }

            foreach (var m in type.Methods.ToList())
            {
                if (!m.HasBody || m.Body.Instructions.Count == 0) continue;
                if (frag != null && Cfg.MethodName(m) != frag.Value.method) continue; // scoped: this method only
                if (!m.Body.Instructions.Any(i => i.OpCode.Code == Code.Ldstr &&
                                                  i.Operand is string s0 && IsMeaningful(s0))) continue;

                // fragment ldstr set captured on ORIGINAL IL by identity, before SimplifyMacros (the
                // ldstr objects persist across widening).
                var fragInstrs = frag == null ? null : Cfg.FragmentInstructions(m, frag.Value.blocks);

                m.Body.SimplifyMacros();                        // widen short branches before insertion
                // snapshot AFTER simplify, BEFORE rewrite — so the injected base64 ldstr is never re-encrypted
                var targets = m.Body.Instructions
                    .Where(i => i.OpCode.Code == Code.Ldstr && i.Operand is string s && IsMeaningful(s)
                                && (fragInstrs == null || fragInstrs.Contains(i)))
                    .ToList();
                var il = m.Body.GetILProcessor();
                foreach (var ins in targets)
                {
                    ins.Operand = Encode((string)ins.Operand);  // ldstr <ciphertext>
                    il.InsertAfter(ins, il.Create(OpCodes.Call, decrypt));
                    literals++;
                }
                m.Body.OptimizeMacros();
            }
        }

        asm.Write(output);
        Console.WriteLine($"STRENC literals={literals} consts={consts} " +
                          $"scope={(frag == null ? "assembly" : frag.Value.method)} out={Path.GetFileName(output)}");
        return 0;
    }

    static bool IsMeaningful(string s) => s.Length >= 1;

    static string Encode(string plain)
    {
        var bytes = Encoding.UTF8.GetBytes(plain);
        for (int i = 0; i < bytes.Length; i++) bytes[i] ^= Key[i % Key.Length];
        return Convert.ToBase64String(bytes);
    }

    // ---- runtime holder: assembly-internal key + decryptor ----
    // Both members are assembly-internal (not private): D is called from every rewritten type's
    // methods and reads __k, and the CLR rejects cross-type access to a private member at JIT time
    // (Method/FieldAccessException) — which staticgate does not catch. This is the A3 ω2 lesson.

    static (FieldReference key, MethodReference decrypt) EnsureRuntime(ModuleDefinition module)
    {
        var existing = module.Types.FirstOrDefault(t => t.Name == HolderType);
        if (existing != null)
            return (existing.Fields.First(f => f.Name == KeyField),
                    existing.Methods.First(m => m.Name == DecryptMethod));

        var holder = new TypeDefinition("", HolderType,
            Mono.Cecil.TypeAttributes.NotPublic | Mono.Cecil.TypeAttributes.Sealed |
            Mono.Cecil.TypeAttributes.Class | Mono.Cecil.TypeAttributes.BeforeFieldInit,
            module.TypeSystem.Object);
        module.Types.Add(holder);

        var byteArray = new ArrayType(module.TypeSystem.Byte);
        var keyField = new FieldDefinition(KeyField,
            Mono.Cecil.FieldAttributes.Assembly | Mono.Cecil.FieldAttributes.Static |
            Mono.Cecil.FieldAttributes.InitOnly, byteArray);
        holder.Fields.Add(keyField);

        BuildKeyCctor(module, holder, keyField, byteArray);
        var decrypt = BuildDecryptor(module, holder, keyField, byteArray);
        return (keyField, decrypt);
    }

    // static .cctor: __k = new byte[] { Key[0], Key[1], ... }
    static void BuildKeyCctor(ModuleDefinition module, TypeDefinition holder, FieldDefinition keyField,
                              ArrayType byteArray)
    {
        var cctor = new MethodDefinition(".cctor",
            Mono.Cecil.MethodAttributes.Private | Mono.Cecil.MethodAttributes.Static |
            Mono.Cecil.MethodAttributes.HideBySig | Mono.Cecil.MethodAttributes.SpecialName |
            Mono.Cecil.MethodAttributes.RTSpecialName,
            module.TypeSystem.Void);
        var il = cctor.Body.GetILProcessor();
        il.Emit(OpCodes.Ldc_I4, Key.Length);
        il.Emit(OpCodes.Newarr, module.TypeSystem.Byte);
        for (int i = 0; i < Key.Length; i++)
        {
            il.Emit(OpCodes.Dup);
            il.Emit(OpCodes.Ldc_I4, i);
            il.Emit(OpCodes.Ldc_I4, (int)Key[i]);
            il.Emit(OpCodes.Stelem_I1);
        }
        il.Emit(OpCodes.Stsfld, keyField);
        il.Emit(OpCodes.Ret);
        cctor.Body.MaxStackSize = 4;
        holder.Methods.Add(cctor);
    }

    // internal static string D(string b64):
    //   byte[] data = Convert.FromBase64String(b64);
    //   for (int i = 0; i < data.Length; i++) data[i] = (byte)(data[i] ^ __k[i % __k.Length]);
    //   return Encoding.UTF8.GetString(data);
    static MethodReference BuildDecryptor(ModuleDefinition module, TypeDefinition holder,
                                          FieldDefinition keyField, ArrayType byteArray)
    {
        var mFromBase64 = module.ImportReference(
            typeof(Convert).GetMethod(nameof(Convert.FromBase64String), new[] { typeof(string) }));
        var mGetUtf8 = module.ImportReference(
            typeof(Encoding).GetProperty(nameof(Encoding.UTF8))!.GetGetMethod());
        var mGetString = module.ImportReference(
            typeof(Encoding).GetMethod(nameof(Encoding.GetString), new[] { typeof(byte[]) }));

        var d = new MethodDefinition(DecryptMethod,
            Mono.Cecil.MethodAttributes.Assembly | Mono.Cecil.MethodAttributes.Static |
            Mono.Cecil.MethodAttributes.HideBySig,
            module.TypeSystem.String);
        d.Parameters.Add(new ParameterDefinition("b64", Mono.Cecil.ParameterAttributes.None,
                                                 module.TypeSystem.String));
        var body = d.Body;
        body.InitLocals = true;
        var data = new VariableDefinition(byteArray);   // [0]
        var idx = new VariableDefinition(module.TypeSystem.Int32); // [1]
        body.Variables.Add(data);
        body.Variables.Add(idx);

        var il = body.GetILProcessor();
        // data = Convert.FromBase64String(b64)
        il.Emit(OpCodes.Ldarg_0);
        il.Emit(OpCodes.Call, mFromBase64);
        il.Emit(OpCodes.Stloc, data);
        // i = 0; goto check
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Stloc, idx);
        var check = il.Create(OpCodes.Ldloc, idx);
        il.Emit(OpCodes.Br, check);

        // loop body: data[i] = (byte)(data[i] ^ __k[i % __k.Length])
        var loop = il.Create(OpCodes.Ldloc, data);      // array (store target)
        il.Append(loop);
        il.Emit(OpCodes.Ldloc, idx);                    // index
        il.Emit(OpCodes.Ldloc, data);                   // data[i] value...
        il.Emit(OpCodes.Ldloc, idx);
        il.Emit(OpCodes.Ldelem_U1);
        il.Emit(OpCodes.Ldsfld, keyField);              // __k[i % len]
        il.Emit(OpCodes.Ldloc, idx);
        il.Emit(OpCodes.Ldsfld, keyField);
        il.Emit(OpCodes.Ldlen);
        il.Emit(OpCodes.Conv_I4);
        il.Emit(OpCodes.Rem);
        il.Emit(OpCodes.Ldelem_U1);
        il.Emit(OpCodes.Xor);
        il.Emit(OpCodes.Conv_U1);
        il.Emit(OpCodes.Stelem_I1);
        // i++
        il.Emit(OpCodes.Ldloc, idx);
        il.Emit(OpCodes.Ldc_I4_1);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Stloc, idx);
        // check: i < data.Length
        il.Append(check);
        il.Emit(OpCodes.Ldloc, data);
        il.Emit(OpCodes.Ldlen);
        il.Emit(OpCodes.Conv_I4);
        il.Emit(OpCodes.Blt, loop);
        // return Encoding.UTF8.GetString(data)
        il.Emit(OpCodes.Call, mGetUtf8);
        il.Emit(OpCodes.Ldloc, data);
        il.Emit(OpCodes.Callvirt, mGetString);
        il.Emit(OpCodes.Ret);
        body.MaxStackSize = 8;

        holder.Methods.Add(d);
        return d;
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
