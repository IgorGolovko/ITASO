// --fragment address parsing: "<Cfg.MethodName>#b<i,j,k>" -> (method, block indices). A null/empty
// address means "no restriction" (assembly-global, back-compat). The method string must match
// Cfg.MethodName exactly on the transform side, so the same fragment the extractor emitted is scoped.

using System;
using System.Linq;

static class FragmentArg
{
    public static (string method, int[] blocks)? Parse(string? addr)
    {
        if (string.IsNullOrEmpty(addr)) return null;
        int hash = addr.LastIndexOf("#b", StringComparison.Ordinal);
        if (hash < 0) throw new ArgumentException($"bad --fragment '{addr}' (expected <method>#b<i,j,...>)");
        string method = addr[..hash];
        int[] blocks = addr[(hash + 2)..]
            .Split(',', StringSplitOptions.RemoveEmptyEntries)
            .Select(int.Parse).ToArray();
        if (blocks.Length == 0) throw new ArgumentException($"--fragment '{addr}' has no block indices");
        return (method, blocks);
    }
}
