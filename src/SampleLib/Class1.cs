using System;
using System.Collections.Generic;
using System.Linq;

namespace SampleLib;

/// <summary>
/// A small but behaviourally non-trivial library used as the subject assembly of the
/// DESSERT'2026 real micro-experiment. Its public API is exercised by SampleLib.Tests;
/// the obfuscator rewrites this assembly and the gate re-runs those tests against the result.
/// </summary>
public static class TextMetrics
{
    private const string Vowels = "aeiouAEIOU";

    /// <summary>Counts the vowels in <paramref name="text"/> (public API — tested).</summary>
    public static int CountVowels(string text)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        int n = 0;
        foreach (char c in text)
            if (IsVowel(c)) n++;
        return n;
    }

    /// <summary>Returns the words of <paramref name="text"/> ordered by descending length (public API — tested).</summary>
    public static IReadOnlyList<string> WordsByLength(string text)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        return Tokenize(text).OrderByDescending(w => w.Length).ThenBy(w => w, StringComparer.Ordinal).ToList();
    }

    /// <summary>Shannon entropy (bits/char) of the character distribution (public API — tested).</summary>
    public static double Entropy(string text)
    {
        if (string.IsNullOrEmpty(text)) return 0.0;
        var freq = new Dictionary<char, int>();
        foreach (char c in text) freq[c] = freq.TryGetValue(c, out int v) ? v + 1 : 1;
        double len = text.Length, h = 0.0;
        foreach (int count in freq.Values)
        {
            double p = count / len;
            h -= p * Math.Log2(p);
        }
        return h;
    }

    /// <summary>
    /// Fixture for fragment-precise metering (B2): two user calls + two string literals split across
    /// two CFG blocks, so a fragment scoped to the first block has a fragment-local denominator of 1
    /// (not the method total of 2). SampleLib's other methods carry ≤1 signal/method and cannot expose
    /// the method-level-attribution dilution the fragment-precise meter fixes (public API — tested).
    /// </summary>
    public static string Classify(string s)
    {
        var head = Tag(s, "hi");                 // block 0: ldstr "hi" + call Tag
        if (s.Length > 3)
            return Tag(head, "lo");              // block 1: ldstr "lo" + call Tag
        return head;                             // block 2
    }

    // ---- DFG fixtures (block-level def-use; SampleLib is corpus-EXCLUDED, so these cannot
    //      perturb the trio). Assertions in test_dfg_fragmentize.py check algorithm invariants
    //      (reachability, cross-block dependency, entry-arg def, no-dataflow → no edges), NOT
    //      exact Roslyn block indices, so they are robust to codegen. ----

    /// <summary>Loop-carried local: `acc`/`i` are defined then used across CFG blocks → guarantees
    /// at least one cross-block DFG edge. Arg `seed` is used in the loop condition.</summary>
    public static long DfgLoop(int seed)
    {
        long acc = 0;
        for (int i = 0; i < seed; i++)
            acc = acc + i;
        return acc;
    }

    /// <summary>Arg used only AFTER a branch that does not read it (the branch tests DateTime, not
    /// `a`), so the sole edge into the arg-using block must originate at the synthetic entry def
    /// (block 0).</summary>
    public static int DfgArgAfterBranch(int a)
    {
        if (DateTime.UtcNow.Ticks > 0)
            return a + 1;
        return 0;
    }

    /// <summary>No locals, no argument reads → no def-use → empty dfgEdges (negative case:
    /// the builder must not fabricate edges).</summary>
    public static int DfgConst() => 42;

    // ---- private helpers: targets of the structure-preserving (safe) rename transform ----

    private static string Tag(string s, string k) => k + ":" + s;

    private static bool IsVowel(char c) => Vowels.IndexOf(c) >= 0;

    private static IEnumerable<string> Tokenize(string text)
    {
        foreach (var token in text.Split(new[] { ' ', '\t', '\n', '\r', '.', ',', ';', ':' },
                                         StringSplitOptions.RemoveEmptyEntries))
            yield return token;
    }
}
