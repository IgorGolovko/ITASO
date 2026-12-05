using System;
using System.Linq;
using SampleLib;
using Xunit;

namespace SampleLib.Tests;

/// <summary>
/// Reference behaviour of the subject assembly. The DESSERT'2026 gate re-runs exactly
/// these tests against the obfuscated assembly; test-equivalence (6) holds iff every
/// outcome here is reproduced.
/// </summary>
public class TextMetricsTests
{
    [Theory]
    [InlineData("", 0)]
    [InlineData("rhythm", 0)]
    [InlineData("Obfuscation", 5)]
    [InlineData("AEIOU aeiou", 10)]
    public void CountVowels_matches_reference(string input, int expected)
        => Assert.Equal(expected, TextMetrics.CountVowels(input));

    [Fact]
    public void CountVowels_null_throws()
        => Assert.Throws<ArgumentNullException>(() => TextMetrics.CountVowels(null!));

    [Fact]
    public void WordsByLength_orders_by_descending_length_then_ordinal()
    {
        var result = TextMetrics.WordsByLength("the quick brown fox; jumps. over").ToArray();
        Assert.Equal(new[] { "brown", "jumps", "quick", "over", "fox", "the" }, result);
    }

    [Fact]
    public void Entropy_of_uniform_four_symbols_is_two_bits()
        => Assert.Equal(2.0, TextMetrics.Entropy("abcd"), 10);

    [Fact]
    public void Entropy_of_empty_is_zero()
        => Assert.Equal(0.0, TextMetrics.Entropy(""));

    [Theory]
    [InlineData("abcd", "lo:hi:abcd")]   // length > 3 -> both tags applied
    [InlineData("ab", "hi:ab")]          // length <= 3 -> only the first tag
    public void Classify_TagsByLength(string input, string expected)
        => Assert.Equal(expected, TextMetrics.Classify(input));
}
