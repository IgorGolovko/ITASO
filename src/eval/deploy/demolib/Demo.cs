namespace DemoLib;
public static class Demo
{
    public static string Greet(string who) => "hello, " + who + "!";
    public static int Sum(int[] xs) { int s = 0; foreach (var x in xs) s += x * 2 + 1; return s; }
    public static bool IsPrime(int n) {
        if (n < 2) return false;
        for (int i = 2; i * i <= n; i++) if (n % i == 0) return false;
        return true;
    }
    public static string Classify(int n) => IsPrime(n) ? "prime:" + n : "composite:" + n;
}
