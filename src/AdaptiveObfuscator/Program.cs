using System.Diagnostics;
// Thin launcher: shells the bundled Python orchestrator (Феатура G). Locates the repo-relative
// venv + obfuscate_assembly.py relative to the executable, forwards all args, mirrors exit code.
var exeDir = AppContext.BaseDirectory;
var repo = new DirectoryInfo(exeDir);
while (repo is not null && !File.Exists(Path.Combine(repo.FullName, "src", "eval", "deploy", "obfuscate_assembly.py")))
    repo = repo.Parent;
if (repo is null) { Console.Error.WriteLine("cannot locate src/eval/deploy/obfuscate_assembly.py"); return 2; }
var py = Path.Combine(repo.FullName, "src", "eval", "models", ".venv", "Scripts", "python.exe");
var script = Path.Combine(repo.FullName, "src", "eval", "deploy", "obfuscate_assembly.py");
var psi = new ProcessStartInfo(py) { UseShellExecute = false };
psi.Environment["PYTHONUTF8"] = "1";
psi.ArgumentList.Add(script);
foreach (var a in args) psi.ArgumentList.Add(a);
var p = Process.Start(psi)!;
p.WaitForExit();
return p.ExitCode;
