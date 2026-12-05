import os, pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import obfuscate_assembly as oa

REPO = pathlib.Path(__file__).resolve().parent.parent.parent.parent
SAMPLELIB = REPO / "src" / "SampleLib" / "bin" / "Release" / "net10.0" / "SampleLib.dll"
OBF = REPO / "src" / "Obfuscator" / "bin" / "Release" / "net10.0" / "Obfuscator.dll"


def test_end_to_end_smoke_samplelib(tmp_path):
    subprocess.run(["dotnet", "build", str(REPO / "src" / "SampleLib" / "SampleLib.csproj"),
                    "-c", "Release"], check=True)
    out = tmp_path / "out.dll"
    report = oa.obfuscate(SAMPLELIB, out, work=tmp_path)
    assert out.exists()
    # out.dll must load in the CLR (static gate)
    rc = subprocess.run(["dotnet", str(OBF), "staticgate", "--in", str(out)]).returncode
    assert rc == 0
    assert report["meta"]["gate"] == "static-only"
    assert "warnings" in report["meta"]
    assert report["coverage"]["n_candidates"] >= 0


def test_end_to_end_acceptance_out_of_corpus(tmp_path):
    demo = REPO / "src" / "eval" / "deploy" / "demolib"
    subprocess.run(["dotnet", "build", str(demo / "DemoLib.csproj"), "-c", "Release"], check=True)
    dll = demo / "bin" / "Release" / "net10.0" / "DemoLib.dll"
    assert dll.exists()
    out = tmp_path / "DemoLib.obf.dll"
    report = oa.obfuscate(dll, out, work=tmp_path)
    assert out.exists()
    rc = subprocess.run(["dotnet", str(OBF), "staticgate", "--in", str(out)]).returncode
    assert rc == 0                                        # obfuscated out-of-corpus lib still loads
    assert report["meta"]["input"] == "DemoLib.dll"
    assert "oov" in report["meta"] and report["coverage"]["n_fragments"] > 0


def test_launcher_runs(tmp_path):
    launcher = REPO / "src" / "eval" / "deploy" / "adaptive-obfuscate.cmd"
    out = tmp_path / "out.dll"
    env = dict(os.environ, PYTHONUTF8="1")
    rc = subprocess.run([str(launcher), "--in", str(SAMPLELIB), "--out", str(out)], env=env).returncode
    assert rc == 0 and out.exists()


def test_csharp_wrapper_exe(tmp_path):
    proj = REPO / "src" / "AdaptiveObfuscator" / "AdaptiveObfuscator.csproj"
    subprocess.run(["dotnet", "build", str(proj), "-c", "Release"], check=True)
    exe = REPO / "src" / "AdaptiveObfuscator" / "bin" / "Release" / "net10.0" / "AdaptiveObfuscator.dll"
    out = tmp_path / "out.dll"
    rc = subprocess.run(["dotnet", str(exe), "--in", str(SAMPLELIB), "--out", str(out)]).returncode
    assert rc == 0 and out.exists()
