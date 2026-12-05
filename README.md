# Adaptive obfuscation for .NET assemblies

This repository contains the source code accompanying the dissertation *Information Technology for Adaptive Software Obfuscation*. The software extracts features from fragments of Common Intermediate Language (CIL) code, uses predictions from trained models to select obfuscation strategies for each fragment, and records which candidate transformations pass validation.

## Repository layout

| Directory | Purpose |
| --- | --- |
| `src/Obfuscator` | Reads CIL, extracts fragment features, and transforms assemblies. |
| `src/AdaptiveObfuscator` | Provides the command-line interface for processing an assembly. |
| `src/eval/models` | Prepares model inputs, implements the base models, and selects strategies. |
| `src/eval/deploy` | Contains the launch scripts and the source code for the `DemoLib` example. |
| `src/SampleLib`, `src/SampleLib.Tests` | Provide a sample library and its functional tests. |

## Build the engine

With the .NET 10 SDK installed, run the following command from the repository root.

```powershell
dotnet build .\src\Obfuscator\Obfuscator.csproj -c Release
```

## Use the trained models

The launcher expects a Python environment at `src/eval/models/.venv`. Package versions are listed in `src/eval/models/requirements-models.txt`.

To run inference, place a compatible set of model files in `src/eval/models/prod`. The required files are `manifest.json`, `ae.pt`, `lstm.pt`, `transformer.pt`, and `gb.joblib`. The trained models and experimental datasets are kept separately from the source code.
