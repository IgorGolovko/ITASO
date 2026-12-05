@echo off
set PYTHONUTF8=1
set HERE=%~dp0
"%HERE%..\models\.venv\Scripts\python.exe" "%HERE%obfuscate_assembly.py" %*
