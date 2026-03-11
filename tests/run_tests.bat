@echo off
REM convenience wrapper for running the project's pytest suite on Windows
REM usage: run_tests.bat

SETLOCAL ENABLEDELAYEDEXPANSION

REM project root is one directory up from this script
SET ROOT_DIR=%~dp0..
PUSHD "%ROOT_DIR%"

IF NOT EXIST "venv\Scripts\python.exe" (
    echo error: virtualenv python not found at "%ROOT_DIR%\venv\Scripts\python.exe" >&2
    POPD
    EXIT /B 1
)

"venv\Scripts\python.exe" -m pytest "%ROOT_DIR%\tests" -v --tb=short

POPD
