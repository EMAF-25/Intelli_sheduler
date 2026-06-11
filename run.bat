@echo off
setlocal
set PY=C:\Users\CSA\AppData\Local\Programs\Python\Python311\python.exe
set SCRIPTS=C:\Users\CSA\AppData\Local\Programs\Python\Python311\Scripts

if "%1"=="test" (
    echo Running Phase 1 tests...
    %PY% -m pytest tests/test_phase1.py -v
    goto :eof
)
if "%1"=="smoke" (
    echo Running smoke demo...
    %PY% main.py
    goto :eof
)
if "%1"=="dashboard" (
    echo Launching Streamlit dashboard...
    %SCRIPTS%\streamlit.exe run app\dashboard.py
    goto :eof
)
if "%1"=="train" (
    echo Training PPO agent...
    %PY% -m rl.train
    goto :eof
)
if "%1"=="eval" (
    echo Running evaluation...
    %PY% -m evaluation.evaluator
    goto :eof
)
if "%1"=="import" (
    echo Importing dataset and retraining predictor...
    set PYTHONIOENCODING=utf-8
    %PY% import_dataset.py
    goto :eof
)
if "%1"=="alltest" (
    echo Running all tests...
    %PY% -m pytest tests/ -v
    goto :eof
)

echo Usage: run.bat [test^|smoke^|dashboard^|train^|eval^|import^|alltest]
