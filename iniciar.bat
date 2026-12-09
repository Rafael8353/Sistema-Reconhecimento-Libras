@echo off
rem Abre o Tradutor de Libras no Windows (de dois cliques neste arquivo).
rem Na primeira vez, cria o ambiente "libras" do Miniconda (alguns minutos);
rem nas proximas, so abre o programa.
cd /d "%~dp0"

set "CONDA_BAT="
for %%P in ("%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\anaconda3" "%ProgramData%\anaconda3") do (
    if not defined CONDA_BAT if exist "%%~P\condabin\conda.bat" set "CONDA_BAT=%%~P\condabin\conda.bat"
)
if not defined CONDA_BAT (
    for /f "delims=" %%i in ('where conda.bat 2^>nul') do if not defined CONDA_BAT set "CONDA_BAT=%%i"
)
if not defined CONDA_BAT (
    echo.
    echo Nao encontrei o Miniconda.
    echo Instale em https://www.anaconda.com/download/success ^(opcao Miniconda^) e rode este arquivo de novo.
    echo.
    pause
    exit /b 1
)

call "%CONDA_BAT%" env list | findstr /b /c:"libras " >nul
if errorlevel 1 (
    echo Primeira vez: criando o ambiente do projeto ^(pode levar alguns minutos^)...
    call "%CONDA_BAT%" env create -f environment.yml
    if errorlevel 1 (
        echo.
        echo Nao foi possivel criar o ambiente. Confira a mensagem acima.
        pause
        exit /b 1
    )
)

call "%CONDA_BAT%" activate libras
python scripts\gui_app.py
if errorlevel 1 pause
