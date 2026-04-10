@echo off
setlocal

set ENV_NAME=openff_env

conda env list | findstr /B "%ENV_NAME%" >nul 2>&1
if %errorlevel% == 0 (
    conda env update -n %ENV_NAME% -f environment.yml --prune
) else (
    conda env create -n %ENV_NAME% -f environment.yml
)

echo.
echo Установка завершена. 
