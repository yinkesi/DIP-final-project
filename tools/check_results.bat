@echo off
setlocal
pushd "%~dp0.." || exit /b 1
call tools\env.bat || exit /b 1
g++ -std=c++17 -O1 %INC% tools/check_results.cpp %LIB_BASE% -o build/check_results.exe || exit /b 1
build\check_results.exe %1
if not "%errorlevel%"=="0" exit /b 1
popd
exit /b 0
