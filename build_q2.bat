@echo off
setlocal EnableExtensions EnableDelayedExpansion
pushd "%~dp0" || exit /b 1

call tools\env.bat || exit /b 1
set "objects="
for %%F in (q1_conv_freq/core/convolution.cpp q2_edge/core/canny.cpp q2_edge/core/operators.cpp q2_edge/plot_q2.cpp q2_edge/main.cpp) do (
    echo [CXX] %%F
    set "extra="
    if "%%~nF"=="main" set "extra=-fno-tree-vrp -fno-tree-ccp -fno-tree-copy-prop"
    if "%%~nF"=="plot_q2" set "extra=-fno-tree-vrp -fno-tree-ccp -fno-tree-copy-prop"
    g++ -std=c++17 -O2 -Wall !extra! %INC% -c "%%F" -o "build/q2_%%~nF.o" || exit /b 1
    set "objects=!objects! build/q2_%%~nF.o"
)
g++ %objects% %LIB_BASE% -o build/q2.exe || exit /b 1
echo [OK] Built build/q2.exe
if /i "%~1"=="run" (
    build\q2.exe %2
    if not "!errorlevel!"=="0" exit /b 1
)
popd
exit /b 0
