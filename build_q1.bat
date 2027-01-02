@echo off
setlocal EnableExtensions EnableDelayedExpansion
pushd "%~dp0" || exit /b 1
call tools\env.bat || exit /b 1
set "objects="
for %%F in (q1_conv_freq/core/convolution.cpp q1_conv_freq/core/fourier.cpp q1_conv_freq/plot_q1.cpp q1_conv_freq/main.cpp) do (
    echo [CXX] %%F
    set "extra="
    if "%%~nF"=="plot_q1" set "extra=-fno-tree-vrp -fno-tree-ccp -fno-tree-copy-prop"
    g++ -std=c++17 -O2 -Wall !extra! %INC% -c "%%F" -o "build/q1_%%~nF.o" || exit /b 1
    set "objects=!objects! build/q1_%%~nF.o"
)
g++ %objects% %LIB_BASE% -o build/q1.exe || exit /b 1
echo [OK] Built build/q1.exe
if /i "%~1"=="run" (
    build\q1.exe %2
    if not "!errorlevel!"=="0" exit /b 1
)
popd
exit /b 0
