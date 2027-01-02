@echo off
setlocal EnableExtensions EnableDelayedExpansion
pushd "%~dp0" || exit /b 1

call tools\env.bat || exit /b 1
set "objects="
for %%F in (q3_stitching/core/homography.cpp q3_stitching/core/warp.cpp q3_stitching/features_match.cpp q3_stitching/plot_q3.cpp q3_stitching/main.cpp) do (
    echo [CXX] %%F
    set "extra="
    set "extra=-fno-tree-vrp -fno-tree-ccp -fno-tree-copy-prop"
    g++ -std=c++17 -O2 -Wall !extra! %INC% -c "%%F" -o "build/q3_%%~nF.o" || exit /b 1
    set "objects=!objects! build/q3_%%~nF.o"
)
g++ %objects% %LIB_Q3% -o build/q3.exe || exit /b 1
echo [OK] Built build/q3.exe
if /i "%~1"=="run" (
    build\q3.exe %2
    if not "!errorlevel!"=="0" exit /b 1
)
popd
exit /b 0
