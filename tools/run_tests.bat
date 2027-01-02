@echo off
setlocal EnableExtensions EnableDelayedExpansion
pushd "%~dp0.." || exit /b 1
call tools\env.bat || exit /b 1
if /i "%~1"=="q3" goto q3
for %%F in (q1_conv_freq/core/convolution.cpp q1_conv_freq/core/fourier.cpp q2_edge/core/canny.cpp q2_edge/core/operators.cpp) do (
    echo [CXX] %%F
    g++ -std=c++17 -O1 %INC% -c %%F -o build/ut_%%~nF.o || exit /b 1
)
call :test test_q1 "build/ut_convolution.o build/ut_fourier.o" || exit /b 1
for %%T in (test_q2_canny test_q2_operators) do (
    call :test %%T "build/ut_convolution.o build/ut_canny.o build/ut_operators.o" || exit /b 1
)
:q3
set "LIB_BASE=%LIB_Q3%"
call :test test_q3_stitch "q3_stitching/core/homography.cpp q3_stitching/core/warp.cpp q3_stitching/features_match.cpp" || exit /b 1
echo [OK] All requested C++ unit tests passed.
popd
exit /b 0

:test
echo [CXX] tools/%1.cpp
g++ -std=c++17 -O1 %INC% tools/%1.cpp %~2 %LIB_BASE% -o build/%1.exe || exit /b 1
build\%1.exe
if not "%errorlevel%"=="0" exit /b 1
exit /b 0
