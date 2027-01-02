@echo off
rem Called inside the caller's setlocal. All paths are relative to the project root.
if not defined OPENCV_DIR set "OPENCV_DIR=D:/opencv/build/install"
if not exist "%OPENCV_DIR%/include/opencv2/core.hpp" (
    echo [ERROR] Set OPENCV_DIR to the OpenCV install directory.
    exit /b 1
)
where g++.exe >nul 2>&1 || (echo [ERROR] Add MinGW-w64 bin to PATH. & exit /b 1)
for %%I in (g++.exe) do set "CXX_BIN_DIR=%%~dp$PATH:I"
set "PATH=%CXX_BIN_DIR%;%OPENCV_DIR%/x64/mingw/bin;%PATH%"
if not exist build mkdir build
for %%D in (libgomp-1.dll libstdc++-6.dll libgcc_s_seh-1.dll libwinpthread-1.dll) do (
    if exist "%CXX_BIN_DIR%%%D" copy /Y "%CXX_BIN_DIR%%%D" "build\%%D" >nul || exit /b 1
)
set INC=-I"%OPENCV_DIR%/include"
set LIB_BASE=-L"%OPENCV_DIR%/x64/mingw/lib" -lopencv_imgcodecs4130 -lopencv_imgproc4130 -lopencv_core4130
set LIB_Q3=-L"%OPENCV_DIR%/x64/mingw/lib" -lopencv_features2d4130 -lopencv_calib3d4130 -lopencv_flann4130 %LIB_BASE%
exit /b 0
