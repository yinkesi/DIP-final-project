@echo off
setlocal EnableExtensions
pushd "%~dp0" || exit /b 1
call tools\run_tests.bat || exit /b 1
call tools\check_results.bat || exit /b 1
echo [OK] Unit tests and archived results verified.
popd
exit /b 0
