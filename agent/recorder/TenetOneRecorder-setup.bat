@echo off
setlocal
set DEST=%USERPROFILE%\TenetOneRecorder
set OUT=%USERPROFILE%\TenetOneRecordings
if not exist "%DEST%" mkdir "%DEST%"
if not exist "%OUT%" mkdir "%OUT%"
if /I not "%~dp0" == "%DEST%\" copy /Y "%~dp0tenetone-recorder-agent.jar" "%DEST%\tenetone-recorder-agent.jar" >nul
echo TenetOne recorder installed.
echo.
echo In Minecraft Launcher:
echo   Installations -^> edit your 1.8.9 profile -^> More Options -^> JVM Arguments
echo   Lunar: use Custom JVM Arguments, not Java Path/badlion-java-path
echo.
echo Add this argument without deleting -Xmx:
echo   -javaagent:%DEST%\tenetone-recorder-agent.jar
echo.
echo This exact argument has been copied to your clipboard.
echo -javaagent:%DEST%\tenetone-recorder-agent.jar| clip
echo Paste it into Custom JVM Arguments. Do not paste it into Java Path.
echo.
echo Then start Minecraft. The recorder window appears and records automatically when you join a server.
echo Output folder: %OUT%
echo.
pause
start "" "%OUT%"
