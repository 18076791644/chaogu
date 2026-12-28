@echo off
setlocal
if not defined DRAGON_HOST exit /b 2
title Dragon Cloud
echo Open http://127.0.0.1:18787/ after Connected.
echo Keep this window open. Type k and press Enter to show the private access code.
if /i "%~1"=="--test" goto test
ssh.exe -t -o "UserKnownHostsFile=%USERPROFILE%/.ssh/dragon-ecs-known" -o StrictHostKeyChecking=yes -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=12 -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -i "%USERPROFILE%\.ssh\dragon-ecs-guangzhou" -L 127.0.0.1:18787:127.0.0.1:8787 dragon@%DRAGON_HOST% "echo Connected; read -r answer; if [ x$answer = xk ]; then cat tiger/.access; fi; sleep infinity"
if errorlevel 1 pause
exit /b
:test
ssh.exe -T -o "UserKnownHostsFile=%USERPROFILE%/.ssh/dragon-ecs-known" -o StrictHostKeyChecking=yes -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=12 -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -i "%USERPROFILE%\.ssh\dragon-ecs-guangzhou" -L 127.0.0.1:18787:127.0.0.1:8787 dragon@%DRAGON_HOST% "echo Connected; sleep 12"
