# Run the auction recorder (default: wait until 09:14:50 today; add --now for a single test round)
# Usage: powershell -ExecutionPolicy Bypass -File scripts\run_auction_recorder.ps1
#        powershell -ExecutionPolicy Bypass -File scripts\run_auction_recorder.ps1 --now
$root = "D:\vibecoding_project\p1\dragon_hunter_pc"
& "D:\conda\python.exe" "$root\src\dh\live\auction_recorder.py" @args
