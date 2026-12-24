$ErrorActionPreference = "Continue"
$staging = $PSScriptRoot
$token = "a2c88ece6175d21d1a07df1e3dca3787"
$log = "$staging\piece_download.log"
function Log($m) { "$(Get-Date -Format HH:mm:ss) $m" | Add-Content $log }
$man = [ordered]@{}
Get-Content "$staging\pieces_sha256.txt" | ForEach-Object { $a = $_ -split '\s+'; if ($a.Count -ge 2) { $man[$a[1].Trim()] = $a[0].Trim() } }
if ($man.Count -ne 56) { Log "FATAL manifest count=$($man.Count)"; Write-Output "FATAL_MANIFEST"; exit 1 }
$pending = [System.Collections.ArrayList]@()
foreach ($n in ($man.Keys | Sort-Object)) {
  $f = "$staging\relay_raw\$n"
  $done = $false
  if (Test-Path $f) { if ((Get-FileHash $f -Algorithm SHA256).Hash.ToLower() -eq $man[$n]) { $done = $true } }
  if (-not $done) { [void]$pending.Add($n) }
}
Log "START pending=$($pending.Count)"
$round = 0
while ($pending.Count -gt 0 -and $round -lt 30) {
  $round++
  $batch = @($pending | Select-Object -First 4)
  $jobs = [ordered]@{}
  foreach ($n in $batch) {
    $jobs[$n] = Start-Job -ScriptBlock {
      param($staging, $token, $n)
      & curl.exe -sS --retry 2 --connect-timeout 30 -o "$staging\relay_raw\$n" "https://gitee.com/api/v5/repos/wei-xiaowei_1/t4-relay-temp-1224/raw/${n}?access_token=$token"
    } -ArgumentList $staging, $token, $n
  }
  $deadline = (Get-Date).AddSeconds(600)
  while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 10
    $running = @($jobs.Values | Where-Object { $_.State -eq 'Running' })
    if ($running.Count -eq 0) { break }
  }
  foreach ($n in $batch) {
    $j = $jobs[$n]
    if ($j.State -eq 'Running') {
      Stop-Job $j -ErrorAction SilentlyContinue
      Get-CimInstance Win32_Process -Filter "Name='curl.exe'" | Where-Object { $_.CommandLine -like "*raw/$n*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
      Log "STALL $n killed"
    }
    Receive-Job $j -ErrorAction SilentlyContinue | Out-Null
    Remove-Job $j -Force -ErrorAction SilentlyContinue
    $f = "$staging\relay_raw\$n"
    $ok = $false
    if (Test-Path $f) { if ((Get-FileHash $f -Algorithm SHA256).Hash.ToLower() -eq $man[$n]) { $ok = $true } }
    if ($ok) { [void]$pending.Remove($n); Log "OK $n remaining=$($pending.Count)" }
    else { if (Test-Path $f) { Remove-Item $f -Force }; Log "RETRY $n" }
  }
}
Log "DONE pending=$($pending.Count) rounds=$round"
if ($pending.Count -eq 0) { Write-Output "ALL_PIECES_VERIFIED" } else { Write-Output "PENDING: $($pending -join ',')" }