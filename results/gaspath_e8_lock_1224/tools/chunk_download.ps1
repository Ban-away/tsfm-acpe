$ErrorActionPreference = "Continue"
$staging = $PSScriptRoot
$key = "$env:USERPROFILE\.ssh\autodl_rsa"
$log = "$staging\chunk_download.log"
function Log($m) { "$(Get-Date -Format HH:mm:ss) $m" | Add-Content $log }
$man = [ordered]@{}
Get-Content "$staging\chunks_sha256.txt" | ForEach-Object { $a = $_ -split '\s+'; if ($a.Count -ge 2) { $man[$a[1].Trim()] = $a[0].Trim() } }
if ($man.Count -ne 59) { Log "FATAL manifest count=$($man.Count) expected 59"; Write-Output "FATAL_MANIFEST"; exit 1 }
$pending = [System.Collections.ArrayList]@()
foreach ($n in ($man.Keys | Sort-Object)) {
  $f = "$staging\chunks\$n"
  $done = $false
  if (Test-Path $f) { $h = (Get-FileHash $f -Algorithm SHA256).Hash.ToLower(); if ($h -eq $man[$n]) { $done = $true } }
  if (-not $done) { [void]$pending.Add($n) }
}
Log "START total=$($man.Count) pending=$($pending.Count)"
$round = 0
while ($pending.Count -gt 0 -and $round -lt 40) {
  $round++
  $batch = @($pending | Select-Object -First 4)
  $jobs = [ordered]@{}
  foreach ($n in $batch) {
    $jobs[$n] = Start-Job -ScriptBlock {
      param($key, $staging, $n)
      & scp.exe -i $key -P 33261 -o BatchMode=yes -o ServerAliveInterval=15 -q "root@connect.nmb1.seetacloud.com:/root/autodl-tmp/_t4_work/chunks/$n" "$staging\chunks\$n"
    } -ArgumentList $key, $staging, $n
  }
  $deadline = (Get-Date).AddSeconds(420)
  while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 10
    $running = @($jobs.Values | Where-Object { $_.State -eq 'Running' })
    if ($running.Count -eq 0) { break }
  }
  foreach ($n in $batch) {
    $j = $jobs[$n]
    if ($j.State -eq 'Running') {
      Stop-Job $j -ErrorAction SilentlyContinue
      Get-CimInstance Win32_Process -Filter "Name='scp.exe' OR Name='ssh.exe'" | Where-Object { $_.CommandLine -like "*chunks/$n*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
      Log "STALL $n killed"
    }
    Receive-Job $j -ErrorAction SilentlyContinue | Out-Null
    Remove-Job $j -Force -ErrorAction SilentlyContinue
    $f = "$staging\chunks\$n"
    $ok = $false
    if (Test-Path $f) { $h = (Get-FileHash $f -Algorithm SHA256).Hash.ToLower(); if ($h -eq $man[$n]) { $ok = $true } }
    if ($ok) { [void]$pending.Remove($n); Log "OK $n remaining=$($pending.Count)" }
    else { if (Test-Path $f) { Remove-Item $f -Force }; Log "RETRY $n" }
  }
}
Log "DONE pending=$($pending.Count) rounds=$round"
if ($pending.Count -eq 0) { Write-Output "ALL_CHUNKS_VERIFIED" } else { Write-Output "PENDING: $($pending -join ',')" }
