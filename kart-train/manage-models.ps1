<#
  KartSim 학습 모델 관리 (대화형)

  - webclone\farm\state\runs 아래의 학습 작업과, farm/pack 및 local-worker 사본을 보여 줍니다.
  - 선택한 작업의 학습 폴더, pack 사본, worker 사본, hub.json 기록을 함께 삭제합니다.
  - 게임 개인 기록(Documents\카트라이더\플레이어 자료)과 리플레이/KSV 파일은 건드리지 않습니다.
  - 패널/학습 서비스가 실행 중이면 안전을 위해 거부합니다. (고급: -Force)
  - 미리보기만 하려면 -DryRun
#>
param(
  [switch]$Force,
  [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
try {
  [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
  $OutputEncoding = [Console]::OutputEncoding
} catch { }

$Root = $PSScriptRoot
if (-not $Root) { $Root = Split-Path -Parent $MyInvocation.MyCommand.Path }

$Farm         = Join-Path $Root 'webclone\farm'
$State        = Join-Path $Farm 'state'
$Runs         = Join-Path $State 'runs'
$Hub          = Join-Path $State 'hub.json'
$Local        = Join-Path $Root 'webclone\local'
$Autopilot    = Join-Path $Local 'autopilot.json'
$LogPath      = Join-Path $Local 'model-manager.log'
$Utf8NoBom    = New-Object System.Text.UTF8Encoding($false)
$ServicePorts = @(8890, 8865, 8895, 8892)
$StatusNames  = @{
  queued   = '대기'
  running  = '학습 중'
  stopping = '중지 중'
  stopped  = '중지됨'
  killed   = '강제 종료'
  done     = '완료'
  failed   = '오류'
}

function Write-Log {
  param([string]$Text)
  try {
    $folder = Split-Path -Parent $LogPath
    if (-not (Test-Path -LiteralPath $folder)) {
      New-Item -ItemType Directory -Path $folder -Force | Out-Null
    }
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Text
    Add-Content -LiteralPath $LogPath -Value $line -Encoding UTF8
  } catch { }
}

function Format-Size {
  param([long]$Bytes)
  if ($Bytes -ge 1GB) { return ('{0:F2} GB' -f ($Bytes / 1GB)) }
  if ($Bytes -ge 1MB) { return ('{0:F1} MB' -f ($Bytes / 1MB)) }
  if ($Bytes -ge 1KB) { return ('{0:F0} KB' -f ($Bytes / 1KB)) }
  return ('{0} B' -f $Bytes)
}

function Test-Under {
  param([string]$Path, [string]$Parent)
  $prefix = $Parent.TrimEnd('\') + '\'
  return $Path.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)
}

function Get-ArgValue {
  param($List, [string]$Name)
  if (-not $List) { return $null }
  $items = @($List)
  for ($i = 0; $i -lt $items.Count - 1; $i++) {
    if ([string]$items[$i] -eq $Name) { return [string]$items[$i + 1] }
  }
  return $null
}

function Get-HubData {
  if (-not (Test-Path -LiteralPath $Hub)) {
    return [pscustomobject]@{ Raw = $null; Jobs = @{} }
  }
  $raw = Get-Content -LiteralPath $Hub -Raw -Encoding UTF8 | ConvertFrom-Json
  $jobs = @{}
  if ($raw -and $raw.PSObject.Properties['jobs'] -and $raw.jobs) {
    foreach ($property in $raw.jobs.PSObject.Properties) {
      $jobs[$property.Name] = $property.Value
    }
  }
  return [pscustomobject]@{ Raw = $raw; Jobs = $jobs }
}

function Get-PackDirs {
  $dirs = New-Object 'System.Collections.Generic.List[string]'
  $canonical = Join-Path $Farm 'pack'
  if (Test-Path -LiteralPath $canonical) { $dirs.Add($canonical) }
  $worker = Join-Path $Farm 'local-worker'
  $base = Join-Path $worker 'pack'
  if (Test-Path -LiteralPath $base) { $dirs.Add($base) }
  if (Test-Path -LiteralPath $worker) {
    Get-ChildItem -LiteralPath $worker -Directory -Filter 'slot-*' -ErrorAction SilentlyContinue | ForEach-Object {
      $slotPack = Join-Path $_.FullName 'pack'
      if (Test-Path -LiteralPath $slotPack) { $dirs.Add($slotPack) }
    }
  }
  return @($dirs | Select-Object -Unique)
}

function Get-PathSize {
  param([string]$Path)
  if (-not (Test-Path -LiteralPath $Path)) { return 0L }
  $item = Get-Item -LiteralPath $Path -Force
  if ($item.PSIsContainer) {
    $sum = (Get-ChildItem -LiteralPath $Path -Recurse -File -ErrorAction SilentlyContinue |
            Measure-Object -Property Length -Sum).Sum
    if ($sum) { return [long]$sum }
    return 0L
  }
  return [long]$item.Length
}

function Get-BestFromCsv {
  param([string]$Path)
  $tail = Get-Content -LiteralPath $Path -Tail 20 -ErrorAction SilentlyContinue
  for ($i = $tail.Count - 1; $i -ge 0; $i--) {
    $line = [string]$tail[$i]
    if (-not $line) { continue }
    $parts = $line -split ','
    if ($parts.Count -ge 15) {
      $value = $parts[14].Trim()
      if ($value -match '^[0-9]+(?:\.[0-9]+)?$') { return [double]$value }
    }
  }
  return $null
}

function Get-ModelItems {
  param($HubData)

  $packDirs = @(Get-PackDirs)
  $runDirs = New-Object 'System.Collections.Generic.List[object]'
  if (Test-Path -LiteralPath $Runs) {
    Get-ChildItem -LiteralPath $Runs -Directory -ErrorAction SilentlyContinue | ForEach-Object { $runDirs.Add($_) }
  }
  foreach ($pack in $packDirs) {
    $packRuns = Join-Path $pack 'runs'
    if (Test-Path -LiteralPath $packRuns) {
      Get-ChildItem -LiteralPath $packRuns -Directory -ErrorAction SilentlyContinue | ForEach-Object { $runDirs.Add($_) }
    }
  }

  $runsByName = @{}
  foreach ($dir in $runDirs) {
    if (-not $runsByName.ContainsKey($dir.Name)) {
      $runsByName[$dir.Name] = New-Object 'System.Collections.Generic.List[object]'
    }
    $runsByName[$dir.Name].Add($dir)
  }

  $names = New-Object 'System.Collections.Generic.HashSet[string]'
  foreach ($name in $runsByName.Keys) { [void]$names.Add($name) }
  foreach ($name in $HubData.Jobs.Keys) { [void]$names.Add($name) }

  $canonicalPack = (Join-Path $Farm 'pack')
  $items = New-Object 'System.Collections.Generic.List[object]'

  foreach ($name in $names) {
    $dirs = @()
    if ($runsByName.ContainsKey($name)) { $dirs = @($runsByName[$name] | ForEach-Object { $_ }) }

    $packFiles = @()
    foreach ($pack in $packDirs) {
      $file = Join-Path $pack ($name + '.pt')
      if (Test-Path -LiteralPath $file) { $packFiles += Get-Item -LiteralPath $file -Force }
    }

    $job = $null
    if ($HubData.Jobs.ContainsKey($name)) { $job = $HubData.Jobs[$name] }
    $argsList = @()
    if ($job -and $job.PSObject.Properties['args']) { $argsList = @($job.args) }

    $map = Get-ArgValue $argsList '--map'
    if (-not $map) {
      if ($name -match '^(.+?)-(?:s1|s2|x)-') { $map = $Matches[1] } else { $map = '' }
    }

    $kart = Get-ArgValue $argsList '--kart'
    if (-not $kart) {
      if ($name -match '-k(\d+)') { $kart = $Matches[1] } else { $kart = '0' }
    }

    $init = Get-ArgValue $argsList '--init'
    if ($name -match '-x-') { $stage = '실험' }
    elseif ($init -or $name -match '-s2-') { $stage = '2단계' }
    elseif ($name -match '-s1-') { $stage = '1단계' }
    else { $stage = '기타' }

    $status = '기록 없음'
    if ($job -and $job.PSObject.Properties['status']) {
      $rawStatus = [string]$job.status
      if ($StatusNames.ContainsKey($rawStatus)) { $status = $StatusNames[$rawStatus] }
      else { $status = $rawStatus }
    }

    $submitted = 0.0
    if ($job -and $job.PSObject.Properties['submitted']) { $submitted = [double]$job.submitted }

    $lastWrite = [datetime]'1970-01-01'
    foreach ($dir in $dirs) {
      if ($dir.LastWriteTime -gt $lastWrite) { $lastWrite = $dir.LastWriteTime }
    }
    foreach ($file in $packFiles) {
      if ($file.LastWriteTime -gt $lastWrite) { $lastWrite = $file.LastWriteTime }
    }

    $best = $null
    foreach ($dir in $dirs) {
      $csv = Join-Path $dir.FullName 'progress.csv'
      if (Test-Path -LiteralPath $csv) {
        $best = Get-BestFromCsv $csv
        if ($null -ne $best) { break }
      }
    }
    if ($null -eq $best) {
      foreach ($dir in $dirs) {
        $records = Join-Path $dir.FullName 'records'
        if (Test-Path -LiteralPath $records) {
          $times = @()
          Get-ChildItem -LiteralPath $records -File -Filter '*.json' -ErrorAction SilentlyContinue | ForEach-Object {
            if ($_.BaseName -match '-([0-9]+(?:\.[0-9]+)?)s$') { $times += [double]$Matches[1] }
          }
          if ($times.Count -gt 0) {
            $best = ($times | Measure-Object -Minimum).Minimum
            break
          }
        }
      }
    }
    if ($null -eq $best) {
      foreach ($dir in $dirs) {
        $log = Join-Path $dir.FullName 'log.txt'
        if (Test-Path -LiteralPath $log) {
          $lines = @(Get-Content -LiteralPath $log -Tail 400 -ErrorAction SilentlyContinue)
          for ($i = $lines.Count - 1; $i -ge 0; $i--) {
            if ([string]$lines[$i] -match 'best=([0-9]+(?:\.[0-9]+)?)') {
              $best = [double]$Matches[1]
              break
            }
          }
          if ($null -ne $best) { break }
        }
      }
    }

    $size = 0L
    foreach ($dir in $dirs) { $size += Get-PathSize $dir.FullName }
    foreach ($file in $packFiles) { $size += [long]$file.Length }

    $hasCanonical = $false
    $hasWorker = $false
    foreach ($dir in $dirs) {
      if (Test-Under $dir.FullName $Runs) { $hasCanonical = $true }
      if (Test-Under $dir.FullName (Join-Path $Farm 'local-worker')) { $hasWorker = $true }
    }
    $hasCanonicalPack = $false
    foreach ($file in $packFiles) {
      if ([string]::Equals($file.DirectoryName, $canonicalPack, [System.StringComparison]::OrdinalIgnoreCase)) {
        $hasCanonicalPack = $true
      } else {
        $hasWorker = $true
      }
    }
    $flags = '{0} {1} {2}' -f $(if ($hasCanonical) { 'R' } else { '-' }),
                              $(if ($hasCanonicalPack) { 'P' } else { '-' }),
                              $(if ($hasWorker) { 'W' } else { '-' })

    $ptFiles = @()
    foreach ($dir in $dirs) {
      Get-ChildItem -LiteralPath $dir.FullName -File -Filter '*.pt' -ErrorAction SilentlyContinue | ForEach-Object {
        $ptFiles += $_.Name
      }
    }
    $ptFiles = @($ptFiles | Select-Object -Unique | Sort-Object)

    $items.Add([pscustomobject]@{
      Name      = $name
      Map       = $map
      Kart      = $kart
      Stage     = $stage
      Status    = $status
      Best      = $best
      Size      = $size
      LastWrite = $lastWrite
      Submitted = $submitted
      RunDirs   = @($dirs)
      PackFiles = @($packFiles)
      InHub     = $HubData.Jobs.ContainsKey($name)
      Flags     = $flags
      PtFiles   = $ptFiles
    })
  }

  return @($items | Sort-Object -Property @{ Expression = 'LastWrite'; Descending = $true }, @{ Expression = 'Name'; Descending = $false })
}

function Get-AppProcesses {
  $found = @()
  try { $processes = Get-CimInstance Win32_Process -ErrorAction Stop } catch { return @() }
  foreach ($process in $processes) {
    $command = [string]$process.CommandLine
    if (-not $command) { continue }
    if ($command.IndexOf($Root, [System.StringComparison]::OrdinalIgnoreCase) -lt 0) { continue }
    if ($command -match '(?i)(panel\.py|farm\.py|worker\.py|env-server\.mjs|worker_dashboard\.py)') {
      $found += [pscustomobject]@{
        PID         = $process.ProcessId
        Name        = $process.Name
        CommandLine = $command
      }
    }
  }
  return @($found)
}

function Get-ListeningServicePorts {
  $listening = @()
  try {
    $connections = Get-NetTCPConnection -State Listen -ErrorAction Stop
    foreach ($connection in $connections) {
      if ($ServicePorts -contains [int]$connection.LocalPort) { $listening += [int]$connection.LocalPort }
    }
  } catch {
    foreach ($port in $ServicePorts) {
      $client = New-Object System.Net.Sockets.TcpClient
      try {
        $task = $client.ConnectAsync('127.0.0.1', $port)
        if ($task.Wait(150)) { $listening += $port }
      } catch { } finally { $client.Close() }
    }
  }
  return @($listening | Select-Object -Unique | Sort-Object)
}

function Test-ServicesStopped {
  if ($Force) { return $true }
  $processes = @(Get-AppProcesses)
  $ports = @(Get-ListeningServicePorts)
  if ($processes.Count -eq 0 -and $ports.Count -eq 0) { return $true }

  Write-Host ''
  Write-Host '패널이나 학습이 아직 실행 중입니다.' -ForegroundColor Yellow
  Write-Host 'start.bat 창을 닫고, 게임/패널/학습을 모두 종료한 뒤 다시 실행해 주세요.' -ForegroundColor Yellow
  Write-Host '(게임 본체만 켜져 있는 것은 괜찮습니다.)' -ForegroundColor DarkGray
  if ($processes.Count -gt 0) {
    Write-Host ''
    Write-Host '실행 중인 프로세스:' -ForegroundColor Yellow
    foreach ($process in $processes) {
      $command = $process.CommandLine
      if ($command.Length -gt 100) { $command = $command.Substring(0, 99) + '…' }
      Write-Host ('  PID {0}  {1}' -f $process.PID, $process.Name) -ForegroundColor Yellow
      Write-Host ('    {0}' -f $command) -ForegroundColor DarkGray
    }
  }
  if ($ports.Count -gt 0) {
    Write-Host ''
    Write-Host ('사용 중인 포트: {0}' -f ($ports -join ', ')) -ForegroundColor Yellow
    Write-Host '다른 프로그램이 이 포트를 쓰고 있을 수 있습니다. 해당 프로그램도 종료해 주세요.' -ForegroundColor DarkGray
  }
  Write-Host ''
  Write-Host '정말 강제로 진행하려면: manage-models.bat -Force' -ForegroundColor DarkGray
  return $false
}

function Read-Selection {
  param([string]$Text, [int]$Count)
  $result = [pscustomobject]@{ Quit = $false; Items = @() }
  $value = $Text.Trim()
  if ($value -in @('q', 'quit', 'exit')) {
    $result.Quit = $true
    return $result
  }
  if ($value -in @('a', 'all', '*')) {
    $result.Items = @(1..$Count)
    return $result
  }
  $set = New-Object 'System.Collections.Generic.SortedSet[int]'
  foreach ($part in ($value -split '[,\s]+')) {
    if (-not $part) { continue }
    if ($part -match '^(\d+)\s*-\s*(\d+)$') {
      $first = [int]$Matches[1]
      $last = [int]$Matches[2]
      if ($first -gt $last) { $swap = $first; $first = $last; $last = $swap }
      if ($first -lt 1 -or $last -gt $Count) {
        throw ('번호 범위를 확인해 주세요: {0} (1~{1})' -f $part, $Count)
      }
      for ($i = $first; $i -le $last; $i++) { [void]$set.Add($i) }
    } elseif ($part -match '^\d+$') {
      $index = [int]$part
      if ($index -lt 1 -or $index -gt $Count) {
        throw ('번호 범위를 확인해 주세요: {0} (1~{1})' -f $index, $Count)
      }
      [void]$set.Add($index)
    } else {
      throw ('알 수 없는 입력입니다: {0}' -f $part)
    }
  }
  if ($set.Count -eq 0) { throw '번호를 하나 이상 선택해 주세요.' }
  $result.Items = @($set | ForEach-Object { $_ })
  return $result
}

function Write-Json {
  param([string]$Path, $Object)
  $json = $Object | ConvertTo-Json -Depth 40
  $temporary = $Path + '.tmp'
  [System.IO.File]::WriteAllText($temporary, $json, $Utf8NoBom)
  if (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path -Force }
  Move-Item -LiteralPath $temporary -Destination $Path -Force
}

function Update-Autopilot {
  param($Deleted)
  if (-not (Test-Path -LiteralPath $Autopilot)) { return }
  try {
    $planFile = Get-Content -LiteralPath $Autopilot -Raw -Encoding UTF8 | ConvertFrom-Json
  } catch {
    Write-Host 'autopilot.json을 읽지 못해 계획 정리는 건너뜁니다.' -ForegroundColor Yellow
    return
  }
  if (-not ($planFile.PSObject.Properties['plans']) -or -not $planFile.plans) { return }

  $changed = $false
  foreach ($plan in @($planFile.plans)) {
    if (-not $plan) { continue }

    $current = @()
    if ($plan.PSObject.Properties['job'] -and $plan.job) { $current += [string]$plan.job }
    if ($plan.PSObject.Properties['origin'] -and $plan.origin) { $current += [string]$plan.origin }
    if ($plan.PSObject.Properties['waiting'] -and $plan.waiting) {
      if ($plan.waiting.PSObject.Properties['job'] -and $plan.waiting.job) { $current += [string]$plan.waiting.job }
      if ($plan.waiting.PSObject.Properties['model'] -and $plan.waiting.model) { $current += [string]$plan.waiting.model }
    }
    if ($plan.PSObject.Properties['coach'] -and $plan.coach -and
        $plan.coach.PSObject.Properties['asked'] -and $plan.coach.asked) {
      $current += [string]$plan.coach.asked
    }
    $currentHit = @($current | Where-Object { $Deleted.Contains([string]$_) })

    $historyHit = $false
    if ($plan.PSObject.Properties['jobs'] -and $plan.jobs) {
      $historyHit = @($plan.jobs | Where-Object { $Deleted.Contains([string]$_) }).Count -gt 0
    }

    if ($currentHit.Count -eq 0 -and -not $historyHit) { continue }
    $changed = $true

    if ($historyHit) {
      $keep = @($plan.jobs | Where-Object { -not $Deleted.Contains([string]$_) })
      $plan | Add-Member -NotePropertyName jobs -NotePropertyValue $keep -Force
    }
    if ($currentHit.Count -gt 0) {
      $plan | Add-Member -NotePropertyName dismissed -NotePropertyValue $true -Force
      if ($plan.PSObject.Properties['state'] -and $plan.state -eq 'running') {
        $plan | Add-Member -NotePropertyName state -NotePropertyValue 'stopped' -Force
        $plan | Add-Member -NotePropertyName message -NotePropertyValue '모델이 삭제되어 이 훈련 계획을 멈췄습니다.' -Force
        if ($plan.PSObject.Properties['waiting']) {
          $plan | Add-Member -NotePropertyName waiting -NotePropertyValue $null -Force
        }
      }
    }
  }

  if ($changed) {
    Write-Json $Autopilot $planFile
    Write-Host 'autopilot.json의 관련 계획을 정리했습니다.' -ForegroundColor Green
    Write-Log 'autopilot.json cleaned.'
  }
}

function Remove-Models {
  param($Selected)

  $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
  $backupDir = Join-Path $Local 'model-manager-backups'
  if (-not (Test-Path -LiteralPath $backupDir)) {
    New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
  }
  if (Test-Path -LiteralPath $Hub) {
    Copy-Item -LiteralPath $Hub -Destination (Join-Path $backupDir ('hub-{0}.json' -f $stamp)) -Force
  }
  if (Test-Path -LiteralPath $Autopilot) {
    Copy-Item -LiteralPath $Autopilot -Destination (Join-Path $backupDir ('autopilot-{0}.json' -f $stamp)) -Force
  }
  Write-Host ''
  Write-Host ('메타데이터 백업: {0}' -f $backupDir) -ForegroundColor DarkGray

  $hubData = Get-HubData
  $deleted = New-Object 'System.Collections.Generic.HashSet[string]'
  $errors = New-Object 'System.Collections.Generic.List[string]'
  $freed = 0L

  foreach ($item in $Selected) {
    Write-Host ''
    Write-Host ('[{0}]' -f $item.Name) -ForegroundColor Cyan
    $jobOk = $true
    $label = if ($DryRun) { '미리보기' } else { '삭제됨' }

    foreach ($dir in @($item.RunDirs)) {
      $bytes = Get-PathSize $dir.FullName
      try {
        if (-not $DryRun) { Remove-Item -LiteralPath $dir.FullName -Recurse -Force -ErrorAction Stop }
        Write-Host ('  {0} 폴더: {1}' -f $label, $dir.FullName) -ForegroundColor Green
        $freed += $bytes
      } catch {
        $jobOk = $false
        $message = '폴더 삭제 실패: {0} — {1}' -f $dir.FullName, $_.Exception.Message
        $errors.Add($message)
        Write-Host ('  {0}' -f $message) -ForegroundColor Red
      }
    }

    foreach ($file in @($item.PackFiles)) {
      $bytes = [long]$file.Length
      try {
        if (-not $DryRun) { Remove-Item -LiteralPath $file.FullName -Force -ErrorAction Stop }
        Write-Host ('  {0} 파일: {1}' -f $label, $file.FullName) -ForegroundColor Green
        $freed += $bytes
      } catch {
        $jobOk = $false
        $message = '파일 삭제 실패: {0} — {1}' -f $file.FullName, $_.Exception.Message
        $errors.Add($message)
        Write-Host ('  {0}' -f $message) -ForegroundColor Red
      }
    }

    if ($DryRun) {
      if ($item.InHub) { Write-Host '  hub.json 기록도 삭제 예정' -ForegroundColor DarkGray }
      continue
    }

    if ($jobOk) {
      $removedHub = $false
      if ($hubData.Raw -and $hubData.Raw.PSObject.Properties['jobs'] -and $hubData.Raw.jobs) {
        $property = $hubData.Raw.jobs.PSObject.Properties[$item.Name]
        if ($property) {
          $hubData.Raw.jobs.PSObject.Properties.Remove($item.Name)
          $removedHub = $true
        }
      }
      [void]$deleted.Add($item.Name)
      if ($removedHub) { Write-Host '  hub.json 기록 삭제' -ForegroundColor Green }
    } else {
      Write-Host '  일부 파일을 지우지 못해 hub.json 기록은 남겨 두었습니다.' -ForegroundColor Yellow
    }
  }

  if ($DryRun) {
    Write-Host ''
    Write-Host ('미리보기 완료: {0}개 작업, {1}을(를) 삭제할 예정입니다. 실제 파일은 그대로입니다.' -f
                $Selected.Count, (Format-Size $freed)) -ForegroundColor Yellow
    Write-Log ('미리보기: ' + (($Selected | ForEach-Object { $_.Name }) -join ', '))
    return
  }

  if ($deleted.Count -gt 0) {
    if ($hubData.Raw) {
      try {
        Write-Json $Hub $hubData.Raw
        Write-Host 'hub.json을 갱신했습니다.' -ForegroundColor Green
      } catch {
        $message = 'hub.json 저장 실패: {0}' -f $_.Exception.Message
        $errors.Add($message)
        Write-Host ('  {0}' -f $message) -ForegroundColor Red
      }
    }
    try {
      Update-Autopilot $deleted
    } catch {
      $message = 'autopilot.json 정리 실패: {0}' -f $_.Exception.Message
      $errors.Add($message)
      Write-Host ('  {0}' -f $message) -ForegroundColor Red
    }
  }

  Write-Host ''
  Write-Host ('완료: 완전히 정리된 작업 {0}개, 삭제된 용량 {1}' -f $deleted.Count, (Format-Size $freed)) -ForegroundColor Green
  if ($errors.Count -gt 0) {
    Write-Host ('오류 {0}건:' -f $errors.Count) -ForegroundColor Red
    foreach ($errorText in $errors) { Write-Host ('  - {0}' -f $errorText) -ForegroundColor Red }
  }

  $logText = '삭제: ' + (($deleted | Sort-Object) -join ', ') + ' / ' + (Format-Size $freed)
  if ($errors.Count -gt 0) { $logText += ' / 오류: ' + ($errors -join ' | ') }
  Write-Log $logText
}

function Clear-Screen {
  if (-not [Console]::IsInputRedirected) {
    try { Clear-Host } catch { }
  }
}

function Show-Header {
  Write-Host '============================================================' -ForegroundColor Cyan
  Write-Host '  KartSim 학습 모델 관리' -ForegroundColor Cyan
  Write-Host '   - 훈련된 모델(작업)을 골라 삭제합니다.' -ForegroundColor Gray
  Write-Host '   - 학습 폴더(runs), pack 사본, worker 사본, hub 기록을 함께 지웁니다.' -ForegroundColor Gray
  Write-Host '   - 게임 개인 기록과 리플레이/KSV 파일은 건드리지 않습니다.' -ForegroundColor Gray
  if ($DryRun) { Write-Host '   * 미리보기 모드: 실제로 삭제하지 않습니다.' -ForegroundColor Yellow }
  Write-Host '============================================================' -ForegroundColor Cyan
}

function Show-List {
  param($Items)
  $total = 0L
  foreach ($item in $Items) { $total += [long]$item.Size }
  Write-Host ''
  Write-Host ('총 {0}개 학습 모델 · {1}' -f $Items.Count, (Format-Size $total)) -ForegroundColor White
  Write-Host ''
  Write-Host ('{0,4}  {1,-44}  {2,-12}  {3,-5}  {4,-5}  {5,-7}  {6,9}  {7,8}  {8}' -f
              '#', '작업 이름', '맵', '차량', '단계', '상태', '최고', '크기', '사본') -ForegroundColor DarkCyan
  Write-Host ('-' * 122) -ForegroundColor DarkGray
  $index = 0
  foreach ($item in $Items) {
    $index++
    $name = $item.Name
    if ($name.Length -gt 44) { $name = $name.Substring(0, 43) + '…' }
    $map = if ($item.Map) { $item.Map } else { '-' }
    $best = if ($null -ne $item.Best) { '{0:F3}초' -f [double]$item.Best } else { '-' }
    Write-Host ('{0,4}  {1,-44}  {2,-12}  {3,-5}  {4,-5}  {5,-7}  {6,9}  {7,8}  {8}' -f
                $index, $name, $map, $item.Kart, $item.Stage, $item.Status, $best,
                (Format-Size $item.Size), $item.Flags)
  }
  Write-Host ''
  Write-Host '사본: R=본체 학습 폴더, P=pack 사본, W=worker 사본 (해당 사본도 함께 삭제됩니다)' -ForegroundColor DarkGray
  Write-Host ''
}

function Show-Selection {
  param($Items)
  Write-Host ''
  Write-Host '다음 항목을 영구 삭제합니다:' -ForegroundColor Yellow
  foreach ($item in $Items) {
    Write-Host ('  - {0}' -f $item.Name) -ForegroundColor White
    $best = if ($null -ne $item.Best) { '{0:F3}초' -f [double]$item.Best } else { '-' }
    Write-Host ('    맵 {0} · 차량 {1} · {2} · {3} · 최고 {4} · {5}' -f
                $(if ($item.Map) { $item.Map } else { '-' }), $item.Kart, $item.Stage, $item.Status,
                $best, (Format-Size $item.Size)) -ForegroundColor Gray
    if ($item.PtFiles.Count -gt 0) {
      Write-Host ('    모델 파일: {0}' -f ($item.PtFiles -join ', ')) -ForegroundColor DarkGray
    }
    foreach ($dir in @($item.RunDirs)) {
      Write-Host ('    폴더: {0}' -f $dir.FullName) -ForegroundColor DarkGray
    }
    foreach ($file in @($item.PackFiles)) {
      Write-Host ('    파일: {0}' -f $file.FullName) -ForegroundColor DarkGray
    }
    if ($item.InHub) { Write-Host '    hub.json 기록' -ForegroundColor DarkGray }
  }
}

# ---- main ----

if (-not (Test-Path -LiteralPath $Farm)) {
  Write-Host ''
  Write-Host 'kart-train 폴더에서 실행해 주세요.' -ForegroundColor Red
  Write-Host ('이 스크립트 위치: {0}' -f $Root) -ForegroundColor DarkGray
  Write-Host 'manage-models.bat 과 manage-models.ps1 을 kart-train 폴더에 함께 두어야 합니다.' -ForegroundColor DarkGray
  exit 1
}

if (-not (Test-ServicesStopped)) { exit 1 }

try {
  $hubData = Get-HubData
} catch {
  Write-Host ('hub.json을 읽을 수 없습니다: {0}' -f $_.Exception.Message) -ForegroundColor Red
  exit 1
}

$items = @(Get-ModelItems $hubData)
if ($items.Count -eq 0) {
  Clear-Screen
  Show-Header
  Write-Host ''
  Write-Host '삭제할 학습 모델이 없습니다.' -ForegroundColor Green
  if (-not [Console]::IsInputRedirected) { [void](Read-Host 'Enter를 누르면 닫힙니다') }
  exit 0
}

while ($true) {
  $hubData = Get-HubData
  $items = @(Get-ModelItems $hubData)
  if ($items.Count -eq 0) {
    Clear-Screen
    Show-Header
    Write-Host ''
    Write-Host '삭제할 학습 모델이 더 없습니다.' -ForegroundColor Green
    break
  }

  Clear-Screen
  Show-Header
  Show-List $items
  Write-Host '번호를 쉼표로 구분해 입력하세요. (예: 1,3,5 / 범위: 2-4 / 전체: a / 종료: q)' -ForegroundColor White
  $answer = Read-Host '선택'

  try {
    $selection = Read-Selection $answer $items.Count
  } catch {
    Write-Host ''
    Write-Host $_.Exception.Message -ForegroundColor Yellow
    Start-Sleep -Milliseconds 900
    continue
  }

  if ($selection.Quit) { break }

  $selected = @($selection.Items | ForEach-Object { $items[$_ - 1] })
  Show-Selection $selected
  Write-Host ''
  $confirm = Read-Host "정말 삭제하려면 DELETE 를 입력하세요 (취소: Enter)"
  if ($confirm -ne 'DELETE') {
    Write-Host '취소했습니다.' -ForegroundColor Yellow
    Start-Sleep -Milliseconds 700
    continue
  }

  Remove-Models $selected
  Write-Host ''
  [void](Read-Host 'Enter를 누르면 목록을 새로 고칩니다')
}

Write-Host ''
Write-Host '종료합니다.' -ForegroundColor DarkGray
if (-not [Console]::IsInputRedirected) { [void](Read-Host 'Enter를 누르면 닫힙니다') }
exit 0
