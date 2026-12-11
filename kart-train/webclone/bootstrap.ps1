# Installs what setup_env.py needs before it can run: Python 3.10+ and Node.js 22+. Windows, no admin rights needed.
# Downloads come from the official sites (python.org, nodejs.org). Every download is checked: Python against a pinned
# sha256, Node.js against SHASUMS256.txt.
# Python is installed for the current user; Node.js is unpacked into <project>\.tools\node (the launchers add it to PATH).
# Selected executables are written to <project>\.cache\python-path.txt and node-path.txt.
#   -Fresh  ignore what is installed (test run: Node.js is unpacked again, Python is only downloaded and checked)
param([switch]$Fresh)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
$Root = Split-Path -Parent $PSScriptRoot
$Cache = Join-Path $Root '.cache'
$Tools = Join-Path $Root '.tools'
New-Item -ItemType Directory -Force $Cache | Out-Null

$PyVersion = '3.11.9'
$PyFile = "python-$PyVersion-amd64.exe"
$PySha = '5EE42C4EEE1E6B4464BB23722F90B45303F79442DF63083F05322F1785F5FDDE'
$PyMirrors = @("https://www.python.org/ftp/python/$PyVersion/")
$NodeMajor = 24
$NodeMirrors = @('https://nodejs.org/dist/')

function Say($mark, $text) { Write-Host "[$mark] $text" }
function HostOf($url) { ([uri]$url).Host }

function Speed($url) {
    # bytes per second for the first 512 KB; 0 when there is no answer within 8 seconds
    $out = & curl.exe -s -L -r 0-524287 --max-time 8 -o NUL -w '%{http_code} %{speed_download}' $url 2>$null
    $parts = "$out".Trim().Split(' ')
    if ($parts.Count -eq 2 -and $parts[0] -match '^20[06]$') {
        return [double]::Parse($parts[1], [Globalization.CultureInfo]::InvariantCulture)
    }
    return 0
}

function Ranked($bases, $file) {
    $scored = @(foreach ($base in $bases) { [pscustomobject]@{ Base = $base; Speed = (Speed ($base + $file)) } })
    $order = @($scored | Sort-Object Speed -Descending)
    Say '측정' (($order | ForEach-Object { '{0} {1:n1} MB/s' -f (HostOf $_.Base), ($_.Speed / 1MB) }) -join ', ')
    return @($order | ForEach-Object { $_.Base })
}

function Fetch($bases, $file, [scriptblock]$check) {
    $target = Join-Path $Cache $file
    if ((Test-Path $target) -and (& $check $target)) { return $target }
    Remove-Item $target -ErrorAction SilentlyContinue
    $part = "$target.part"
    $sources = if ($bases.Count -gt 1) { Ranked $bases $file } else { $bases }
    foreach ($base in $sources) {
        Say '진행' "$file 다운로드 중 ($(HostOf $base))"
        & curl.exe -L --fail --retry 3 --connect-timeout 15 -C - -# -o $part ($base + $file)
        $code = $LASTEXITCODE
        if ($code -eq 0) {
            if (& $check $part) { Move-Item -Force $part $target; return $target }
            Say '전환' "$(HostOf $base)에서 내려받은 파일의 해시가 일치하지 않아 다음 소스로 전환합니다"
            Remove-Item $part -ErrorAction SilentlyContinue
        } else {
            # a broken connection keeps the part for the next source; a refused range or an HTTP error does not
            if ($code -eq 22 -or $code -eq 33) { Remove-Item $part -ErrorAction SilentlyContinue }
            Say '전환' "$(HostOf $base) 다운로드 미완료 (curl $code), 다음 소스로 전환합니다"
        }
    }
    throw "$file 다운로드에 모두 실패했습니다. 네트워크 연결을 확인한 뒤 start.bat을 다시 실행하면 이어서 다운로드합니다."
}

function PythonOk($exe) {
    # sys.executable of a Python 3.10 or newer, or $null
    if (-not $exe -or -not (Test-Path $exe)) { return $null }
    $out = & $exe -c "import sys; print(sys.version_info[0], sys.version_info[1], sys.executable)" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
    $fields = "$out".Trim() -split ' ', 3
    if ($fields.Count -eq 3 -and [int]$fields[0] -eq 3 -and [int]$fields[1] -ge 10) { return $fields[2] }
    return $null
}

function FindPython {
    # the Microsoft Store placeholder in WindowsApps only opens the Store, it is not a Python
    $candidates = @(Get-Command python.exe -All -ErrorAction SilentlyContinue | ForEach-Object { $_.Source } | Where-Object { $_ -notmatch '\\WindowsApps\\' })
    foreach ($v in '311', '312', '313', '310') {
        $candidates += "$env:LOCALAPPDATA\Programs\Python\Python$v\python.exe"
        $candidates += "$env:ProgramFiles\Python$v\python.exe"
    }
    foreach ($exe in $candidates) { $found = PythonOk $exe; if ($found) { return $found } }
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $exe = & $launcher.Source -3 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0) { $found = PythonOk "$exe".Trim(); if ($found) { return $found } }
    }
    return $null
}

function InstallPython {
    $exe = Fetch $PyMirrors $PyFile { param($path) (Get-FileHash $path -Algorithm SHA256).Hash -eq $PySha }
    Say '완료' "$PyFile 무결성 검증 통과"
    if ($Fresh) { return $null }
    Say '진행' "Python $PyVersion 설치 중 (현재 사용자 전용, 관리자 권한 불필요, 약 1분 소요)"
    $log = Join-Path $Cache 'python-install.log'
    $process = Start-Process $exe -Wait -PassThru -ArgumentList @('/quiet', 'InstallAllUsers=0', 'PrependPath=1', 'Include_test=0',
        'Include_launcher=1', 'InstallLauncherAllUsers=0', '/log', "`"$log`"")
    if ($process.ExitCode -ne 0 -and $process.ExitCode -ne 3010) {
        throw "Python 설치 프로그램 실패 (종료 코드 $($process.ExitCode)), 로그: $log"
    }
    $found = PythonOk "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
    if (-not $found) { $found = FindPython }
    if (-not $found) { throw "Python 설치는 끝났지만 python.exe를 찾을 수 없습니다. 로그: $log" }
    return $found
}

function NodeMajorOf($exe) {
    if (-not $exe -or -not (Test-Path $exe)) { return 0 }
    $out = & $exe --version 2>$null
    if ($LASTEXITCODE -eq 0 -and "$out" -match '^v(\d+)\.') { return [int]$Matches[1] }
    return 0
}

function FindNode {
    $candidates = @((Join-Path $Tools 'node\node.exe')) + @(Get-Command node.exe -All -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
    foreach ($exe in $candidates) { if ((NodeMajorOf $exe) -ge 22) { return $exe } }
    return $null
}

function Text($url) {
    $out = & curl.exe -s -L --fail --max-time 20 $url 2>$null
    if ($LASTEXITCODE -ne 0) { return $null }
    return ($out -join "`n")
}

function InstallNode {
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { 'x64' }
    $pick = $null
    foreach ($base in $NodeMirrors) {
        $index = Text ($base + 'index.json')
        if (-not $index) { continue }
        try { $list = $index | ConvertFrom-Json } catch { continue }
        $pick = $list | Where-Object { $_.version -like "v$NodeMajor.*" -and $_.files -contains "win-$arch-zip" } | Select-Object -First 1
        if ($pick) { break }
    }
    if (-not $pick) { throw 'Node.js 버전 목록을 가져오지 못했습니다 (공식 사이트 연결 실패).' }
    $version = $pick.version
    $file = "node-$version-win-$arch.zip"
    $sha = $null
    foreach ($base in $NodeMirrors) {
        $sums = Text ($base + "$version/SHASUMS256.txt")
        if (-not $sums) { continue }
        $line = $sums -split "`n" | Where-Object { $_ -match ('^[0-9a-f]{64}\s+' + [regex]::Escape($file) + '$') } | Select-Object -First 1
        if ($line -and $line -match '^([0-9a-f]{64})') { $sha = $Matches[1].ToUpper(); break }
    }
    if (-not $sha) { throw "$file의 해시(SHA256) 값을 가져오지 못했습니다." }
    $zip = Fetch @($NodeMirrors | ForEach-Object { $_ + "$version/" }) $file { param($path) (Get-FileHash $path -Algorithm SHA256).Hash -eq $sha }
    Say '완료' "$file 무결성 검증 통과, .tools\node에 압축 해제 중"
    New-Item -ItemType Directory -Force $Tools | Out-Null
    $staging = Join-Path $Tools 'node.unpacking'
    Remove-Item -Recurse -Force $staging -ErrorAction SilentlyContinue
    New-Item -ItemType Directory $staging | Out-Null
    $tar = Join-Path $env:SystemRoot 'System32\tar.exe'  # bsdtar reads zip and is much faster than Expand-Archive
    if (Test-Path $tar) { & $tar -xf $zip -C $staging }
    if (-not (Test-Path $tar) -or $LASTEXITCODE -ne 0) { Expand-Archive -Force $zip $staging }
    $inner = Get-ChildItem $staging -Directory | Select-Object -First 1
    $dest = Join-Path $Tools 'node'
    Remove-Item -Recurse -Force $dest -ErrorAction SilentlyContinue
    Move-Item $inner.FullName $dest
    Remove-Item -Recurse -Force $staging -ErrorAction SilentlyContinue
    $exe = Join-Path $dest 'node.exe'
    if ((NodeMajorOf $exe) -lt 22) { throw 'Node.js 압축 해제 후 실행할 수 없습니다.' }
    return $exe
}

try {
    if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) { throw '시스템에 curl.exe가 없습니다 (Windows 10 1803 이후 기본 포함). Windows를 업데이트해 주세요.' }
    $python = if ($Fresh) { $null } else { FindPython }
    if ($python) { Say '완료' "Python: $python" } else {
        Say '부족' 'Python 3.10 이상 없음: 자동 다운로드 및 설치 진행'
        $python = InstallPython
        if ($python) { Say '완료' "Python 설치 완료: $python" }
    }
    if ($python) { [IO.File]::WriteAllText((Join-Path $Cache 'python-path.txt'), $python) }
    $node = if ($Fresh) { $null } else { FindNode }
    if ($node) { Say '완료' "Node.js: $node" } else {
        Say '부족' 'Node.js 22 이상 없음: 자동 다운로드 진행'
        $node = InstallNode
        Say '완료' "Node.js 설치 완료: $node"
    }
    [IO.File]::WriteAllText((Join-Path $Cache 'node-path.txt'), $node)
} catch {
    Say '부족' $_.Exception.Message
    exit 1
}
exit 0
