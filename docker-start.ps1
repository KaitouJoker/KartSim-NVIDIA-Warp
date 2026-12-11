# KartSim 원클릭 시작 (Windows, Docker Desktop): 3개 이미지(kartsim-client, kartsim-data, kartsim-node)와 MySQL, Redis를 함께 실행합니다.
#
#   docker-start.cmd             # 최초 실행: .env 생성(무작위 비밀번호, 키, 관리자), 이미지 빌드 후 시작
#   docker-start.cmd -NoBuild    # 이미지를 다시 빌드하지 않고 바로 시작
#   docker-start.cmd -Pull       # 로컬에서 빌드하지 않음: Docker Hub의 kbl13350/kartsim-... 이미지 가져오기(docker-push.sh로 푸시됨)
#   docker-stop.cmd              # 중지 (데이터는 Docker 볼륨에 유지됨)
#
# docker-start.sh와 동일하며, 포트·관리자·가입 방식 등은 .env에 기록됩니다(최초 실행 시 생성되며 이후 덮어쓰지 않음).
param([switch]$NoBuild, [switch]$Pull)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

function Fail([string]$message) {
  Write-Host ""
  Write-Host "오류: $message" -ForegroundColor Red
  exit 1
}

function Invoke-Quiet([scriptblock]$block) {
  $previous = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try { & $block *> $null; return $LASTEXITCODE -eq 0 } catch { return $false } finally { $ErrorActionPreference = $previous }
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { Fail "docker를 찾을 수 없습니다. 먼저 Docker Desktop을 설치하고 실행하세요." }
if (-not (Invoke-Quiet { docker compose version })) { Fail "docker compose(Compose v2)가 없습니다. Docker Desktop을 업데이트하세요." }
if (-not (Invoke-Quiet { docker info })) { Fail "Docker가 실행 중이 아닙니다. 먼저 Docker Desktop을 실행하고 Engine running 상태가 될 때까지 기다리세요." }

# 게임 리소스 팩은 git LFS에 있습니다. 포인터 파일만 받아진 경우 페이지는 열리지만 게임에 진입할 수 없습니다.
$pack = Join-Path $PSScriptRoot 'mirror\p3553\DataPack1_00000.rho5'
if (-not (Test-Path -LiteralPath $pack)) { Fail "게임 리소스 mirror\p3553가 없습니다. 먼저 git-lfs를 설치한 뒤 실행하세요: git lfs pull" }
if ((Get-Item -LiteralPath $pack).Length -lt 4096) { Fail "mirror\p3553에 LFS 포인터 파일만 있습니다. 먼저 git-lfs를 설치한 뒤 실행하세요: git lfs install; git lfs pull" }

function New-Secret([int]$bytes) {
  $buffer = New-Object byte[] $bytes
  $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
  try { $rng.GetBytes($buffer) } finally { $rng.Dispose() }
  return -join ($buffer | ForEach-Object { $_.ToString('x2') })
}

# 이 컴퓨터의 LAN IPv4 주소(기본 라우트가 연결된 네트워크 어댑터).
function Get-LanIp {
  if (Get-Command Get-NetRoute -ErrorAction SilentlyContinue) {
    try {
      $route = Get-NetRoute -DestinationPrefix '0.0.0.0/0' -ErrorAction Stop | Sort-Object RouteMetric, InterfaceMetric | Select-Object -First 1
      $address = Get-NetIPAddress -AddressFamily IPv4 -InterfaceIndex $route.InterfaceIndex -ErrorAction Stop | Select-Object -First 1
      if ($address.IPAddress) { return [string]$address.IPAddress }
    } catch {}
  }
  # NetTCPIP 모듈이 없을 때: 기본 게이트웨이가 있고 연결된 네트워크 어댑터를 사용합니다.
  try {
    foreach ($nic in [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
      if ($nic.OperationalStatus -ne 'Up' -or $nic.NetworkInterfaceType -eq 'Loopback') { continue }
      $properties = $nic.GetIPProperties()
      if (-not ($properties.GatewayAddresses | Where-Object { $_.Address.AddressFamily -eq 'InterNetwork' })) { continue }
      foreach ($unicast in $properties.UnicastAddresses) {
        if ($unicast.Address.AddressFamily -eq 'InterNetwork') { return $unicast.Address.ToString() }
      }
    }
  } catch {}
  return ''
}

$envPath = Join-Path $PSScriptRoot '.env'
# 설정값 읽기: 환경 변수가 우선이며(docker compose와 동일), 없으면 .env에서 가져옵니다.
function Get-EnvValue([string]$key) {
  $fromEnvironment = [Environment]::GetEnvironmentVariable($key)
  if ($fromEnvironment) { return $fromEnvironment.Trim() }
  if (-not (Test-Path -LiteralPath $envPath)) { return '' }
  $value = ''
  foreach ($line in [System.IO.File]::ReadAllLines($envPath)) {
    if ($line.StartsWith("$key=")) { $value = $line.Substring($key.Length + 1).Trim().Trim('"').Trim("'") }
  }
  return $value
}

if (-not (Test-Path -LiteralPath $envPath)) {
  Write-Host "최초 실행: .env 생성 중 (무작위 비밀번호 및 키)"
  $content = @"
# KartSim 원클릭 시작 설정 (docker-start로 생성됨). 비밀번호와 키가 포함되어 있으니 커밋하거나 공유하지 마세요.
# 수정 후 docker-start.cmd를 다시 실행하면 적용됩니다. MySQL 비밀번호 두 개는 최초 DB 초기화 시에만 사용되며,
# 이후 변경하려면 먼저 MySQL에서 변경해야 합니다(server-go/README.md의 비밀번호 변경 안내 참고).

# 외부 포트: 웹 http / https 및 게임 노드의 WebRTC(UDP).
KART_HTTP_PORT=8780
KART_HTTPS_PORT=8443
KART_GAME_PORT=8788
# 포트 바인딩 주소: 0.0.0.0은 LAN의 다른 기기에서도 접속 가능, 127.0.0.1은 로컬만 허용.
KART_BIND_ADDR=0.0.0.0

# 플레이어가 이 서버에 접속할 호스트명 또는 IP(쉼표로 구분). 자체 서명 인증서에 기록되며 WebRTC 후보 주소로도 사용됩니다.
# 비워 두면 시작할 때마다 로컬 LAN IP를 자동 감지합니다. 도메인이나 공인 IP가 있으면 여기에 입력하세요.
KART_HOST=
# WebRTC(UDP) 후보 주소는 IP만 가능합니다. 비워 두면 127.0.0.1, LAN IP, KART_HOST의 IP를 사용합니다.
# KART_HOST에 도메인을 적은 경우 여기에 서버의 공인 IP를 입력하세요.
KART_WEBRTC_PUBLIC_IPS=

# ./docker-start.sh --pull 시 가져올 이미지: 비워 두면 Docker Hub의 kbl13350/kartsim-...:latest를 사용합니다.
# 태그를 특정 커밋 해시(예: cc55ba69)로 고정할 수 있습니다. --pull 없이 실행하면 로컬에서 kartsim-...:local을 빌드합니다.
KART_IMAGE_PREFIX=
KART_IMAGE_TAG=

# 관리자: 로그인 후 /multiplayer/admin에 접속하세요. docker-start 최초 실행 시 이 계정을 자동 등록합니다.
KART_ADMIN_USERNAMES=admin
KART_ADMIN_PASSWORD=$(New-Secret 9)

# 가입 방식 open / invite / closed; 신규 계정의 초기 재화와 경기당 쿠폰; 경험치 및 루찌 배율.
KART_REGISTRATION=open
KART_STARTING_LUCCI=20000
KART_STARTING_COUPON=20000
KART_STARTING_KOIN=20000
KART_RACE_COUPON=100
KART_EXP_RATE=1
KART_LUCCI_RATE=1

# 게임 노드: 인원 auto는 컨테이너에 할당된 CPU와 메모리에 따라 자동 계산; 업링크 대역폭(Mbps)은 비워 두면 무제한; 안티치트 kick / log / off.
KART_GAME_NAME=게임 서버 1
KART_MAX_PLAYERS=auto
KART_UPLINK_MBPS=
KART_ANTICHEAT=kick

# 키(무작위 생성). KART_CLUSTER_SECRET은 데이터 서비스와 로컬 게임 노드 간 공유 키입니다.
# 다른 기기의 노드는 관리자 페이지 '게임 노드 → 노드 추가'에서 발급한 노드 키를 사용하세요.
KART_CLUSTER_SECRET=$(New-Secret 32)
KART_BOOTSTRAP_INVITE=$(New-Secret 12)
MYSQL_ROOT_PASSWORD=$(New-Secret 24)
KART_MYSQL_PASSWORD=$(New-Secret 24)
KART_REDIS_PASSWORD=$(New-Secret 24)
"@
  # docker compose가 .env를 읽으려면 UTF-8(BOM 없음)과 LF 줄바꿈이 필요합니다.
  [System.IO.File]::WriteAllText($envPath, ($content -replace "`r`n", "`n") + "`n", (New-Object System.Text.UTF8Encoding $false))
  try {
    # 현재 사용자만 읽을 수 있도록 권한을 제한합니다.
    $acl = Get-Acl -LiteralPath $envPath
    $acl.SetAccessRuleProtection($true, $false)
    $rule = New-Object System.Security.AccessControl.FileSystemAccessRule([System.Security.Principal.WindowsIdentity]::GetCurrent().Name, 'FullControl', 'Allow')
    $acl.SetAccessRule($rule)
    Set-Acl -LiteralPath $envPath -AclObject $acl
  } catch {}
}

$httpPort = Get-EnvValue 'KART_HTTP_PORT'; if (-not $httpPort) { $httpPort = '8780' }
$httpsPort = Get-EnvValue 'KART_HTTPS_PORT'; if (-not $httpsPort) { $httpsPort = '8443' }
$hostNames = Get-EnvValue 'KART_HOST'
$ip = Get-LanIp
if (-not $hostNames) {
  $hostNames = $ip
  $env:KART_HOST = $ip
}
if (-not (Get-EnvValue 'KART_WEBRTC_PUBLIC_IPS')) {
  # WebRTC 후보 주소는 IP만 가능: 로컬 + LAN IP(+ KART_HOST에 적힌 IP).
  $ips = New-Object System.Collections.Generic.List[string]
  $ips.Add('127.0.0.1')
  foreach ($candidate in @($ip) + ($hostNames -split ',')) {
    $candidate = "$candidate".Trim()
    if ($candidate -match '^\d{1,3}(\.\d{1,3}){3}$' -and -not $ips.Contains($candidate)) { $ips.Add($candidate) }
  }
  $env:KART_WEBRTC_PUBLIC_IPS = ($ips -join ',')
}

$ErrorActionPreference = 'Continue'
if ($Pull) {
  $prefix = Get-EnvValue 'KART_IMAGE_PREFIX'; if (-not $prefix) { $prefix = 'kbl13350/kartsim' }
  $imageTag = Get-EnvValue 'KART_IMAGE_TAG'; if (-not $imageTag) { $imageTag = 'latest' }
  $env:KART_IMAGE_PREFIX = $prefix
  $env:KART_IMAGE_TAG = $imageTag
  Write-Host "이미지 가져오는 중: $prefix-{client,data,node}:$imageTag ..."
  & docker compose pull
  if ($LASTEXITCODE -ne 0) { Fail "이미지 가져오기 실패(네트워크 문제이거나 KART_IMAGE_PREFIX / KART_IMAGE_TAG가 잘못되었습니다)" }
  Write-Host "KartSim 시작 중..."
} else {
  Write-Host "KartSim 시작 중(최초 이미지 빌드에는 몇 분 정도 걸립니다)..."
}
# --wait: 모든 컨테이너가 정상(healthy) 상태가 될 때까지 대기. MySQL 최초 초기화는 약 1분 소요됩니다.
$arguments = @('compose', 'up', '-d', '--wait', '--wait-timeout', '600')
if (-not $NoBuild -and -not $Pull) { $arguments += '--build' }
& docker @arguments
$code = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($code -ne 0) {
  & docker compose ps -a
  Fail "시작에 실패했습니다. 로그 확인: docker compose logs --tail 100 (포트 충돌 시 .env에서 KART_HTTP_PORT 등을 변경하세요)"
}

$base = "http://127.0.0.1:$httpPort"
$ok = $false
for ($i = 0; $i -lt 60; $i++) {
  try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 -Uri "$base/multiplayer/healthz" | Out-Null; $ok = $true; break } catch { Start-Sleep -Seconds 2 }
}
if (-not $ok) { Fail "웹 클라이언트 $base 응답 없음: docker compose logs client kart-data" }

# 이미지 내 리소스 매니페스트와 마운트된 mirror/p3553의 버전 일치 여부 확인(-Pull 이미지가 현재 체크아웃과 다를 수 있음).
$ErrorActionPreference = 'Continue'
$check = '/docker-entrypoint.d/06-kart-resources.sh'
$resourceWarning = (& docker compose exec -T client sh -c "[ ! -x $check ] || $check 2>&1" 2>$null | Out-String).Trim()
$ErrorActionPreference = 'Stop'

function Send-Json([string]$path, $body, [hashtable]$headers = @{}) {
  $json = [System.Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json -Compress))
  try {
    $reply = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "$base$path" -ContentType 'application/json; charset=utf-8' -Headers $headers -Body $json
    return @{ ok = $true; text = $reply.Content }
  } catch {
    $text = "$($_.ErrorDetails.Message)"
    if (-not $text) { $text = "$($_.Exception.Message)" }
    return @{ ok = $false; text = $text }
  }
}

# 관리자 계정: 콘솔 로그인(게임 내 세션을 끊지 않음)으로 등록 여부를 확인하고, 없으면 부트스트랩 초대 코드로 등록합니다.
$admin = ((Get-EnvValue 'KART_ADMIN_USERNAMES') -split ',')[0].Trim()
$adminPassword = Get-EnvValue 'KART_ADMIN_PASSWORD'
$adminNote = ''
if ($admin -and $adminPassword) {
  $login = Send-Json '/multiplayer/auth/login' @{ username = $admin; password = $adminPassword; console = $true }
  if ($login.ok) {
    $token = ($login.text | ConvertFrom-Json).token
    Send-Json '/multiplayer/auth/logout' @{} @{ Authorization = "Bearer $token" } | Out-Null
    $adminNote = "관리자 $admin (비밀번호는 .env의 KART_ADMIN_PASSWORD 참고)"
  } else {
    $register = Send-Json '/multiplayer/auth/register' @{ username = $admin; nickname = '관리자'; password = $adminPassword; invite = (Get-EnvValue 'KART_BOOTSTRAP_INVITE') }
    if ($register.ok) {
      $adminNote = "관리자 $admin 생성됨, 비밀번호 $adminPassword (.env의 KART_ADMIN_PASSWORD에도 저장됨)"
    } elseif ($register.text -match 'USERNAME_TAKEN|INVALID_INVITE') {
      $adminNote = "관리자 $admin 계정이 이미 존재합니다(.env의 KART_ADMIN_PASSWORD와 비밀번호가 다릅니다)"
    } else {
      $adminNote = "관리자 ${admin} 자동 등록 실패: $($register.text)"
    }
  }
}

Write-Host ""
Write-Host "KartSim이 시작되었습니다" -ForegroundColor Green
Write-Host "  로컬:       http://localhost:$httpPort"
foreach ($name in ($hostNames -split ',')) {
  if ($name.Trim()) { Write-Host "  LAN:        https://$($name.Trim()):$httpsPort   (자체 서명 인증서이므로 최초 접속 시 브라우저에서 '계속 진행'을 클릭하세요)" }
}
Write-Host "  관리자:     http://localhost:$httpPort/multiplayer/admin"
if ($adminNote) { Write-Host "  $adminNote" }
Write-Host ""
Write-Host "  다른 기기에 게임 노드 추가: 관리자 페이지 '게임 노드 → 노드 추가'에서 키를 발급받은 뒤 server-go/NODE.md의 Docker 안내에 따라 kartsim-node를 실행하세요"
Write-Host "  중지: docker-stop.cmd    로그: docker compose logs -f"
Write-Host "  LAN의 다른 기기에서 접속되지 않으면 Windows 방화벽에서 TCP $httpPort, $httpsPort 및 UDP $(if (Get-EnvValue 'KART_GAME_PORT') { Get-EnvValue 'KART_GAME_PORT' } else { '8788' }) 포트를 허용하세요."
if ($resourceWarning) {
  Write-Host ""
  Write-Host $resourceWarning -ForegroundColor Yellow
}
