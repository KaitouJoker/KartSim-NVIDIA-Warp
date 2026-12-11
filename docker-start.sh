#!/usr/bin/env bash
# KartSim 원클릭 시작 (macOS / Linux): 3개 이미지(kartsim-client, kartsim-data, kartsim-node)와 MySQL, Redis.
#
#   ./docker-start.sh             # 최초 실행: .env 생성(무작위 비밀번호, 키, 관리자), 이미지 빌드 후 시작
#   ./docker-start.sh --no-build  # 이미지를 다시 빌드하지 않고 바로 시작
#   ./docker-start.sh --pull      # 로컬 빌드 생략: Docker Hub의 kbl13350/kartsim-... 가져오기(docker-push.sh로 푸시됨)
#   ./docker-stop.sh              # 중지 (데이터는 Docker 볼륨에 유지됨)
#
# 포트, 관리자 계정명, 가입 방식, 경제 배율 등은 .env에 기록됩니다(최초 실행 시 생성되며 이후 덮어쓰지 않음).
# Docker(Docker Desktop 또는 Docker Engine + compose 플러그인)와 curl이 필요합니다.
set -euo pipefail
cd "$(dirname "$0")"

die() { printf '\n오류: %s\n' "$*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }

build=--build
pull=
for arg in "$@"; do
  case "$arg" in
    --no-build) build= ;;
    --pull) pull=1; build= ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "알 수 없는 인수: $arg (사용 가능: --no-build, --pull)" ;;
  esac
done

command -v docker >/dev/null 2>&1 || die "docker를 찾을 수 없습니다. 먼저 Docker Desktop(macOS) 또는 Docker Engine(Linux)을 설치하세요."
docker compose version >/dev/null 2>&1 || die "docker compose 플러그인(Compose v2)이 없습니다. Linux에서는 docker-compose-plugin을 설치하세요."
docker info >/dev/null 2>&1 || die "Docker가 실행 중이 아니거나 현재 사용자에게 접근 권한이 없습니다. 먼저 Docker Desktop 또는 systemctl start docker를 실행하세요."
command -v curl >/dev/null 2>&1 || die "curl을 찾을 수 없습니다."

# 게임 리소스 팩은 git LFS에 있습니다. 포인터 파일만 받아진 경우 페이지는 열리지만 게임에 진입할 수 없습니다.
pack=mirror/p3553/DataPack1_00000.rho5
if [ ! -f "$pack" ]; then
  die "게임 리소스 mirror/p3553가 없습니다. 먼저 git-lfs를 설치한 뒤 실행하세요: git lfs pull"
fi
if [ "$(wc -c <"$pack" | tr -d ' ')" -lt 4096 ] && head -c 64 "$pack" | grep -q 'git-lfs'; then
  die "mirror/p3553에 LFS 포인터 파일만 있습니다. 먼저 git-lfs를 설치한 뒤 실행하세요: git lfs install && git lfs pull"
fi

random_secret() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex "$1"
  else
    head -c "$1" /dev/urandom | od -An -tx1 | tr -d ' \n'
  fi
}

# 이 컴퓨터의 LAN IPv4 주소(기본 라우트가 연결된 네트워크 인터페이스).
lan_ip() {
  local ip=""
  if command -v ip >/dev/null 2>&1; then
    ip=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") { print $(i + 1); exit }}')
  fi
  if [ -z "$ip" ] && command -v route >/dev/null 2>&1 && command -v ipconfig >/dev/null 2>&1; then
    local dev
    dev=$(route -n get default 2>/dev/null | awk '/interface:/ { print $2; exit }')
    [ -n "$dev" ] && ip=$(ipconfig getifaddr "$dev" 2>/dev/null || true)
    # 기본 라우트가 VPN(utun)을 타서 IPv4가 없을 때는 유선 또는 Wi-Fi 인터페이스를 사용합니다.
    for dev in en0 en1 en2 en3 en4 en5 en6 en7 en8; do
      [ -z "$ip" ] || break
      ip=$(ipconfig getifaddr "$dev" 2>/dev/null || true)
    done
  fi
  if [ -z "$ip" ] && command -v hostname >/dev/null 2>&1; then
    ip=$(hostname -I 2>/dev/null | awk '{ print $1 }' || true)
  fi
  printf '%s' "$ip"
}

# 설정값 읽기: 환경 변수가 우선이며(docker compose와 동일), 없으면 .env에서 가져옵니다(값에 셸 특수 문자가 있을 수 있어 source하지 않음).
env_value() {
  if [ -n "$(printenv "$1" 2>/dev/null)" ]; then printenv "$1"; return 0; fi
  [ -f .env ] || return 0
  sed -n "s/^$1=//p" .env | tail -n 1 | sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/"
}

if [ ! -f .env ]; then
  say "최초 실행: .env 생성 중 (무작위 비밀번호 및 키, 본인만 읽기 가능)"
  (
    umask 077
    cat >.env <<EOF
# KartSim 원클릭 시작 설정 (docker-start.sh로 생성됨). 비밀번호와 키가 포함되어 있으니 커밋하거나 공유하지 마세요.
# 수정 후 ./docker-start.sh를 다시 실행하면 적용됩니다. MySQL 비밀번호 두 개는 최초 DB 초기화 시에만 사용되며,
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

# 관리자: 로그인 후 /multiplayer/admin에 접속하세요. docker-start.sh 최초 실행 시 이 계정을 자동 등록합니다.
KART_ADMIN_USERNAMES=admin
KART_ADMIN_PASSWORD=$(random_secret 9)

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
KART_CLUSTER_SECRET=$(random_secret 32)
KART_BOOTSTRAP_INVITE=$(random_secret 12)
MYSQL_ROOT_PASSWORD=$(random_secret 24)
KART_MYSQL_PASSWORD=$(random_secret 24)
KART_REDIS_PASSWORD=$(random_secret 24)
EOF
  )
else
  chmod 600 .env 2>/dev/null || true
fi

http_port=$(env_value KART_HTTP_PORT); http_port=${http_port:-8780}
https_port=$(env_value KART_HTTPS_PORT); https_port=${https_port:-8443}
host=$(env_value KART_HOST)
ip=$(lan_ip)
if [ -z "$host" ]; then
  host=$ip
  export KART_HOST="$ip"
fi
if [ -z "$(env_value KART_WEBRTC_PUBLIC_IPS)" ]; then
  # WebRTC 후보 주소는 IP만 가능: 로컬 + LAN IP(+ KART_HOST에 적힌 IP).
  ips=127.0.0.1
  for candidate in $ip $(printf '%s' "$host" | tr ',' ' '); do
    case "$candidate" in
      *[!0-9.]*|'') ;;
      *) case ",$ips," in *",$candidate,"*) ;; *) ips="$ips,$candidate" ;; esac ;;
    esac
  done
  export KART_WEBRTC_PUBLIC_IPS="$ips"
fi

if [ -n "$pull" ]; then
  prefix=$(env_value KART_IMAGE_PREFIX); export KART_IMAGE_PREFIX="${prefix:-kbl13350/kartsim}"
  image_tag=$(env_value KART_IMAGE_TAG); export KART_IMAGE_TAG="${image_tag:-latest}"
  say "이미지 가져오는 중: $KART_IMAGE_PREFIX-{client,data,node}:$KART_IMAGE_TAG ..."
  docker compose pull || die "이미지 가져오기 실패(네트워크 문제이거나 KART_IMAGE_PREFIX / KART_IMAGE_TAG가 잘못되었습니다)"
  say "KartSim 시작 중..."
else
  say "KartSim 시작 중(최초 이미지 빌드에는 몇 분 정도 걸립니다)..."
fi
# --wait: 모든 컨테이너가 정상(healthy) 상태가 될 때까지 대기. MySQL 최초 초기화는 약 1분 소요됩니다.
if ! docker compose up -d $build --wait --wait-timeout 600; then
  say ""
  docker compose ps -a || true
  die "시작에 실패했습니다. 로그 확인: docker compose logs --tail 100 (포트 충돌 시 .env에서 KART_HTTP_PORT 등을 변경하세요)"
fi

base="http://127.0.0.1:$http_port"
ok=
for _ in $(seq 1 60); do
  if curl -fsS -o /dev/null "$base/multiplayer/healthz" 2>/dev/null; then ok=1; break; fi
  sleep 2
done
[ -n "$ok" ] || die "웹 클라이언트 $base 응답 없음: docker compose logs client kart-data"

# 이미지 내 리소스 매니페스트와 마운트된 mirror/p3553의 버전 일치 여부 확인(--pull 이미지가 현재 체크아웃과 다를 수 있음).
check=/docker-entrypoint.d/06-kart-resources.sh
resource_warning=$(docker compose exec -T client sh -c "[ ! -x $check ] || $check 2>&1" 2>/dev/null || true)

# 관리자 계정: 콘솔 로그인(게임 내 세션을 끊지 않음)으로 등록 여부를 확인하고, 없으면 부트스트랩 초대 코드로 등록합니다.
admin=$(env_value KART_ADMIN_USERNAMES | cut -d, -f1 | tr -d ' ')
admin_password=$(env_value KART_ADMIN_PASSWORD)
invite=$(env_value KART_BOOTSTRAP_INVITE)
admin_note=""
json_escape() { printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'; }
if [ -n "$admin" ] && [ -n "$admin_password" ]; then
  body=$(printf '{"username":"%s","password":"%s","console":true}' "$(json_escape "$admin")" "$(json_escape "$admin_password")")
  reply=$(curl -sS -X POST -H 'Content-Type: application/json' -d "$body" "$base/multiplayer/auth/login" || true)
  token=$(printf '%s' "$reply" | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')
  if [ -n "$token" ]; then
    curl -sS -o /dev/null -X POST -H "Authorization: Bearer $token" "$base/multiplayer/auth/logout" || true
    admin_note="관리자 $admin (비밀번호는 .env의 KART_ADMIN_PASSWORD 참고)"
  else
    body=$(printf '{"username":"%s","nickname":"관리자","password":"%s","invite":"%s"}' \
      "$(json_escape "$admin")" "$(json_escape "$admin_password")" "$(json_escape "$invite")")
    reply=$(curl -sS -X POST -H 'Content-Type: application/json' -d "$body" "$base/multiplayer/auth/register" || true)
    if printf '%s' "$reply" | grep -q '"token"'; then
      admin_note="관리자 $admin 생성됨, 비밀번호 $admin_password (.env의 KART_ADMIN_PASSWORD에도 저장됨)"
    elif printf '%s' "$reply" | grep -q 'USERNAME_TAKEN\|INVALID_INVITE'; then
      admin_note="관리자 $admin 계정이 이미 존재합니다(.env의 KART_ADMIN_PASSWORD와 비밀번호가 다릅니다)"
    else
      admin_note="관리자 $admin 자동 등록 실패: $reply"
    fi
  fi
fi

say ""
say "KartSim이 시작되었습니다"
say "  로컬:       http://localhost:$http_port"
if [ -n "$host" ]; then
  for name in $(printf '%s' "$host" | tr ',' ' '); do
    say "  LAN:        https://$name:$https_port   (자체 서명 인증서이므로 최초 접속 시 브라우저에서 '계속 진행'을 클릭하세요)"
  done
fi
say "  관리자:     http://localhost:$http_port/multiplayer/admin"
[ -z "$admin_note" ] || say "  $admin_note"
say ""
say "  다른 기기에 게임 노드 추가: 관리자 페이지 '게임 노드 → 노드 추가'에서 키를 발급받은 뒤 server-go/NODE.md의 Docker 안내에 따라 kartsim-node를 실행하세요"
say "  중지: ./docker-stop.sh    로그: docker compose logs -f"
if [ -n "$resource_warning" ]; then
  say ""
  say "$resource_warning"
fi
