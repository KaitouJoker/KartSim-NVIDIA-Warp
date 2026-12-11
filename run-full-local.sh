#!/usr/bin/env bash
# 로컬에서 Go 데이터 서비스(kart-data), KART_GAME_NODES개의 게임 노드(kart-game),
# Vite 프론트엔드를 빌드하고 시작합니다. Ctrl-C를 누르거나 프로세스 중 하나가 종료되면 모두 중지합니다. run-lan.sh가 이 스크립트를 재사용합니다.
#
# 자주 사용하는 환경 변수(나머지 KART_* 변수는 서비스에 그대로 전달됨, server-go/README.md 참고):
#   KART_MYSQL_DSN        기본값 kart:kart@tcp(127.0.0.1:3306)/kartsim?... (server-go/scripts/init-mysql.sql 참고)
#   KART_REDIS_ADDR       기본값 127.0.0.1:6379
#   KART_CLUSTER_SECRET   미설정 시 1회 생성하여 server-go/data/cluster-secret(0600)에 저장
#   KART_GAME_NODES       게임 노드 수, 기본값 1; 포트는 KART_GAME_BASE_PORT(기본값 8788)부터 순차 증가
#   KART_GAME_PUBLIC_ORIGIN  게임 노드가 브라우저에 공개할 origin: 기본값 http://127.0.0.1:<포트>;
#                         {port} 자리표시자 사용 가능. same-origin은 페이지 동일 출처 프록시를 뜻하며(노드 1개만 가능),
#                         run-lan.sh를 사용하거나 /multiplayer/ws를 게임 노드로 전달하는 리버스 프록시를
#                         VITE_MULTIPLAYER_BACKEND_ORIGIN으로 지정해야 함
#   KART_SKIP_DEPENDENCY_CHECK=1  시작 전 MySQL/Redis 연결 확인 건너뛰기
#   KART_VITE_PORT        프론트엔드(Vite) 포트, 기본값 8780
#
# 계정 및 경제(server-go/ECONOMY.md, server-go/README.md 참고):
#   KART_REGISTRATION     open(기본값, 자유 가입) | invite(초대 코드 필요) | closed(가입 중단)
#   KART_ADMIN_USERNAMES  관리자 계정명, 쉼표 구분(예: KART_ADMIN_USERNAMES=alice);
#                         관리자 페이지는 <데이터 서비스>/multiplayer/admin. 목록에 있지만 아직 가입하지 않은 계정명은
#                         모든 가입 모드에서 초대 코드로 가입해야 함: 데이터 서비스 시작 시 [data] 로그에 출력되는
#                         부트스트랩 초대 코드("Bootstrap invitation ... invite=...")를 로그인 화면의 '초대 코드가 있나요?'에 입력
#   KART_BOOTSTRAP_INVITE 부트스트랩 초대 코드(선택): 미설정 또는 이미 사용된 경우 데이터 서비스가 무작위 생성해 로그에 출력
#   KART_ALLOW_GUESTS     기본값 false(로그인 필수); true로 설정하면 게스트 티켓 복원(데이터 서비스와 게임 노드 모두 읽음)
#   KART_TRUSTED_PROXIES  X-Forwarded-For를 신뢰할 프록시, 기본값 루프백 주소(로컬 Vite 프록시 및 테스트 스크립트)
#   KART_EXP_RATE / KART_LUCCI_RATE / KART_STARTING_LUCCI  보상 배율 및 신규 계정 초기 루찌(기본값 1 / 1 / 20000;
#                         그 외 KART_STARTING_COUPON / KART_STARTING_KOIN(기본값 20000)과 KART_RACE_COUPON(기본값 100)이 있으며,
#                         관리자 페이지 '경제 설정' 저장 후에는 관리자 설정이 우선함;
#                         데이터 서비스가 읽고 게임 노드는 하트비트 응답으로 배율을 수신)
#
# bash 3.2 문법만 사용합니다(macOS 기본 /bin/bash 호환).
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
server_dir="$root/server-go"
state_dir="$server_dir/data"

fail() {
  printf '오류: %s\n' "$1" >&2
  shift
  for line in ${1+"$@"}; do printf '  %s\n' "$line" >&2; done
  exit 1
}

# ---------------------------------------------------------------- 설정 --------

data_addr=${KART_DATA_ADDR:-${SERVER_ADDRESS:-127.0.0.1}}
data_port=${KART_DATA_PORT:-${KART_SERVER_PORT:-8787}}
internal_listen=${KART_INTERNAL_LISTEN:-127.0.0.1:8790}
game_addr=${KART_GAME_ADDR:-${SERVER_ADDRESS:-127.0.0.1}}
game_nodes=${KART_GAME_NODES:-1}
game_base_port=${KART_GAME_BASE_PORT:-8788}
game_public_origin=${KART_GAME_PUBLIC_ORIGIN:-}
vite_port=${KART_VITE_PORT:-8780}
mysql_dsn=${KART_MYSQL_DSN:-kart:kart@tcp(127.0.0.1:3306)/kartsim?charset=utf8mb4&collation=utf8mb4_0900_as_ci}
redis_addr=${KART_REDIS_ADDR:-127.0.0.1:6379}
registration=$(printf '%s' "${KART_REGISTRATION:-open}" | tr '[:upper:]' '[:lower:]')
admin_usernames=${KART_ADMIN_USERNAMES:-}

internal_host=${internal_listen%:*}
internal_port=${internal_listen##*:}

is_port() { [[ $1 =~ ^[0-9]+$ ]] && [ "$1" -ge 1 ] && [ "$1" -le 65535 ]; }
is_port "$data_port" || fail "KART_DATA_PORT가 올바른 포트가 아닙니다: $data_port"
is_port "$internal_port" || fail "KART_INTERNAL_LISTEN은 호스트:포트 형식이어야 합니다. 현재 값: $internal_listen"
is_port "$game_base_port" || fail "KART_GAME_BASE_PORT가 올바른 포트가 아닙니다: $game_base_port"
is_port "$vite_port" || fail "KART_VITE_PORT가 올바른 포트가 아닙니다: $vite_port"
[[ $game_nodes =~ ^[0-9]+$ ]] && [ "$game_nodes" -ge 1 ] && [ "$game_nodes" -le 20 ] ||
  fail "KART_GAME_NODES는 1~20 사이의 정수여야 합니다. 현재 값: $game_nodes"
case $registration in
  open | invite | closed) ;;
  *) fail "KART_REGISTRATION은 open, invite, closed 중 하나여야 합니다. 현재 값: $registration" \
    "open: 자유 가입(기본값); invite: 관리자가 생성한 초대 코드로 가입; closed: 가입 중단" ;;
esac
# 관리자 계정명은 가입 규칙과 동일합니다: 영문·숫자·밑줄 3~24자, 쉼표 구분(양쪽 공백 무시).
if [ -n "$admin_usernames" ]; then
  IFS=, read -r -a admin_list <<<"$admin_usernames"
  for name in ${admin_list[@]+"${admin_list[@]}"}; do
    name=${name#"${name%%[![:space:]]*}"}
    name=${name%"${name##*[![:space:]]}"}
    [ -z "$name" ] || [[ $name =~ ^[A-Za-z0-9_]{3,24}$ ]] ||
      fail "KART_ADMIN_USERNAMES의 '$name'은(는) 올바른 계정명이 아닙니다(영문, 숫자, 밑줄 3~24자, 쉼표 구분)"
  done
fi
case $game_base_port in
  "$data_port" | "$internal_port" | "$vite_port")
    fail "KART_GAME_BASE_PORT=$game_base_port 포트가 데이터 서비스 또는 프론트엔드 포트와 충돌합니다" ;;
esac
if [ "$game_nodes" -gt 1 ] && [ -n "$game_public_origin" ] &&
  [[ $game_public_origin != *"{port}"* ]]; then
  fail "여러 게임 노드가 KART_GAME_PUBLIC_ORIGIN=$game_public_origin 을 공유할 수 없습니다" \
    "same-origin은 노드 1개에만 사용할 수 있습니다. 여러 노드는 {port} 자리표시자를 사용하세요(예: https://game.example.com:{port})"
fi
# same-origin 노드는 목록에서 origin이 null이므로 브라우저가 '<데이터 서비스 origin>/multiplayer/ws'로 WebSocket을 연결합니다.
# 데이터 서비스에는 이 라우트가 없으므로 run-lan.sh의 Vite 프록시나 외부 리버스 프록시가 게임 노드로 전달해야 합니다.
if [ "$game_public_origin" = same-origin ] && [ "${VITE_MULTIPLAYER_SAME_ORIGIN:-}" != 1 ] &&
  [ -z "${VITE_MULTIPLAYER_BACKEND_ORIGIN:-}" ]; then
  fail "KART_GAME_PUBLIC_ORIGIN=same-origin에는 동일 출처 프록시가 필요합니다. 없으면 브라우저가 데이터 서비스로 WebSocket을 연결해 로비에 진입할 수 없습니다." \
    "LAN 환경에서는 ./run-lan.sh를 바로 실행하세요(Vite가 /multiplayer/ws를 게임 노드로 프록시합니다)." \
    "또는 /multiplayer/ws는 게임 노드로, 나머지는 데이터 서비스로 전달하는 리버스 프록시 origin을 VITE_MULTIPLAYER_BACKEND_ORIGIN에 설정하세요."
fi

# 게임 노드 포트는 기준 포트부터 증가하며 데이터 서비스·내부 API·Vite가 쓰는 포트는 건너뜁니다.
game_ports=()
port=$game_base_port
while [ "${#game_ports[@]}" -lt "$game_nodes" ]; do
  case $port in
    "$data_port" | "$internal_port" | "$vite_port") ;;
    *) game_ports+=("$port") ;;
  esac
  port=$((port + 1))
done

# 0.0.0.0 같은 와일드카드 주소로 수신 대기할 때 로컬 연결 확인은 루프백 주소를 사용합니다.
probe_host() {
  case $1 in
    "" | 0.0.0.0 | "::" | "[::]" | localhost) echo 127.0.0.1 ;;
    *) echo "$1" ;;
  esac
}
data_url="http://$(probe_host "$data_addr"):$data_port"
internal_url=${KART_DATA_INTERNAL_URL:-http://$(probe_host "$internal_host"):$internal_port}
game_probe=$(probe_host "$game_addr")

game_origin_for() {
  case $game_public_origin in
    "") echo "http://127.0.0.1:$1" ;;
    *"{port}"*) echo "${game_public_origin//\{port\}/$1}" ;;
    *) echo "$game_public_origin" ;;
  esac
}

# --------------------------------------------------------- 포트 및 의존성 확인 --------

# tcp_open HOST PORT: 3초 내에 TCP 연결이 성립하면 성공(nc 없이 동작).
tcp_open() {
  local host=$1 port=$2 ticks=0 pid
  (exec 3<>"/dev/tcp/$host/$port") 2>/dev/null &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$ticks" -ge 30 ]; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      return 1
    fi
    sleep 0.1
    ticks=$((ticks + 1))
  done
  wait "$pid"
}

for port in "$data_port" "$internal_port" "${game_ports[@]}" "$vite_port"; do
  if tcp_open 127.0.0.1 "$port"; then
    fail "포트 $port 이(가) 이미 사용 중입니다(kart-data, kart-game, 이전 Java 서버 또는 Vite가 실행 중일 수 있음). 먼저 중지해 주세요." \
      "사용 중인 프로세스 확인: lsof -nP -iTCP:$port -sTCP:LISTEN"
  fi
done

# split_host_port ADDR DEFAULT_PORT: "호스트 포트" 출력, [IPv6]:포트 지원.
split_host_port() {
  local addr=$1 host port
  if [[ $addr =~ ^\[([^]]*)\](:([0-9]+))?$ ]]; then
    host=${BASH_REMATCH[1]}
    port=${BASH_REMATCH[3]}
  elif [[ $addr == *:* ]]; then
    host=${addr%:*}
    port=${addr##*:}
  else
    host=$addr
    port=
  fi
  echo "${host:-127.0.0.1} ${port:-$2}"
}

# redact_dsn DSN: 오류 메시지 출력을 위해 go-sql-driver DSN의 비밀번호를 ***로 가립니다. 드라이버 파싱 규칙과 동일하게
# 인증 정보는 마지막 / 앞의 마지막 @ 이전에 위치하며, 사용자명은 첫 번째 : 까지입니다(비밀번호 자체에 @와 : 포함 가능).
redact_dsn() {
  local dsn=$1 head tail= cred
  head=$dsn
  if [[ $dsn == */* ]]; then
    head=${dsn%/*}
    tail=/${dsn##*/}
  fi
  if [[ $head == *@* ]]; then
    cred=${head%@*}
    [[ $cred == *:* ]] && cred="${cred%%:*}:***"
    head="$cred@${head##*@}"
  fi
  printf '%s%s' "$head" "$tail"
}

check_mysql() {
  # go-sql-driver DSN: [사용자[:비밀번호]@][프로토콜[(주소)]]/DB명[?매개변수], DB명은 마지막 / 뒤에 옵니다.
  local head=${mysql_dsn%/*} tail=${mysql_dsn##*/} cred= netaddr proto addr host port db user pass
  [[ $mysql_dsn == */* ]] ||
    fail "KART_MYSQL_DSN 형식이 올바르지 않습니다(/DB명 누락): $(redact_dsn "$mysql_dsn")"
  db=${tail%%\?*}
  if [[ $head == *@* ]]; then
    cred=${head%@*}
    netaddr=${head##*@}
  else
    netaddr=$head
  fi
  user=${cred%%:*}
  pass=
  [[ $cred == *:* ]] && pass=${cred#*:}
  proto=${netaddr%%(*}
  addr=
  [[ $netaddr == *"("*")" ]] && { addr=${netaddr#*(}; addr=${addr%)}; }
  if [ "$proto" = unix ]; then
    [ -S "$addr" ] || fail "MySQL 소켓이 존재하지 않습니다: ${addr} (KART_MYSQL_DSN이 unix 프로토콜 사용 중)"
    return 0
  fi
  read -r host port <<<"$(split_host_port "${addr:-127.0.0.1:3306}" 3306)"

  if ! tcp_open "$host" "$port"; then
    fail "MySQL($host:${port})에 연결할 수 없습니다. kart-data에는 MySQL 8.0.19 이상(8.4 권장)이 필요합니다." \
      "Homebrew: brew install mysql@8.4 && brew services start mysql@8.4" \
      "          이후 DB 및 계정 생성: mysql -h127.0.0.1 -P3306 -uroot -p < server-go/scripts/init-mysql.sql" \
      "          (Homebrew로 설치한 root는 기본적으로 비밀번호가 없으므로 비밀번호 입력 시 그냥 Enter를 누르세요)" \
      "Docker:   docker compose -f server-go/scripts/dev-deps.compose.yml up -d (MySQL과 Redis를 함께 시작하며 DB/계정이 이미 준비됨)" \
      "MySQL이 기본 주소에 없다면 KART_MYSQL_DSN을 설정하세요. 예:" \
      "  KART_MYSQL_DSN='kart:kart@tcp(127.0.0.1:3306)/kartsim?charset=utf8mb4&collation=utf8mb4_0900_as_ci'"
  fi
  if ! command -v mysql >/dev/null 2>&1; then
    echo "안내: mysql CLI 클라이언트가 설치되어 있지 않아 $host:$port 포트 연결만 확인하고 계정 및 DB 확인은 건너뜁니다." >&2
    return 0
  fi
  local output collation
  if ! output=$(MYSQL_PWD=$pass mysql --protocol=TCP -h "$host" -P "$port" -u "$user" \
    --connect-timeout=5 --batch --skip-column-names \
    -e "SELECT DEFAULT_COLLATION_NAME FROM information_schema.SCHEMATA WHERE SCHEMA_NAME=DATABASE()" \
    "$db" 2>&1); then
    fail "MySQL 연결은 가능하지만 KART_MYSQL_DSN의 계정으로 DB ${db}에 로그인할 수 없습니다:" \
      "$output" \
      "관리자 권한으로 실행하세요: mysql -h$host -P$port -uroot -p < server-go/scripts/init-mysql.sql" \
      "(kartsim DB와 kart/kart 계정을 생성합니다. 다른 계정이나 비밀번호를 사용 중이면 KART_MYSQL_DSN을 맞게 수정하세요)"
  fi
  collation=$(printf '%s' "$output" | tail -n 1)
  if [ "$collation" != utf8mb4_0900_as_ci ]; then
    echo "안내: DB $db의 기본 정렬 규칙(collation)이 ${collation}입니다. utf8mb4_0900_as_ci를 권장합니다(server-go/scripts/init-mysql.sql 참고)." >&2
  fi
}

check_redis() {
  local host port reply
  read -r host port <<<"$(split_host_port "$redis_addr" 6379)"
  if ! tcp_open "$host" "$port"; then
    fail "Redis($host:${port})에 연결할 수 없습니다. kart-data는 온라인 닉네임과 게임 노드 등록에 Redis를 사용하므로 없으면 멀티플레이 로비에 진입할 수 없습니다." \
      "Homebrew: brew install redis && brew services start redis" \
      "Docker:   docker compose -f server-go/scripts/dev-deps.compose.yml up -d redis" \
      "Redis가 기본 주소에 없다면 KART_REDIS_ADDR(및 KART_REDIS_PASSWORD / KART_REDIS_DB)을 설정하세요."
  fi
  command -v redis-cli >/dev/null 2>&1 || return 0
  if [ -n "${KART_REDIS_PASSWORD:-}" ]; then
    reply=$(REDISCLI_AUTH=$KART_REDIS_PASSWORD redis-cli -h "$host" -p "$port" \
      -n "${KART_REDIS_DB:-0}" ping 2>&1 || true)
  else
    reply=$(redis-cli -h "$host" -p "$port" -n "${KART_REDIS_DB:-0}" ping 2>&1 || true)
  fi
  [ "$reply" = PONG ] || fail "Redis($host:${port})에 연결되었지만 PING에 실패했습니다: $reply" \
    "KART_REDIS_PASSWORD와 KART_REDIS_DB를 확인하세요."
}

if [ "${KART_SKIP_DEPENDENCY_CHECK:-}" != 1 ]; then
  check_mysql
  check_redis
fi

command -v go >/dev/null 2>&1 ||
  fail "go 명령을 찾을 수 없습니다. Go 1.26 이상을 설치하세요: brew install go (또는 https://go.dev/dl/)"
command -v curl >/dev/null 2>&1 || fail "curl 명령을 찾을 수 없어 서비스 준비 상태를 확인할 수 없습니다."

# ------------------------------------------------------ 클러스터 키 및 빌드 --------

if [ -z "${KART_CLUSTER_SECRET:-}" ]; then
  # 개발용 키: 한 번 생성해 재사용하여 재시작 전후로 발급된 티켓과 노드 식별자가 유지되도록 합니다.
  secret_file="$state_dir/cluster-secret"
  mkdir -p "$state_dir"
  if [ ! -s "$secret_file" ]; then
    (umask 077 && od -An -tx1 -N32 /dev/urandom | tr -d ' \n' >"$secret_file.tmp" &&
      mv -f "$secret_file.tmp" "$secret_file")
    echo "개발용 클러스터 키를 생성했습니다: $secret_file"
  fi
  chmod 600 "$secret_file"
  KART_CLUSTER_SECRET=$(cat "$secret_file")
fi
[ "${#KART_CLUSTER_SECRET}" -ge 32 ] ||
  fail "KART_CLUSTER_SECRET은 최소 32자 이상이어야 합니다(openssl rand -base64 48로 생성 가능)."
# export하지 않음: 키는 start_service를 통해 kart-data와 kart-game에만 전달되며 npm과 Vite에는 노출되지 않습니다.
cluster_secret=$KART_CLUSTER_SECRET
unset KART_CLUSTER_SECRET

if [[ ! -d "$root/client/node_modules" ]]; then
  (cd "$root/client" && npm ci)
fi

echo "Go 서비스 빌드 중..."
(cd "$server_dir" && go build -o bin/ ./cmd/kart-data ./cmd/kart-game)

# 별도 복사본 실행: 이후 server-go에서 다시 go build해도 실행 중인 바이너리를 덮어쓰지 않습니다.
runtime_dir=$(mktemp -d "${TMPDIR:-/tmp}/kartsim-local.XXXXXX")
cp "$server_dir/bin/kart-data" "$server_dir/bin/kart-game" "$runtime_dir/"
# 안티치트 플러그인(로컬에 빌드된 경우)을 게임 노드와 함께 복사합니다. kart-game은 같은 위치의 plugins/에서 이를 찾습니다.
if compgen -G "$server_dir/plugins/*.wasm" >/dev/null; then
  mkdir -p "$runtime_dir/plugins"
  cp "$server_dir"/plugins/*.wasm "$runtime_dir/plugins/"
fi

# ------------------------------------------------------------ 프로세스 관리 --------

pids=()
labels=()
client_pid=
stopping=0

# descendants PID: PID의 모든 하위 프로세스를 나열합니다(npm → vite 등의 프로세스 트리).
descendants() {
  local child
  for child in $(pgrep -P "$1" 2>/dev/null || true); do
    echo "$child"
    descendants "$child"
  done
}

# stop_group SECONDS PID...: SIGTERM 전송 후 최대 SECONDS초 대기, 초과 시 SIGKILL.
stop_group() {
  local limit=$(($1 * 10)) ticks=0 pid alive
  shift
  [ "$#" -gt 0 ] || return 0
  for pid in "$@"; do kill -TERM "$pid" 2>/dev/null || true; done
  while :; do
    alive=
    for pid in "$@"; do
      if kill -0 "$pid" 2>/dev/null; then alive="$alive $pid"; fi
    done
    [ -n "$alive" ] || break
    if [ "$ticks" -ge "$limit" ]; then
      echo "프로세스$alive 이(가) 제시간에 종료되지 않아 강제 종료합니다." >&2
      for pid in $alive; do kill -KILL "$pid" 2>/dev/null || true; done
      break
    fi
    sleep 0.1
    ticks=$((ticks + 1))
  done
  for pid in "$@"; do wait "$pid" 2>/dev/null || true; done
}

stop_services() {
  [ "$stopping" = 0 ] || return 0
  stopping=1
  # 종료 정리 중에 Ctrl-C를 다시 눌러도 정리가 중단되지 않도록 하며 각 단계에 제한 시간을 둡니다.
  trap '' INT TERM HUP
  local game_pids=() index=1
  if [ -n "$client_pid" ]; then
    # shellcheck disable=SC2046 # PID 목록을 공백 기준으로 분리
    stop_group 5 "$client_pid" $(descendants "$client_pid")
  fi
  # 게임 노드를 먼저 중지하고(아웃박스 플러시 및 데이터 서비스에 오프라인 통지), 마지막에 데이터 서비스를 중지합니다.
  while [ "$index" -lt "${#pids[@]}" ]; do
    game_pids+=("${pids[$index]}")
    index=$((index + 1))
  done
  stop_group 10 ${game_pids[@]+"${game_pids[@]}"}
  if [ "${#pids[@]}" -gt 0 ]; then stop_group 10 "${pids[0]}"; fi
  if [ -n "${runtime_dir:-}" ]; then rm -rf -- "$runtime_dir"; fi
}
trap stop_services EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# 서비스가 별도 프로세스 그룹에서 실행되어 터미널 종료 시 SIGHUP을 받지 못하므로 여기서 정상 정리로 전환합니다.
trap 'exit 129' HUP

# start_service LABEL VAR=값... 프로그램: server-go 디렉터리에서 시작하고 로그에 [LABEL] 접두사를 붙입니다.
# env 인수 대신 서브셸에서 export 후 exec하여 MySQL 비밀번호와 클러스터 키가 ps 명령줄에 노출되지 않고 해당 서비스에만 전달되게 합니다.
# set -m으로 서비스를 별도 프로세스 그룹에 두어 터미널 Ctrl-C가 이 스크립트(와 Vite)에만 전달되도록 하고,
# stop_services가 '게임 노드 → 데이터 서비스' 순서로 종료하여 게임 노드가 오프라인될 때 데이터 서비스가 살아 있게 합니다.
start_service() {
  local label=$1
  shift
  set -m
  (
    cd "$server_dir" || exit 1
    while [ "$#" -gt 1 ]; do
      export "$1"
      shift
    done
    exec "$1"
  ) > >(awk -v prefix="[$label] " '{ print prefix $0; fflush() }') 2>&1 &
  pids+=("$!")
  set +m
  labels+=("$label")
}

# wait_ready LABEL PID URL SECONDS: 준비될 때까지 healthz를 폴링합니다.
wait_ready() {
  local label=$1 pid=$2 url=$3 ticks=0
  while [ "$ticks" -lt $(($4 * 2)) ]; do
    if curl -fsS --max-time 2 "$url/multiplayer/healthz" >/dev/null 2>&1; then return 0; fi
    if ! kill -0 "$pid" 2>/dev/null; then fail "$label 이(가) 시작 도중 종료되었습니다. 위 로그를 확인하세요."; fi
    sleep 0.5
    ticks=$((ticks + 1))
  done
  fail "$label 이(가) $4초 내에 준비되지 않았습니다($url/multiplayer/healthz)."
}

# 나머지 계정·경제 변수(KART_ADMIN_USERNAMES, KART_ALLOW_GUESTS, KART_TRUSTED_PROXIES,
# KART_EXP_RATE 등)가 설정되어 있으면 환경을 통해 서비스에 그대로 전달됩니다.
start_service data \
  KART_DATA_ADDR="$data_addr" KART_DATA_PORT="$data_port" \
  KART_INTERNAL_LISTEN="$internal_listen" \
  KART_MYSQL_DSN="$mysql_dsn" KART_REDIS_ADDR="$redis_addr" \
  KART_CLUSTER_SECRET="$cluster_secret" \
  KART_REGISTRATION="$registration" \
  "$runtime_dir/kart-data"
# 최초 MySQL 연결 시 서버가 최대 30초 재시도하며 테이블 생성 시간도 포함됩니다.
wait_ready kart-data "${pids[0]}" "$data_url" 60

node_ids=()
index=0
for port in "${game_ports[@]}"; do
  index=$((index + 1))
  node_id="game-$index"
  node_ids+=("$node_id")
  start_service "$node_id" \
    KART_GAME_ADDR="$game_addr" KART_GAME_PORT="$port" \
    KART_NODE_ID="$node_id" KART_NODE_NAME="로컬 게임 서버 $index" \
    KART_PUBLIC_ORIGIN="$(game_origin_for "$port")" \
    KART_DATA_INTERNAL_URL="$internal_url" \
    KART_OUTBOX_DIR="$state_dir/outbox-$node_id" \
    KART_CLUSTER_SECRET="$cluster_secret" \
    "$runtime_dir/kart-game"
done
index=1
for port in "${game_ports[@]}"; do
  wait_ready "${labels[$index]}" "${pids[$index]}" "http://$game_probe:$port" 30
  index=$((index + 1))
done

# 게임 노드는 준비 직후 데이터 서비스에 등록됩니다. 플레이어에게 보이는 목록에 나타나는지 확인합니다.
missing=
for attempt in {1..20}; do
  servers=$(curl -fsS --max-time 2 "$data_url/multiplayer/game-servers" 2>/dev/null || true)
  missing=
  for node_id in "${node_ids[@]}"; do
    case $servers in
      *"\"nodeId\":\"$node_id\""*) ;;
      *) missing="$missing $node_id" ;;
    esac
  done
  [ -z "$missing" ] && break
  sleep 0.5
done
if [ -n "$missing" ]; then
  echo "경고: 게임 노드$missing 이(가) $data_url/multiplayer/game-servers 목록에 나타나지 않았습니다." \
    "위 하트비트 로그(KART_CLUSTER_SECRET, KART_DATA_INTERNAL_URL, Redis)를 확인하세요." >&2
fi

echo
echo "데이터 서비스: ${data_url} (내부 API ${internal_listen}, 게임 노드 전용)"
index=0
for port in "${game_ports[@]}"; do
  echo "게임 서버 ${node_ids[$index]}: http://$game_probe:${port} (공개 주소 $(game_origin_for "$port"))"
  index=$((index + 1))
done
case $registration in
  open) echo "가입: 자유 가입(KART_REGISTRATION=open), 플레이어가 게임 로그인 화면에서 직접 가입합니다." ;;
  invite) echo "가입: 초대 코드 필요(KART_REGISTRATION=invite), 첫 초대 코드는 위 [data] 로그 또는 KART_BOOTSTRAP_INVITE를 확인하세요." ;;
  closed) echo "가입: 가입 중단(KART_REGISTRATION=closed), 기존 계정으로만 로그인할 수 있습니다." ;;
esac
echo "관리자 페이지: ${data_url}/multiplayer/admin"
if [ -n "$admin_usernames" ]; then
  echo "  관리자 계정: ${admin_usernames} (관리자 페이지에 로그인해 쿠폰/루찌/코인/경험치 지급 가능)"
  echo "  아직 가입하지 않은 관리자 계정명은 모든 가입 모드에서 부트스트랩 초대 코드로 가입해야 합니다: 초대 코드는 위 [data] 로그의" \
    "'Bootstrap invitation for KART_ADMIN_USERNAMES' 줄에 있는 invite=..." \
    "${KART_BOOTSTRAP_INVITE:+(즉 KART_BOOTSTRAP_INVITE; 이미 사용된 경우 로그에 새로 생성된 초대 코드가 표시됨)}이며," \
    "게임 로그인 화면 가입 시 '초대 코드가 있나요?'를 눌러 입력하세요."
else
  echo "  안내: KART_ADMIN_USERNAMES가 설정되지 않아 DB에 이미 관리자로 지정된 계정만 관리자 페이지를 사용할 수 있습니다." \
    "관리자 지정 방법: KART_ADMIN_USERNAMES=계정명 ./run-full-local.sh (또는 ./run-lan.sh)"
fi

# Vite LAN 프록시: /multiplayer/ws는 첫 번째 게임 노드로, 나머지 /multiplayer/ 및 /api/는 데이터 서비스로 전달합니다.
export KART_LAN_BACKEND=${KART_LAN_BACKEND:-$data_url}
export KART_LAN_GAME_BACKEND=${KART_LAN_GAME_BACKEND:-http://$game_probe:${game_ports[0]}}
# 프론트엔드는 기본적으로 http://127.0.0.1:8787에 연결합니다. 데이터 서비스 주소나 포트가 바뀐 경우 알려 줍니다(동일 출처 프록시 모드 제외).
if [ "${VITE_MULTIPLAYER_SAME_ORIGIN:-}" != 1 ]; then
  export VITE_MULTIPLAYER_BACKEND_ORIGIN=${VITE_MULTIPLAYER_BACKEND_ORIGIN:-$data_url}
fi

echo "프론트엔드 시작 중(접속 주소는 Vite가 출력합니다)..."
# KART_VITE_HOST(run-lan.sh가 설정)가 `npm run dev`의 루프백 주소를 덮어씁니다.
# 뒤에 적은 --port/--host가 dev 스크립트의 값을 덮어씁니다(Vite는 중복 옵션 중 마지막 값을 사용).
(cd "$root/client" && exec npm run dev -- --port "$vite_port" ${KART_VITE_HOST:+--host "$KART_VITE_HOST"}) &
client_pid=$!

# 프로세스 중 하나라도 종료되면 전체 세션을 종료합니다(EXIT 시 일괄 정리).
while :; do
  if ! kill -0 "$client_pid" 2>/dev/null; then
    status=0
    wait "$client_pid" || status=$?
    client_pid=
    exit "$status"
  fi
  index=0
  while [ "$index" -lt "${#pids[@]}" ]; do
    if ! kill -0 "${pids[$index]}" 2>/dev/null; then
      echo "오류: ${labels[$index]} 이(가) 예기치 않게 종료되어 나머지 프로세스를 중지합니다." >&2
      exit 1
    fi
    index=$((index + 1))
  done
  sleep 1
done
