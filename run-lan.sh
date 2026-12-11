#!/usr/bin/env bash
# LAN의 다른 기기에서도 개발 프론트엔드를 실행할 수 있게 합니다: 데이터 서비스와 게임 노드가 모든 네트워크 인터페이스에서 수신 대기하고,
# 프론트엔드는 HTTPS로 제공되며 데이터 서비스와 단일 게임 노드를 페이지 주소의 동일 출처로 프록시합니다.
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
# 모든 네트워크 인터페이스에서 수신 대기하고 기기가 사용하는 임의의 호스트명을 허용합니다.
# 내부 API(KART_INTERNAL_LISTEN, 기본값 127.0.0.1:8790)는 로컬 전용으로 유지하며 0.0.0.0으로 바꾸지 마세요.
export KART_DATA_ADDR=0.0.0.0
export KART_GAME_ADDR=0.0.0.0
export KART_LAN_HOSTS='*'
export KART_VITE_HOST=0.0.0.0
# 다른 기기가 Vite 프록시(로컬 127.0.0.1, xfwd)를 통해 데이터 서비스에 접속하므로, 루프백 프록시가 전달한
# X-Forwarded-For를 신뢰해야 가입 속도 제한(IP당 시간당 5회)이 모든 기기를 127.0.0.1로 묶지 않고 기기의 실제 IP로 계산됩니다.
# 루프백 주소는 kart-data의 기본값이기도 하며 여기서 명시적으로 전달합니다. LAN 기기가 8787에 직접 연결할 때는
# 신뢰 목록에 없는 자체 IP가 출처이므로 X-Forwarded-For를 위조할 수 없습니다.
export KART_TRUSTED_PROXIES=${KART_TRUSTED_PROXIES:-127.0.0.1/32,::1/128}

# 다른 기기의 HTTPS 페이지에서는 wss://만 연결할 수 있습니다. 여기서는 게임 노드를 1개만 실행하고
# Vite가 페이지 동일 출처에서 /multiplayer/ws를 프록시하며, 게임 서버 목록에서 origin은 null이 됩니다(KART_PUBLIC_ORIGIN=same-origin).
if [ "${KART_GAME_NODES:-1}" != 1 ]; then
  echo "안내: run-lan.sh는 게임 노드 1개만 실행합니다(프론트엔드 동일 출처 프록시 경유). KART_GAME_NODES=${KART_GAME_NODES} 설정은 무시됩니다." >&2
fi
export KART_GAME_NODES=1
export KART_GAME_PUBLIC_ORIGIN=same-origin

# 다른 기기에서 게임에 필요한 보안 컨텍스트 API를 쓰려면 HTTPS가 필요합니다. 실행할 때마다 현재 머신의 모든 주소를 포함한
# 자체 서명 인증서를 새로 생성하며, 각 기기의 브라우저에서 최초 1회 신뢰 여부를 묻습니다.
ips=$(ifconfig | awk '/inet /{print $2}')
cert_dir="$root/client/.lan-cert"
mkdir -p "$cert_dir"
chmod 700 "$cert_dir"
san="DNS:localhost,DNS:$(hostname)"
for ip in $ips; do san="$san,IP:$ip"; done
# 개인 키는 본인만 읽을 수 있게 제한: macOS 기본 LibreSSL openssl은 umask에 따라 key.pem을 생성하며(보통 0644)
# 기존 파일을 덮어쓸 때 이전 권한을 유지하므로 생성 후 chmod를 한 번 더 적용합니다.
(umask 077 && openssl req -x509 -newkey rsa:2048 -nodes -days 825 -subj "/CN=KartSim LAN" \
  -addext "subjectAltName=$san" -addext "extendedKeyUsage=serverAuth" \
  -keyout "$cert_dir/key.pem" -out "$cert_dir/cert.pem" 2>/dev/null)
chmod 600 "$cert_dir/key.pem"
export KART_LAN_CERT="$cert_dir/cert.pem" KART_LAN_KEY="$cert_dir/key.pem"
# Vite 프록시: /multiplayer/ws → 게임 노드; 나머지 /multiplayer/ 및 /api/ → 데이터 서비스.
export KART_LAN_BACKEND="http://127.0.0.1:${KART_DATA_PORT:-${KART_SERVER_PORT:-8787}}"
export KART_LAN_GAME_BACKEND="http://127.0.0.1:${KART_GAME_BASE_PORT:-8788}"
export VITE_MULTIPLAYER_SAME_ORIGIN=1

for ip in $ips; do
  [[ $ip == 127.* ]] || echo "LAN 게임 주소: https://$ip:${KART_VITE_PORT:-8780}/" \
    "(관리자 페이지 https://$ip:${KART_VITE_PORT:-8780}/multiplayer/admin)"
done
exec "$root/run-full-local.sh"
