#!/bin/sh
# 인증서: /etc/nginx/tls에 cert.pem과 key.pem(직접 준비한 인증서)이 있으면 그대로 사용합니다.
# 없으면 localhost, 127.0.0.1 및 KART_HOST를 포함하는 자체 서명 인증서를 생성하며 KART_HOST가 바뀌면 다시 생성합니다.
set -eu
# 개인 키는 root만 읽을 수 있게 제한합니다(Nginx 마스터 프로세스가 root 권한으로 인증서를 읽음).
umask 077
dir=/etc/nginx/tls
mkdir -p "$dir"
san="DNS:localhost,IP:127.0.0.1"
for host in $(echo "${KART_HOST:-}" | tr ',' ' '); do
  case "$host" in
    *[!0-9.]*) case "$host" in *:*) san="$san,IP:$host" ;; *) san="$san,DNS:$host" ;; esac ;;
    *) san="$san,IP:$host" ;;
  esac
done
if [ -f "$dir/cert.pem" ] && [ -f "$dir/key.pem" ] && [ ! -f "$dir/self-signed.san" ]; then
  echo "kart-tls: using the certificate in $dir"
  exit 0
fi
if [ ! -f "$dir/cert.pem" ] || [ "$(cat "$dir/self-signed.san" 2>/dev/null)" != "$san" ]; then
  openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=KartSim" \
    -addext "subjectAltName=$san" -keyout "$dir/key.pem" -out "$dir/cert.pem" 2>/dev/null
  echo "$san" > "$dir/self-signed.san"
  echo "kart-tls: generated a self-signed certificate for $san"
fi
