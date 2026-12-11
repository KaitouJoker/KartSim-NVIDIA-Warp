#!/usr/bin/env bash
# KartSim 원클릭 시작(docker-start.sh)으로 실행된 모든 컨테이너를 중지합니다. 계정·인벤토리 등 데이터는 Docker 볼륨 mysql-data에 유지되며,
# 다음 ./docker-start.sh 실행 시 계속 사용됩니다. 데이터까지 함께 삭제하려면: docker compose down -v (복구 불가).
set -euo pipefail
cd "$(dirname "$0")"
command -v docker >/dev/null 2>&1 || { echo "docker를 찾을 수 없습니다" >&2; exit 1; }
# down 명령에는 compose 파일의 변수가 필요합니다. .env가 없을 때는 컨테이너와 네트워크 삭제용 임시 값을 넣습니다.
if [ -f .env ]; then
  docker compose down
else
  MYSQL_ROOT_PASSWORD=x KART_MYSQL_PASSWORD=x KART_REDIS_PASSWORD=x KART_CLUSTER_SECRET=x docker compose down
fi
echo "KartSim이 중지되었습니다(데이터 유지)."
