#!/usr/bin/env bash
# 3개 이미지를 빌드하여 Docker Hub(또는 다른 레지스트리)에 푸시합니다(amd64, arm64 멀티 아키텍처):
#
#   ./docker-push.sh                  # kbl13350/kartsim-client, kartsim-data, kartsim-node로 푸시
#   ./docker-push.sh 이름             # 이름/kartsim-...로 푸시(Docker Hub 사용자·조직 또는 ghcr.io/이름)
#   ./docker-push.sh --build-only     # 빌드만 수행(빌드 가능 여부 확인·캐시 예열), 푸시하지 않음
#
# 태그: latest와 현재 커밋 해시(예: cc55ba69). 작업 트리에 커밋되지 않은 변경 사항이 있으면 푸시를 거부합니다(태그와 커밋 일치 보장).
# 강제 푸시하려면 --dirty를 추가하세요. 푸시 전 Docker Desktop 로그인 또는 docker login이 필요합니다.
# 아키텍처는 KART_PLATFORMS로 변경합니다. 예: KART_PLATFORMS=linux/amd64 ./docker-push.sh
set -euo pipefail
cd "$(dirname "$0")"

die() { printf '\n오류: %s\n' "$*" >&2; exit 1; }

namespace=kbl13350
push=1
dirty=
for arg in "$@"; do
  case "$arg" in
    --build-only) push= ;;
    --dirty) dirty=1 ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "알 수 없는 인수: $arg" ;;
    *) namespace=$arg ;;
  esac
done
platforms=${KART_PLATFORMS:-linux/amd64,linux/arm64}

command -v docker >/dev/null 2>&1 || die "docker를 찾을 수 없습니다"
docker buildx version >/dev/null 2>&1 || die "docker buildx가 없습니다(Docker Desktop에는 기본 포함, Linux에서는 docker-buildx-plugin 설치)"
[ -f mirror/assets/VorbisDecodeWorker-IhDQFtip.js ] || die "mirror/assets가 없습니다(클라이언트 빌드에 필요)"
[ -f server-go/plugins/anticheat.wasm ] || die "server-go/plugins/anticheat.wasm이 없습니다(노드 이미지에 안티치트 플러그인 포함 필요)"

revision=$(git rev-parse HEAD)
tag=$(git rev-parse --short=8 HEAD)
if [ -n "$push" ] && [ -z "$dirty" ] && [ -n "$(git status --porcelain | grep -v 'node_modules$' || true)" ]; then
  git status --short | grep -v 'node_modules$' >&2
  die "작업 트리에 커밋되지 않은 변경 사항이 있어 이미지가 커밋 $tag와 일치하지 않습니다. 먼저 커밋하거나 --dirty를 추가하세요"
fi

# 멀티 아키텍처 이미지 빌드에는 docker-container 드라이버 빌더가 필요합니다(기본 docker 드라이버는 호스트 아키텍처만 빌드 가능).
builder=kartsim-multiarch
if ! docker buildx inspect "$builder" >/dev/null 2>&1; then
  docker buildx create --name "$builder" --driver docker-container >/dev/null
fi

output=()
if [ -n "$push" ]; then
  output=(--push)
  echo "$namespace/kartsim-{client,data,node}:{latest,$tag} 푸시 중 ($platforms)"
else
  echo "빌드만 수행 중 ($platforms), 푸시하지 않음"
fi

build() { # 이미지 이름 빌드 인수...
  local name=$1
  shift
  echo ""
  echo "== $namespace/$name"
  docker buildx build --builder "$builder" --platform "$platforms" --provenance=false \
    --label "org.opencontainers.image.source=https://github.com/kbl13350/KartSim" \
    --label "org.opencontainers.image.revision=$revision" \
    -t "$namespace/$name:latest" -t "$namespace/$name:$tag" ${output[@]+"${output[@]}"} "$@"
}

build kartsim-data --target data server-go
build kartsim-node --target node server-go
build kartsim-client -f client/Dockerfile .

echo ""
if [ -n "$push" ]; then
  echo "완료: $namespace/kartsim-client, $namespace/kartsim-data, $namespace/kartsim-node (latest, $tag)"
  echo "이 이미지로 원클릭 시작: ./docker-start.sh --pull | 다른 기기 노드 실행: docker run ... $namespace/kartsim-node (server-go/NODE.md)"
else
  echo "빌드 완료(푸시하지 않음)"
fi
