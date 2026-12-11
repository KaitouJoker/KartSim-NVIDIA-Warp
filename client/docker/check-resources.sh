#!/bin/sh
# 게임 리소스 검사: 마운트된 mirror/p3553와 이미지 내부 리소스 매니페스트(이미지 빌드 시점의 mirror/__p3553)가 같은 버전인지 확인합니다.
# 버전이 다르면 페이지는 정상적으로 열리지만 해당 파일을 읽을 때 실패하며 플레이어에게 '...리소스 매니페스트 버전과 일치하지 않습니다' 오류가 표시됩니다(예: 카트 시티 진입 불가).
# Nginx 시작 시 실행(/docker-entrypoint.d/)되고 docker-start 직후에도 한 번 더 실행해 결과를 알립니다. 경고만 출력하며 시작을 막지 않습니다.
# 모든 항목이 정상이면 아무것도 출력하지 않습니다.
manifest=/srv/web/__p3553/resources
dir=/srv/web/p3553
[ -f "$manifest" ] && [ -d "$dir" ] || exit 0
# 먼저 파일명과 크기(심볼릭 링크 추적)를 출력한 뒤 매니페스트를 이어서 전달합니다(포맷된 JSON이며 각 파일의 "name" 줄이 "size" 줄보다 앞에 위치).
{
  (cd "$dir" && stat -L -c '%n %s' -- * 2>/dev/null)
  echo "@@manifest"
  cat "$manifest"
} | awk '
  $0 == "@@manifest" { listed = 1; next }
  !listed { have[$1] = $2; next }
  /"name":/ { split($0, part, "\""); name = part[4] }
  /"size":/ {
    size = $2; sub(/,.*/, "", size)
    if (!(name in have)) { missing++; if (missing <= 5) gone = gone "\n  " name }
    else if (have[name] != size) {
      bad++
      if (bad <= 10) wrong = wrong sprintf("\n  %s: 매니페스트 %s바이트, mirror/p3553에는 %s바이트", name, size, have[name])
    }
  }
  END {
    if (!bad && !missing) exit
    printf "경고: mirror/p3553의 게임 리소스와 웹 이미지의 리소스 매니페스트 버전이 일치하지 않습니다"
    if (bad) printf "\n크기가 다른 파일 %d개:%s%s", bad, wrong, (bad > 10 ? "\n  ..." : "")
    if (missing) printf "\n누락된 파일 %d개:%s%s", missing, gone, (missing > 5 ? "\n  ..." : "")
    printf "\n플레이어가 이 파일들을 읽을 때 실패합니다(예: 카트 시티 진입 실패). 저장소 디렉터리에서 git pull과 git lfs pull을 실행해\n"
    printf "mirror/p3553를 이미지와 같은 버전으로 맞춘 뒤 재시작하세요. --pull 사용 시 .env의 KART_IMAGE_TAG를 현재 체크아웃 커밋 해시로 지정할 수도 있습니다.\n"
  }
' >&2
exit 0
