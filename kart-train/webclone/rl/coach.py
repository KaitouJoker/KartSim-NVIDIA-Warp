"""AI 教练：把一次训练的成绩和设置交给大模型，换回一段大白话点评和下一轮训练的安排。

The coach reads what a training left behind (its settings, its timed races, its learning curve), asks a chat model
what to do next, and hands back advice the panel can show and dispatch: which saved network to continue from, for how
long, and which of the allowed settings to change. It never touches a training by itself: the panel dispatches, through
the same `continue-job` path as its buttons, and only values this module has checked against the allowed ranges.

Any service that speaks the OpenAI chat-completions format works (DeepSeek, OpenAI, relays): one POST to
<base>/chat/completions with the standard library, so the feature needs no extra package.

The API key stays on this computer in webclone/local/coach.json (a folder git ignores and the diagnostics bundle does
not collect). It is sent only to the service the user picked, and never back to the page.

What is sent to the service: map and kart names, training settings, race times and curve statistics. No file paths,
no computer name, nothing else from this machine.
"""
import json
import math
import os
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

# Model names as the services' own documentation listed them on 2026-12-04; the settings dialog reads the real
# list from the service (GET <base>/models) once a key is in, so a renamed model does not need a new release.
PROVIDERS = [
    {"id": "deepseek", "label": "DeepSeek", "baseUrl": "https://api.deepseek.com", "model": "deepseek-v4-pro",
     "models": ["deepseek-v4-pro", "deepseek-flash"], "keyUrl": "https://platform.deepseek.com/api_keys",
     "env": "DEEPSEEK_API_KEY", "note": "직접 연결이 가능하며 보통 프록시 설정이 필요 없습니다."},
    {"id": "openai", "label": "OpenAI", "baseUrl": "https://api.openai.com/v1", "model": "gpt-6.2-astra",
     "models": ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"],
     "keyUrl": "https://platform.openai.com/api-keys", "env": "OPENAI_API_KEY",
     "note": "네트워크 환경에 따라 연결이 안 될 경우 프록시 주소를 입력해 주세요."},
    {"id": "custom", "label": "기타(OpenAI 호환 API)", "baseUrl": "", "model": "", "models": [], "keyUrl": "",
     "env": "", "note": "중계 서비스 또는 /chat/completions 호환 API: 제공받은 API 주소와 모델명을 입력해 주세요."},
]
DEFAULT_PROVIDER = "deepseek"
TRENDS = {"improving": "개선 중", "plateau": "정체", "unstable": "기복 심함", "not_finishing": "미완주"}
TIMELINE = 30  # timed races sent, sampled evenly over the run
LEARNING = 12  # points of the learning curve sent
RECENT = 20  # timed races the "recent" figures look back over
MODEL_NAME = re.compile(r"[A-Za-z0-9][\w.:/@-]{0,99}")
RACE_LINE = re.compile(r"^RACE round=(\d+) hours=([\d.]+) (\w+) ([\d.]+) s \(([\d.]+) m\)(.*)$")
RACE_FIELD = re.compile(r"(\w+)=(-?[\d.]+)%?(?=\s|$)")
# log name -> name in the digest
RACE_FIELDS = {"boosters": "boosters", "mini_boosts": "miniBoosts", "exceeds": "exceeds", "drifting": "driftingPct",
               "collisions": "collisions", "end_nitro": "endNitro", "end_gauge": "endGauge",
               "final_500_s": "final500S"}


class CoachError(Exception):
    """Something the user can act on, already in plain words. `status`: the HTTP status behind it, when there is one."""

    def __init__(self, text, status=None):
        super().__init__(text)
        self.status = status


def http(url, *, method="GET", headers=None, body=None, proxy="", timeout=300):
    """(status, text) of one request. A proxy given in the settings wins over the system's."""
    request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    opener = (urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
              if proxy else urllib.request.build_opener())
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def provider_of(key):
    return next((row for row in PROVIDERS if row["id"] == key), None)


def race_rows(log_lines):
    """Every timed race of a training log, with the driving figures train.py prints beside the time."""
    rows = []
    for line in log_lines:
        match = RACE_LINE.match(line)
        if not match:
            continue
        row = {"h": float(match[2]), "outcome": match[3], "s": float(match[4]), "m": round(float(match[5]))}
        for name, value in RACE_FIELD.findall(match[6].split("|")[0]):
            if name in RACE_FIELDS:
                row[RACE_FIELDS[name]] = float(value) if "." in value else int(value)
        rows.append(row)
    return rows


def _sample(rows, count):
    """`count` rows spread evenly over `rows`, the first and the last always among them."""
    if len(rows) <= count:
        return list(rows)
    return [rows[round(index * (len(rows) - 1) / (count - 1))] for index in range(count)]


def _median(values, digits=2):
    values = [value for value in values if value is not None]
    return round(statistics.median(values), digits) if values else None


def learning_rows(progress_lines):
    """The learning curve of progress.csv as a few averaged points."""
    if len(progress_lines) < 2:
        return []
    header = progress_lines[0].split(",")
    wanted = {"hours": "h", "entropy": "entropy", "kl": "kl", "value_loss": "valueLoss", "fell": "fell",
              "stalled": "stalled", "episode_m_per_s": "episodeMps"}
    rows = []
    for line in progress_lines[1:]:
        values = line.split(",")
        if len(values) < len(header):
            continue
        entry = dict(zip(header, values))
        try:
            rows.append({short: float(entry[name]) for name, short in wanted.items()})
        except (KeyError, ValueError):
            continue
    if not rows:
        return []
    size = max(1, math.ceil(len(rows) / LEARNING))
    points = []
    for start in range(0, len(rows), size):
        chunk = rows[start:start + size]
        point = {"h": round(chunk[-1]["h"], 2)}
        for name, digits in (("entropy", 3), ("kl", 4), ("valueLoss", 4), ("fell", 3), ("stalled", 3), ("episodeMps", 1)):
            point[name] = round(sum(row[name] for row in chunk) / len(chunk), digits)
        points.append(point)
    return points


def digest(task, settings, switches_on, log_lines, progress_lines, *, history=(), previous=None, heatmap=None):
    """What the coach is told about one training.

    task: plain facts for the reader (job, map, kart, stage, status, hours…), already free of paths and host names.
    settings: {flag: value} of the allowed settings the training ran with. switches_on: flags that were on.
    """
    races = race_rows(log_lines)
    finished = [row for row in races if row["outcome"] == "finished"]
    outcomes = {}
    for row in races:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    best = min(finished, key=lambda row: row["s"], default=None)
    recent = races[-RECENT:]
    recent_done = [row["s"] for row in recent if row["outcome"] == "finished"]
    quarter = max(1, len(finished) // 4)
    result = {
        "evaluations": len(races), "finished": len(finished), "outcomes": outcomes,
        "bestS": best["s"] if best else None, "bestAtHours": best["h"] if best else None,
        "firstQuarterMedianS": _median([row["s"] for row in finished[:quarter]]),
        "lastQuarterMedianS": _median([row["s"] for row in finished[-quarter:]]),
        "recentMedianS": _median(recent_done),
        "recentFastestS": min(recent_done, default=None), "recentSlowestS": max(recent_done, default=None),
        "recentFinished": f"{len(recent_done)}/{len(recent)}",
    }
    if not finished and races:
        result["farthestM"] = max(row["m"] for row in races)
    averages = {}
    for name in RACE_FIELDS.values():
        values = [row[name] for row in recent if name in row]
        if values:
            averages[name] = round(sum(values) / len(values), 2)
    return {
        "task": task, "settings": settings, "switchesOn": list(switches_on), "result": result,
        "bestRace": best, "recentAverages": averages, "timeline": _sample(races, TIMELINE),
        "learning": learning_rows(progress_lines),
        "rollbacks": sum(1 for line in log_lines if line.startswith("ROLLBACK")),
        "history": list(history), "previousAdvice": previous,
        **({"heatmap": heatmap} if heatmap else {}),
    }


def basis(log_lines, status):
    """What an advice was based on: asked again with nothing new, the saved answer is the answer."""
    races = race_rows(log_lines)
    return {"races": len(races), "status": status, "hours": races[-1]["h"] if races else 0.0}


def _prompt_context(knobs, switches):
    def number(value):
        return f"{value:g}"
    knob_lines = "\n".join(f"- {flag}({label}): 범위 {number(low)}–{number(high)}, 기본값 {number(default)}"
                           f"{', 정수만 가능' if kind is int else ''}. {text}"
                           for flag, label, kind, default, low, high, text in knobs)
    switch_lines = "\n".join(f"- {flag}({label}): {text}" for flag, label, text in switches)
    return f"""당신은 강화학습 트레이닝 코치입니다. 학습자는 PPO 알고리즘으로 《카트라이더》 트랙 주행을 배우는 신경망이며 시뮬레이터에서 학습합니다. 당신의 조언을 읽는 사람은 프로그래밍을 잘 모릅니다. 한 번의 학습 기록(JSON)을 받으면 학습 상태를 진단하고 다음 라운드 계획을 세워 주세요.

학습 방식 요약:
- 보상의 단위는 '트랙을 따라 전진한 거리(미터)'이며, 아래의 각종 보상과 감점은 모두 미터 단위로 환산됩니다.
- 표준 절차는 2단계입니다. 1단계는 처음부터 시작해 '게이지 보상'(--gauge-reward 100)을 켜고 완주와 드리프트 부스터 충전을 익힙니다. 2단계는 기존 모델에서 이어서 학습하며 게이지 보상을 0으로 두고 랩타임 단축에 집중합니다.
- 학습 도중 일정 간격으로 공식 타임어택을 수행합니다(정식 출발선에서 규정 랩 완주). outcome이 finished여야 완주이며, fell은 트랙 이탈, noProgress는 멈춤/진행 불가를 뜻합니다.
- 매 라운드 새 학습은 이전 라운드에서 저장한 네트워크에서 이어집니다. best는 타임어택 최고 기록 시점의 네트워크, last는 학습 종료 시점의 네트워크입니다.
- 학습에는 롤백 보호 기능이 내장되어 있어 타임어택 기록이 연속으로 크게 나빠지면 자동으로 best로 되돌아갑니다. 탐색 모드를 켜면 이 보호가 꺼집니다.

기록 JSON의 필드 설명:
- task: 이번 학습의 기본 정보. settings: 사용된 설정값. switchesOn: 켜진 옵션 스위치.
- result: 타임어택 요약(초). firstQuarterMedianS와 lastQuarterMedianS는 전반 1/4과 후반 1/4 완주 기록의 중앙값이며, 둘이 비슷하면 후반부에 진전이 없었음을 뜻합니다.
- timeline: 시간순으로 샘플링한 타임어택 기록. h는 학습 경과 시간(시간), s는 소요 시간(초), m은 주행 거리(미터), boosters는 부스터 사용 횟수, miniBoosts는 순간 부스터 횟수, exceeds는 익시드(3단 가속) 성공 횟수, driftingPct는 드리프트 시간 비율, collisions는 벽 충돌 틱 수(1틱 = 0.032초), endNitro와 endGauge는 결승선 통과 시 남은 부스터 개수와 게이지(많이 남으면 마지막 구간에서 낭비한 것), final500S는 마지막 500m 소요 시간입니다.
- recentAverages: 최근 {RECENT}회 타임어택의 위 지표 평균. bestRace: 가장 빨랐던 주행 기록.
- learning: 학습 과정 샘플. entropy는 정책 엔트로피(낮을수록 행동이 고정되며 너무 낮아지면 새로운 주행 라인을 시도하지 않음), kl은 라운드당 정책 변화량, fell과 stalled는 연습 주행에서 트랙 이탈 및 멈춤 비율, episodeMps는 연습 주행 평균 속도(m/s)입니다.
- rollbacks: 롤백이 발동된 횟수.
- history: 이 트랙과 카트의 이전 학습 기록(오래된 순). previousAdvice: 이전에 당신이 제안한 조언과 적용 결과.
- heatmap: 최신 크리틱 히트맵 트레이스 세부 요약(있을 때만 포함). overall은 전체 평균 예상 V/리턴 G/분포 σ/예측 오차 |V-G|/속도/벽 충돌 틱 수(Long 헤드), topErrorSections는 가치 예측 오차가 가장 큰 상위 구간, topUncertaintySections는 불확실성(σ)이 가장 큰 상위 구간, wallSections는 벽 충돌 발생 구간, sections는 구간별 세부 수치(predV, returnG, std, absError, speedKmh, walls, ticks 및 Short 데이터 존재 시 shortAbsError, shortBias)입니다. PopArt·트윈 크리틱(예: hl_gauss_popart) 트레이스에는 criticZVmin/criticZVmax(z-공간 지지 범위), popartUpdates, popartMeanLong/popartStdLong 및 Short 헤드 요약(popartMeanShort/popartStdShort, criticVminShort/criticVmaxShort, shortAbsError, shortBias, shortMinPred/shortMaxPred, shortMinReturn/shortMaxReturn, shortClipLowPct/shortClipHighPct, shortFinishBias)이 함께 포함됩니다. 특정 구간에 오차·불확실성·충돌이 집중되어 있으면 진단 근거로 적극 활용하세요.
- HL-Gauss / PopArt 지지 구간(--critic-vmin / --critic-vmax) 점검 지침: heatmap.criticLoss가 hl_gauss 또는 hl_gauss_popart일 때 **Long과 Short 두 헤드를 모두** 점검하세요. criticZVmin/criticZVmax(정규화 z-범위), criticVmin/criticVmax(Long 원시 범위), criticVminShort/criticVmaxShort(Short 원시 범위)를 실제 분포(metrics.predV·returnG, overall.meanStd, 그리고 shortMinPred/shortMaxPred·shortMinReturn/shortMaxReturn)와 비교합니다. 특히 shortClipLowPct/shortClipHighPct가 0%를 뚜렷이 넘거나 결승선 직전 꼬리 편향(shortFinishBias) 및 shortBias/shortAbsError가 크게 치우쳐 있다면(예: shortMinPred > shortMinReturn인 하단 바닥 클리핑이나 TD 절벽 왜곡), 지지 구간이 너무 좁은 신호이므로 범위를 좁히지 말고 오히려 하한/상한 여유를 넓히는 방안을 우선 검토하세요. 반대로 두 헤드 모두 클리핑이 거의 없고 실제 분포가 지지 구간의 일부분에만 과도하게 몰려 있을 때만(예: [-10, 10] 중 2.5~4.7에만 집중) 실제 min/max 바깥 여유 마진을 두고(충돌·음수 리턴 신호 보존을 위해 --critic-vmin은 0.0 이하 권장) 좁혀 bin 해상도를 높이는 방안을 검토하세요. 단, vmin/vmax 변경 시 이어 학습(--init)에서 액터와 관측 정규화는 유지되지만 크리틱 헤드는 새 축에 맞춰 재초기화되므로 최소 0.5~1시간 이상의 충분한 학습 시간과 보수적인 --lr을 함께 제안하세요.

조정할 수 있는 설정(아래 항목만 사용하며 이름은 그대로 입력):
{knob_lines}

켜거나 끌 수 있는 옵션:
{switch_lines}

또한 best와 last 중 어디서 이어서 학습할지, 다음 라운드를 얼마나 학습할지(0.05~24시간) 결정해야 합니다.

조언 작성 원칙:
- 근거가 있는 설정만 바꾸고 한 번에 최소한만 변경하세요(보통 0~3개). 각 항목의 변경 이유를 분명히 설명하세요. 설정이 이미 적절하면 바꾸지 말고, 기록이 꾸준히 좋아지고 있다면 '설정 유지 후 계속 학습'이 가장 좋은 선택인 경우가 많습니다.
- 성장이 멈췄다면 솔직하게 말하고 가장 시도해 볼 만한 방향 한 가지를 고르세요. 바꿀 수 있는 항목을 한꺼번에 다 바꾸지 마세요.
- previousAdvice에서 이전 변경으로 기록이 나빠졌다면 같은 방향을 더 밀어붙이지 말고 다른 접근을 시도하세요.
- 학습 시간은 기대 효과에 맞게 정하세요. 빠르게 향상 중이면 길게 잡고, 한계에 가까워졌으면 짧은 시간으로 변경 효과를 먼저 검증하세요.
- 누구나 이해하기 쉬운 자연스러운 한국어로 작성하고 불필요한 영문 약어는 피하세요. 전문 용어가 나오면 무슨 뜻인지 간단히 덧붙여 설명하세요."""


def system_prompt(knobs, switches):
    return _prompt_context(knobs, switches) + """

JSON 객체 하나만 출력하고 다른 텍스트는 일절 출력하지 마세요. 형식은 다음과 같습니다:
{
  "headline": "한 줄 총평 (30자 이내)",
  "trend": "improving, plateau, unstable, not_finishing 중 하나",
  "findings": ["관찰한 현상과 근거 2~4개, 각 한 문장, 구체적 수치 포함"],
  "start": "best 또는 last",
  "hours": 2,
  "settings": [{"flag": "--entropy", "value": 0.005, "reason": "변경 이유"}],
  "switches": [{"flag": "--explore", "on": true, "reason": "변경 이유"}],
  "expect": "이 계획대로 학습했을 때 예상되는 결과 한 문장",
  "stop": false
}
변경할 항목이 없으면 settings와 switches는 빈 배열로 두세요. stop이 true이면 현재 학습 방식으로는 한계에 도달해 추가 학습의 실익이 크지 않다고 판단한 것입니다."""


def external_prompt(facts, knobs, switches):
    """Self-contained analysis prompt + training record JSON for pasting into an external LLM or agent."""
    payload = json.dumps(facts, ensure_ascii=False, indent=2)
    return _prompt_context(knobs, switches) + f"""

아래 형식으로 이해하기 쉽게 답변해 주세요:
1. 한 줄 총평과 현재 추세 (개선 중 / 정체 / 기복 심함 / 미완주)
2. 핵심 관찰 및 근거 (구체적 수치 포함 2~4개)
3. 다음 라운드 추천 계획
   - 시작 모델: `best` 또는 `last`
   - 권장 학습 시간: 0.05~24시간
   - 변경할 설정(`--flag`와 목표 값) 및 스위치 켜기/끄기와 각 변경 이유 (변경이 불필요하면 '설정 유지' 명시)
4. 예상 효과 및 현재 방식의 한계 도달 여부

## 훈련 기록 (JSON)
```json
{payload}
```
"""


def _text(value, limit):
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def clean(raw, knobs, switches, current_settings, current_switches):
    """The model's answer, reduced to what the panel may show and dispatch: known settings inside their ranges."""
    if not isinstance(raw, dict):
        raise CoachError("AI 응답이 약속된 형식이 아닙니다. 다시 시도해 주세요.")
    kinds = {flag: (label, kind, low, high) for flag, label, kind, _, low, high, _ in knobs}
    defaults = {flag: default for flag, _, _, default, *_ in knobs}
    switch_names = {flag: label for flag, label, _ in switches}
    settings, seen = [], set()
    for entry in raw.get("settings") if isinstance(raw.get("settings"), list) else []:
        if not isinstance(entry, dict) or entry.get("flag") not in kinds or entry["flag"] in seen:
            continue
        flag, value = entry["flag"], entry.get("value")
        label, kind, low, high = kinds[flag]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        value = min(max(value, low), high)
        value = int(round(value)) if kind is int else float(f"{value:.6g}")
        before = current_settings.get(flag, defaults[flag])
        if math.isclose(value, before, rel_tol=1e-9, abs_tol=1e-12):
            continue  # "change" to the value it already has
        seen.add(flag)
        settings.append({"flag": flag, "label": label, "value": value, "before": before,
                         "reason": _text(entry.get("reason"), 300)})
    # Ensure HL-Gauss support bounds remain valid (vmin < vmax) after merging coach suggestions.
    if "--critic-vmin" in kinds and "--critic-vmax" in kinds:
        proposed = {item["flag"]: item["value"] for item in settings}
        eff_vmin = proposed.get("--critic-vmin", current_settings.get("--critic-vmin", defaults["--critic-vmin"]))
        eff_vmax = proposed.get("--critic-vmax", current_settings.get("--critic-vmax", defaults["--critic-vmax"]))
        if eff_vmin >= eff_vmax:
            settings = [item for item in settings if item["flag"] not in ("--critic-vmin", "--critic-vmax")]
    toggles, seen = [], set()
    for entry in raw.get("switches") if isinstance(raw.get("switches"), list) else []:
        if not isinstance(entry, dict) or entry.get("flag") not in switch_names or entry["flag"] in seen:
            continue
        on = entry.get("on")
        if not isinstance(on, bool) or on == (entry["flag"] in current_switches):
            continue
        seen.add(entry["flag"])
        toggles.append({"flag": entry["flag"], "label": switch_names[entry["flag"]], "on": on,
                        "reason": _text(entry.get("reason"), 300)})
    hours = raw.get("hours")
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not math.isfinite(hours):
        hours = 1.0
    hours = min(max(round(hours * 20) / 20, 0.05), 24.0)
    findings = [_text(item, 300) for item in raw.get("findings") if isinstance(item, str)][:6] \
        if isinstance(raw.get("findings"), list) else []
    headline = _text(raw.get("headline"), 120)
    if not headline:
        raise CoachError("AI 응답에 내용이 비어 있습니다. 다시 시도해 주세요.")
    return {"headline": headline, "trend": raw.get("trend") if raw.get("trend") in TRENDS else "",
            "findings": [item for item in findings if item], "start": "last" if raw.get("start") == "last" else "best",
            "hours": hours, "settings": settings[:6], "switches": toggles[:4],
            "expect": _text(raw.get("expect"), 300), "stop": raw.get("stop") is True}


def apply(advice, settings, switches):
    """(settings, switches) of the next training: the old training's own, with the advice on top."""
    settings = {**settings, **{entry["flag"]: entry["value"] for entry in advice.get("settings", [])}}
    switches = set(switches)
    for entry in advice.get("switches", []):
        (switches.add if entry["on"] else switches.discard)(entry["flag"])
    return settings, sorted(switches)


def _strip_think(text):
    """Remove <think>...</think> blocks (and any unclosed trailing <think>) from reasoning-model output."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    idx = cleaned.lower().find("<think>")
    if idx >= 0:
        cleaned = cleaned[:idx]
    return cleaned.strip()


def _extract_content(message):
    """Return (content_text, reasoning_text) from an OpenAI-compatible chat message dict."""
    if not isinstance(message, dict):
        return "", ""
    raw_content = message.get("content")
    if isinstance(raw_content, str):
        content = raw_content
    elif isinstance(raw_content, list):
        parts = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif (isinstance(item, dict)
                  and item.get("type") in (None, "text", "output_text")
                  and isinstance(item.get("text"), str)):
                parts.append(item["text"])
        content = "\n".join(parts)
    else:
        content = ""
    raw_reasoning = message.get("reasoning_content")
    if not raw_reasoning:
        raw_reasoning = message.get("reasoning")
    reasoning = raw_reasoning if isinstance(raw_reasoning, str) else ""
    if "<think>" in content.lower():
        if not reasoning:
            match = re.search(r"<think>(.*?)(?:</think>|$)", content, flags=re.DOTALL | re.IGNORECASE)
            if match:
                reasoning = match.group(1)
        content = _strip_think(content)
    return content, reasoning.strip()


def _is_empty_json_object(text):
    """True when text is blank or parses to an empty JSON object (`{}` / `{ }`)."""
    stripped = _strip_think(text)
    if not stripped:
        return True
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else stripped
    try:
        parsed = json.loads(candidate)
    except ValueError:
        return False
    return isinstance(parsed, dict) and not parsed


def parse_json(text):
    """The JSON object in a model's reply, with or without a code fence or a sentence around it."""
    text = _strip_think(text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise CoachError("AI가 약속된 형식으로 응답하지 않았습니다. 다시 시도해 보시고 계속 반복되면 다른 모델로 변경해 주세요.")
    try:
        return json.loads(text[start:end + 1])
    except ValueError:
        raise CoachError("AI가 약속된 형식으로 응답하지 않았습니다. 다시 시도해 보시고 계속 반복되면 다른 모델로 변경해 주세요.") from None


class Coach:
    def __init__(self, folder, knobs, switches, *, transport=http, environ=os.environ, now=time.time):
        """
        folder: webclone/local. knobs: newmap.KNOBS rows the coach may set. switches: (flag, label, help) it may flip.
        transport: `http`, replaced in tests.
        """
        self.path = Path(folder) / "coach.json"
        self.cache = Path(folder) / "coach"
        self.knobs, self.switches = list(knobs), list(switches)
        self._transport, self._environ, self._now = transport, environ, now
        self._lock = threading.RLock()
        self._running, self._failed = {}, {}

    # ---- settings ----
    def _stored(self):
        try:
            data = json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def settings(self):
        """The settings a request runs with, key included. Never sent to the page."""
        stored = self._stored()
        row = provider_of(stored.get("provider")) or provider_of(DEFAULT_PROVIDER)
        keys = stored.get("keys") if isinstance(stored.get("keys"), dict) else {}
        key = str(keys.get(row["id"]) or "")
        from_env = False
        if not key and row["env"] and self._environ.get(row["env"]):
            key, from_env = self._environ[row["env"]].strip(), True
        own = stored.get("providers", {}).get(row["id"], {}) if isinstance(stored.get("providers"), dict) else {}
        return {"provider": row["id"], "label": row["label"], "apiKey": key, "fromEnv": from_env,
                "model": str(own.get("model") or row["model"]),
                "baseUrl": str(own.get("baseUrl") or row["baseUrl"]).rstrip("/"),
                "proxy": str(stored.get("proxy") or "")}

    def configured(self):
        settings = self.settings()
        return bool(settings["apiKey"] and settings["model"] and settings["baseUrl"])

    def public(self):
        """What the page may know: everything but the key, of which it gets the last four characters."""
        settings = self.settings()
        key = settings.pop("apiKey")
        stored = self._stored()
        own = stored.get("providers") if isinstance(stored.get("providers"), dict) else {}
        keys = stored.get("keys") if isinstance(stored.get("keys"), dict) else {}
        providers = []
        for row in PROVIDERS:
            saved = own.get(row["id"], {}) if isinstance(own.get(row["id"]), dict) else {}
            has = bool(keys.get(row["id"])) or bool(row["env"] and self._environ.get(row["env"]))
            providers.append({**{name: row[name] for name in ("id", "label", "models", "keyUrl", "note")},
                              "model": str(saved.get("model") or row["model"]),
                              "baseUrl": str(saved.get("baseUrl") or row["baseUrl"]),
                              "defaultBaseUrl": row["baseUrl"], "hasKey": has})
        return {**settings, "hasKey": bool(key), "keyTail": key[-4:] if len(key) >= 12 else "",
                "configured": self.configured(), "providers": providers}

    def save(self, body):
        """Store what the settings dialog sent; an empty key keeps the one already saved for that service."""
        if not isinstance(body, dict):
            raise ValueError("설정 내용이 올바르지 않습니다.")
        row = provider_of(body.get("provider"))
        if not row:
            raise ValueError("알 수 없는 AI 서비스입니다. 페이지를 새로고침한 뒤 다시 선택해 주세요.")
        stored = self._stored()
        own = stored.get("providers", {}).get(row["id"], {}) if isinstance(stored.get("providers"), dict) else {}
        # A field the request leaves out keeps what was saved; one sent empty goes back to the service's default.
        model = str((body["model"] if "model" in body else own.get("model")) or row["model"]).strip()
        if not MODEL_NAME.fullmatch(model):
            raise ValueError("모델명은 제공사 문서의 영문 이름을 입력해야 합니다. 예: " + (row["model"] or "deepseek-v4-pro"))
        base = str((body["baseUrl"] if "baseUrl" in body else own.get("baseUrl")) or row["baseUrl"]).strip().rstrip("/")
        if base.endswith("/chat/completions"):
            base = base[:-len("/chat/completions")]
        address = urlparse(base)
        if address.scheme not in ("http", "https") or not address.hostname or len(base) > 300:
            raise ValueError("API 주소는 https://로 시작해야 합니다. 예: https://api.deepseek.com")
        if address.username or address.password:
            raise ValueError("API 주소에 계정 정보나 비밀번호를 포함하지 마세요.")
        proxy = str((body["proxy"] if "proxy" in body else stored.get("proxy")) or "").strip()
        if proxy:
            address = urlparse(proxy)
            if address.scheme not in ("http", "https") or not address.hostname or len(proxy) > 200:
                raise ValueError("프록시 주소는 http://127.0.0.1:7890 형식으로 입력해 주세요(HTTP 프록시만 지원).")
        key = str(body.get("apiKey") or "").strip()
        if key and (len(key) < 8 or len(key) > 400 or re.search(r"\s|[^\x21-\x7e]", key)):
            raise ValueError("API 키 형식이 올바르지 않습니다. 공백 없는 영문·숫자 문자열을 제공사 웹사이트에서 그대로 복사해 입력해 주세요.")
        with self._lock:
            stored = self._stored()
            keys = stored.get("keys") if isinstance(stored.get("keys"), dict) else {}
            providers = stored.get("providers") if isinstance(stored.get("providers"), dict) else {}
            if body.get("clearKey"):
                keys.pop(row["id"], None)
            elif key:
                keys[row["id"]] = key
            providers[row["id"]] = {"model": model, "baseUrl": base}
            self._write({"version": 1, "provider": row["id"], "keys": keys, "providers": providers, "proxy": proxy})
        return self.public()

    def _write(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        # The key is a password: only this user may read the file.
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=1)
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        temporary.replace(self.path)

    # ---- talking to the service ----
    def _call(self, path, payload=None, timeout=300):
        settings = self.settings()
        if not settings["apiKey"]:
            raise CoachError("API 키가 아직 입력되지 않았습니다. 먼저 'AI 코치 설정'에서 입력해 주세요.")
        host = urlparse(settings["baseUrl"]).hostname or settings["baseUrl"]
        headers = {"Authorization": f"Bearer {settings['apiKey']}", "Accept": "application/json",
                   "User-Agent": "kart-train-panel"}
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            status, text = self._transport(settings["baseUrl"] + path, method="POST" if payload is not None else "GET",
                                           headers=headers, body=body, proxy=settings["proxy"], timeout=timeout)
        except (OSError, ValueError) as error:  # URLError, timeouts and refused connections are all OSError
            reason = getattr(error, "reason", None) or error
            raise CoachError(f"{host}에 연결할 수 없습니다({type(reason).__name__}: {reason}). 네트워크를 확인하세요"
                             + ("(OpenAI 연결이 제한된 환경에서는 설정에 프록시 주소를 입력해야 합니다)." if "openai" in host else " 또는 설정에 프록시 주소를 입력해 주세요.")
                             ) from None
        if status >= 400:
            raise CoachError(self._problem(status, text, settings, host), status)
        try:
            return json.loads(text)
        except ValueError:
            raise CoachError(f"{host}에서 예상한 형식의 응답이 오지 않았습니다. API 주소가 잘못되었을 수 있습니다(OpenAI 호환 API 주소여야 합니다).", 404) from None

    @staticmethod
    def _problem(status, text, settings, host):
        try:
            detail = json.loads(text).get("error")
            detail = detail.get("message") if isinstance(detail, dict) else detail
        except (ValueError, AttributeError):
            detail = ""
        detail = _text(detail, 200).replace(settings["apiKey"], "…")
        said = f" 제공사 메시지: {detail}" if detail else ""
        if status in (401, 403):
            return f"API 키가 잘못되었거나 만료되었습니다({host} 응답 {status}). 'AI 코치 설정'에서 다시 입력해 주세요." + said
        if status == 402:
            return f"{settings['label']} 계정 잔액이 부족합니다(402). 충전 후 다시 시도해 주세요." + said
        if status == 404:
            return f"모델명 '{settings['model']}' 또는 API 주소가 올바르지 않습니다(404). 설정에서 '연결 테스트'를 눌러 목록에서 모델을 다시 선택해 주세요." + said
        if status == 429:
            return "요청이 너무 많거나 사용량 한도를 초과했습니다(429). 잠시 후 다시 시도하거나 제공사 웹사이트에서 잔액을 확인해 주세요." + said
        if status >= 500:
            return f"{settings['label']} 서버에 일시적인 오류가 발생했습니다({status}). 몇 분 뒤 다시 시도해 주세요." + said
        return f"{settings['label']}에서 요청을 수락하지 않았습니다({status})." + said

    def models(self):
        """Model names the key may use, as the service lists them."""
        data = self._call("/models", timeout=30)
        rows = data.get("data") if isinstance(data, dict) else None
        names = sorted({str(row.get("id")) for row in rows or [] if isinstance(row, dict) and row.get("id")})
        return [name for name in names if MODEL_NAME.fullmatch(name)][:300]

    def chat(self, system, user, timeout=300, *, json_mode=True):
        """The model's reply to one question, asked for as a JSON object."""
        settings = self.settings()
        payload = {"model": settings["model"],
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        used_json_mode = json_mode
        try:
            data = self._call("/chat/completions", payload, timeout)
        except CoachError as error:
            # Some models and relays know no JSON mode; the prompt alone asks for JSON too.
            if not used_json_mode or error.status != 400:
                raise
            payload.pop("response_format", None)
            used_json_mode = False
            data = self._call("/chat/completions", payload, timeout)

        def _parse_choice(resp_data):
            try:
                choice = resp_data["choices"][0]
                message = choice["message"]
            except (KeyError, IndexError, TypeError, AttributeError):
                raise CoachError("AI 서비스의 응답을 해석할 수 없습니다. API 주소가 OpenAI 호환 인터페이스가 아닐 수 있습니다.") from None
            content, reasoning = _extract_content(message)
            return choice, content, reasoning

        choice, content, reasoning = _parse_choice(data)
        # Reasoning/thinking local servers (e.g. basalt) can emit `{ }` with 0 thinking tokens when
        # response_format=json_object constrains token 0; retry once without response_format.
        if used_json_mode and _is_empty_json_object(content):
            payload.pop("response_format", None)
            data = self._call("/chat/completions", payload, timeout)
            choice, content, reasoning = _parse_choice(data)

        if not content.strip():
            if choice.get("finish_reason") == "length":
                if reasoning:
                    raise CoachError("AI가 사고 과정(reasoning)으로 응답 길이 한도를 모두 사용해 최종 답변을 출력하지 못했습니다. 다시 시도해 보시고 계속 반복되면 다른 모델로 변경해 주세요.")
                raise CoachError("AI 응답이 너무 길어 중간에 잘렸습니다. 다시 시도해 보시고 계속 반복되면 다른 모델로 변경해 주세요.")
            if reasoning:
                raise CoachError("AI가 사고 과정(reasoning)만 반환하고 최종 답변을 비워 두었습니다. 다시 시도해 보시고 계속 반복되면 다른 모델로 변경해 주세요.")
            raise CoachError("이번에 AI가 내용을 반환하지 않았습니다. 다시 시도해 주세요.")
        return content

    def test(self):
        """Check the key and the model without spending more than a few tokens."""
        settings = self.settings()
        try:
            names = self.models()
        except CoachError as error:
            # A wrong key or no network is the answer; a relay without a model list is asked a real question instead.
            if error.status != 404:
                raise
            names = []
        if names and settings["model"] in names:
            return {"ok": True, "models": names, "text": f"연결 정상 — {settings['label']}의 모델 {settings['model']}을(를) 사용할 수 있습니다."}
        if names:
            return {"ok": False, "models": names,
                    "text": f"API 키는 정상이나 계정에 '{settings['model']}' 모델이 없습니다. 목록에서 모델을 선택한 뒤 저장해 주세요."}
        self.chat("JSON으로만 응답하세요.", '{"ok": true} JSON으로 응답하세요.', timeout=60)
        return {"ok": True, "models": [], "text": f"연결 정상 — 모델 {settings['model']}에서 응답을 확인했습니다."}

    def export_prompt(self, facts):
        """Build a ready-to-paste external LLM prompt with the sanitized training record (no API key required)."""
        return external_prompt(facts, self.knobs, self.switches)

    def advise(self, facts, current_settings, current_switches):
        """Ask the model about one training: `facts` is digest()'s result."""
        if not self.configured():
            raise CoachError("AI 코치가 아직 설정되지 않았습니다. 먼저 API 키를 입력해 주세요.")
        reply = self.chat(system_prompt(self.knobs, self.switches), json.dumps(facts, ensure_ascii=False))
        return clean(parse_json(reply), self.knobs, self.switches, current_settings, current_switches)

    # ---- one advice per training, kept on disk ----
    def _file(self, job):
        if not re.fullmatch(r"[\w.-]{1,120}", job or ""):
            raise CoachError("작업 이름이 올바르지 않습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요.")
        return self.cache / f"{job}.json"

    def record(self, job):
        try:
            data = json.loads(self._file(job).read_text("utf-8"))
        except (OSError, ValueError, CoachError):
            return None
        return data if isinstance(data, dict) and isinstance(data.get("advice"), dict) else None

    def _store(self, job, record):
        path = self._file(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=1), "utf-8")
        temporary.replace(path)

    def request(self, job, gather, force=False):
        """Start an analysis in the background unless a current one exists. `gather()` -> (facts, basis, settings, switches)."""
        self._file(job)
        with self._lock:
            if job in self._running:
                return {"ok": True, "state": "running", "text": "AI 코치가 이번 학습을 분석하고 있습니다. 잠시만 기다려 주세요."}
            self._failed.pop(job, None)
            self._running[job] = self._now()
        threading.Thread(target=self._work, args=(job, gather, force), daemon=True).start()
        return {"ok": True, "state": "running", "text": "이번 학습을 AI 코치에게 전달했습니다. 보통 1분 이내에 결과가 도착합니다."}

    def _work(self, job, gather, force):
        try:
            self.analyse(job, gather, force)
        except CoachError as error:
            with self._lock:
                self._failed[job] = {"text": str(error), "at": self._now()}
        except Exception as error:  # a broken log or an unexpected reply must not kill the thread silently
            with self._lock:
                self._failed[job] = {"text": f"분석 중 오류가 발생했습니다: {type(error).__name__}: {error}", "at": self._now()}
        finally:
            with self._lock:
                self._running.pop(job, None)

    def analyse(self, job, gather, force=False):
        """The advice for a training, from disk when nothing changed since it was given."""
        facts, based_on, settings, switches = gather()
        saved = self.record(job)
        if saved and not force and saved.get("basis") == based_on:
            return saved
        if not based_on["races"]:
            raise CoachError("이번 학습에서는 아직 타임어택 기록이 없어 코치가 분석할 수 없습니다. 조금 더 학습한 뒤 다시 요청해 주세요.")
        advice = self.advise(facts, settings, switches)
        used = self.settings()
        record = {"job": job, "at": self._now(), "provider": used["label"], "model": used["model"],
                  "basis": based_on, "advice": advice, "applied": (saved or {}).get("applied", []) if not force else []}
        self._store(job, record)
        return record

    def state(self, job, based_on=None):
        """What the page shows for a training: running, failed, or the saved advice (stale when races were added)."""
        with self._lock:
            running, failed = job in self._running, self._failed.get(job)
        saved = self.record(job)
        result = {"state": "running" if running else "failed" if failed else "done" if saved else "none",
                  "error": failed["text"] if failed and not running else "", "record": saved}
        if saved and based_on is not None:
            result["stale"] = saved.get("basis") != based_on
        return result

    def mark_applied(self, job, new_job):
        """Remember which training followed an advice, so the next advice can be told how it turned out."""
        with self._lock:
            saved = self.record(job)
            if not saved:
                return
            saved.setdefault("applied", []).append({"job": new_job, "at": self._now()})
            self._store(job, saved)

    def applied_to(self, new_job):
        """The advice a training was started from: (the analysed job, its record), or None."""
        try:
            files = sorted(self.cache.glob("*.json"))
        except OSError:
            return None
        for path in files:
            saved = self.record(path.stem)
            if saved and any(entry.get("job") == new_job for entry in saved.get("applied", [])):
                return path.stem, saved
        return None
