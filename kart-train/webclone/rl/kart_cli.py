#!/usr/bin/env python3
"""CLI-friendly backend training, inspection, LoRA merging, and evaluation interface for KartSim.

Designed for both interactive terminal usage and automated scripts/CI/headless servers
without requiring `panel.py` or `farm.py` to be running (with optional `--dispatch` to
submit jobs to a running local `farm.py` hub).

Examples:
  python kart_train.py catalog pets --search 드래곤
  python kart_train.py single --track village_R01 --kart 0 --pet 1 --arch mlp_82 --hours 1
  python kart_train.py base --name pro_v1 --arch pro_137 --tracks village_R01,forest_I02 --karts 0 --build-presets stock,full_max --pets 0,1 --hours 4
  python kart_train.py lora --base pro_v1 --name r01_pet1 --track village_R01 --kart 0 --pet 1 --rank 16 --hours 1.5
  python kart_train.py merge-lora --base pro_v1 --lora r01_pet1 --out merged.pt
  python kart_train.py eval --model pro_v1/loras/r01_pet1 --ksv run.ksv --fingering run_keys.json
  python kart_train.py models list
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WEBCLONE = HERE.parent
ROOT = WEBCLONE.parent
for _p in (HERE, WEBCLONE, WEBCLONE / "farm"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cohort_builder
import config
import fingering
import flying_pet
import frequency
import kart_build
import lora as lora_mod
import model_registry
import model_store
import newmap
import race_options
import train_unified

POPULAR_SPEED_TRACKS = (
    "village_R01",
    "village_R02",
    "forest_R01",
    "forest_I02",
    "desert_R01",
    "ice_R01",
    "mine_R01",
    "northeu_R01",
)

LORA_SCOPE_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "foundation_track",
        "compatibleWith": ["foundation_base", "foundation_xl"],
        "label": "Foundation 트랙 타임어택 프리셋",
        "whenToUse": "대상 카트/플라잉 펫이 베이스 모델이 학습한 분포와 유사하고 단일 또는 소수 트랙 기록 단축에 집중할 때 기본 추천(초기 2라운드 Critic PopArt 단독 워밍업 포함).",
        "modules": "전체 레이어 attn.{q,k,v,out}_proj (r=16) + 후반 레이어 SwiGLU FFN (r=16) + actor.action_head (r_eff=13)",
    },
    {
        "id": "foundation_full_adapt",
        "compatibleWith": ["foundation_base", "foundation_xl"],
        "label": "Foundation 신규 세대 카트/신규 튜닝/신규 플라잉 펫 전체 적응 프리셋",
        "whenToUse": "베이스 모델이 보지 못한 신규 세대 카트, 특수 큐브 풀튜닝 또는 신규 고성능 플라잉 펫으로 교체하여 슬립률/부스터 지속 시간/가속 반응을 보정할 때 사용합니다.",
        "modules": "foundation_track 전체 레이어 + 전체 레이어 물리 조건 FiLM (r=8) + actor.physics_encoder.last (r=8)",
    },
    {
        "id": "actor_only",
        "compatibleWith": ["pro_137", "pro_137_xl", "pro_137_gru_lite", "resmlp_82_twin", "resmlp_82_silu", "mlp_82_wide", "mlp_82", "foundation_base", "foundation_xl"],
        "label": "범용 정책 백본 전용 적응",
        "whenToUse": "Pro / 와이드 MLP 베이스 모델 파인튜닝 기본 추천. 베이스 모델의 가치 구조를 유지해 망각 및 과적합 방지에 가장 안정적입니다.",
        "modules": "정책 특징 및 백본 Linear/Conv1d 레이어(최종 액션 출력 헤드 및 가치 분기 제외)",
    },
    {
        "id": "actor_and_heads",
        "compatibleWith": ["pro_137", "pro_137_xl", "pro_137_gru_lite", "resmlp_82_twin", "resmlp_82_silu", "mlp_82_wide", "mlp_82", "foundation_base", "foundation_xl"],
        "label": "범용 정책 + 액션 출력 헤드 적응",
        "whenToUse": "Pro / MLP 베이스 모델을 조작 리듬 차이가 큰 트랙이나 카트로 전이할 때 사용합니다.",
        "modules": "전체 정책 분기 및 최종 액션 출력 헤드",
    },
    {
        "id": "all",
        "compatibleWith": ["pro_137", "pro_137_xl", "pro_137_gru_lite", "resmlp_82_twin", "resmlp_82_silu", "mlp_82_wide", "mlp_82", "foundation_base", "foundation_xl"],
        "label": "전체 네트워크 주입 적응",
        "whenToUse": "Pro / MLP 베이스 모델에서 도메인 차이가 매우 클 때(예: 개인전 베이스 모델을 팀전이나 새 규칙으로 전이) 사용하며 표현력이 가장 높습니다.",
        "modules": "Actor + Critic 전체 Linear/Conv1d 레이어",
    },
)

BACKBONE_ADVICE: dict[str, str] = {
    "foundation_base": "주력 베이스 모델 추천(8GB VRAM 적합): 9464차원 네이티브 듀얼 레이어 BEV + 84차원 카트/플라잉 펫 물리 조건 + 32프레임 히스토리 + PopArt 듀얼 헤드 가치",
    "foundation_xl": "플래그십 대규모 베이스 모델(≥16GB VRAM 권장): 56.6M 파라미터, 20개 이상 트랙 × 다세대 카트 × 다수 플라잉 펫 장기 사전학습에 적합",
    "pro_137": "고처리량 순수 스피드 베이스 모델: BEV 레이캐스트 오버헤드 없이 샘플링이 매우 빠르며 일반 평면 스피드 트랙의 빠른 사전학습에 적합",
    "pro_137_xl": "대용량 137차원 베이스 모델: 768/1024 와이드 잔차 백본, 입체 교차로/단절 구간이 없는 대량 스피드 사전학습에 적합",
    "mlp_82_wide": "웹 오프라인 AI 드라이버 호환 베이스 모델: 512×3 Tanh, 다중 트랙 사전학습을 지원하면서 live-policy 실시간 제어로 바로 내보낼 수 있는 유일한 모델",
    "mlp_82": "클래식 단일 트랙 경량 네트워크: 추론이 매우 빠르며 베이스 모델 없이 단일 트랙을 빠르게 학습해 웹 오프라인 AI 드라이버로 내보내기에 적합",
}

STRATEGY_GUIDE_DATA: dict[str, Any] = {
    "modes": {
        "title": "1. 세 가지 학습 모드 선택 기준 (Single vs Base vs LoRA)",
        "items": [
            "1. [LoRA 파인튜닝 · 일상 타임어택 기본 추천] 동일 규칙(个人/组队, 동일 속도 등급)의 베이스 모델이 있다면 `lora`를 우선 실행하세요. 베이스 모델의 주행 라인 예측, 드리프트 탈출, 듀얼 레이어 BEV 장애물 회피 사전 지식을 이어받아 0.5~2시간 만에 수렴하며 경량 *_lora.pt와 병합된 전체 best.pt를 함께 내보냅니다.",
            "2. [베이스 모델 학습 · 한 번 구축해 장기 재사용] 여러 트랙, 다세대 카트, 다양한 튜닝 및 126종 플라잉 펫에 대응하는 범용 주행 기반을 구축할 때 `base`를 실행하세요(4~24시간 소요, `--resume auto`로 언제든 이어서 학습 가능).",
            "3. [단일 트랙 전용 학습 · 베이스 없음 또는 웹 실시간 AI 드라이버] 사용할 베이스 모델 없이 트랙 1개만 빠르게 학습하거나, 웹 버전 \"게임 본체 / AI 드라이버\"에서 실시간 주행할 `mlp_82` / `mlp_82_wide`를 내보내야 할 때 `single`을 실행하세요.",
        ],
    },
    "base": {
        "title": "2. 베이스 모델(Base Model) 아키텍처 및 학습 매트릭스 구성 전략",
        "items": [
            "1. [백본 아키텍처] 8GB VRAM 환경에서는 `--arch foundation_base`(18.1M, 9464차원 네이티브 듀얼 레이어 BEV + 84차원 카트/펫 물리 조건)를 주력으로 추천합니다. ≥16GB VRAM에 조합 수가 50개 이상이면 `--arch foundation_xl`(56.6M), 다층 입체 인지 없이 최고 샘플링 속도가 필요하면 `pro_137`, 웹 실시간 AI 드라이버 내보내기가 필요하면 `mlp_82_wide`를 선택하세요.",
            "2. [트랙 선택: 개수보다 기믹 다양성] 네 가지 기믹을 포괄하는 대표 트랙 6~16개를 권장합니다: 일반 고속 코너(village_R01/R02) + 분기 지름길(forest_I02) + 다층 입체/레일/노면 명령(mine_R01) + 동적 기믹(factory_I07).",
            "3. [카트 및 튜닝: 양 끝단 앵커링] 카트는 `--karts-preset generations`(연습 카트와 세대별 물리 범위 포함), 튜닝은 `--build-presets stock,full_max` 양 끝단 앵커만 지정해도 84차원 물리 인코더가 부드럽게 보간하도록 학습합니다(주의: Foundation 베이스 모델은 학습 시작 시 VehPhysNormalizer를 자동 피팅하려면 서로 다른 카트/튜닝/펫 물리 조합이 최소 2개 이상 필요합니다).",
            "4. [플라잉 펫 및 슬롯 순환] 플라잉 펫은 `0`(없음) + 대표 보너스 펫 3~5종이면 충분하며 126종 전체 선택으로 인한 조합 폭발을 피하세요. 8GB VRAM은 `--max-active-slots 4 --rotate-every 5`, ≥16GB VRAM은 6~8 슬롯을 권장합니다.",
        ],
    },
    "lora": {
        "title": "3. LoRA 파인튜닝 프리셋(Scope) 및 하이퍼파라미터 선택 전략",
        "items": [
            "1. [Foundation 베이스 모델: 단일 트랙 타임어택] 대상 카트/펫이 베이스 모델과 유사하면 `--scope foundation_track`(기본값)을 선택하세요. 전체 레이어 QKVO + 후반 레이어 SwiGLU + 액션 헤드만 학습하며(r=16, α=32, ~1MB FP16), 초기 2라운드 동안 Actor를 자동 동결하고 Critic PopArt 가치 스케일만 워밍업해 새 트랙 보상으로 정책이 붕괴되는 것을 방지합니다.",
            "2. [Foundation 베이스 모델: 신규 카트/튜닝/플라잉 펫 전이] 베이스 모델이 학습하지 못한 신규 세대 카트, 특수 큐브 튜닝 또는 고성능 신규 플라잉 펫을 사용할 때는 `--scope foundation_full_adapt`를 선택하세요. 전체 레이어 물리 조건 FiLM과 차량 파라미터 인코더 마지막 레이어(r=8, α=16)를 추가로 열어 드리프트 슬립률과 가속 곡선을 정밀 보정합니다.",
            "3. [Pro / 와이드 MLP 베이스 모델] 기본 추천은 `--scope actor_only`(망각 방지에 가장 안정적)이며, 조작 리듬 변화가 크면 `actor_and_heads`, 규칙 차이가 매우 크면 `all`을 선택하세요.",
            "4. [Rank / 학습률 / 규칙 일치] 단일 대상 타임어택은 기본값 `--rank 16 --alpha 32 --lr 5e-4`(0.5~2시간), 근접 도메인 정밀 미세 조정은 `--rank 8 --lr 3e-4`, 소규모 다중 대상 파인튜닝(3~5트랙)은 `--rank 32 --alpha 64 --lr 3e-4`를 권장합니다. 파인튜닝 시 경기 모드(个人/组队)와 속도 등급은 베이스 모델과 일치시켜 주세요.",
        ],
    },
}

CLI_TOP_EPILOG = """선택 요약(상세 가이드는 `python kart_train.py guide` 실행):
  • 일상 단일 트랙 타임어택 / 신규 카트·펫 적응 ──> 동일 규칙 베이스 모델이 있으면 `lora` 우선 추천(0.5~2시간, *_lora.pt + 병합 best.pt 동시 출력)
  • 다중 트랙·카트·펫 범용 베이스 사전학습 ──> `base --arch foundation_base`(8GB VRAM) 또는 `foundation_xl`(≥16GB VRAM) 추천
  • 베이스 모델 없는 단일 트랙 학습 / 웹 AI 드라이버 ─> `single --arch mlp_82`(웹 실시간 제어 호환) 또는 `pro_137`
"""

CLI_BASE_EPILOG = """베이스 모델 선택 및 구성 권장:
  • 백본 아키텍처: 주력 추천 `--arch foundation_base`(18.1M, 9464차원 듀얼 레이어 BEV + 84차원 카트/펫 물리 조건, 8GB VRAM 적합),
              ≥16GB VRAM 대규모 매트릭스는 `foundation_xl`(56.6M), 순수 평면 고처리량은 `pro_137`, 웹 AI 드라이버 내보내기는 `mlp_82_wide`.
  • 트랙 구성: 기믹이 상호 보완되는 6~16개 트랙 선택(일반 코너 village_R01 + 분기 지름길 forest_I02 + 입체/레일 mine_R01 + 동적 기믹 factory_I07).
  • 카트/튜닝/펫: `--karts-preset generations --build-presets stock,full_max --pets 0,1,12`(순정+풀튜닝 양 끝단으로 물리 공간 앵커링;
              Foundation 베이스 모델은 학습 시작 시 84차원 차량 파라미터 정규화기 자동 피팅을 위해 서로 다른 조합을 최소 2개 이상 포함하세요).
  • VRAM 순환: 8GB VRAM은 `--max-active-slots 4 --rotate-every 5`, ≥16GB VRAM은 `--max-active-slots 8` 권장.
"""

CLI_LORA_EPILOG = """LoRA 파인튜닝 선택 권장:
  • Foundation 베이스 모델 (`foundation_base` / `foundation_xl`):
      - `--scope foundation_track`(기본값, 단일 트랙 타임어택 우선): 카트/펫이 베이스 모델과 유사할 때 사용, 붕괴 방지를 위한 Critic PopArt 2라운드 워밍업 포함.
      - `--scope foundation_full_adapt`(신규 세대 카트/튜닝/펫 우선): 전체 레이어 물리 FiLM + 차량 파라미터 인코더 말단(r=8) 추가 파인튜닝.
  • Pro / 와이드 MLP 베이스 모델 (`pro_137` / `mlp_82_wide`):
      - 기본 `--scope actor_only`가 과적합 방지에 가장 안정적이며, 도메인 차이가 크면 `actor_and_heads` 또는 `all` 선택.
  • Rank 및 학습률: 단일 대상 타임어택 `--rank 16 --alpha 32 --lr 5e-4`(0.5~2시간), 근접 도메인 미세 조정 `--rank 8 --lr 3e-4`, 다중 대상 `--rank 32 --lr 3e-4`.
  • 규칙 일치: `--mode`(个人/组队)와 `--speed-version/--speed-tier`를 베이스 모델 학습 시와 동일하게 유지하세요.
"""

CLI_SINGLE_EPILOG = """단일 트랙 전용 학습 선택 권장:
  • 동일 규칙의 베이스 모델이 있다면 `python kart_train.py lora --base <베이스 모델명> ...`을 사용하는 편이 보통 3~5배 빠르게 더 좋은 기록에 도달합니다.
  • 웹 버전 "게임 본체 / AI 드라이버"로 가져와 실시간 주행하려면 `--arch mlp_82` 또는 `--arch mlp_82_wide`를 유지하세요.
  • 오프라인 최고 기록 공식 `.ksv` 리플레이 및 표준 키입력 `.json` 추출만 필요하다면 `--arch pro_137` 또는 `--arch foundation_base`를 선택할 수 있습니다.
"""


def _base_strategy_tips(arch: str, cohort: dict[str, Any]) -> list[str]:
    tips: list[str] = []
    distinct_veh = len({(e["kart"], e.get("build", ""), e.get("pet", 0)) for e in cohort.get("entries", [])})
    if arch == "mlp_82":
        tips.append("현재 베이스 모델로 경량 mlp_82 (0.18M)가 선택되어 다중 트랙 일반화 용량이 제한적입니다. `--arch foundation_base` 또는 `--arch mlp_82_wide` 사용을 권장합니다.")
    elif arch.startswith("foundation_") and distinct_veh < 2:
        tips.append("현재 Foundation 베이스 모델에 카트/튜닝/펫 물리 조합이 1개뿐입니다. 84차원 차량 파라미터 정규화기 자동 피팅을 활성화하려면 `--build-presets stock,full_max` 또는 2종 이상의 카트(물리 설정 ≥2개)를 지정해 주세요.")
    elif arch.startswith("foundation_"):
        tips.append(f"{arch} 네이티브 9464차원 듀얼 레이어 BEV + {distinct_veh}종의 카트/펫 물리 시그니처 자동 정규화가 활성화되었습니다.")
    else:
        tips.append(f"현재 {arch}를 사용 중입니다. 트랙에 다층 입체 교차로/단절 구간이 있거나 신규 세대 카트/플라잉 펫 조건 일반화가 필요하면 `--arch foundation_base`를 권장합니다.")
    return tips


def _lora_strategy_tips(arch: str, scope: str, rank: int, target_count: int) -> list[str]:
    tips: list[str] = []
    if arch.startswith("foundation_"):
        if scope == "foundation_track":
            tips.append("Foundation 트랙 타임어택 프리셋(foundation_track)이 선택되었습니다. 초기 2라운드 동안 Actor를 자동 동결해 PopArt 가치 헤드를 워밍업·보정하며, 베이스 모델이 보지 못한 신규 세대 카트/플라잉 펫을 사용할 경우 `--scope foundation_full_adapt`를 권장합니다.")
        elif scope == "foundation_full_adapt":
            tips.append("Foundation 카트/플라잉 펫 전체 적응 프리셋(foundation_full_adapt)이 선택되었습니다. 전체 레이어 물리 FiLM과 차량 파라미터 인코더 말단(r=8)을 함께 파인튜닝하여 신규 세대 카트/튜닝/플라잉 펫 전이에 적합합니다.")
        else:
            tips.append(f"현재 Foundation 베이스 모델에 범용 scope={scope}가 지정되었습니다. 보통 전용 `--scope foundation_track` 또는 `foundation_full_adapt`를 더 권장합니다.")
    else:
        tips.append(f"현재 {arch} 베이스 모델에 scope={scope}, r={rank}가 적용됩니다. 경기 모드와 속도 등급이 베이스 모델과 일치하는지 확인해 주세요.")
    if target_count > 1 and rank < 16:
        tips.append(f"현재 다중 대상 LoRA({target_count}개 조합) 대비 rank={rank}가 다소 작습니다. `--rank 16` 또는 `--rank 32`로 높이는 것을 권장합니다.")
    return tips


def _split_csv(raw: str | list | tuple | None) -> list[str]:
    return train_unified._split_csv(raw)


def _emit(payload: Any, as_json: bool, lines: list[str] | None = None) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if lines:
        for line in lines:
            print(line)


def _load_json_config(path_str: str) -> dict[str, Any]:
    if not path_str:
        return {}
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {path_str}")
    data = json.loads(p.read_text("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"설정 파일은 JSON 객체여야 합니다: {path_str}")
    return data


def _merge_config(ns: argparse.Namespace, cfg: dict[str, Any], explicit_flags: set[str]) -> argparse.Namespace:
    """Apply JSON config values only for fields not explicitly passed on the command line."""
    for key, val in cfg.items():
        attr = key.replace("-", "_")
        if attr in explicit_flags:
            continue
        if hasattr(ns, attr):
            setattr(ns, attr, val)
    return ns


def _explicit_dests(argv: list[str], parser: argparse.ArgumentParser) -> set[str]:
    dests: set[str] = set()
    option_map: dict[str, str] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            option_map[opt] = action.dest
    for token in argv:
        if not token.startswith("-"):
            continue
        key = token.split("=", 1)[0]
        if key in option_map:
            dests.add(option_map[key])
    return dests


def _tracks_for_preset(preset: str, trainable: dict[str, dict]) -> list[str]:
    by_lower = {k.lower(): k for k in trainable}
    if preset == "popular_speed":
        chosen = [by_lower[t.lower()] for t in POPULAR_SPEED_TRACKS if t.lower() in by_lower]
        if chosen:
            return chosen
        return sorted(trainable.keys())[:8]
    if preset == "all_speed":
        speed = [
            tid for tid, row in sorted(trainable.items())
            if not row.get("virtual")
            and (
                newmap.KINDS.get(row.get("gameType"), row.get("gameType", "")) == "竞速"
                or str(row.get("gameType") or "").lower() in ("speed", "r", "0")
            )
        ]
        return speed or sorted(trainable.keys())
    if preset == "all_trainable":
        return sorted(trainable.keys())
    raise ValueError(f"알 수 없는 트랙 프리셋입니다: {preset}")


def _karts_for_preset(preset: str, valid_karts: dict[int, dict]) -> list[int]:
    if preset == "popular":
        chosen = [0]
        for kid in sorted(valid_karts):
            if kid != 0 and len(chosen) < 6:
                chosen.append(kid)
        return chosen
    if preset == "generations":
        chosen = [0]
        seen_grades: set[Any] = set()
        for kid, row in sorted(valid_karts.items()):
            if kid == 0:
                continue
            g = row.get("grade")
            if g is not None and g not in seen_grades:
                seen_grades.add(g)
                chosen.append(kid)
        return chosen
    raise ValueError(f"알 수 없는 카트 프리셋입니다: {preset}")


def _resolve_model_target(ref: str, which: str = "best", models_dir: str = "") -> tuple[Path, Path, dict]:
    """Resolve a model reference (`<name>`, `<base>/loras/<lora>`, or `.pt` path) -> (ckpt_path, model_dir, manifest)."""
    raw = str(ref or "").strip()
    if not raw:
        raise ValueError("--model로 모델 이름 또는 .pt 경로를 지정해야 합니다.")
    p = Path(raw)
    if p.is_file():
        mdir = p.parent
        return p, mdir, model_store.read_manifest(mdir)

    root = model_store.current_models_root(models_dir or None)
    norm = raw.replace("\\", "/").strip("/")
    mdir: Path | None = None
    if "/loras/" in norm:
        base_part, lora_part = norm.split("/loras/", 1)
        cand = root / model_store.safe_name(base_part) / "loras" / model_store.safe_name(lora_part)
        if cand.is_dir():
            mdir = cand
    if mdir is None:
        mdir = model_store.resolve_model_dir(norm, models_dir=models_dir or None, create=False)
    if not mdir.is_dir():
        raise FileNotFoundError(f"모델 디렉토리를 찾을 수 없습니다: {ref} (검색 루트: {root})")

    filenames = [f"{which}.pt", "best.pt", "last.pt"] if which in ("best", "last") else [f"{which}.pt"]
    for fn in filenames:
        cand = mdir / fn
        if cand.is_file():
            return cand, mdir, model_store.read_manifest(mdir)
    raise FileNotFoundError(f"모델 디렉토리 {mdir}에서 가중치 파일을 찾을 수 없습니다(예상 파일: {filenames[0]}).")


def _scan_all_models(models_dir: str = "", kind_filter: str = "all") -> list[dict[str, Any]]:
    root = model_store.current_models_root(models_dir or None)
    rows: list[dict[str, Any]] = []
    if not root.is_dir():
        return rows
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        summary = model_store._summarize_model_dir(child, models_dir=models_dir or None)
        if summary:
            summary["id"] = summary["name"]
            if kind_filter == "all" or summary["kind"] == kind_filter:
                rows.append(summary)
        loras_dir = child / "loras"
        if loras_dir.is_dir():
            for lchild in sorted(loras_dir.iterdir()):
                if not lchild.is_dir() or lchild.name.startswith("."):
                    continue
                lsum = model_store._summarize_model_dir(lchild, models_dir=models_dir or None)
                if lsum:
                    lsum["kind"] = "lora"
                    lsum["baseModel"] = child.name
                    lsum["id"] = f"{child.name}/loras/{lsum['name']}"
                    if kind_filter == "all" or kind_filter == "lora":
                        rows.append(lsum)
    return sorted(rows, key=lambda r: -(r.get("updatedAt") or 0))


def _dispatch_to_farm(job_name: str, train_args: list[str], tracks: list[str], machine: str = "",
                      extra_pack_files: dict[str, bytes] | None = None) -> dict[str, Any]:
    import farm

    data = farm.ask({"cmd": "status"})
    chosen = machine
    if not chosen:
        for wname, record in (data.get("workers") or {}).items():
            if record.get("approved") and not record.get("retired"):
                chosen = wname
                break
    if not chosen:
        raise RuntimeError("사용 가능한 farm worker를 찾을 수 없습니다. 먼저 farm/worker를 실행하거나 --dispatch 옵션을 빼고 포그라운드에서 직접 실행해 주세요.")
    farm.PACK.mkdir(parents=True, exist_ok=True)
    for rel, raw in (extra_pack_files or {}).items():
        (farm.PACK / rel).write_bytes(raw)
    farm.pack(tracks)
    farm.ask({"cmd": "submit", "worker": chosen, "job": job_name, "args": train_args})
    return {"dispatched": True, "worker": chosen, "job": job_name, "args": train_args}


def _cmd_catalog(args: argparse.Namespace) -> int:
    trainable, valid_karts = train_unified._load_cli_catalogs(newmap.CLIENT)
    kw = (args.search or "").strip().lower()
    limit = int(args.limit or 0)

    if args.what == "tracks":
        rows = [
            {
                "track": tid,
                "name": str(row.get("name") or tid),
                "kind": newmap.KINDS.get(row.get("gameType"), row.get("gameType", "")),
                "laps": int(row.get("laps") or 2),
            }
            for tid, row in sorted(trainable.items())
            if not kw or kw in f"{tid} {row.get('name', '')}".lower()
        ]
        if limit > 0:
            rows = rows[:limit]
        lines = [f"학습 가능한 트랙 ({len(rows)}개):"] + [
            f"  {r['track']:<24} {r['name']:<20} {r['kind']} · {r['laps']}랩" for r in rows
        ]
        _emit({"kind": "tracks", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    if args.what == "karts":
        rows = []
        for kid, row in sorted(valid_karts.items()):
            text = f"{kid} {row.get('name', '')}".lower()
            if kw and kw not in text:
                continue
            able = kart_build.kart_capability(newmap.CLIENT, kid, row.get("grade"), row.get("name", ""))
            rows.append({
                "id": kid,
                "name": row.get("name") or f"카트 {kid}",
                "grade": row.get("grade"),
                "buildable": bool(able),
                "parts": able.get("parts") if able else None,
                "cube": bool(able.get("cube")) if able else False,
            })
        if limit > 0:
            rows = rows[:limit]
        lines = [f"사용 가능한 카트 ({len(rows)}종):"] + [
            f"  #{r['id']:<6} {r['name']:<24} grade={r['grade']} parts={r['parts'] or '-'} cube={'yes' if r['cube'] else 'no'}"
            for r in rows
        ]
        _emit({"kind": "karts", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    if args.what == "pets":
        try:
            flying_pet.ensure_catalog(newmap.CLIENT, config.BENCH)
        except (OSError, RuntimeError):
            pass
        rows = [{"id": 0, "name": "플라잉 펫 없음(기본값)", "summary": "플라잉 펫 미착용, 기본 물리 유지", "stats": {}}]
        rows.extend(flying_pet.entries(newmap.CLIENT))
        if kw:
            rows = [r for r in rows if kw in f"{r['id']} {r['name']} {r.get('summary', '')}".lower()]
        if limit > 0:
            rows = rows[:limit]
        lines = [f"플라잉 펫 목록 ({len(rows)}개, 0=미착용 포함):"] + [
            f"  #{r['id']:<5} {r['name']:<22} {r.get('summary', '')}" for r in rows
        ]
        _emit({"kind": "pets", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    if args.what == "backbones":
        rows = []
        for r in model_registry.list_backbones():
            item = {**r, "selectionAdvice": BACKBONE_ADVICE.get(r["id"], "")}
            if kw and kw not in f"{item['id']} {item['label']} {item['description']} {item['selectionAdvice']}".lower():
                continue
            rows.append(item)
        lines = [f"등록된 백본 아키텍처 ({len(rows)}종):"] + [
            f"  {r['id']:<16} obs={r['obsDim']:<4} {r['label']} — {r['description']}\n"
            f"    └─ 선택 권장: {r['selectionAdvice']}"
            for r in rows
        ]
        _emit({"kind": "backbones", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    if args.what == "lora-scopes":
        rows = [
            dict(s) for s in LORA_SCOPE_CATALOG
            if not kw or kw in f"{s['id']} {s['label']} {s['whenToUse']} {s['modules']}".lower()
        ]
        lines = [f"LoRA 주입 범위 프리셋 ({len(rows)}종):"] + [
            f"  {r['id']:<23} {r['label']}\n"
            f"    ├─ 사용 시점: {r['whenToUse']}\n"
            f"    └─ 주입 모듈: {r['modules']} (호환: {', '.join(r['compatibleWith'])})"
            for r in rows
        ]
        _emit({"kind": "lora-scopes", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    if args.what == "presets":
        rows = cohort_builder.list_build_presets()
        if kw:
            rows = [r for r in rows if kw in f"{r['id']} {r['label']} {r['description']}".lower()]
        lines = [f"차고 튜닝 프리셋 ({len(rows)}종):"] + [
            f"  {r['id']:<16} {r['label']:<10} — {r['description']}" for r in rows
        ]
        _emit({"kind": "presets", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    raise ValueError(f"알 수 없는 카탈로그 유형입니다: {args.what}")


def _cmd_guide(args: argparse.Namespace) -> int:
    topic = str(getattr(args, "topic", "all") or "all")
    keys = ("modes", "base", "lora") if topic == "all" else (topic,)
    payload = {k: STRATEGY_GUIDE_DATA[k] for k in keys}
    lines = ["KartSim 베이스 모델 및 LoRA 학습 선택 전략 가이드", "=" * 44]
    for k in keys:
        sec = STRATEGY_GUIDE_DATA[k]
        lines.append(f"\n{sec['title']}")
        for item in sec["items"]:
            lines.append(f"  {item}")
    lines.append("\n팁: `python kart_train.py catalog backbones` 또는 `catalog lora-scopes`를 실행하면 아키텍처와 LoRA 프리셋 목록을 확인할 수 있습니다.")
    _emit({"topic": topic, "sections": payload}, args.json, lines)
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    if args.models_action == "list":
        rows = _scan_all_models(args.models_dir, kind_filter=args.kind)
        lines = [f"모델 저장소 (총 {len(rows)}개, 루트 경로: {model_store.current_models_root(args.models_dir or None)}):"]
        for r in rows:
            ckpts = [
                lbl for flag, lbl in (
                    ("hasBest", "best.pt"), ("hasLast", "last.pt"),
                    ("hasBestLora", "best_lora.pt"), ("hasLastLora", "last_lora.pt"),
                ) if r.get(flag)
            ]
            best_txt = f"best={r['bestSeconds']}s" if r.get("bestSeconds") is not None else "best=-"
            base_txt = f" base={r['baseModel']} r={r.get('loraRank') or '?'}" if r["kind"] == "lora" else ""
            lines.append(
                f"  [{r['kind']:<6}] {r['id']:<34} arch={r['arch']:<11}{base_txt} {best_txt:<14} "
                f"weights=[{','.join(ckpts)}] dir={r['modelDir']}"
            )
        _emit({"modelsRoot": str(model_store.current_models_root(args.models_dir or None)), "count": len(rows), "models": rows}, args.json, lines)
        return 0

    if args.models_action == "info":
        if not args.name:
            raise ValueError("모델 이름을 입력해 주세요(예: `models info my_base` 또는 `models info my_base/loras/my_lora`).")
        ckpt, mdir, manifest = _resolve_model_target(args.name, which="best", models_dir=args.models_dir)
        out = (mdir / "output") if (mdir / "output").is_dir() else mdir
        summary = model_store._summarize_model_dir(mdir, models_dir=args.models_dir or None) or {}
        ckpt_info = model_registry.inspect_checkpoint(ckpt)
        loras = model_store.list_loras_for_base(mdir.name, models_dir=args.models_dir or None) if summary.get("kind") != "lora" else []
        payload = {
            "summary": summary,
            "checkpoint": str(ckpt),
            "checkpointInfo": ckpt_info,
            "manifest": manifest,
            "outputFiles": sorted(p.name for p in out.iterdir()) if out.is_dir() else [],
            "loras": loras,
        }
        lines = [
            f"모델: {summary.get('name', mdir.name)} (유형: {summary.get('kind', 'single')}, 아키텍처: {ckpt_info.get('arch')})",
            f"  모델 경로: {model_store.rel_display(mdir)}",
            f"  출력 경로: {model_store.rel_display(out)}",
            f"  체크포인트: {ckpt.name} (obsDim={ckpt_info.get('obsDim')} heads={ckpt_info.get('heads')})",
            f"  출력 파일: {', '.join(payload['outputFiles']) or '(비어 있음)'}",
        ]
        if loras:
            lines.append(f"  하위 LoRA ({len(loras)}개): {', '.join(row['name'] for row in loras)}")
        _emit(payload, args.json, lines)
        return 0

    raise ValueError(f"알 수 없는 작업입니다: {args.models_action}")


def _build_unified_ns(
    *,
    train_mode: str,
    name: str,
    arch: str,
    track: str,
    kart: int,
    build: str,
    pet: int,
    mode: str,
    speed_version: str,
    speed_tier: str,
    repeat: int,
    hours: float,
    max_rounds: int,
    workers: int,
    envs: int,
    rollout: int,
    episode_steps: int,
    eval_every: int,
    lr: float,
    seed: int,
    env_backend: str,
    device: str,
    models_dir: str,
    init: str = "",
    resume: str = "",
    cohort_spec: str = "",
    tracks: str = "",
    karts: str = "",
    build_presets: str = "",
    pets: str = "",
    add_target: list[str] | None = None,
    exclude: list[str] | None = None,
    max_active_slots: int = 4,
    rotate_every: int = 5,
    eval_targets: int = 4,
    base_model: str = "",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    lora_scope: str = "actor_only",
    lora_lr: float = 5e-4,
    lora_update_norm: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        train_mode=train_mode,
        arch=arch,
        map=track,
        name=name,
        kart=int(kart),
        laps=0,
        hours=float(hours),
        max_rounds=int(max_rounds),
        workers=int(workers),
        envs=int(envs),
        rollout=int(rollout),
        repeat=int(repeat),
        episode_steps=int(episode_steps),
        official=0.25,
        gauge_reward=0.0,
        flying_start=False,
        wall_penalty=0.4,
        wall_speed_penalty=0.0,
        start_section=-1,
        finish_drift_guard=False,
        mode=mode,
        speed_version=speed_version,
        speed_tier=speed_tier,
        kart_build=build,
        flying_pet=int(pet),
        cohort_spec=cohort_spec,
        tracks=tracks,
        karts=karts,
        build_presets=build_presets,
        pets=pets,
        add_target=list(add_target or []),
        exclude=list(exclude or []),
        resume=resume,
        max_active_slots=int(max_active_slots),
        rotate_every=int(rotate_every),
        eval_targets=int(eval_targets),
        base_model=base_model,
        init=init,
        lora_rank=int(lora_rank),
        lora_alpha=float(lora_alpha),
        lora_dropout=float(lora_dropout),
        lora_scope=lora_scope,
        lora_lr=float(lora_lr),
        lora_update_norm=bool(lora_update_norm),
        lr=float(lr),
        gamma=0.997,
        lam=0.95,
        clip=0.2,
        entropy=0.01,
        epochs=4,
        minibatch=4096,
        eval_every=int(eval_every),
        max_kl=0.03,
        seed=int(seed),
        torch_threads=2,
        device=device,
        env_backend=env_backend,
        warp_parity="fast",
        models_dir=models_dir,
        race=False,
        ksv="",
        trajectory="",
        ksv_name="AI",
        steer_choices=4,
    )


def _cmd_single(args: argparse.Namespace) -> int:
    trainable, valid_karts = train_unified._load_cli_catalogs(newmap.CLIENT)
    track_row = next((r for k, r in trainable.items() if k.lower() == args.track.lower()), None)
    if not track_row:
        raise ValueError(f"학습할 수 없거나 존재하지 않는 트랙입니다: {args.track}")
    track = track_row["track"]
    kart = int(args.kart)
    if kart not in valid_karts:
        raise ValueError(f"존재하지 않거나 학습할 수 없는 카트입니다: #{kart}")
    model_registry.get_backbone(args.arch)
    if not frequency.valid(args.repeat):
        raise ValueError(f"지원하지 않는 repeat 값입니다: {args.repeat}")

    build_code = train_unified.resolve_build_or_preset(args.build, kart, newmap.CLIENT, valid_karts.get(kart))
    pet_id = flying_pet.check(args.pet, newmap.CLIENT) if args.pet else 0
    race = race_options.normalize(args.mode, args.speed_version, args.speed_tier, build_code, pet_id)
    seed = int(args.seed) if args.seed is not None else secrets.randbelow(1_000_000)

    default_name = model_store.sanitize_slug(
        f"{track}-{args.arch}-k{kart}{race_options.tag(*race)}{frequency.tag(args.repeat)}"
    )
    name = model_store.safe_name(args.name or default_name)
    meta = {"train_mode": "single", "arch": args.arch}
    mdir = model_store.resolve_model_dir(name, meta, models_dir=args.models_dir or None, create=False)
    out_dir = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=False)

    train_argv = [
        "--train-mode", "single",
        "--arch", args.arch,
        "--name", name,
        "--map", track,
        "--kart", str(kart),
        "--hours", f"{args.hours:g}",
        "--repeat", str(args.repeat),
        "--lr", f"{args.lr:g}",
        "--seed", str(seed),
        "--env-backend", args.env_backend,
        "--device", args.device,
        *race_options.cli_args(*race),
    ]
    if args.max_rounds:
        train_argv += ["--max-rounds", str(args.max_rounds)]
    if args.init:
        train_argv += ["--init", args.init]
    if args.resume:
        train_argv += ["--resume", args.resume]

    plan = {
        "mode": "single",
        "name": name,
        "arch": args.arch,
        "track": track,
        "kart": kart,
        "build": build_code,
        "pet": pet_id,
        "petName": flying_pet.short(pet_id, newmap.CLIENT) if pet_id else "플라잉 펫 없음",
        "race": race_options.fields(race),
        "repeat": args.repeat,
        "hours": args.hours,
        "maxRounds": args.max_rounds,
        "seed": seed,
        "modelDir": model_store.rel_display(mdir),
        "outputDir": model_store.rel_display(out_dir),
        "strategyTips": [
            "동일 규칙의 베이스 모델이 있다면 `lora` 파인튜닝을 우선 권장합니다(수렴 속도 3~5배 향상). 웹 오프라인 실시간 AI 드라이버로 내보내려면 mlp_82 / mlp_82_wide를 사용하세요."
        ],
        "trainArgv": train_argv,
    }

    if args.dry_run:
        lines = [
            f"[DRY-RUN] 단일 트랙 전용 학습: {name} (아키텍처 {args.arch})",
            f"  대상: {track} · #{kart} · 튜닝={build_code or '순정'} · 플라잉 펫={plan['petName']}",
            f"  경로: {plan['modelDir']} (출력: {plan['outputDir']})",
            f"  인자: {' '.join(train_argv)}",
            *(f"  [선택 팁] {t}" for t in plan["strategyTips"]),
        ]
        _emit(plan, args.json, lines)
        return 0

    if args.dispatch:
        dispatched = _dispatch_to_farm(name, [*train_argv, "--rules", str(newmap.RULES)], [track], machine=args.machine)
        _emit({**plan, **dispatched}, args.json, [f"단일 트랙 작업 {name}을(를) worker={dispatched['worker']}에 배포했습니다 (경로: {plan['modelDir']})"])
        return 0

    ns = _build_unified_ns(
        train_mode="single",
        name=name,
        arch=args.arch,
        track=track,
        kart=kart,
        build=build_code,
        pet=pet_id,
        mode=race[0],
        speed_version=race[1],
        speed_tier=race[2],
        repeat=args.repeat,
        hours=args.hours,
        max_rounds=args.max_rounds,
        workers=args.workers,
        envs=args.envs,
        rollout=args.rollout,
        episode_steps=args.episode_steps,
        eval_every=args.eval_every,
        lr=args.lr,
        seed=seed,
        env_backend=args.env_backend,
        device=args.device,
        models_dir=args.models_dir,
        init=args.init,
        resume=args.resume,
    )
    train_unified.main(ns)
    return 0


def _build_cli_cohort(args: argparse.Namespace, trainable: dict[str, dict], valid_karts: dict[int, dict]) -> dict:
    tracks_list = _split_csv(getattr(args, "tracks", ""))
    if not tracks_list and getattr(args, "tracks_preset", ""):
        tracks_list = _tracks_for_preset(args.tracks_preset, trainable)
    if not tracks_list and getattr(args, "track", ""):
        tracks_list = [args.track]

    raw_karts = _split_csv(getattr(args, "karts", ""))
    if raw_karts:
        karts_list = [int(k) for k in raw_karts]
    elif getattr(args, "karts_preset", ""):
        karts_list = _karts_for_preset(args.karts_preset, valid_karts)
    else:
        karts_list = [int(getattr(args, "kart", 0) or 0)]

    presets_list = _split_csv(getattr(args, "build_presets", "")) or ["stock"]
    raw_pets = _split_csv(getattr(args, "pets", ""))
    pets_list = [int(p) for p in raw_pets] if raw_pets else [int(getattr(args, "pet", 0) or 0)]
    custom_loadouts = [
        train_unified.parse_target_spec(spec, newmap.CLIENT, valid_karts)
        for spec in (getattr(args, "add_target", None) or [])
    ]
    excluded = list(getattr(args, "exclude", None) or [])
    return cohort_builder.build_cohort(
        {
            "mode": args.mode,
            "speedVersion": args.speed_version,
            "speedTier": args.speed_tier,
            "tracks": tracks_list,
            "karts": karts_list,
            "buildPresets": presets_list,
            "flyingPets": pets_list,
            "customLoadouts": custom_loadouts,
            "excludedKeys": excluded,
        },
        trainable,
        valid_karts,
        newmap.CLIENT,
    )


def _cmd_base(args: argparse.Namespace) -> int:
    trainable, valid_karts = train_unified._load_cli_catalogs(newmap.CLIENT)
    model_registry.get_backbone(args.arch)
    if not frequency.valid(args.repeat):
        raise ValueError(f"지원하지 않는 repeat 값입니다: {args.repeat}")

    if not args.tracks and not args.tracks_preset and not args.add_target:
        args.tracks_preset = "popular_speed"
    cohort = _build_cli_cohort(args, trainable, valid_karts)
    if not cohort["entries"]:
        raise ValueError("베이스 모델 학습 매트릭스가 비어 있습니다. 트랙, 카트, 튜닝 프리셋 및 플라잉 펫 파라미터를 확인해 주세요.")

    first = cohort["entries"][0]
    seed = int(args.seed) if args.seed is not None else secrets.randbelow(1_000_000)
    default_name = model_store.sanitize_slug(
        f"base-{args.arch}-{cohort['tracksCount']}m-{cohort['kartsCount']}k"
    )
    name = model_store.safe_name(args.name or default_name)
    meta = {"train_mode": "base", "arch": args.arch}
    mdir = model_store.resolve_model_dir(name, meta, models_dir=args.models_dir or None, create=False)
    out_dir = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=False)

    cohort_file = f"cohort-{name}.json"
    train_argv = [
        "--train-mode", "base",
        "--arch", args.arch,
        "--name", name,
        "--map", first["track"],
        "--kart", str(first["kart"]),
        "--hours", f"{args.hours:g}",
        "--repeat", str(args.repeat),
        "--max-active-slots", str(args.max_active_slots),
        "--rotate-every", str(args.rotate_every),
        "--eval-targets", str(args.eval_targets),
        "--lr", f"{args.lr:g}",
        "--seed", str(seed),
        "--env-backend", args.env_backend,
        "--device", args.device,
        *race_options.cli_args(cohort["mode"], cohort["speedVersion"], cohort["speedTier"],
                               first.get("build", ""), first.get("pet", 0)),
    ]
    if args.max_rounds:
        train_argv += ["--max-rounds", str(args.max_rounds)]
    if args.init:
        train_argv += ["--init", args.init]
    if args.resume:
        train_argv += ["--resume", args.resume]

    plan = {
        "mode": "base",
        "name": name,
        "arch": args.arch,
        "cohortSummary": {
            "totalEntries": cohort["totalEntries"],
            "tracksCount": cohort["tracksCount"],
            "kartsCount": cohort["kartsCount"],
            "buildsCount": cohort["buildsCount"],
            "petsCount": cohort["petsCount"],
            "tracks": cohort["tracks"],
            "karts": cohort["karts"],
            "pets": cohort["pets"],
        },
        "warnings": cohort.get("warnings", []),
        "hours": args.hours,
        "maxRounds": args.max_rounds,
        "seed": seed,
        "modelDir": model_store.rel_display(mdir),
        "outputDir": model_store.rel_display(out_dir),
        "strategyTips": _base_strategy_tips(args.arch, cohort),
        "trainArgv": train_argv,
    }

    if args.dry_run:
        cs = plan["cohortSummary"]
        lines = [
            f"[DRY-RUN] 베이스 모델 배치 학습: {name} (아키텍처 {args.arch})",
            f"  매트릭스: {cs['tracksCount']} 트랙 × {cs['kartsCount']} 카트 × {cs['buildsCount']} 튜닝 × {cs['petsCount']} 플라잉 펫 = {cs['totalEntries']}개 조합",
            f"  경로: {plan['modelDir']} (출력: {plan['outputDir']})",
            *(f"  [선택 팁] {t}" for t in plan["strategyTips"]),
        ]
        if plan["warnings"]:
            lines.append(f"  참고: {'; '.join(plan['warnings'])}")
        _emit(plan, args.json, lines)
        return 0

    for tip in plan["strategyTips"]:
        print(f"[선택 팁] {tip}", flush=True)

    cohort_json = json.dumps(cohort, indent=2, ensure_ascii=False)
    if args.dispatch:
        out_dir_real = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=True)
        (out_dir_real / "cohort_spec.json").write_text(cohort_json, "utf-8")
        dispatched = _dispatch_to_farm(
            name,
            [*train_argv, "--rules", str(newmap.RULES), "--cohort-spec", cohort_file],
            cohort["tracks"],
            machine=args.machine,
            extra_pack_files={cohort_file: cohort_json.encode("utf-8")},
        )
        _emit({**plan, **dispatched}, args.json, [f"베이스 모델 작업 {name}을(를) worker={dispatched['worker']}에 배포했습니다 (경로: {plan['modelDir']})"])
        return 0

    out_dir_real = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=True)
    spec_path = out_dir_real / "cohort_spec.json"
    spec_path.write_text(cohort_json, "utf-8")
    ns = _build_unified_ns(
        train_mode="base",
        name=name,
        arch=args.arch,
        track=first["track"],
        kart=first["kart"],
        build=first.get("build", ""),
        pet=first.get("pet", 0),
        mode=cohort["mode"],
        speed_version=cohort["speedVersion"],
        speed_tier=cohort["speedTier"],
        repeat=args.repeat,
        hours=args.hours,
        max_rounds=args.max_rounds,
        workers=args.workers,
        envs=args.envs,
        rollout=args.rollout,
        episode_steps=args.episode_steps,
        eval_every=args.eval_every,
        lr=args.lr,
        seed=seed,
        env_backend=args.env_backend,
        device=args.device,
        models_dir=args.models_dir,
        init=args.init,
        resume=args.resume,
        cohort_spec=str(spec_path),
        max_active_slots=args.max_active_slots,
        rotate_every=args.rotate_every,
        eval_targets=args.eval_targets,
    )
    train_unified.main(ns)
    return 0


def _cmd_lora(args: argparse.Namespace) -> int:
    trainable, valid_karts = train_unified._load_cli_catalogs(newmap.CLIENT)
    if not frequency.valid(args.repeat):
        raise ValueError(f"지원하지 않는 repeat 값입니다: {args.repeat}")

    base_path, base_name = train_unified._resolve_base_checkpoint(args.base, "", models_dir=args.models_dir)
    base_info = model_registry.inspect_checkpoint(base_path)
    arch = base_info["arch"]
    chosen_scope = str(args.scope or ("foundation_track" if arch.startswith("foundation_") else "actor_only"))

    lora_alpha = float(args.alpha) if args.alpha is not None else float(args.rank * 2)
    lora_mod.LoRAConfig(rank=int(args.rank), alpha=lora_alpha, dropout=float(args.dropout), scope=chosen_scope).validate()

    is_multi = bool(args.tracks or args.karts or args.build_presets or args.pets or args.add_target)
    if is_multi:
        cohort = _build_cli_cohort(args, trainable, valid_karts)
    else:
        track_row = next((r for k, r in trainable.items() if k.lower() == args.track.lower()), None)
        if not track_row:
            raise ValueError(f"대상 트랙을 학습할 수 없거나 존재하지 않습니다: {args.track}")
        kart = int(args.kart)
        if kart not in valid_karts:
            raise ValueError(f"존재하지 않거나 학습할 수 없는 카트입니다: #{kart}")
        build_code = train_unified.resolve_build_or_preset(args.build, kart, newmap.CLIENT, valid_karts.get(kart))
        pet_id = flying_pet.check(args.pet, newmap.CLIENT) if args.pet else 0
        race = race_options.normalize(args.mode, args.speed_version, args.speed_tier, build_code, pet_id)
        cohort = cohort_builder.single_entry_cohort(
            track=track_row["track"],
            kart=kart,
            build=race_options.build_of(race),
            pet=race_options.pet_of(race),
            laps=int(track_row.get("laps") or 2),
            race=race,
            track_name=track_row.get("name") or track_row["track"],
            kart_name=valid_karts[kart].get("name") or f"카트 {kart}",
            client_dir=newmap.CLIENT,
        )

    if not cohort["entries"]:
        raise ValueError("LoRA 대상 조합이 비어 있습니다. 트랙, 카트, 튜닝 및 플라잉 펫 파라미터를 확인해 주세요.")

    first = cohort["entries"][0]
    seed = int(args.seed) if args.seed is not None else secrets.randbelow(1_000_000)
    pet_tag = f"-fp{first['pet']}" if first.get("pet") else ""
    default_name = model_store.sanitize_slug(f"lora-{first['track']}-k{first['kart']}{pet_tag}-r{args.rank}")
    name = model_store.safe_name(args.name or default_name)

    meta = {"train_mode": "lora", "base_model": base_name, "arch": arch}
    mdir = model_store.resolve_model_dir(name, meta, models_dir=args.models_dir or None, create=False)
    out_dir = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=False)

    train_argv = [
        "--train-mode", "lora",
        "--base-model", base_name,
        "--arch", arch,
        "--name", name,
        "--map", first["track"],
        "--kart", str(first["kart"]),
        "--hours", f"{args.hours:g}",
        "--repeat", str(args.repeat),
        "--lora-rank", str(args.rank),
        "--lora-alpha", f"{lora_alpha:g}",
        "--lora-dropout", f"{args.dropout:g}",
        "--lora-scope", chosen_scope,
        "--lora-lr", f"{args.lr:g}",
        "--seed", str(seed),
        "--env-backend", args.env_backend,
        "--device", args.device,
        *race_options.cli_args(cohort["mode"], cohort["speedVersion"], cohort["speedTier"],
                               first.get("build", ""), first.get("pet", 0)),
    ]
    if args.update_norm:
        train_argv.append("--lora-update-norm")
    if args.max_rounds:
        train_argv += ["--max-rounds", str(args.max_rounds)]
    if args.resume:
        train_argv += ["--resume", args.resume]

    plan = {
        "mode": "lora",
        "name": name,
        "baseModel": base_name,
        "baseCheckpoint": str(base_path),
        "arch": arch,
        "lora": {"rank": int(args.rank), "alpha": lora_alpha, "dropout": float(args.dropout), "scope": chosen_scope, "lr": float(args.lr)},
        "targetCount": cohort["totalEntries"],
        "firstTarget": {
            "track": first["track"], "kart": first["kart"], "build": first.get("build", ""), "pet": first.get("pet", 0)
        },
        "hours": args.hours,
        "maxRounds": args.max_rounds,
        "seed": seed,
        "modelDir": model_store.rel_display(mdir),
        "outputDir": model_store.rel_display(out_dir),
        "dualExports": ["best_lora.pt", "last_lora.pt", "best.pt", "last.pt"],
        "strategyTips": _lora_strategy_tips(arch, chosen_scope, int(args.rank), int(cohort["totalEntries"])),
        "trainArgv": train_argv,
    }

    if args.dry_run:
        lines = [
            f"[DRY-RUN] LoRA 파인튜닝: {name} (베이스 {base_name} · 아키텍처 {arch} · r={args.rank} α={lora_alpha:g} scope={chosen_scope})",
            f"  대상: {first['track']} · #{first['kart']} · 튜닝={first.get('build') or '순정'} · 플라잉 펫={first.get('petName')} (총 {cohort['totalEntries']}개 조합)",
            f"  경로: {plan['modelDir']} (출력: {plan['outputDir']})",
            f"  이중 출력: 경량 LoRA (best_lora.pt / last_lora.pt) + 자동 병합 전체 가중치 (best.pt / last.pt)",
            *(f"  [선택 팁] {t}" for t in plan["strategyTips"]),
        ]
        _emit(plan, args.json, lines)
        return 0

    for tip in plan["strategyTips"]:
        print(f"[선택 팁] {tip}", flush=True)

    cohort_json = json.dumps(cohort, indent=2, ensure_ascii=False)
    if args.dispatch:
        out_dir_real = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=True)
        (out_dir_real / "cohort_spec.json").write_text(cohort_json, "utf-8")
        base_pack_name = f"base-{base_name}.pt"
        cohort_file = f"cohort-{name}.json"
        dispatched = _dispatch_to_farm(
            name,
            [*train_argv, "--init", base_pack_name, "--rules", str(newmap.RULES), "--cohort-spec", cohort_file],
            cohort["tracks"],
            machine=args.machine,
            extra_pack_files={
                base_pack_name: base_path.read_bytes(),
                cohort_file: cohort_json.encode("utf-8"),
            },
        )
        _emit({**plan, **dispatched}, args.json, [f"LoRA 작업 {name}을(를) worker={dispatched['worker']}에 배포했습니다 (경로: {plan['modelDir']})"])
        return 0

    out_dir_real = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=True)
    spec_path = out_dir_real / "cohort_spec.json"
    spec_path.write_text(cohort_json, "utf-8")
    ns = _build_unified_ns(
        train_mode="lora",
        name=name,
        arch=arch,
        track=first["track"],
        kart=first["kart"],
        build=first.get("build", ""),
        pet=first.get("pet", 0),
        mode=cohort["mode"],
        speed_version=cohort["speedVersion"],
        speed_tier=cohort["speedTier"],
        repeat=args.repeat,
        hours=args.hours,
        max_rounds=args.max_rounds,
        workers=args.workers,
        envs=args.envs,
        rollout=args.rollout,
        episode_steps=args.episode_steps,
        eval_every=args.eval_every,
        lr=args.lr,
        seed=seed,
        env_backend=args.env_backend,
        device=args.device,
        models_dir=args.models_dir,
        init=str(base_path),
        resume=args.resume,
        cohort_spec=str(spec_path),
        base_model=base_name,
        lora_rank=args.rank,
        lora_alpha=lora_alpha,
        lora_dropout=args.dropout,
        lora_scope=args.scope,
        lora_lr=args.lr,
        lora_update_norm=args.update_norm,
    )
    train_unified.main(ns)
    return 0


def _cmd_merge_lora(args: argparse.Namespace) -> int:
    import torch
    from action_space import checkpoint_heads

    base_path, base_name = train_unified._resolve_base_checkpoint(args.base, "", models_dir=args.models_dir)
    lora_ref = Path(args.lora)
    if lora_ref.is_file():
        lora_path = lora_ref
    else:
        root = model_store.current_models_root(args.models_dir or None)
        lora_name = model_store.safe_name(args.lora.split("/loras/")[-1])
        lora_dir = root / model_store.safe_name(base_name) / "loras" / lora_name
        cand = lora_dir / f"{args.which}_lora.pt"
        if not cand.is_file():
            cand = lora_dir / ("best_lora.pt" if args.which == "last" else "last_lora.pt")
        if not cand.is_file():
            raise FileNotFoundError(f"LoRA 가중치 파일을 찾을 수 없습니다: {lora_dir / f'{args.which}_lora.pt'}")
        lora_path = cand

    base_ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
    lora_ckpt = torch.load(lora_path, map_location="cpu", weights_only=False)
    if "lora_tensors" not in lora_ckpt:
        raise ValueError(f"{lora_path}은(는) 경량 LoRA 어댑터 파일이 아닙니다(lora_tensors 누락).")

    arch = model_registry.infer_arch(base_ckpt)
    heads = list(checkpoint_heads(base_ckpt))
    policy = model_registry.build_policy(arch, heads=heads, **model_registry.infer_critic_config(base_ckpt))
    policy.load_state_dict(base_ckpt["policy"], strict=True)
    cfg = lora_mod.LoRAConfig.from_dict(lora_ckpt.get("config"))
    lora_mod.inject_lora(policy, cfg)
    lora_mod.load_lora_state(policy, lora_ckpt)
    merged_sd = lora_mod.export_merged_state_dict(policy)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_meta = lora_ckpt.get("base_meta") or {}
    payload = {
        "policy": merged_sd,
        "optim": None,
        "state": base_meta.get("state") or base_ckpt.get("state") or {},
        "args": base_meta.get("args") or base_ckpt.get("args") or {},
        "heads": heads,
        "arch": arch,
        "model_kind": "lora",
        "base_model": base_name,
        "lora_merged": True,
        **({"pro_version": 1} if arch.startswith("pro_") else {}),
        **(
            {
                "foundation_version": 1,
                "obs_schema": (
                    lora_ckpt.get("obs_schema")
                    or base_meta.get("obs_schema")
                    or base_ckpt.get("obs_schema")
                    or train_unified.OBS_SCHEMA_NATIVE
                ),
            }
            if arch.startswith("foundation_")
            else {}
        ),
    }
    tmp = out_path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)

    result = {
        "ok": True,
        "baseCheckpoint": str(base_path),
        "loraCheckpoint": str(lora_path),
        "arch": arch,
        "output": str(out_path),
        "bytes": out_path.stat().st_size,
    }
    _emit(result, args.json, [
        f"LoRA를 전체 가중치로 병합했습니다: {out_path} (아키텍처 {arch}, {result['bytes'] / 1024:.1f} KB)"
    ])
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    import torch
    from action_space import checkpoint_heads

    ckpt_path, mdir, manifest = _resolve_model_target(args.model, which=args.which, models_dir=args.models_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "lora_tensors" in ckpt:
        raise ValueError(f"{ckpt_path}은(는) 순수 LoRA 어댑터입니다. 같은 디렉토리의 best.pt / last.pt를 사용하거나 먼저 `merge-lora`를 실행해 주세요.")

    ckpt_args = ckpt.get("args") if isinstance(ckpt.get("args"), dict) else {}
    arch = model_registry.infer_arch(ckpt)
    spec = model_registry.get_backbone(arch)
    heads = list(checkpoint_heads(ckpt))

    track = args.track or str(manifest.get("map") or ckpt_args.get("map") or "village_R01")
    kart = int(args.kart if args.kart is not None else (manifest.get("kart") if manifest.get("kart") is not None else ckpt_args.get("kart", 0)))
    raw_build = args.build if args.build is not None else str(manifest.get("build") or ckpt_args.get("kart_build") or "")
    pet = int(args.pet if args.pet is not None else (manifest.get("pet") if manifest.get("pet") is not None else ckpt_args.get("flying_pet", 0)))
    mode = args.mode or str(ckpt_args.get("mode") or race_options.DEFAULT_MODE)
    speed_version = args.speed_version or str(ckpt_args.get("speed_version") or race_options.DEFAULT_VERSION)
    speed_tier = args.speed_tier or str(ckpt_args.get("speed_tier") or race_options.DEFAULT_TIER)
    repeat = int(args.repeat or ckpt_args.get("repeat") or frequency.DEFAULT_REPEAT)

    _, valid_karts = train_unified._load_cli_catalogs(newmap.CLIENT)
    build_code = train_unified.resolve_build_or_preset(raw_build, kart, newmap.CLIENT, valid_karts.get(kart))
    pet_id = flying_pet.check(pet, newmap.CLIENT) if pet else 0
    race = race_options.normalize(mode, speed_version, speed_tier, build_code, pet_id)

    import train as base
    _, about = base.prepare(track)
    entry = cohort_builder.single_entry_cohort(
        track=track, kart=kart, build=race_options.build_of(race), pet=race_options.pet_of(race),
        laps=int(about.get("laps") or 2), race=race, track_name=str(about.get("name") or track),
        client_dir=newmap.CLIENT,
    )["entries"][0]

    device = base.choose_device(args.device, racing=True)
    if isinstance(device, tuple):
        device = device[0]
    policy = model_registry.build_policy(arch, heads=heads, **model_registry.infer_critic_config(ckpt)).to(device)
    policy.load_state_dict(ckpt["policy"], strict=True)
    if spec.is_foundation:
        policy.obs_schema = (
            train_unified.OBS_SCHEMA_NATIVE
            if train_unified._resolve_use_native_obs(spec, args, ckpt)
            else train_unified.OBS_SCHEMA_BRIDGE
        )
    policy.eval()

    ksv_path = Path(args.ksv) if args.ksv else None
    if ksv_path:
        ksv_path.parent.mkdir(parents=True, exist_ok=True)
    fingering_out = Path(args.fingering) if args.fingering else None
    raw_traj: Path | None = None
    tmp_dir: Path | None = None
    if fingering_out:
        fingering_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix="kart-cli-eval-"))
        raw_traj = tmp_dir / "raw_trajectory.json"

    resolved_window = (
        int(args.window)
        if int(getattr(args, "window", 0) or 0) > 0
        else int(ckpt_args.get("window") or spec.default_window)
    )
    eval_ns = argparse.Namespace(
        repeat=repeat,
        episode_steps=1000,
        official=1.0,
        workers=1,
        steer_choices=heads[0],
        window=resolved_window,
        obs_mode=str(getattr(args, "obs_mode", "auto") or "auto"),
        min_repress_ticks=int(
            spec.min_repress_ticks if ckpt_args.get("min_repress_ticks") is None else ckpt_args["min_repress_ticks"]
        ),
    )
    try:
        outcome, sec, prog, did = train_unified._eval_one_target(
            policy, spec, entry, device, eval_ns,
            ksv_path=ksv_path, traj_path=raw_traj, driver_name=args.driver_name or "AI",
        )
        if fingering_out and raw_traj and raw_traj.is_file():
            raw_bytes = raw_traj.read_bytes()
            std_bytes, _, _ = fingering.make_file(raw_bytes, "standard")
            fingering_out.write_bytes(std_bytes)
    finally:
        if tmp_dir and tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    result = {
        "ok": True,
        "checkpoint": str(ckpt_path),
        "arch": arch,
        "obsSchema": str(getattr(policy, "obs_schema", "")) if spec.is_foundation else "",
        "window": resolved_window if spec.uses_window else 1,
        "track": track,
        "kart": kart,
        "build": build_code,
        "pet": pet_id,
        "outcome": outcome,
        "seconds": round(sec, 3),
        "progress": round(prog, 1),
        "details": did,
        "ksv": str(ksv_path) if ksv_path and ksv_path.is_file() else None,
        "fingering": str(fingering_out) if fingering_out and fingering_out.is_file() else None,
    }
    _emit(result, args.json, [
        f"RESULT model={ckpt_path.name} arch={arch} track={track} kart=#{kart} pet=#{pet_id}: "
        f"outcome={outcome} time={sec:.2f} s progress={prog:.0f} m {did}"
    ])
    return 0


def _add_common_train_flags(sub: argparse.ArgumentParser, default_hours: float, default_lr: float) -> None:
    sub.add_argument("--name", default="", help="Model directory name under models/ (or models/<base>/loras/)")
    sub.add_argument("--mode", choices=race_options.MODES, default=race_options.DEFAULT_MODE)
    sub.add_argument("--speed-version", choices=tuple(race_options.SPEEDS), default=race_options.DEFAULT_VERSION)
    sub.add_argument("--speed-tier", default=race_options.DEFAULT_TIER)
    sub.add_argument("--repeat", type=int, default=frequency.DEFAULT_REPEAT, help="Physics ticks per decision (default 2 = 31.25 Hz)")
    sub.add_argument("--hours", type=float, default=default_hours, help="Training wall-clock hours")
    sub.add_argument("--max-rounds", type=int, default=0, help="Stop after N PPO rounds (0 = unlimited until hours)")
    sub.add_argument("--workers", type=int, default=4)
    sub.add_argument("--envs", type=int, default=16)
    sub.add_argument("--rollout", type=int, default=128)
    sub.add_argument("--episode-steps", type=int, default=1000)
    sub.add_argument("--eval-every", type=int, default=10)
    sub.add_argument("--lr", type=float, default=default_lr)
    sub.add_argument("--seed", type=int, default=1)
    sub.add_argument("--env-backend", choices=("auto", "warp", "node"), default="auto")
    sub.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    sub.add_argument("--models-dir", default="", help="Override models/ root directory")
    sub.add_argument("--resume", default="", help="Resume from 'auto'/'last' or a specific .pt path")
    sub.add_argument("--config", default="", help="Load default CLI parameters from a JSON file")
    sub.add_argument("--dry-run", action="store_true", help="Validate & print resolved plan without running training")
    sub.add_argument("--dispatch", action="store_true", help="Submit job to running local farm.py hub instead of foreground execution")
    sub.add_argument("--machine", default="", help="Target worker name when --dispatch is set")
    sub.add_argument("--json", action="store_true", help="Output machine-readable JSON")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="kart_train.py",
        description="KartSim CLI 학습 및 모델 관리 백엔드 인터페이스(단일 트랙 전용 학습 / 베이스 모델 배치 학습 / 중첩 LoRA 파인튜닝 지원)",
        epilog=CLI_TOP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subs = ap.add_subparsers(dest="command", required=True)

    # 0. guide
    p_guide = subs.add_parser("guide", help="베이스 모델 아키텍처, 조합 매트릭스 구성 및 LoRA 프리셋 선택 전략 가이드 보기")
    p_guide.add_argument("topic", nargs="?", choices=("all", "modes", "base", "lora"), default="all")
    p_guide.add_argument("--json", action="store_true")

    # 1. catalog
    p_cat = subs.add_parser("catalog", help="학습 가능한 트랙, 카트, 126종 플라잉 펫, 백본 아키텍처, 튜닝 프리셋 및 LoRA 프리셋 조회")
    p_cat.add_argument("what", choices=("tracks", "karts", "pets", "backbones", "presets", "lora-scopes"))
    p_cat.add_argument("--search", default="", help="Keyword filter")
    p_cat.add_argument("--limit", type=int, default=0, help="Max items to display (0 = all)")
    p_cat.add_argument("--json", action="store_true")

    # 2. models
    p_mod = subs.add_parser("models", help="models/ 디렉토리 및 중첩 LoRA와 output/ 출력 파일 조회")
    p_mod.add_argument("models_action", choices=("list", "info"))
    p_mod.add_argument("name", nargs="?", default="", help="Model name or <base>/loras/<lora> for info")
    p_mod.add_argument("--kind", choices=("all", "single", "base", "lora"), default="all")
    p_mod.add_argument("--models-dir", default="")
    p_mod.add_argument("--json", action="store_true")

    # 3. single
    p_single = subs.add_parser(
        "single",
        help="모드 1: 단일 트랙 + 지정 카트 / 튜닝 / 플라잉 펫 전용 학습",
        epilog=CLI_SINGLE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_single.add_argument("--arch", choices=tuple(model_registry.BACKBONES), default="mlp_82")
    p_single.add_argument("--track", default="village_R01")
    p_single.add_argument("--kart", type=int, default=0)
    p_single.add_argument("--build", default="", help="Garage build preset (stock/full_max/cube_speed/...) or raw build code")
    p_single.add_argument("--pet", type=int, default=0, help="Flying-pet itemId (0 = none; 1..126 catalog)")
    p_single.add_argument("--init", default="", help="Optional starting .pt checkpoint")
    _add_common_train_flags(p_single, default_hours=1.0, default_lr=3e-4)

    # 4. base
    p_base = subs.add_parser(
        "base",
        help="모드 2: 베이스 모델 학습(다중 트랙 / 다중 카트 / 다중 튜닝 프리셋 / 다중 플라잉 펫 + 커스텀 설정)",
        epilog=CLI_BASE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_base.add_argument("--arch", choices=tuple(model_registry.BACKBONES), default="pro_137",
                        help="Backbone architecture (recommended: foundation_base for 8GB+ VRAM, foundation_xl for >=16GB VRAM)")
    p_base.add_argument("--tracks", default="", help="Comma-separated track IDs")
    p_base.add_argument("--tracks-preset", choices=("", "popular_speed", "all_speed", "all_trainable"), default="")
    p_base.add_argument("--karts", default="", help="Comma-separated kart IDs")
    p_base.add_argument("--karts-preset", choices=("", "popular", "generations"), default="")
    p_base.add_argument("--build-presets", default="stock", help="Comma-separated build presets (recommended anchor pair: stock,full_max)")
    p_base.add_argument("--pets", default="0", help="Comma-separated flying-pet IDs (e.g. 0,1,12)")
    p_base.add_argument("--add-target", action="append", default=[], help="Extra custom target: track:kart=ID[:build=PRESET_OR_CODE][:pet=ID][:weight=W]")
    p_base.add_argument("--exclude", action="append", default=[], help="Cohort entry key to exclude")
    p_base.add_argument("--max-active-slots", type=int, default=4)
    p_base.add_argument("--rotate-every", type=int, default=5)
    p_base.add_argument("--eval-targets", type=int, default=4)
    p_base.add_argument("--init", default="", help="Optional starting .pt checkpoint")
    _add_common_train_flags(p_base, default_hours=4.0, default_lr=3e-4)

    # 5. lora
    p_lora = subs.add_parser(
        "lora",
        help="모드 3: 베이스 모델 기반 LoRA 파인튜닝(models/<base>/loras/<lora>/에 중첩 저장)",
        epilog=CLI_LORA_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_lora.add_argument("--base", required=True, help="Base model name under models/ or direct .pt path")
    p_lora.add_argument("--track", default="village_R01")
    p_lora.add_argument("--kart", type=int, default=0)
    p_lora.add_argument("--build", default="", help="Garage build preset or raw build code")
    p_lora.add_argument("--pet", type=int, default=0)
    p_lora.add_argument("--tracks", default="", help="Optional comma-separated tracks for small-batch multi-target LoRA")
    p_lora.add_argument("--karts", default="", help="Optional comma-separated karts for multi-target LoRA")
    p_lora.add_argument("--build-presets", default="", help="Optional comma-separated build presets for multi-target LoRA")
    p_lora.add_argument("--pets", default="", help="Optional comma-separated flying-pet IDs for multi-target LoRA")
    p_lora.add_argument("--add-target", action="append", default=[])
    p_lora.add_argument("--exclude", action="append", default=[])
    p_lora.add_argument("--rank", type=int, default=16, help="LoRA rank r (16=single-target default, 8=near-domain polish, 32=multi-target)")
    p_lora.add_argument("--alpha", type=float, default=None, help="Defaults to 2 * rank")
    p_lora.add_argument("--dropout", type=float, default=0.0)
    p_lora.add_argument("--scope", choices=(*lora_mod.LORA_SCOPES, ""), default="",
                        help="Foundation base: foundation_track (default, same/similar kart) or foundation_full_adapt (new kart/build/pet); Pro/MLP base: actor_only (default)")
    p_lora.add_argument("--update-norm", action="store_true", help="Also adapt obs_mean/obs_var running stats")
    _add_common_train_flags(p_lora, default_hours=1.5, default_lr=5e-4)

    # 6. merge-lora
    p_merge = subs.add_parser("merge-lora", help="경량 *_lora.pt 어댑터를 베이스 모델과 병합해 독립 전체 .pt 가중치로 생성")
    p_merge.add_argument("--base", required=True, help="Base model name or .pt path")
    p_merge.add_argument("--lora", required=True, help="LoRA name under models/<base>/loras/ or *_lora.pt path")
    p_merge.add_argument("--which", choices=("best", "last"), default="best")
    p_merge.add_argument("--out", required=True, help="Output merged .pt path")
    p_merge.add_argument("--models-dir", default="")
    p_merge.add_argument("--json", action="store_true")

    # 7. eval
    p_eval = subs.add_parser("eval", help="공식 Node V8 엔진으로 모델 평가 및 선택적 KSV·표준 키입력 JSON 내보내기")
    p_eval.add_argument("--model", required=True, help="Model name, <base>/loras/<lora>, or .pt path")
    p_eval.add_argument("--which", choices=("best", "last"), default="best")
    p_eval.add_argument("--track", default="")
    p_eval.add_argument("--kart", type=int, default=None)
    p_eval.add_argument("--build", default=None)
    p_eval.add_argument("--pet", type=int, default=None)
    p_eval.add_argument("--mode", default="")
    p_eval.add_argument("--speed-version", default="")
    p_eval.add_argument("--speed-tier", default="")
    p_eval.add_argument("--repeat", type=int, default=0)
    p_eval.add_argument("--window", type=int, default=0, help="Override history window frames (0 = inherit checkpoint or backbone default)")
    p_eval.add_argument("--obs-mode", choices=("auto", "native", "bridge"), default="auto", help="Foundation sensor mode (auto = inherit checkpoint obs_schema)")
    p_eval.add_argument("--ksv", default="", help="Optional output .ksv path")
    p_eval.add_argument("--fingering", default="", help="Optional output standard AI-leaderboard fingering .json path")
    p_eval.add_argument("--driver-name", default="AI")
    p_eval.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p_eval.add_argument("--models-dir", default="")
    p_eval.add_argument("--json", action="store_true")

    return ap


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    args = ap.parse_args(raw_argv)

    # Apply JSON --config defaults for training subcommands while keeping explicit CLI flags dominant
    if getattr(args, "config", ""):
        sub_parser = ap._subparsers._group_actions[0].choices[args.command]
        explicit = _explicit_dests(raw_argv[1:], sub_parser)
        cfg = _load_json_config(args.config)
        _merge_config(args, cfg, explicit)

    handlers = {
        "guide": _cmd_guide,
        "catalog": _cmd_catalog,
        "models": _cmd_models,
        "single": _cmd_single,
        "base": _cmd_base,
        "lora": _cmd_lora,
        "merge-lora": _cmd_merge_lora,
        "eval": _cmd_eval,
    }
    try:
        return int(handlers[args.command](args))
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        else:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
