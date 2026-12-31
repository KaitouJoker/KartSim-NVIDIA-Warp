"""Read a task's ancestry and recorded parameters without guessing historical defaults."""
import json
import re

import model_store
import newmap


# Labels only: values always come from that task's saved configuration or dispatch arguments.
HIDDEN = {"shortcut_reward", "shortcut_penalty", "shortcut_practice", "shortcut_walls", "equal_branch_progress"}
PARAMETERS = [
    (flag[2:].replace("-", "_"), label) for flag, label, *_ in newmap.KNOBS
] + [(flag[2:].replace("-", "_"), label) for flag, label, *_ in newmap.SWITCHES] + [
    ("hours", "계획 학습 시간(시간)"), ("map", "맵"), ("kart", "카트 ID"), ("laps", "랩 수"),
    ("rules", "기록된 규칙 버전"), ("borrow_kart", "참고 카트 ID"),
    ("workers", "환경 프로세스 수"), ("envs", "프로세스당 환경 수"), ("rollout", "라운드당 샘플링 스텝 수"),
    ("repeat", "결정당 물리 틱 수"), ("episode_steps", "연습 주행 최대 결정 수"),
    ("torch_threads", "학습 연산 스레드"), ("inference_threads", "추론 연산 스레드"),
    ("device", "연산 장치 설정"), ("steer_choices", "조향 액션 수"),
    ("gamma", "할인율(감마)"), ("lam", "어드밴티지 추정 계수"), ("clip", "정책 업데이트 클리핑"),
    ("epochs", "라운드당 업데이트 에폭 수"), ("minibatch", "업데이트 미니배치 크기"), ("eval_every", "타임어택 간격(라운드)"),
    ("equal_branch_progress", "분기 경로 진행도 동등화(실험)"), ("resume", "동일 작업 이어하기"),
    ("profile_digest", "차량 리소스 구성 요약"),
    ("shortcut_start", "지름길 시작 설정"),
    ("shortcut_start_prob", "지름길 스폰 비율"),
]
PARAMETERS = [(key, label) for key, label in PARAMETERS if key not in HIDDEN]
PARAMETERS = list(dict(PARAMETERS).items())
SWITCHES = {"resume", "race", "flying_start", "equal_branch_progress"}
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def argument_config(args):
    """Only explicitly supplied values; omitted flags must not become today's defaults."""
    result = {}
    i = 0
    while i < len(args):
        token = str(args[i])
        i += 1
        if not token.startswith("--"):
            continue
        flag, equal, value = token[2:].partition("=")
        key = flag.replace("-", "_")
        if not equal:
            if key in SWITCHES:
                result[key] = True
                continue
            if i == len(args) or str(args[i]).startswith("--"):
                continue
            value = str(args[i])
            i += 1
        try:
            result[key] = json.loads(value)
        except (ValueError, TypeError):
            result[key] = value
    return result


def recorded_config(name, job, runs):
    try:
        cfg_path = model_store.output_path(name, "config.json", job=job, runs_dir=runs)
        saved = json.loads(cfg_path.read_text("utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("not an object")
        return saved, "config", None
    except FileNotFoundError:
        problem = "저장된 실행 구성이 없어 작업 분배 시 명시적으로 지정된 파라미터만 표시합니다."
    except (OSError, ValueError):
        problem = "저장된 실행 구성을 읽을 수 없어 작업 분배 시 명시적으로 지정된 파라미터만 표시합니다."
    return argument_config(job.get("args", [])), "dispatch", problem


def parent_of(init, jobs):
    """Match recorded filenames exactly, including last-model exports and direct checkpoint paths."""
    parts = str(init or "").replace("\\", "/").split("/")
    filename = parts[-1]
    if len(parts) > 1 and filename in ("best.pt", "last.pt") and parts[-2] in jobs:
        return {"name": parts[-2], "which": filename[:-3]}
    stem = filename[:-3] if filename.endswith(".pt") else ""
    if stem in jobs:
        return {"name": stem, "which": "best"}
    if stem.endswith("-last") and stem[:-5] in jobs:
        return {"name": stem[:-5], "which": "last"}
    return None


def build(name, data, runs):
    jobs = data["jobs"]
    if not SAFE_NAME.fullmatch(name) or name in (".", "..") or name not in jobs:
        return None
    nodes, seen = [], set()
    while True:
        seen.add(name)
        job = jobs[name]
        config, source, warning = recorded_config(name, job, runs)
        init = config.get("init", argument_config(job.get("args", [])).get("init", ""))
        # A saved run configuration is authoritative; do not add today's defaults or mix it with dispatch options.
        parent = parent_of(init, jobs)
        nodes.append({"name": name, "parent": parent, "init": init, "config": config,
                      "configSource": source, "warning": warning,
                      "machine": job.get("worker"), "status": newmap.STATUS.get(job.get("status"), job.get("status")),
                      "started": job.get("started"), "submitted": job.get("submitted"),
                      "parameters": [{"key": key, "label": label, "known": key in config,
                                      "value": config.get(key)} for key, label in PARAMETERS]})
        if not parent:
            end = {"kind": "unknown" if init else "scratch", "model": init}
            # In a partial record, an absent --init only establishes the submitted start.
            if source == "dispatch" and "--resume" in job.get("args", []):
                end = {"kind": "unknown", "model": "동일 작업의 이전 체크포인트(출처 미보관)"}
            break
        if parent["name"] in seen:
            end = {"kind": "cycle", "model": parent["name"]}
            break
        if not SAFE_NAME.fullmatch(parent["name"]) or parent["name"] in (".", ".."):
            end = {"kind": "unknown", "model": init}
            break
        name = parent["name"]

    for i, node in enumerate(nodes):
        parent_config = nodes[i + 1]["config"] if i + 1 < len(nodes) else None
        for param in node["parameters"]:
            key = param["key"]
            param["parentKnown"] = parent_config is not None and key in parent_config
            param["parentValue"] = parent_config.get(key) if parent_config is not None else None
            param["changed"] = param["known"] and param["parentKnown"] and param["value"] != param["parentValue"]
    return {"job": nodes[0]["name"], "nodes": nodes, "end": end}
