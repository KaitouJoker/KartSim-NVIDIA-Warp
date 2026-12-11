"""一键训练：把“第一步从零学”和“第二步接着练”连成一个计划，面板自己接力，不用人回来点第二下。

A plan is what a beginner asks for: this map, this kart, about this long. The panel dispatches step one and, once it
has ended with a finished race, step two by itself. A first step that never finished a race gets another go from its
last network before the plan gives up, with advice in plain words.

Plans are kept in webclone/local/autopilot.json, so a panel that was closed and opened again carries on (on macOS
and Linux the training itself keeps running while the panel is closed).

A plan may be led by the AI coach (教练带练, webclone/rl/coach.py): its second step is then split into rounds of the
same total length, and before each round the coach reads the training that just ended and sets the next one up.
A coach that cannot be reached never strands a plan: that round runs with the settings it had.

This module only decides. Every dispatch goes through the panel's own `act`, the same path as its buttons, and all
the facts it needs about the hub are handed in, so the rules can be tested without a hub, a worker or a model.
"""
import json
import re
import threading
import time
from pathlib import Path

# (hours of step one, hours of step two). 推荐 is the recipe the two standard steps were tuned with.
PRESETS = {
    "quick": {"label": "가볍게 체험", "hours": (0.4, 0.6), "note": "효과를 먼저 확인하는 용도, 기록은 대략적"},
    "standard": {"label": "추천", "hours": (1.0, 2.0), "note": "대부분의 트랙에 적합"},
    "long": {"label": "기록 단축", "hours": (2.0, 6.0), "note": "취침 전 장시간 학습에 적합"},
}
DEFAULT_PRESET = "standard"
ACTIVE = ("queued", "running", "stopping")
EXTRA_FIRST_STEPS = 2  # more goes at step one for a kart that has not finished a race yet
MIN_HOURS = 0.05  # the shortest training the panel accepts
KEEP = 20  # plans remembered
COACH_ROUNDS = {"quick": 2, "standard": 2, "long": 3}  # trainings the second step is split into when the coach leads
COACH_NOTES = 8  # coach decisions a plan keeps for its card
THINKING = "이번 라운드 학습이 끝났습니다. AI 코치가 기록을 분석하고 다음 라운드를 준비 중이며 보통 1분 이내에 완료됩니다."
THINKING_FIRST = "AI 코치가 이 카트의 기존 기록을 확인하고 이번 라운드 학습 계획을 준비 중이며 보통 1분 이내에 완료됩니다."
DISPATCHED = re.compile(r"(?:작업|任务) ([^\s（(]+)\s*[（(]")
FULL = "가득 찼"  # newmap.py's wording when every training slot of the computer is taken
FULL_MARKERS = ("가득 찼", "가득 차", "占满")


def plain_error(text):
    """The last line that says something, without the packing list a dispatch prints first."""
    lines = [line.strip() for line in str(text or "").splitlines()
             if line.strip() and not line.startswith("RESULT packed ")]
    return lines[-1] if lines else "반환된 원인이 없습니다."


class Autopilot:
    def __init__(self, path, *, hub_data, act, has_finished_model, has_saved_model, pick_machine, job_hours,
                 status_of=lambda job: job.get("status", ""), now=time.time, settle=3.0,
                 best_job=None, job_best=None, coach_ready=None, coach_ask=None, coach_state=None):
        """
        hub_data()                                   the hub's {"jobs": ..., "workers": ...}
        act(body)                                    the panel's action entry: {"ok": bool, "text": str}
        has_finished_model(track, kart, repeat, race, data)   this kart has a model that finished a race here
        has_saved_model(job)                         the job saved any network to continue from
        pick_machine(data)                           (the local training computer or None, why not)
        job_hours(job)                               hours a job has trained so far
        For 教练带练 (all optional; without them a plan is never coach-led):
        best_job(track, kart, repeat, race, data)    the job whose model is this kart's fastest here, or None
        job_best(job)                                a job's best race in seconds, or None
        coach_ready()                                the AI coach has a key and a model
        coach_ask(job)                               start the coach's analysis of a training (returns at once)
        coach_state(job)                             {"state": "none" | "running" | "done" | "failed", "advice": …,
                                                      "error": …, "stale": the training raced again since}
        """
        self.path = Path(path)
        self._hub_data, self._act = hub_data, act
        self._has_finished_model, self._has_saved_model = has_finished_model, has_saved_model
        self._pick_machine, self._job_hours, self._status_of = pick_machine, job_hours, status_of
        self._now, self._settle = now, settle
        self._best_job, self._job_best = best_job, job_best
        self._coach_ready, self._coach_ask, self._coach_state = coach_ready, coach_ask, coach_state
        self._lock = threading.RLock()
        self._plans = self._load()

    # ---- storage ----
    def _load(self):
        try:
            plans = json.loads(self.path.read_text("utf-8")).get("plans", [])
        except (OSError, ValueError, AttributeError):
            return []
        return [plan for plan in plans if isinstance(plan, dict) and plan.get("id") and plan.get("track")]

    def _save(self):
        ended = [plan for plan in self._plans if plan["state"] != "running"]
        for plan in ended[:max(0, len(self._plans) - KEEP)]:
            self._plans.remove(plan)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"version": 1, "plans": self._plans}, ensure_ascii=False, indent=1), "utf-8")
        temporary.replace(self.path)

    def _find(self, plan_id):
        return next((plan for plan in self._plans if plan["id"] == plan_id), None)

    def _end(self, plan, state, message):
        plan.update(state=state, message=message, waiting=None, updated=self._now())
        return True

    # ---- dispatching ----
    def _new_job(self, before, plan, text):
        """The name of the job a dispatch just created: what newmap.py printed, checked against the hub."""
        named = DISPATCHED.search(text or "")
        deadline = time.monotonic() + self._settle
        while True:
            jobs = self._hub_data().get("jobs", {})
            if named and named[1] in jobs:
                return named[1]
            added = [name for name, job in jobs.items() if name not in before and job.get("worker") == plan["machine"]]
            if added:
                return max(added, key=lambda name: jobs[name].get("submitted", 0))
            if time.monotonic() >= deadline:
                return named[1] if named else None
            time.sleep(0.2)

    def _dispatch(self, plan, kind, hours, job=None, model=None):
        """Start one training of the plan: (worked, why not, the new job)."""
        before = set(self._hub_data().get("jobs", {}))
        body = {"machine": plan["machine"], "hours": round(float(hours), 3)}
        if kind == "continue":
            body.update(action="continue-job", job=job)
        elif kind == "coach":  # the settings of `job` with the coach's advice on top, starting from `model`
            body.update(action="continue-job", job=job, coach=True, model=model)
        else:
            # A plan for a built kart carries the build code as the fourth value of its race.
            mode, version, tier, *built = plan["race"]
            body.update(action=kind, track=plan["track"], kart=plan["kart"], repeat=plan["repeat"],
                        mode=mode, speedVersion=version, speedTier=tier, **({"build": built[0]} if built else {}))
        try:
            result = self._act(body)
        except Exception as error:  # a dispatch must never take the watcher down with it
            return False, f"{type(error).__name__}: {error}", None
        if not result.get("ok"):
            return False, plain_error(result.get("text") or result.get("error")), None
        name = self._new_job(before, plan, result.get("text", ""))
        if not name:
            return False, "작업이 전달되었지만 패널에서 어떤 작업인지 식별하지 못했습니다. '현재 작업' 탭에서 확인해 주세요.", None
        return True, "", name

    def _follow(self, plan, kind, hours, phase, message, job=None, model=None):
        """Dispatch the plan's next training; a full computer is waited for, anything else ends the plan."""
        ok, why, name = self._dispatch(plan, kind, hours, job, model)
        if ok:
            plan.update(job=name, jobs=[*plan["jobs"], name], phase=phase, message=message, waiting=None,
                        updated=self._now())
            return True
        if any(m in why for m in FULL_MARKERS):
            waiting = {"kind": kind, "hours": hours, "phase": phase, "message": message, "job": job, "model": model}
            changed = plan.get("waiting") != waiting
            plan.update(waiting=waiting, message="이 PC의 학습 슬롯이 모두 사용 중입니다. 자리가 나면 자동으로 이어서 학습합니다.", updated=self._now())
            return changed
        return self._end(plan, "failed", f"다음 단계 학습을 자동으로 시작하지 못했습니다: {why}")

    # ---- what the page asks for ----
    def start(self, track, kart, preset, repeat, race, names=None, coach=False):
        if preset not in PRESETS:
            return {"ok": False, "text": "알 수 없는 학습 시간 옵션입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        race = list(race)
        if coach and not (self._coach_ready and self._coach_ready()):
            return {"ok": False, "text": "AI 코치가 아직 설정되지 않았습니다. 오른쪽 상단 'AI 코치'에서 API 키를 입력하거나 '코치 주도 학습'을 해제해 주세요."}
        with self._lock:
            if any(plan["state"] == "running" and self._same(plan, track, kart, repeat, race) for plan in self._plans):
                return {"ok": False, "text": "이 트랙과 카트는 이미 원클릭 학습이 진행 중입니다. 완료될 때까지 기다리거나 먼저 '학습 중지'를 눌러 주세요."}
            data = self._hub_data()
            machine, why = self._pick_machine(data)
            if not machine:
                return {"ok": False, "text": why}
            first, second = PRESETS[preset]["hours"]
            continuing = bool(self._has_finished_model(track, kart, repeat, tuple(race), data))
            now = self._now()
            plan = {"id": f"ap-{int(now * 1000)}", "track": track, "kart": kart, "repeat": repeat, "race": race,
                    "machine": machine, "preset": preset, "hours": [first, second],
                    "phase": "step2" if continuing else "step1", "continued": continuing,
                    "state": "running", "job": None, "jobs": [], "extra": 0, "message": "", "waiting": None,
                    "trackName": (names or {}).get("track", ""), "kartName": (names or {}).get("kart", ""),
                    "created": now, "updated": now}
            total = second if continuing else first + second
            origin = None
            if coach:
                rounds = COACH_ROUNDS[preset]
                plan["coach"] = {"hours": [round(second / rounds, 3)] * rounds, "round": 0, "asked": None, "notes": []}
                # A kart that already has a model: the coach reads that training first and sets up round one itself.
                origin = self._best_job(track, kart, repeat, tuple(race), data) if continuing and self._best_job else None
            if origin:
                plan.update(origin=origin, message=THINKING_FIRST)
                plan["coach"]["asked"] = origin
                self._coach_ask(origin)
                job = None
            else:
                hours = first if not continuing else plan["coach"]["hours"][0] if coach else second
                ok, why, job = self._dispatch(plan, "next" if continuing else "start", hours)
                if not ok:
                    return {"ok": False, "text": ("이 PC에서 동시에 진행할 수 있는 학습 수가 가득 찼습니다. 하나가 끝날 때까지 기다리거나 '현재 작업' 탭에서 하나를 중지해 주세요."
                                                  if any(m in why for m in FULL_MARKERS) else f"학습을 시작하지 못했습니다: {why}")}
                plan.update(job=job, jobs=[job])
                if coach and continuing:
                    plan["coach"]["round"] = 1
            # A newer plan for the same map and kart replaces the old result card.
            for old in self._plans:
                if old["state"] != "running" and self._same(old, track, kart, repeat, race):
                    old["dismissed"] = True
            self._plans.append(plan)
            self._save()
            led = " 매 라운드가 끝날 때마다 AI 코치가 기록을 확인하고 다음 라운드 설정을 조정합니다." if coach else ""
            return {"ok": True, "plan": plan["id"], "job": job,
                    "text": (f"시작했습니다: AI 코치가 기존 기록을 먼저 확인한 뒤 앞으로 약 {total:g}시간의 학습 계획을 세웁니다." if origin else
                             f"시작했습니다: 기존 기록을 바탕으로 약 {total:g}시간 추가 학습합니다.{led}" if continuing else
                             f"시작했습니다: 먼저 약 {first:g}시간 기초를 다진 뒤 자동으로 약 {second:g}시간 기록 단축 학습을 진행합니다. 중간에 조작할 필요가 없습니다.{led}")}

    def stop(self, plan_id):
        with self._lock:
            plan = self._find(plan_id)
            if not plan:
                return {"ok": False, "text": "패널에서 이 학습을 찾을 수 없습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
            if plan["state"] != "running":
                return {"ok": True, "text": "이 학습은 이미 종료되었습니다."}
            job = self._hub_data().get("jobs", {}).get(plan["job"])
            if job and self._status_of(job) in ACTIVE:
                result = self._act({"action": "stop", "job": plan["job"]})
                if not result.get("ok"):
                    return {"ok": False, "text": f"학습을 중지하지 못했습니다: {plain_error(result.get('text'))}"}
            self._end(plan, "stopped", "중지되었습니다. 지금까지 학습한 기록과 모델은 그대로 보존되어 있으며, 이어하려면 '학습 계속'을 눌러 주세요.")
            self._save()
            return {"ok": True, "text": "학습을 중지했습니다. 지금까지 학습한 기록과 모델은 그대로 보존됩니다."}

    def note_stopped(self, job):
        """The ordinary 停止 button was used on a job: its plan must not start the next step behind the user's back."""
        with self._lock:
            for plan in self._plans:
                if plan["state"] == "running" and plan["job"] == job:
                    self._end(plan, "stopped", "중지되었습니다. 지금까지 학습한 기록과 모델은 그대로 보존되어 있으며, 이어하려면 '학습 계속'을 눌러 주세요.")
                    self._save()

    def resume(self, plan_id):
        with self._lock:
            plan = self._find(plan_id)
            if not plan:
                return {"ok": False, "text": "패널에서 이 학습을 찾을 수 없습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
            if plan["state"] == "running":
                return {"ok": True, "text": "이 학습은 현재 진행 중입니다."}
            if plan["state"] == "done":
                return {"ok": False, "text": "이 학습은 이미 완료되었습니다. 기록을 더 단축하려면 '학습 시작'을 다시 눌러 주세요."}
            data = self._hub_data()
            machine, why = self._pick_machine(data)
            if not machine:
                return {"ok": False, "text": why}
            plan["machine"] = machine
            first = plan["phase"] == "step1"
            coach = plan.get("coach")
            planned = plan["hours"][0 if first else 1]
            last = plan["job"]
            if coach and not first:
                planned = coach["hours"][max(coach["round"], 1) - 1]
                ended = last in data.get("jobs", {}) and self._status_of(data["jobs"][last]) == "done" if last else True
                if ended and coach["round"] < len(coach["hours"]):
                    # Stopped between two rounds: nothing to continue, the coach sets up the next round.
                    plan.update(state="running", message="", waiting=None, dismissed=False, updated=self._now())
                    self._save()
                    return {"ok": True, "text": "재개했습니다: AI 코치가 다음 라운드를 이어서 준비합니다.", "plan": plan["id"], "job": last}
            if last and last in data.get("jobs", {}) and self._has_saved_model(last):
                left = max(MIN_HOURS, round(planned - (self._job_hours(last) or 0.0), 2))
                ok, why, job = self._dispatch(plan, "continue", left, last)
            elif not first and not self._has_finished_model(plan["track"], plan["kart"], plan["repeat"],
                                                             tuple(plan["race"]), data):
                return {"ok": False, "text": "이어서 학습할 모델을 찾지 못했습니다. '학습 시작'을 다시 눌러 주세요."}
            else:
                ok, why, job = self._dispatch(plan, "start" if first else "next", planned)
            if not ok:
                return {"ok": False, "text": ("이 PC에서 동시에 진행할 수 있는 학습 수가 가득 찼습니다. 하나가 끝난 뒤 '학습 계속'을 눌러 주세요."
                                              if any(m in why for m in FULL_MARKERS) else f"학습을 이어서 진행하지 못했습니다: {why}")}
            plan.update(state="running", job=job, jobs=[*plan["jobs"], job], message="", waiting=None,
                        dismissed=False, updated=self._now())
            self._save()
            return {"ok": True, "text": "이전 진행 상황에서 이어서 학습을 시작했습니다.", "plan": plan["id"], "job": job}

    def dismiss(self, plan_id):
        with self._lock:
            plan = self._find(plan_id)
            if plan and plan["state"] != "running":
                plan["dismissed"] = True
                self._save()
            return {"ok": True, "text": ""}

    @staticmethod
    def _same(plan, track, kart, repeat, race):
        return (plan["track"].lower() == str(track).lower() and plan["kart"] == kart and plan["repeat"] == repeat
                and list(plan["race"]) == list(race))

    # ---- following the hub ----
    def tick(self):
        """Look at every running plan once and take its next step when its training has ended."""
        with self._lock:
            running = [plan for plan in self._plans if plan["state"] == "running"]
            if not running:
                return False
            data = self._hub_data()
            changed = [self._advance(plan, data) for plan in running]
            if any(changed):
                self._save()
            return any(changed)

    def _advance(self, plan, data):
        waiting = plan.get("waiting")
        if waiting:
            return self._follow(plan, waiting["kind"], waiting["hours"], waiting["phase"], waiting["message"],
                                waiting.get("job"), waiting.get("model"))
        coach = plan.get("coach")
        if coach and plan.get("origin") and not plan["jobs"]:
            return self._coach_step(plan, plan["origin"])  # round one waits for the coach's reading of the old model
        job = data.get("jobs", {}).get(plan["job"])
        if job is None:
            return self._end(plan, "failed", "이 학습의 기록을 찾을 수 없습니다. '학습 시작'을 다시 눌러 주세요.")
        status = self._status_of(job)
        if status in ACTIVE:
            return False
        if status == "failed":
            reason = str(job.get("error") or "").strip()
            return self._end(plan, "failed", "학습 프로그램에 오류가 발생해 중지되었습니다" + (f": {reason}" if reason else ".")
                             + " '학습 계속'을 눌러 다시 시도해 보시고, 계속 실패하면 '서비스 진단'에서 진단 패키지를 내보내 도움을 요청해 주세요.")
        if status != "done":
            # stopped or killed without the plan's own stop: the background services or the computer went down
            return self._end(plan, "interrupted",
                             "학습이 도중에 중단되었습니다(백그라운드 서비스가 종료되었거나 PC가 절전/재시작됨). '학습 계속'을 누르면 지금까지 학습한 내용을 잃지 않고 이어서 진행합니다.")
        if plan["phase"] == "step2":
            if coach and coach["round"] < len(coach["hours"]):
                return self._coach_step(plan, plan["job"])
            return self._end(plan, "done", "")
        first, second = plan["hours"]
        if self._has_finished_model(plan["track"], plan["kart"], plan["repeat"], tuple(plan["race"]), data):
            if coach:
                coach["round"] = 1
                return self._follow(plan, "next", coach["hours"][0], "step2", "")
            return self._follow(plan, "next", second, "step2", "")
        if plan.get("extra", 0) < EXTRA_FIRST_STEPS and self._has_saved_model(plan["job"]):
            plan["extra"] = plan.get("extra", 0) + 1
            return self._follow(plan, "continue", first, "step1",
                                f"아직 이 트랙을 완주하지 못해 자동으로 추가 {plan['extra']}라운드(약 {first:g}시간)를 진행합니다.", plan["job"])
        return self._end(plan, "failed",
                         "오래 학습했지만 아직 이 트랙을 완주하지 못했습니다. 초보 AI에게는 난이도가 높은 트랙입니다. "
                         "먼저 쉬운 트랙(예: '빌리지 고가의 질주')으로 연습하거나 '기록 단축' 프리셋으로 더 긴 시간을 배정해 보세요.")

    # ---- 教练带练 ----
    def _say(self, plan, message):
        if plan.get("message") == message:
            return False
        plan.update(message=message, updated=self._now())
        return True

    def _fastest(self, plan, fallback):
        """The plan's training with the fastest race so far: a round that got slower is not built upon."""
        timed = [(self._job_best(name), name) for name in [*plan["jobs"], plan.get("origin")] if name] if self._job_best else []
        timed = [entry for entry in timed if entry[0] is not None]
        return min(timed)[1] if timed else fallback

    def _coach_step(self, plan, analysed):
        """Have the coach read `analysed` and start the plan's next round from what it says."""
        coach = plan["coach"]
        hours = coach["hours"][coach["round"]]
        number = coach["round"] + 1
        state = self._coach_state(analysed) if self._coach_state else {"state": "failed", "error": "패널이 AI 코치에 연결되어 있지 않습니다."}
        kind = state.get("state")
        if kind == "running":
            return self._say(plan, THINKING if plan["jobs"] else THINKING_FIRST)
        if kind == "done" and not state.get("stale"):
            advice = state.get("advice") or {}
            model = f"{analysed}:last" if advice.get("start") == "last" else self._fastest(plan, analysed)
            changes = [f"{entry['label']} {entry['before']:g} → {entry['value']:g}" for entry in advice.get("settings", [])] \
                + [f"{entry['label']} {'켜기' if entry['on'] else '끄기'}" for entry in advice.get("switches", [])]
            coach.update(round=number, asked=None)
            coach["notes"] = [*coach["notes"], {"round": number, "headline": advice.get("headline", ""), "changes": changes,
                                                "from": model, "at": self._now()}][-COACH_NOTES:]
            message = f"{number}라운드가 AI 코치의 계획대로 진행 중입니다: {advice.get('headline', '')}" \
                + (f" (변경: {', '.join(changes)})" if changes else " (설정 변경 없음)")
            return self._follow(plan, "coach", hours, "step2", message, analysed, model)
        if kind == "failed" and coach.get("asked") == analysed:
            # Asked and no answer: the plan goes on as if there were no coach for this round.
            why = str(state.get("error") or "응답 없음").rstrip(".。")
            coach.update(round=number, asked=None)
            coach["notes"] = [*coach["notes"], {"round": number, "headline": "", "changes": [], "failed": why,
                                                "at": self._now()}][-COACH_NOTES:]
            message = f"이번에는 AI 코치에 연결하지 못했습니다({why}). 학습이 지연되지 않도록 {number}라운드는 기존 설정대로 이어서 진행합니다."
            if plan["jobs"]:
                return self._follow(plan, "continue", hours, "step2", message, plan["job"])
            return self._follow(plan, "next", hours, "step2", message)
        # Not asked yet, the panel was restarted while it was thinking, or its answer is older than the last races.
        coach["asked"] = analysed
        if self._coach_ask:
            self._coach_ask(analysed)
        self._say(plan, THINKING if plan["jobs"] else THINKING_FIRST)
        return True

    @staticmethod
    def _unstarted(plan):
        """Hours of the plan's trainings that have not been dispatched yet."""
        coach = plan.get("coach")
        if plan["phase"] == "step1":
            return plan["hours"][1]
        return sum(coach["hours"][coach["round"]:]) if coach else 0.0

    def run_forever(self, interval=10.0):
        while True:
            time.sleep(interval)
            try:
                self.tick()
            except Exception as error:  # keep watching: one bad read of the hub must not strand every plan
                print(f"원클릭 학습 점검 실패: {type(error).__name__}: {error}", flush=True)

    # ---- what the page shows ----
    def view(self, rows):
        """Plans for the overview. `rows` are the panel's job rows by name (hours, planned, best, status…)."""
        with self._lock:
            plans = [dict(plan) for plan in self._plans if not plan.get("dismissed")]
        shown = []
        for plan in plans:
            mine = [rows[name] for name in plan["jobs"] if name in rows]
            current = rows.get(plan["job"]) or {}
            done = sum(float(row.get("hours") or 0) for row in mine)
            # A training that is over counts for what it trained, not for what was planned: one that was
            # stopped or interrupted early must not push the finish time out by the hours it never ran.
            total = sum(float(row.get("planned" if row.get("active") else "hours") or 0) for row in mine)
            if plan["state"] == "running":
                total += self._unstarted(plan)
            coach = plan.get("coach")
            timed = [row for row in mine if row.get("best") is not None]
            best = min((row["best"] for row in timed), default=None)
            best_job = min(timed, key=lambda row: row["best"]).get("name") if timed else None
            shown.append({
                "id": plan["id"], "track": plan["track"], "kart": plan["kart"], "repeat": plan["repeat"],
                "race": plan["race"], "trackName": plan.get("trackName") or plan["track"],
                "kartName": plan.get("kartName") or f"카트 {plan['kart']}",
                "preset": plan["preset"], "state": plan["state"], "phase": plan["phase"],
                "continued": bool(plan.get("continued")), "extra": plan.get("extra", 0),
                "waiting": bool(plan.get("waiting")), "message": plan.get("message", ""),
                "job": plan["job"], "jobs": plan["jobs"], "bestJob": best_job or plan["job"],
                "created": plan["created"], "updated": plan["updated"],
                "doneHours": round(done, 3), "totalHours": round(max(total, done), 3), "best": best,
                "jobHours": current.get("hours"), "jobPlanned": current.get("planned"),
                "jobStatus": current.get("status"), "finishedRace": best is not None,
                "canWatch": bool(timed or current.get("model") or current.get("last")),
                "coach": {"round": coach["round"], "rounds": len(coach["hours"]), "notes": coach["notes"],
                          "thinking": plan["state"] == "running" and bool(coach.get("asked"))} if coach else None,
            })
        return shown


def presets():
    return [{"id": key, "label": value["label"], "note": value["note"], "hours": list(value["hours"]),
             "total": sum(value["hours"]), "default": key == DEFAULT_PRESET} for key, value in PRESETS.items()]
