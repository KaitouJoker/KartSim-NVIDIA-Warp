"""Small read-only dashboard served by a training worker.

The dashboard deliberately reads local run files instead of adding another
message to the hub protocol.  A worker can therefore expose its own status
even when the hub is temporarily unreachable.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
try:
    import config
except ImportError:  # downloaded standalone by a worker, where webclone/config.py is absent
    DEFAULT_PORT = int(os.environ.get("KART_WORKER_DASHBOARD_PORT") or 8892)
else:
    DEFAULT_PORT = config.WORKER_DASHBOARD_PORT
STATE_MAX_AGE = 20
UPDATE_INTERVAL = 60
OWNER_CHECK_INTERVAL = 5
# exec() during a hot update retains __name__ == "__main__". Remember whether
# this is a reload before redefining Dashboard, so it cannot start a second
# server on the already occupied port and abort the update halfway through.
_HOT_RELOAD = "Dashboard" in globals()


def local_diagnostics_hint(port):
    return f"학습 PC 본체에서 http://127.0.0.1:{port} 페이지를 열어 내보내세요"


def owner_alive(pid):
    """Report whether the worker that started this page is still running."""
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: the process exists
        try:
            code = ctypes.c_ulong()
            return not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


class _Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second page bind a port that is still in
    # use, so a stale page could keep answering. Fail the bind instead.
    allow_reuse_address = os.name != "nt"


def _number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _read_csv(path):
    try:
        with path.open("r", newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    except (OSError, UnicodeError, csv.Error):
        return []


def _read_config(run, job=None):
    config = {}
    # New workers can provide job arguments even before train.py writes config.
    args = (job or {}).get("args", [])
    for index, arg in enumerate(args):
        if arg.startswith("--"):
            key, sep, value = arg[2:].partition("=")
            config[key.replace("-", "_")] = value if sep else (
                args[index + 1] if index + 1 < len(args) and not args[index + 1].startswith("--") else True)
    try:
        saved = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            config.update(saved)
    except (OSError, ValueError):
        pass
    return config


def _run_details(run, latest, config):
    rounds = int(_number(latest.get("round")) or 0)
    hours = _number(latest.get("hours"))
    fps = _number(latest.get("fps"))
    repeat = _number(config.get("repeat", 2))
    every = int(_number(config.get("eval_every", 20)) or 0)
    try:
        progress_updated = (run / "progress.csv").stat().st_mtime
    except OSError:
        progress_updated = None
    # Read a bounded tail: EVAL is flushed before the race, while the matching
    # CSV row and RACE line are written only after the race completes.
    try:
        with (run / "log.txt").open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 16384))
            tail = stream.read().decode("utf-8", errors="replace")
    except OSError:
        tail = ""
    starts = re.findall(r"^EVAL round=(\d+) starting\s*$", tail, re.MULTILINE)
    evaluating = bool(starts and int(starts[-1]) > rounds)
    if config.get("sim_for"):
        mode = "helper"
    elif (_number(config.get("benchmark_copies")) or 0) > 0:
        mode = "benchmark"
    elif config.get("race"):
        mode = "race"
    else:
        mode = "training"
    next_race = None
    if mode == "training" and every > 0 and rounds > 0 and hours is not None and hours > 0:
        # Same estimate as panel.pace: average elapsed seconds per round.
        next_race = round((every - rounds % every) * hours * 3600 / rounds)
    return {
        "map": config.get("map"), "kart": int(_number(config.get("kart")) or 0),
        "laps": int(_number(config.get("laps")) or 0),
        "rules": _number(config.get("rules")), "mode": mode,
        "speedup": round(fps * repeat * 0.016) if fps is not None and repeat is not None and repeat > 0 else None,
        "next_race_seconds": next_race, "progress_updated": progress_updated,
        "evaluating": evaluating, "eval_every": every,
    }


def _run_summary(run, job=None):
    progress = _read_csv(run / "progress.csv")
    evaluations = []
    best = None
    best_at_hours = None
    last_improvement = None
    for row in progress:
        outcome = (row.get("race_outcome") or "").strip()
        seconds = _number(row.get("race_s"))
        hours = _number(row.get("hours"))
        recorded_best = _number(row.get("best_s"))
        if outcome == "finished" and seconds is not None:
            improved = best is not None and seconds < best - 1e-9
            gain = best - seconds if improved else None
            if best is None or seconds < best:
                best = seconds
                best_at_hours = hours
            if improved:
                last_improvement = {"hours": hours, "gain": gain, "seconds": seconds}
            evaluations.append({"hours": hours, "seconds": seconds, "best": best,
                                "gain": gain, "improved": improved})
        if recorded_best is not None and (best is None or recorded_best < best):
            best, best_at_hours = recorded_best, hours
    latest = progress[-1] if progress else {}
    latest_eval = evaluations[-1] if evaluations else None
    hours_now = _number(latest.get("hours"))
    if hours_now is None and evaluations:
        hours_now = evaluations[-1]["hours"]
    return {
        **_run_details(run, latest, _read_config(run, job)),
        "name": run.name,
        "best": best,
        "last": latest_eval["seconds"] if latest_eval else None,
        "improvement_hours": ((hours_now - last_improvement["hours"])
                              if hours_now is not None and last_improvement and last_improvement["hours"] is not None else None),
        "improvement_gain": last_improvement["gain"] if last_improvement else None,
        "hours": hours_now,
        "fps": _number(latest.get("fps")),
        "round": int(_number(latest.get("round")) or 0),
        "evaluations": evaluations,
        "best_at_hours": best_at_hours,
        "updated": run.stat().st_mtime if run.exists() else None,
    }


def snapshot(folder, trainings=(), port=DEFAULT_PORT):
    """Return JSON-safe state for the worker's local training package."""
    folder = Path(folder)
    active = [training for training in trainings if getattr(training, "job", None) and
              getattr(training, "process", None) is not None]
    rows = []
    for training in active:
        run = Path(training.pack) / "runs" / training.job["name"]
        if run.is_dir():
            rows.append(_run_summary(run, training.job))
    return {"updated": time.time(), "port": port, "runs": rows,
            "active": sorted(row["name"] for row in rows),
            "worker": os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME") or "worker"}


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>학습 진화</title><style>
:root{color-scheme:dark;--bg:#0b1018;--panel:#131b27;--line:#263449;--text:#edf3fb;--muted:#92a1b5;--green:#48d597;--blue:#68b5ff;--orange:#ffbd69}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}main{max-width:1120px;margin:auto;padding:28px 22px 48px}header{display:flex;align-items:end;justify-content:space-between;gap:20px;margin-bottom:24px}h1{font-size:27px;margin:0 0 4px}h2{font-size:17px;margin:0 0 12px}.sub,.muted{color:var(--muted)}.sub{font-size:13px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:25px}.stat,.run{background:var(--panel);border:1px solid var(--line);border-radius:8px}.stat{padding:16px}.label{font-size:12px;color:var(--muted);margin-bottom:7px}.value{font-size:25px;font-weight:700}.green{color:var(--green)}.blue{color:var(--blue)}.orange{color:var(--orange)}.runs{display:grid;gap:14px}.run{padding:17px}.runhead{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px}.runname{font-size:17px;font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.badge{font-size:12px;padding:3px 8px;border-radius:999px;background:#123d31;color:var(--green);white-space:nowrap}.metrics{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}.metric b{display:block;font-size:18px}.metric span{font-size:12px;color:var(--muted)}.metric .gain{font-size:13px;color:var(--green);font-weight:600}.evolution{margin-top:18px}.chartbox{height:250px;position:relative}.chartbox canvas{width:100%;height:100%;display:block}.legend{display:flex;gap:18px;font-size:12px;color:var(--muted);margin-top:4px}.key{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;background:var(--blue)}.key.best{background:var(--green)}.empty{padding:28px;text-align:center;color:var(--muted);border:1px dashed var(--line);border-radius:8px}@media(max-width:760px){main{padding:20px 14px}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.metrics{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}header{display:block}.chartbox{height:210px}}
.mapgroup,.run,.runname{min-width:0}.runs{grid-template-columns:minmax(0,1fr)}.maptitle{font-size:21px;color:var(--blue);margin:8px 0 12px}.comparison{margin-bottom:20px}.comparisonhead{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:13px;color:var(--muted);margin-bottom:10px}.comparisonhead strong{color:var(--green);font-size:17px}.metrics{grid-template-columns:repeat(auto-fit,minmax(135px,1fr))}.countdown b{color:var(--orange)}#status:not(:empty){margin-bottom:18px}@media(max-width:760px){.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body><main><header><div><h1>학습 진화</h1><div class="sub" id="worker">워커 정보 불러오는 중…</div></div><div><button id="diagnostics" type="button">진단 패키지 내보내기</button><div class="sub" id="updated">--</div></div></header><div class="sub orange" id="status" role="status" aria-live="polite"></div><section class="grid" id="summary"></section><h2 id="tasksTitle">현재 진행 중인 작업</h2><section class="runs" id="runs"><div class="empty">학습 기록 불러오는 중…</div></section></main><script>
const $=id=>document.getElementById(id),fmt=(n,d=2)=>n==null?'--':Number(n).toFixed(d),duration=h=>{if(h==null)return'--';let m=Math.max(0,Math.floor(h*60)),s=Math.max(0,Math.floor((h*3600)%60));return m?`${m}분 ${s}초`:`${s}초`},time=v=>{if(v==null)return'--';let n=Math.max(0,Number(v)),m=Math.floor(n/60),s=(n%60).toFixed(2).padStart(5,'0');return`${String(m).padStart(2,'0')}:${s}`};
function stat(label,value,cls=''){return`<div class="stat"><div class="label">${label}</div><div class="value ${cls}">${value}</div></div>`}
function draw(canvas,points){let box=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1,w=Math.max(1,box.width),h=Math.max(1,box.height);canvas.width=w*dpr;canvas.height=h*dpr;let c=canvas.getContext('2d');c.scale(dpr,dpr);let L=52,R=12,T=18,B=34,p=points.filter(x=>Number.isFinite(x.hours)&&Number.isFinite(x.seconds));if(!p.length){c.fillStyle='#92a1b5';c.textAlign='center';c.fillText('첫 타임어택 완료 후 진화 곡선이 표시됩니다',w/2,h/2);return}let minX=Math.min(0,...p.map(x=>x.hours)),maxX=Math.max(...p.map(x=>x.hours)),minY=Math.min(...p.map(x=>x.seconds)),maxY=Math.max(...p.map(x=>x.seconds));if(maxX===minX)maxX=minX+1;if(maxY===minY){minY-=1;maxY+=1}let px=x=>L+(x-minX)/(maxX-minX)*(w-L-R),py=y=>T+(maxY-y)/(maxY-minY)*(h-T-B);c.font='11px system-ui';c.strokeStyle='#263449';c.fillStyle='#92a1b5';c.lineWidth=1;for(let i=0;i<4;i++){let v=minY+(maxY-minY)*i/3,y=py(v);c.beginPath();c.moveTo(L,y);c.lineTo(w-R,y);c.stroke();c.textAlign='right';c.fillText(time(v),L-8,y+4)}for(let i=0;i<4;i++){let v=minX+(maxX-minX)*i/3,x=px(v);c.textAlign='center';c.fillText(`${fmt(v,1)}h`,x,h-9)}c.save();c.beginPath();c.rect(L,T,w-L-R,h-T-B);c.clip();c.strokeStyle='#68b5ff';c.lineWidth=1.5;c.beginPath();p.forEach((q,i)=>i?c.lineTo(px(q.hours),py(q.seconds)):c.moveTo(px(q.hours),py(q.seconds)));c.stroke();p.forEach(q=>{c.fillStyle='#68b5ff';c.beginPath();c.arc(px(q.hours),py(q.seconds),3,0,Math.PI*2);c.fill()});c.strokeStyle='#48d597';c.lineWidth=2.5;c.beginPath();p.forEach((q,i)=>{if(i===0)c.moveTo(px(q.hours),py(q.best));else{c.lineTo(px(q.hours),py(p[i-1].best));c.lineTo(px(q.hours),py(q.best))}});c.stroke();let last=p[p.length-1];c.fillStyle='#48d597';c.beginPath();c.arc(px(last.hours),py(last.best),4,0,Math.PI*2);c.fill();c.restore()}
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let lastState=null,viewState=null;
function countdown(r,d,now=Date.now()){
  if(d.stale)return'상태 확인 대기';
  if(r.mode==='helper')return'시뮬레이션 보조 작업(단독 실전 측정 없음)';
  if(r.mode==='benchmark')return'처리량 테스트(실전 측정 미진행)';
  if(r.mode==='race')return'실전 측정 전용 작업';
  if(r.eval_every===0)return'실전 측정 미예정';
  if(r.progress_updated!=null&&d.observed_at!=null&&d.observed_at-r.progress_updated+(now-d.received_at)/1000>90)return'진행률 업데이트 지연';
  if(r.evaluating)return'실전 측정 중';
  if(!Number.isFinite(r.next_race_seconds)||!Number.isFinite(r.progress_updated))return'학습 진행 대기 중';
  const age=Math.max(0,(d.observed_at??d.updated)-r.progress_updated)+Math.max(0,(now-d.received_at)/1000);
  const remaining=Math.max(0,Math.ceil(r.next_race_seconds-age));
  return remaining?`약 ${remaining}초`:'실전 측정 시작 대기 중';
}
function tickCountdowns(){if(!viewState)return;(viewState.runs||[]).forEach((r,i)=>{const element=$(`countdown${i}`);if(element)element.textContent=countdown(r,viewState)})}
function groupRuns(rows){
  const maps=new Map();
  rows.forEach((r,i)=>{
    const mapKey=r.map||`unknown:${r.name}`;
    if(!maps.has(mapKey))maps.set(mapKey,{name:r.map||'트랙 확인 대기',groups:new Map()});
    const map=maps.get(mapKey),key=JSON.stringify([r.kart??null,r.laps??null,r.rules??null]);
    if(!map.groups.has(key))map.groups.set(key,{kart:r.kart,laps:r.laps,rules:r.rules,runs:[]});
    map.groups.get(key).runs.push({...r,index:i});
  });
  return [...maps.values()];
}
function runCard(r,d){
  const elapsed=r.improvement_hours==null?'향상 기록 없음':`${duration(r.improvement_hours)} 전`;
  const gainText=r.improvement_gain==null?'첫 완주 후 집계 시작':`이전보다 ${fmt(r.improvement_gain,2)}초 단축`;
  return `<article class="run"><div class="runhead"><div class="runname" title="${esc(r.name)}">${esc(r.name)}</div><span class="badge">${d.stale?'상태 확인 대기':r.evaluating?'실전 측정 중':'학습 중'} · ${(r.round||0).toLocaleString()}라운드</span></div><div class="metrics"><div class="metric"><b>${time(r.best)}</b><span>작업 최고 기록</span></div><div class="metric"><b>${time(r.last)}</b><span>최근 기록</span></div><div class="metric"><b>${elapsed}</b><span class="gain">${gainText}</span></div><div class="metric"><b>${duration(r.hours)}</b><span>누적 학습 시간</span></div><div class="metric"><b>${r.fps==null?'--':Math.round(r.fps).toLocaleString()}</b><span>결정/초</span></div><div class="metric"><b>${r.speedup==null?'--':`${r.speedup.toLocaleString()}×`}</b><span title="패널과 동일: 초당 결정 수 × 결정당 게임 시간(초), 모든 병렬 환경 합산">작업 총 시뮬레이션 배속</span></div><div class="metric countdown"><b id="countdown${r.index}">${countdown(r,d)}</b><span>다음 실전 측정까지 · 예상</span></div></div><div class="evolution"><div class="sub">진화 곡선 · 랩 타임이 짧을수록 우수</div><div class="chartbox"><canvas id="chart${r.index}"></canvas></div><div class="legend"><span><i class="key"></i>회차별 기록</span><span><i class="key best"></i>누적 최고 기록</span></div></div></article>`;
}
function render(d){
  const stale=d.stale??(d.updated==null||Date.now()/1000-d.updated>20);
  if(stale&&!(d.runs||[]).length&&lastState)d={...lastState,stale:true,status_error:d.status_error};else d={...d,stale};
  if(!stale)lastState=d;
  d={...d,received_at:Date.now()};viewState=d;
  $('worker').textContent=`${d.worker} · 상태 5초마다 갱신 · 카운트다운 매초 업데이트`;
  $('updated').textContent=d.updated==null?'상태 미수신':`업데이트: ${new Date(d.updated*1000).toLocaleTimeString()}`;
  $('status').textContent=d.stale?(d.status_error?'상태를 일시적으로 읽을 수 없어 업데이트를 기다리는 중입니다. 현재 실행 상태는 확인이 필요합니다.':'상태 업데이트가 지연되어 마지막 기록을 표시합니다. 현재 실행 상태는 확인이 필요합니다.'):'';
  $('tasksTitle').textContent=d.stale?'마지막 기록된 작업':'트랙별 작업 보기';
  const rows=d.runs||[],maps=groupRuns(rows),fps=rows.map(r=>r.fps).filter(Number.isFinite),speeds=rows.map(r=>r.speedup).filter(Number.isFinite);
  $('summary').innerHTML=stat(d.stale?'마지막 기록된 작업':'진행 중인 작업',rows.length,rows.length?'green':'')+stat('트랙 수',new Set(rows.map(r=>r.map).filter(Boolean)).size,'blue')+stat('총 결정/초',fps.length?Math.round(fps.reduce((a,b)=>a+b,0)).toLocaleString():'--','orange')+stat('총 시뮬레이션 배속',speeds.length?`${speeds.reduce((a,b)=>a+b,0).toLocaleString()}×`:'--','green');
  if(!rows.length){$('runs').innerHTML=`<div class="empty">${d.stale?'작업 상태를 확인할 수 없어 업데이트를 기다리는 중…':'현재 진행 중인 작업이 없습니다'}</div>`;return}
  $('runs').innerHTML=maps.map(map=>`<section class="mapgroup"><h2 class="maptitle">${esc(map.name)}</h2>${[...map.groups.values()].map(group=>{
    const best=group.runs.map(r=>r.best).filter(Number.isFinite);
    const label=`${group.kart==null?'카트 확인 대기':group.kart==0?'연습 카트':`카트 ${group.kart}`} · ${group.laps?`${group.laps}랩`:'트랙 기본 랩 수'} · ${group.rules==null?'규칙 확인 대기':`규칙 ${group.rules}`}`;
    return `<div class="comparison"><div class="comparisonhead"><span>${esc(label)}</span><span>작업 ${group.runs.length}개 · 그룹 최고 기록 <strong>${best.length?time(Math.min(...best)):'--'}</strong></span></div><div class="runs">${group.runs.map(r=>runCard(r,d)).join('')}</div></div>`;
  }).join('')}</section>`).join('');
  rows.forEach((r,i)=>draw($(`chart${i}`),r.evaluations||[]));
}
setInterval(tickCountdowns,1000);
let diagnosticBusy=false;async function exportDiagnostics(){if(diagnosticBusy)return;diagnosticBusy=true;const button=$('diagnostics');button.disabled=true;button.textContent='생성 중…';try{let r=await fetch('/diagnostics.zip',{cache:'no-store'});if(!r.ok){const message=await r.text();throw Error(message||'내보내기 실패, 다시 시도해 주세요')}let blob=await r.blob(),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='worker-diagnostics.zip';a.click();URL.revokeObjectURL(url);button.textContent='진단 패키지 다운로드 완료'}catch(error){button.textContent=error.message||'내보내기 실패, 다시 시도해 주세요'}finally{diagnosticBusy=false;setTimeout(()=>{button.disabled=false;button.textContent='진단 패키지 내보내기'},2500)}}$('diagnostics').addEventListener('click',exportDiagnostics);async function refresh(){try{let r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error();render(await r.json())}catch{$('updated').textContent='상태를 일시적으로 읽을 수 없음'}}refresh();setInterval(refresh,5000);window.addEventListener('resize',refresh);
</script></body></html>'''


class _Handler(BaseHTTPRequestHandler):
    dashboard = None

    def log_message(self, *_args):
        pass

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/status":
            self._reply(200, json.dumps(self.dashboard.read_state(), ensure_ascii=False).encode(), "application/json; charset=utf-8")
        elif path == "/diagnostics.zip":
            self.dashboard.send_diagnostics(self)
        elif path in ("/", "/index.html"):
            self._reply(200, PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/health":
            self._reply(200, b"ok", "text/plain; charset=utf-8")
        else:
            self._reply(404, b"not found", "text/plain; charset=utf-8")

    def _reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Dashboard:
    def __init__(self, folder, trainings=(), port=DEFAULT_PORT):
        self.folder = Path(folder)
        self.trainings = trainings
        self.port = port
        self.server = None
        self.thread = None
        self.hub = None
        self.source_digest = hashlib.sha256(Path(__file__).read_bytes()).digest()
        self.diagnostic_lock = threading.Lock()
        self.diagnostic_module = None

    def read_state(self):
        # Uploads and hub requests can block the publisher for longer than
        # STATE_MAX_AGE. An old snapshot means unknown status, not zero tasks.
        # Use getattr so existing dashboard instances can hot-load this change.
        status_error = False
        previous_rows = {row["name"]: row for row in getattr(self, "last_state", {}).get("runs", [])
                         if isinstance(row, dict) and "name" in row}
        try:
            state = json.loads((self.folder / "worker_dashboard_state.json").read_text(encoding="utf-8"))
            if (not isinstance(state, dict) or not isinstance(state.get("runs"), list)
                    or not isinstance(state.get("active"), list)
                    or not math.isfinite(float(state.get("updated")))):
                raise ValueError("invalid dashboard snapshot")
        except (OSError, ValueError, TypeError):
            status_error = True
            state = getattr(self, "last_state", None)
        if state is None:
            state = {"updated": None, "port": self.port, "runs": [], "active": [], "worker": "worker"}
        stale = status_error or time.time() - float(state["updated"]) > STATE_MAX_AGE
        rows = []
        # Enrich in the web process too: already-running worker publishers keep
        # their old Python imports until restarted. Only inspect active names
        # from their snapshot; historical run folders must never become active.
        roots = [self.folder] + sorted(self.folder.glob("slot-*"))
        for row in state["runs"]:
            name = row.get("name", "")
            if stale and name in previous_rows:
                row = {**previous_rows[name], **row}
            if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) and name not in (".", ".."):
                run = next((root / "pack" / "runs" / name for root in roots
                            if (root / "pack" / "runs" / name / "config.json").is_file()), None)
                if run is not None and not stale:
                    try:
                        row = _run_summary(run)
                    except OSError:
                        pass
            rows.append(row)
        self.last_state = {**state, "runs": rows}
        return {**state, "runs": rows, "stale": stale, "status_error": status_error,
                "observed_at": time.time()}

    def _diagnostics(self):
        if self.diagnostic_module is not None:
            return self.diagnostic_module
        try:
            import diagnostics
            self.diagnostic_module = diagnostics
            return diagnostics
        except ImportError:
            pass
        request = urllib.request.Request(self.hub.rstrip("/") + "/diagnostics.py") if self.hub else None
        if request is None:
            raise OSError("진단 모듈을 사용할 수 없습니다: 작업 분배기 주소가 설정되지 않았습니다")
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                source = response.read()
        except (OSError, urllib.error.URLError) as error:
            raise OSError(f"진단 모듈 다운로드 실패: {error}") from error
        destination = self.folder / "diagnostics.py"
        try:
            destination.write_bytes(source)
        except OSError as error:
            raise OSError(f"진단 모듈 저장 실패: {error}") from error
        try:
            spec = importlib.util.spec_from_file_location("worker_diagnostics", destination)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as error:
            raise OSError(f"진단 모듈 로드 실패: {error}") from error
        self.diagnostic_module = module
        return module

    def send_diagnostics(self, handler):
        address = getattr(handler, "client_address", ("127.0.0.1", 0))[0]
        if address not in ("127.0.0.1", "::1"):
            return handler._reply(403, local_diagnostics_hint(self.port).encode(), "text/plain; charset=utf-8")
        if not self.diagnostic_lock.acquire(blocking=False):
            return handler._reply(409, "진단 패키지를 생성 중입니다. 잠시 후 다시 시도해 주세요.".encode(), "text/plain; charset=utf-8")
        try:
            data, name = self._diagnostics().create_worker_archive(self.folder)
        except Exception as error:
            return handler._reply(500, f"진단 패키지를 생성할 수 없습니다: {error}".encode(), "text/plain; charset=utf-8")
        finally:
            self.diagnostic_lock.release()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/zip")
        handler.send_header("Content-Disposition", f'attachment; filename="{name}"')
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def update_once(self):
        if not self.hub:
            return False
        request = urllib.request.Request(self.hub.rstrip("/") + "/worker_dashboard.py")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                source = response.read()
            if not source.startswith(b'"""Small read-only dashboard'):
                return False
            code = compile(source, str(Path(__file__)), "exec")
            digest = hashlib.sha256(source).digest()
            if digest == self.source_digest:
                return False
            exec(code, globals())
            self.__class__ = Dashboard
            self.source_digest = digest
            temporary = self.folder / "worker_dashboard.py.update"
            temporary.write_bytes(source)
            os.replace(temporary, Path(__file__))
            return True
        except (OSError, urllib.error.URLError, SyntaxError, ValueError):
            return False

    def start(self):
        handler = type("WorkerDashboardHandler", (_Handler,), {})
        handler.dashboard = self
        self.server = _Server(("0.0.0.0", self.port), handler)
        self.source_digest = hashlib.sha256(Path(__file__).read_bytes()).digest()
        self.thread = threading.Thread(target=self.server.serve_forever, name="worker-dashboard", daemon=True)
        self.thread.start()
        return self

    def stop(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


if _HOT_RELOAD:
    # Old releases could enter a nested serve() while exec-ing __main__. The
    # surviving HTTP handler then still points at an earlier Dashboard class.
    # Reattach those live handlers so API enrichments reach existing workers.
    for _base_handler in BaseHTTPRequestHandler.__subclasses__():
        if _base_handler.__name__ == "_Handler" and _base_handler.__module__ == __name__:
            for _live_handler in _base_handler.__subclasses__():
                _live_dashboard = getattr(_live_handler, "dashboard", None)
                if _live_dashboard is not None and getattr(_live_dashboard, "server", None) is not None:
                    _live_dashboard.__class__ = Dashboard
                    _live_handler.do_GET = _Handler.do_GET


def serve(hub, folder, port, owner=None):
    dashboard = Dashboard(folder, port=port)
    dashboard.hub = hub
    dashboard.start()
    next_update = time.monotonic() + UPDATE_INTERVAL
    try:
        # Exit with the worker so a stale page never keeps holding the port.
        while owner is None or owner_alive(owner):
            time.sleep(OWNER_CHECK_INTERVAL)
            if time.monotonic() >= next_update:
                dashboard.update_once()
                next_update = time.monotonic() + UPDATE_INTERVAL
    except KeyboardInterrupt:
        pass
    dashboard.stop()


if not _HOT_RELOAD and __name__ == "__main__" and len(sys.argv) in (5, 6) and sys.argv[1] == "--serve":
    serve(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) == 6 else None)

