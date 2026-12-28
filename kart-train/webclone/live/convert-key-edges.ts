// Standalone converter's physics pass, bundled beside the local client's resource files.
import { readFileSync, writeFileSync } from "node:fs";
import { KartEnv, loadWarpConfig } from "./kartenv";
import { encodeAction } from "./action-space";
import { parseTrajectory, driveByEdges, standardProblems, EDGE_KEY, type ReplayEdge } from "./live-trajectory";

const [input, output, durationArg, lapsArg, sourceName, revision] = process.argv.slice(2);
const source = JSON.parse(readFileSync(input!, "utf8").replace(/^\uFEFF/, ""));
const c = source.configuration;
function requireThat(ok: unknown, message: string): asserts ok { if (!ok) throw new Error(message); }
requireThat(c && /^[A-Za-z0-9_-]+$/.test(c.track) && Number.isSafeInteger(c.kart) && c.kart >= 0, "유효한 트랙 또는 카트 정보가 없습니다");
// The record's own tick length, 16 or 8 ms (FINGERING_STANDARD.md, 프레임 길이): the events are driven and written at it, never re-timed.
const tickMs: number = c.physicsFrameMs;
requireThat((tickMs === 16 || tickMs === 8) && c.controlMs === tickMs, "물리 주기와 조작 주기가 동일하게 16 ms 또는 8 ms인 기록만 지원하며, 시간 반올림은 하지 않습니다");
requireThat(c.region === "国服" && c.speed === 7 && c.resourceVersion === "p3553" && c.personalNitro === true &&
  c.startSlot === 0 && c.flyingPet === null && Array.isArray(c.garageParts) && c.garageParts.length === 0,
  "현재 변환은 중국 서버, 속도 7, p3553, 개인전 부스터, 0번 출발 위치, 플라잉 펫 없음, 순정 카트만 지원하며 알 수 없는 설정은 대체하지 않습니다");
requireThat(c.gameRevision === revision, "기록된 게임 소스 버전이 로컬과 일치하지 않아 신뢰할 수 있는 차량 상태를 생성할 수 없습니다");
requireThat(JSON.stringify(source.columns) === JSON.stringify(["milliseconds_since_GO", "DrivingAction", "down_1_or_up_0"]), "지원하지 않는 이벤트 열 정의입니다");
const labels: Record<number,string> = {0:"left",1:"right",2:"forward",3:"brake/reverse",4:"drift",5:"nitro",8:"instant"};
requireThat(Object.entries(labels).every(([id,label]) => source.actionIds?.[id] === label), "키 번호 정의가 일치하지 않습니다");
const about = JSON.parse(readFileSync(`${c.track}-track.json`, "utf8"));
const laps = Number(lapsArg) || about.laps;
requireThat(laps === about.laps, "랩 수가 로컬 타임어택 설정과 일치하지 않습니다");
requireThat(Array.isArray(source.edges) && source.edges.length > 0 && source.edges.length <= 200000, "키 입력 이벤트가 비어 있거나 너무 많습니다");
let previous = -1, edgeCount = 0, pulseCount = 0;
const groups = new Map<number, ReplayEdge[]>();
const sourceHeld = new Map<number, boolean>();
for (const event of source.edges) {
  requireThat(Array.isArray(event) && event.length === 3, "이벤트는 [밀리초, DrivingAction, 0 또는 1] 형식이어야 합니다");
  const [time, action, down] = event;
  requireThat(Number.isSafeInteger(time) && time >= 0 && time % tickMs === 0 && time >= previous &&
    Number.isInteger(action) && Object.hasOwn(EDGE_KEY, action) && (down === 0 || down === 1), `이벤트 시간이 ${tickMs} ms에 정렬되지 않았거나, 순서가 잘못되었거나, 알 수 없는 키가 포함되어 있습니다`);
  requireThat((sourceHeld.get(action) ?? false) !== (down === 1), "중복된 키 누름 또는 뗌 이벤트가 포함되어 있어 웹 입력 큐와의 일치를 보장할 수 없습니다");
  sourceHeld.set(action, down === 1);
  previous = time;
  const group = groups.get(time) ?? [];
  if (group.some(edge => edge.action === action)) pulseCount++;
  group.push({action,down:down === 1}); groups.set(time,group); edgeCount++;
}
const duration = Number(durationArg) || previous + tickMs;
requireThat(Number.isSafeInteger(duration) && duration >= previous && duration % tickMs === 0 && duration <= 3200000, "종료 시간이 유효하지 않거나 마지막 키 입력보다 빠릅니다");
const warpConfig = await loadWarpConfig(`${c.track}-track.1s`, c.track);
const env = new KartEnv({track:`${c.track}-track.1s`,trackId:c.track,param:"practiceV1-param.xml",laps,tickMs,kartItemId:c.kart,speedGrade:c.speed,warpConfig});
requireThat(env.profile.internalId === c.assetName && env.profile.engineGrade === c.engineGrade, "카트 리소스 또는 엔진 등급이 일치하지 않습니다");
const row = (action: number) => {
  const v = env.v, p = v.body.position, u = v.body.linearVelocity;
  return [p.x,p.y,p.z,u.x,u.y,u.z,v.state.boostGauge,v.state.nitro,v.runtime.physicsState,v.runtime.animationSlot,action];
};
env.reset();
const start = row(0);
const tuning = Object.fromEntries(Object.entries(env.v.tuning).filter(([,v]) => typeof v === "boolean" || typeof v === "number" && Number.isFinite(v)));
const environment = {tuning,rules:{shape:{...env.profile.box},clipMs:env.profile.clipMs,visual:{
  autoChargeLowSpeed:env.profile.visual.autoChargeLowSpeed,transformTime:env.profile.visual.transformTime,isTransformAutoCharge:env.profile.visual.isTransformAutoCharge}}};
// Use the exact ordered edge batch rather than collapsing same-tick pulses to held booleans.
const drive = driveByEdges(env), held: any = drive.held;
let activeEdges: ReplayEdge[] = [];
const ticks: any[] = [];
let consumed = 0;
for (let time = 0; time <= duration; time += tickMs) {
  activeEdges = groups.get(time) ?? []; consumed += activeEdges.length;
  drive.edges = activeEdges;
  const result = env.step(held);
  const action = encodeAction([held.left && held.right ? 3 : held.left ? 1 : held.right ? 2 : 0,
    held.up ? 1 : held.down ? 2 : 0, +held.drift, +held.boost, +held.exceed]);
  ticks.push({tick:ticks.length,timeMs:time,action,keys:{...held},edges:activeEdges,state:row(action)});
  if (result.done) break;
}
requireThat(consumed === edgeCount, "모든 이벤트가 재생되기 전에 로컬 경기가 종료되어 잘린 키 입력 기록 출력을 거부합니다");
const measuredMs = env.raceMs ? env.raceMs - tickMs : 0;
const notes = ["차량 상태는 원본 순서 이벤트를 기반으로 로컬 물리 환경에서 생성되었으며, 원본 파일의 실측 궤적이 아닙니다"];
if (measuredMs !== duration) notes.push(`원본 종료 시간 ${duration} ms, 로컬 완주 ${measuredMs || "미완주"} ms`);
const converted = {format:"kart-ai-live-trajectory-v1",source:"converted-key-edges",exportedAt:new Date().toISOString(),
  conversion:{inputFile:sourceName,sourceConfiguration:c,sourceDurationMs:duration,edgeCount,pulseCount,consumedEdges:consumed,
    stateProvenance:"local-physics-simulation",measuredRaceMs:measuredMs,finished:env.done === "finished"},
  environment,race:{trackId:c.track,trackName:about.name,kart:{itemId:c.kart,name:`카트 ${c.kart}`},flyingPet:{equipped:false,itemId:null},
    laps,raceMs:measuredMs || duration,ticks:ticks.length,state:env.done || "recording-ended",notes},
  timing:{tickMs,tickHz:1000/tickMs,repeat:1,decisionMs:tickMs,decisionHz:1000/tickMs,actionGranularity:"per-physics-tick"},start,ticks};
parseTrajectory(converted);
const problems = standardProblems(converted); // the output is a 키 입력 표준 파일 (FINGERING_STANDARD.md), 게임 AI 랭킹용
requireThat(!problems.length, `변환 결과가 키 입력 표준에 맞지 않습니다: ${problems.join('; ')}`);
writeFileSync(output!, JSON.stringify(converted));
console.log(JSON.stringify({output,ticks:ticks.length,edgeCount,pulseCount,consumedEdges:consumed,finished:env.done === "finished",sourceDurationMs:duration,measuredRaceMs:measuredMs,notes}));
