// Kart generation, rarity and speed-tier metadata shared by task setup.
const TASK_KART_PREVIEW = `<svg class="kartGlyph" viewBox="0 0 96 52" aria-hidden="true"><path d="M8 35h12l7-13h27l8 8h12l9 6v7H62l-5 7H43l-5-7H20l-4 5H8z" fill="currentColor" opacity=".84"/><circle cx="24" cy="41" r="6" fill="none" stroke="currentColor" stroke-width="3.2"/><circle cx="71" cy="41" r="7" fill="none" stroke="currentColor" stroke-width="3.2"/><path d="M34 22h18M51 22l7 8" fill="none" stroke="#0b1016" stroke-width="2.2" opacity=".75"/></svg>`;
// engineGrade is the game's own generation marker: 2 SR, 3 Z7, 4 HT, 5 HT+, 6 9, 7 X, 8 V1, 9 迅, and 1 covers C1..PRO.
// Names are only used for what the catalog lumps together: the C1..PRO split, the SR-R special series, and Z7+.
const KART_GRADE_LABELS = { 9: "12세대 XUN", 8: "11세대 V1", 7: "10세대 X", 6: "9세대 JIU(9)", 5: "8.5세대 HT+", 4: "8세대 HT", 3: "7세대 Z7", 2: "6세대 SR" };
const KART_EARLY_RULES = [
  ["1세대 C1", /(?:^|[^A-Za-z0-9])C1(?:$|[^0-9])/i],
  ["2세대 E2", /(?:^|[^A-Za-z0-9])E2(?:$|[^0-9])/i],
  ["3세대 G3", /(?:^|[^A-Za-z0-9])G3(?:$|[^0-9])/i],
  ["4세대 R4", /(?:^|[^A-Za-z0-9])R4(?:$|[^0-9])/i],
  ["5세대 PRO", /(?:^|[^A-Za-z])Pro(?:$|[^A-Za-z])/i],
];
// Fallback for rows served without grade (older payloads): match order is by specificity.
const KART_GENERATION_RULES = [
  ["SR-R 특수", /SR\s*[-–—]\s*R/i],
  ["12세대 XUN", /(?:^|[\s\-（(·])迅(?:$|[\s\-）)·])/],
  ["11세대 V1", /(?:^|[^A-Za-z0-9])V1(?:$|[^A-Za-z0-9])/],
  ["8.5세대 HT+", /HT\+/i],
  ["8세대 HT", /(?:^|[^A-Za-z])HT(?:$|[^A-Za-z+])/i],
  ["7.5세대 Z7+", /Z7\+/i],
  ["7세대 Z7", /Z7/i],
  ["6세대 SR", /SR/i],
  ["10세대 X", /(?:^|[^A-Za-z0-9-])X(?:$|[^A-Za-z0-9])/i],
  ["9세대 JIU(9)", /(?:^|[^A-Za-z0-9])9(?:$|[^0-9])/],
  ["5세대 PRO", /(?:^|[^A-Za-z])Pro(?:$|[^A-Za-z])/i],
  ["4세대 R4", /(?:^|[^A-Za-z0-9])R4(?:$|[^A-Za-z0-9])/i],
  ["3세대 G3", /(?:^|[^A-Za-z0-9])G3(?:$|[^A-Za-z0-9])/i],
  ["2세대 E2", /(?:^|[^A-Za-z0-9])E2(?:$|[^A-Za-z0-9])/i],
  ["1세대 C1", /(?:^|[^A-Za-z0-9])C1(?:$|[^0-9])/i],
];
const KART_GENERATION_ORDER = ["12세대 XUN", "11세대 V1", "10세대 X", "9세대 JIU(9)", "8.5세대 HT+", "8세대 HT", "7.5세대 Z7+", "7세대 Z7", "6세대 SR", "SR-R 특수", "5세대 PRO", "4세대 R4", "3세대 G3", "2세대 E2", "1세대 C1"];
const KART_CATEGORY_BADGES = { "全部车型": "전", "SR-R 특수": "특", "기타": "기" };
const KART_GENERATION_META = {
  "12세대 XUN": ["XUN", "#ff6b9d"], "11세대 V1": ["V1", "#60a5fa"], "10세대 X": ["X", "#facc15"],
  "9세대 JIU(9)": ["9", "#c084fc"], "8.5세대 HT+": ["HT+", "#22d3ee"], "8세대 HT": ["HT", "#2dd4bf"],
  "7.5세대 Z7+": ["Z7+", "#a3e635"], "7세대 Z7": ["Z7", "#4ade80"], "6세대 SR": ["SR", "#fb923c"],
  "SR-R 특수": ["SR-R", "#fb7185"], "5세대 PRO": ["PRO", "#a78bfa"], "4세대 R4": ["R4", "#38bdf8"],
  "3세대 G3": ["G3", "#f87171"], "2세대 E2": ["E2", "#fdba74"], "1세대 C1": ["C1", "#bef264"],
  "기타": ["기타", "#94a3b8"],
};
// itemTitlePanel / itemNameLabel colors from etc_/itemInfoColorByLevel.xml, keyed by itemTable uniqueLevel.
const KART_RARITY_BARS = {
  0: ["#cacaca", "#15181d"], 1: ["#f84836", "#ffffff"], 2: ["#fedb00", "#1c1600"], 3: ["#e65bf8", "#1c0720"],
  4: ["#cacaca", "#15181d"], 5: ["#59e4d9", "#062522"], 6: ["#ba0000", "#ffffff"], 7: ["#ff8f1a", "#201200"],
};
const KART_RARITY_TEXT = { 0: "#969696", 1: "#e82706", 2: "#ffa71d", 3: "#ff2aff", 4: "#969696", 5: "#0afaf0", 6: "#ffde00", 7: "#ff8f1a" };
function kartRarityLevel(rarity) {
  if (rarity === null || rarity === undefined || rarity === "") return null;
  const level = Number(rarity);
  return Number.isInteger(level) ? level : null;
}
function kartRarityStyle(rarity) {
  const level = kartRarityLevel(rarity);
  return (level === null ? null : KART_RARITY_BARS[level]) || ["#334155", "#e7eef7"];
}
function kartTypeLabel(type) {
  return type === 1 ? "아이템" : type === 2 ? "스피드" : "카트";
}
function kartGeneration(row) {
  const name = row.name || "";
  const grade = Number(row.grade);
  if (Number.isInteger(grade)) {
    if (grade === 1) return KART_EARLY_RULES.find(([, pattern]) => pattern.test(name))?.[0] || "기타";
    if (grade === 2 && /SR\s*[-–—]\s*R/i.test(name)) return "SR-R 특수";
    if (grade === 3 && /Z7\+/i.test(name)) return "7.5세대 Z7+";
    if (KART_GRADE_LABELS[grade]) return KART_GRADE_LABELS[grade];
  }
  return KART_GENERATION_RULES.find(([, pattern]) => pattern.test(name))?.[0] || "기타";
}
function kartGenerationBadge(row) {
  const generation = kartGeneration(row);
  const [label, color] = KART_GENERATION_META[generation] || KART_GENERATION_META["기타"];
  return `<span class="kartGeneration" style="--generation-color:${color}" title="${esc(generation)}">${esc(label)}</span>`;
}
const SPEED_VERSION_LABELS = { "国服": "중섭", "国服复古": "중섭 클래식", "韩服复古": "한섭 클래식" };
const speedVersionLabel = version => SPEED_VERSION_LABELS[version] || version;
const SPEED_TIERS = {
  "国服": [
    { label: "일반", tiers: [["标准", "표준"], ["无限", "무한부스터"], ["真无限", "진 무한부스터"]] },
    { label: "속도 채널", tiers: [["S0", "S0 느림"], ["S1", "S1 보통"], ["S2", "S2 빠름"], ["S3", "S3 매우 빠름"]] },
  ],
  "国服复古": [{ label: "클래식 채널", tiers: [["新手", "루키"], ["初级", "초보"], ["L3", "L3"], ["L2", "L2"], ["L1", "L1"], ["Pro", "Pro"]] }],
  "韩服复古": [{ label: "클래식 채널", tiers: [["新手", "루키"], ["初级", "초보"], ["L3", "L3"], ["L2", "L2"], ["L1", "L1"], ["Pro", "Pro"]] }],
};
// Same kart, no boost: theoretical top-speed ranking, with 国服·标准 = 100%.
const SPEED_RANKING = [
  { version: "韩服复古", tier: "Pro", relative: 141.3 },
  { version: "国服复古", tier: "Pro", relative: 141.1 },
  { version: "国服", tier: "S3", relative: 119.8 },
  { version: "韩服复古", tier: "L1", relative: 119.7 },
  { version: "韩服复古", tier: "L2", relative: 119.3 },
  { version: "国服复古", tier: "L1", relative: 115.2 },
  { version: "国服复古", tier: "L2", relative: 111.0 },
  { version: "韩服复古", tier: "L3", relative: 107.1 },
  { version: "国服复古", tier: "L3", relative: 107.0 },
  { version: "国服", tier: "S2", relative: 105.6 },
  { version: "国服", tier: "标准", relative: 100.0 },
  { version: "国服", tier: "无限", relative: 100.0 },
  { version: "国服复古", tier: "新手", relative: 95.6 },
  { version: "国服复古", tier: "初级", relative: 95.6 },
  { version: "韩服复古", tier: "新手", relative: 95.6 },
  { version: "韩服复古", tier: "初级", relative: 95.6 },
  { version: "国服", tier: "真无限", relative: 94.2 },
  { version: "国服", tier: "S1", relative: 94.2 },
  { version: "国服", tier: "S0", relative: 84.1 },
];
const speedTierValues = version => SPEED_TIERS[version].flatMap(group => group.tiers.map(([value]) => value));
const speedTierEntry = (version, tier) => SPEED_TIERS[version].flatMap(group => group.tiers.map(([value, label]) => ({ value, label, group: group.label }))).find(row => row.value === tier);
const OBSERVATION_GROUPS = [
  { name: "차량 상태", rows: [
    ["전진 속도", "forwardSpeed / 60"],
    ["횡방향 속도", "lateralSpeed / 20"],
    ["수직 속도", "verticalSpeed / 20"],
    ["요 각속도", "yawRate / 3 (±2 클리핑)"],
    ["차체 피치", "전방 벡터 Y 성분 × 2"],
    ["차체 롤", "우측 벡터 Y 성분 × 2"],
    ["조향각", "현재 조향각 × 5"],
    ["드리프트 상태", "드리프트 중 1, 아니면 0"],
    ["드리프트 방향", "드리프트 방향 값"],
    ["드리프트 시간", "driftTime / 2 (최대 2초)"],
    ["슬립각", "slipAngle (±1.5 클리핑)"],
    ["부스터 게이지", "boostGauge (최대 1.5)"],
    ["보유 부스터", "nitro / 2"],
    ["부스터 잔여 시간", "boostTime / 3 (최대 3초)"],
    ["출발 부스터", "physicsState = 1일 때 1"],
    ["벽 충돌", "이전 스텝에서 벽 충돌 시 1"],
    ["순간 부스터", "physicsState = 2일 때 1"],
    ["일반 부스터", "physicsState = 3 또는 4일 때 1"],
    ["듀얼 부스터", "physicsState = 10일 때 1"],
    ["변신 애니메이션", "animationSlot이 2/4/5/6일 때 1"],
    ["인스턴트 게이지", "instantGauge / 용량"],
    ["인스턴트 부스터", "인스턴트 부스터 활성 시 1"],
    ["익시드 활성화", "익시드 존재 및 사용 가능 시 1"],
    ["익시드 충전량", "대기 횟수 / 용량"],
    ["익시드 발동", "익시드 적용 중일 때 1"],
    ["익시드 잔여", "잔여 시간 / 총 지속 시간"],
    ["출발 부스터 창", "경기 시작 100ms 미만일 때 1"],
    ["이전 조향", "직전 액션의 조향 입력"],
    ["이전 가속", "직전 액션의 가속 입력"],
    ["이전 드리프트", "직전 액션의 드리프트 입력"],
    ["이전 부스터", "직전 액션의 부스터 입력"],
    ["이전 익시드", "직전 액션의 exceed 입력"],
    ["체공 상태", "지면 높이 / 5 (점프 힌트 포함)"],
  ]},
  { name: "전방 경로 게이트", rows: Array.from({ length: 5 }, (_, gate) => [
    ["전방 거리", "게이트 전방 거리 / 100 (±4 클리핑)"],
    ["횡방향 거리", "게이트 횡방향 거리 / 100 (±4 클리핑)"],
    ["높이 차", "(게이트 높이 - 차량 높이) / 30 (±2 클리핑)"],
    ["법선 전방", "게이트 법선과 차량 전방 내적"],
    ["법선 횡방향", "게이트 법선과 차량 우측 내적"],
  ].map(([name, detail]) => [`게이트 ${gate + 1} · ${name}`, detail])).flat()},
  { name: "경계 레이캐스트", rows: [
    ...[-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90].map(angle =>
      [`${angle}° 레이 거리`, "충돌 거리 / 80 (±60° 이상 최대 30m)"]),
    ...[-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90].map(angle =>
      [`${angle}° 경계/낙차`, "해당 방향에 도로 없음 또는 낙차 시 1"]),
  ]},
  { name: "결승선 정보", rows: [
    ["마지막 랩", "route.lap이 목표 랩과 같을 때 1"],
    ["결승선 거리", "남은 거리 / 1000 (km)"],
  ]},
];
const OBSERVATION_DIM_COUNT = OBSERVATION_GROUPS.reduce((total, group) => total + group.rows.length, 0);
const PRO_KEY_LABELS = [
  ["전진 (up)", "DrivingAction.Forward"],
  ["후진/브레이크 (down)", "DrivingAction.Reverse"],
  ["좌조향 (left)", "DrivingAction.SteerLeft"],
  ["우조향 (right)", "DrivingAction.SteerRight"],
  ["드리프트 (drift)", "DrivingAction.Drift"],
  ["부스터 (boost)", "DrivingAction.UseItemOrBooster"],
  ["익시드 (exceed)", "DrivingAction.GaugeState"],
];
const PRO_FAR_GATE_STEPS = [6, 8, 10, 13, 16, 20, 25];
const OBSERVATION_GROUPS_137 = [
  ...OBSERVATION_GROUPS,
  {
    name: "물리 키 유지 상태",
    proOnly: true,
    rows: PRO_KEY_LABELS.map(([label, action]) => [
      `키 유지 · ${label}`,
      `현재 스텝에서 ${action} 물리 키를 누르고 있으면 1, 아니면 0`,
    ]),
  },
  {
    name: "물리 키 재입력 쿨다운",
    proOnly: true,
    rows: PRO_KEY_LABELS.map(([label]) => [
      `재입력 쿨다운 · ${label}`,
      `minRepressTicks > 0일 때 repressCooldown / minRepressTicks (0~1, 0 초과 시 재입력 로짓 마스킹)`,
    ]),
  },
  {
    name: "드리프트·부스터·타이어 상세",
    proOnly: true,
    rows: [
      ["드리프트 생명주기 B50", "driftLifecycleB50 / 0.5 (0~1 클리핑)"],
      ["순부 드리프트 생명주기 B44", "physicsState = 2일 때 driftLifecycleB44 / 0.5 (0~1 클리핑), 아니면 0"],
      ["듀얼 부스터 활성 창", "physicsState = 3 또는 4이며 dualBoosterState = 8일 때 1, 아니면 0"],
      ["일반 부스터 경과율", "physicsState = 3 또는 4일 때 1 - stateRemainingMs / normalBoosterTime (0~1), 아니면 0"],
      ["트랙 방향 진행 속도", "alongTrackSpeedMs / 80"],
      ["타이어 그립 엔벨로프", "tireEnvelope (±2 클리핑)"],
    ],
  },
  {
    name: "원거리 경로 게이트 (+6~+25)",
    proOnly: true,
    rows: PRO_FAR_GATE_STEPS.flatMap(step => [
      [`원거리 게이트 +${step} · 전방 거리`, "게이트 전방 거리 / 250 (±4 클리핑)"],
      [`원거리 게이트 +${step} · 횡방향 거리`, "게이트 횡방향 거리 / 250 (±4 클리핑)"],
      [`원거리 게이트 +${step} · 높이 차`, "(게이트 높이 - 차량 높이) / 50 (±2 클리핑)"],
      [`원거리 게이트 +${step} · 법선 전방`, "게이트 법선과 차량 전방 내적"],
      [`원거리 게이트 +${step} · 법선 횡방향`, "게이트 법선과 차량 우측 내적"],
    ]),
  },
];
const OBSERVATION_DIM_COUNT_137 = OBSERVATION_GROUPS_137.reduce((total, group) => total + group.rows.length, 0);
// 16 ms per physics tick. 31.25 Hz (repeat 2) is the trained default; slower
// rhythms make each decision cover more game time and need fewer network calls.
const TASK_FREQUENCIES = [
  { value: "62.5", repeat: 1, label: "62.5 Hz", note: "최고" },
  { value: "31.25", repeat: 2, label: "31.25 Hz", note: "기본" },
  { value: "20.8333", repeat: 3, label: "20.8333 Hz", note: "권장 하한" },
  { value: "15.625", repeat: 4, label: "15.625 Hz", note: "비권장" },
  { value: "7.8125", repeat: 8, label: "7.8125 Hz", note: "비권장" },
  { value: "3.90625", repeat: 16, label: "3.90625 Hz", note: "비권장" },
  { value: "1.953125", repeat: 32, label: "1.953125 Hz", note: "비권장" },
  { value: "0.9765625", repeat: 64, label: "0.9765625 Hz", note: "최저 · 비권장" },
];
const taskFrequencyLabel = row => `${row.label}${row.note ? ` (${row.note})` : ""}`;
const taskFrequency = value => TASK_FREQUENCIES.find(row => row.value === String(value)) || TASK_FREQUENCIES[1];
const taskFrequencyFromRepeat = repeat => (TASK_FREQUENCIES.find(row => row.repeat === Number(repeat)) || TASK_FREQUENCIES[1]).value;
const taskRepeat = value => taskFrequency(value).repeat;
const TASK_DEFAULTS = { mode: "个人", speedVersion: "国服", speedTier: "标准", freq: "31.25" };
function defaultTaskDraft(track = S.track, kart = S.kart) {
  return { track, kart, ...TASK_DEFAULTS };
}
