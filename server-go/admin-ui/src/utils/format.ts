// Display helpers: numbers with thousands separators, "—" for missing
// values, and Korean labels of the API's enum values.

const numbers = new Intl.NumberFormat('ko-KR')

/** 1,234,567; "—" for null/undefined/''. */
export function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return numbers.format(value)
}

const heap = new Intl.NumberFormat('ko-KR', { minimumFractionDigits: 1, maximumFractionDigits: 1 })

/** A heap size in MB with one decimal ("0.6 MB"); "—" when missing. */
export function formatHeap(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return `${heap.format(value)} MB`
}

/** +1,234 / -1,234. */
export function formatSigned(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return (value > 0 ? '+' : '') + numbers.format(value)
}

/** The value, or "—" when empty. */
export function text(value: unknown): string {
  if (value === null || value === undefined || value === '') return '—'
  return String(value)
}

export const currencyNames: Record<string, string> = { coupon: '쿠폰', lucci: '루찌', koin: 'K코인', exp: '경험치' }

export function currencyName(currency: string | null | undefined): string {
  return currency ? currencyNames[currency] ?? currency : '—'
}

export type TagType = 'primary' | 'success' | 'info' | 'warning' | 'danger'

export const currencyTags: Record<string, TagType> = { coupon: 'warning', lucci: 'success', koin: 'primary', exp: 'info' }

export const currencyOptions = [
  { value: 'coupon', label: '쿠폰' },
  { value: 'lucci', label: '루찌' },
  { value: 'koin', label: 'K코인' },
  { value: 'exp', label: '경험치' },
]

/** Ledger reasons (wallet_ledger.reason / exp_ledger.reason). */
export const reasonNames: Record<string, string> = {
  starter: '신규 패키지',
  race: '경기 보상',
  racebonus: '경기 보너스',
  shopclaim: '상점 수령',
  levelup: '레벨업 보상',
  timeattack: '타임어택 보상',
  purchase: '상점 구매',
  admin: '관리자 지급',
  lottery: '뽑기',
  lotterydaily: '일일 무료 아이템',
  clubcreate: '클럽 생성',
  clubdonate: '클럽 기부',
  clubwelfare: '클럽 복지',
  dictionary: '아이템 도감',
  expedition: '카트 탐험대',
  license: '라이선스 시험',
  rewardbox: '보상함',
  cityfuel: '카트 시티 주유',
  cityrescue: '긴급 견인',
}

export function reasonName(reason: string | null | undefined): string {
  return reason ? reasonNames[reason] ?? reason : '—'
}

export const reasonOptions = Object.entries(reasonNames).map(([value, label]) => ({ value, label: `${label} (${value})` }))

/** Inventory sources. */
const sourceNames: Record<string, string> = {
  starter: '신규 패키지',
  shop: '상점',
  pack: '패키지',
  daily: '일일 무료',
  lottery: '뽑기/상자',
  license: '라이선스 시험',
  expedition: '카트 탐험대',
  rewardbox: '보상함',
  admin: '관리자',
  quest: '퀘스트',
  club: '클럽',
}

export function sourceName(source: string | null | undefined): string {
  return source ? sourceNames[source] ?? source : '—'
}

export const gameplayNames: Record<string, string> = {
  ordinary: '스피드',
  grip: '그립',
  shadow: '고스트',
  roadblock: '블로킹',
  lte: 'LTE',
  giant: '자이언트',
  rp: 'RP',
  item: '아이템',
  brawl: '50인 난투',
}

export function gameplayName(gameplay: string | null | undefined): string {
  return gameplay ? gameplayNames[gameplay] ?? gameplay : '—'
}

export const gameplayOptions = Object.entries(gameplayNames).map(([value, label]) => ({ value, label }))

export const loginKindNames: Record<string, string> = { login: '로그인', register: '회원가입', resume: '자동 로그인' }

export function loginKindName(kind: string | null | undefined): string {
  return kind ? loginKindNames[kind] ?? kind : '—'
}

export const loginKindOptions = Object.entries(loginKindNames).map(([value, label]) => ({ value, label }))

const loginKindTags: Record<string, TagType> = { register: 'success', login: 'info', resume: 'primary' }

export function loginKindTag(kind: string | null | undefined): TagType {
  return (kind && loginKindTags[kind]) || 'info'
}

/** The anti-cheat checks (ANTICHEAT.md 2). */
export const antiCheatChecks: Record<string, string> = {
  TELEPORT: '좌표 순간이동',
  SPEED: '이동 속도 이상',
  CLOCK: '클럭 가속',
  PROGRESS: '트랙 진행도 이상',
  LAP: '랩 수 이상',
  FINISH_TIME: '완주 시간 이상',
  FINISH_EARLY: '미완주 상태에서 완주',
  FINISH_FAST: '비정상적 빠른 완주',
  CUBE_RATE: '아이템 박스 과속 획득',
  BAD_FRAME: '유효하지 않은 모션 프레임 형식',
}

export function antiCheatCheck(code: string | null | undefined): string {
  return (code && antiCheatChecks[code]) || text(code)
}

export const antiCheatCheckOptions = Object.entries(antiCheatChecks).map(([value, label]) => ({ value, label }))

export const antiCheatActions: Record<string, { label: string; type: TagType }> = {
  kick: { label: '퇴장됨', type: 'danger' },
  log: { label: '기록만 함', type: 'warning' },
}

export const antiCheatActionOptions = Object.entries(antiCheatActions).map(([value, { label }]) => ({ value, label }))

export function antiCheatAction(action: string | null | undefined): { label: string; type: TagType } {
  return (action && antiCheatActions[action]) || { label: text(action), type: 'info' }
}

export const drawKindNames: Record<string, string> = { treasure: '보물찾기', gacha: '프리미엄 뽑기' }

export function drawKindName(kind: string | null | undefined): string {
  return kind ? drawKindNames[kind] ?? kind : '—'
}

const clubGrades: Record<string, string> = { '1': '클럽장', '2': '운영진', '3': '우수 멤버', '4': '멤버' }

export function clubGradeName(grade: number | string | null | undefined): string {
  if (grade === null || grade === undefined || grade === '') return '—'
  return clubGrades[String(grade)] ?? String(grade)
}

/** ClubRow.state. */
export const clubStates: Record<string, { label: string; type: TagType }> = {
  active: { label: '정상', type: 'success' },
  breaking: { label: '해산 중', type: 'warning' },
  disbanded: { label: '해산됨', type: 'danger' },
}

export const clubStateOptions = Object.entries(clubStates).map(([value, { label }]) => ({ value, label }))

export function clubState(state: string | null | undefined): { label: string; type: TagType } {
  return (state && clubStates[state]) || { label: state || '—', type: 'info' }
}

/** License levels (라이선스: baseStringBag licenseLevel1..6); 0 is none. */
const licenseLevels: Record<string, string> = { '0': '없음', '1': '초보', '2': '초급', '3': 'L3', '4': 'L2', '5': 'L1', '6': 'PRO' }

export function licenseLevelName(level: number | null | undefined): string {
  if (level === null || level === undefined) return '—'
  return licenseLevels[String(level)] ?? `등급 ${level}`
}

/** Reward box sources (rewardMajorType). */
export const rewardBoxSources: Record<string, { label: string; type: TagType }> = {
  quest: { label: '퀘스트', type: 'primary' },
  club: { label: '클럽', type: 'success' },
  admin: { label: '관리자', type: 'warning' },
}

export const rewardBoxSourceOptions = Object.entries(rewardBoxSources).map(([value, { label }]) => ({ value, label }))

export function rewardBoxSource(source: string | null | undefined): { label: string; type: TagType } {
  return (source && rewardBoxSources[source]) || { label: source || '—', type: 'info' }
}

/** RewardBoxRow.state. */
export const rewardBoxStates: Record<string, { label: string; type: TagType }> = {
  unclaimed: { label: '미수령', type: 'warning' },
  claimed: { label: '수령 완료', type: 'success' },
  expired: { label: '만료됨', type: 'info' },
}

export const rewardBoxStateOptions = Object.entries(rewardBoxStates).map(([value, { label }]) => ({ value, label }))

export function rewardBoxState(state: string | null | undefined): { label: string; type: TagType } {
  return (state && rewardBoxStates[state]) || { label: state || '—', type: 'info' }
}

/** MapRow.hidden as a state (the list's state filter: public, hidden). */
export const mapStates: Record<string, { label: string; type: TagType }> = {
  public: { label: '공개', type: 'success' },
  hidden: { label: '숨김', type: 'info' },
}

export const mapStateOptions = Object.entries(mapStates).map(([value, { label }]) => ({ value, label }))

export function mapState(hidden: boolean): { label: string; type: TagType } {
  return mapStates[hidden ? 'hidden' : 'public']!
}

/** Map themes, as the map editor names them (client/src/mapeditor/source-tracks.ts THEME_TITLES). */
const themeNames: Record<string, string> = {
  village: '빌리지', forest: '포레스트', desert: '사막', ice: '아이스', tomb: '공동묘지', mine: '광산',
  northeu: '노르테유', factory: '팩토리', pirate: '해적', fairy: '동화', moonhill: '문힐시티',
  gold: '황금문명', china: '차이나', castle: '대저택', nymph: '님프', mechanic: '메카닉',
  xyy: '시양양', wkc: 'WKC', brodi: '브로디', park: '놀이공원', beach: '비치',
  transFormer: '트랜스포머', jurassic: '쥐라기', world: '월드', nemo: '네모',
  sword: '도검', god: '신화', abyss: '어비스', camelot: '카멜롯', olympos: '올림포스',
  korea: '코리아', mabi: '마비노기', maple: '메이플스토리', fengshen: '봉신', steam: '스팀',
}

/** A theme's Korean name; the id itself when unknown. */
export function themeName(theme: string | null | undefined): string {
  return theme ? themeNames[theme] ?? theme : '—'
}

/** 1–5 stars, as the game shows a track's difficulty. */
export function difficultyStars(level: number | null | undefined): string {
  const stars = Math.max(0, Math.min(5, Math.round(level ?? 0)))
  return stars ? '★'.repeat(stars) + '☆'.repeat(5 - stars) : '—'
}

/** 812 KB / 3.4 MB. */
export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return '—'
  if (bytes < 1024 * 1024) return `${numbers.format(Math.ceil(bytes / 1024))} KB`
  return `${heap.format(bytes / (1024 * 1024))} MB`
}

/** A short "Chrome 140 · Windows" from a user agent ("—" when empty). */
export function userAgentSummary(ua: string | null | undefined): string {
  if (!ua) return '—'
  const browsers: [RegExp, string][] = [
    [/MicroMessenger\/([\d.]+)/, '위챗'],
    [/Edg(?:e|A|iOS)?\/(\d+)/, 'Edge'],
    [/OPR\/(\d+)/, 'Opera'],
    [/Firefox\/(\d+)/, 'Firefox'],
    [/FxiOS\/(\d+)/, 'Firefox'],
    [/CriOS\/(\d+)/, 'Chrome'],
    [/Chrome\/(\d+)/, 'Chrome'],
    [/Version\/(\d+)[\d.]* .*Safari\//, 'Safari'],
  ]
  let browser = ''
  for (const [pattern, name] of browsers) {
    const match = pattern.exec(ua)
    if (match) {
      browser = name === '위챗' ? name : `${name} ${match[1]}`
      break
    }
  }
  let os = ''
  if (/Windows/.test(ua)) os = 'Windows'
  else if (/iPhone|iPad|iPod/.test(ua)) os = 'iOS'
  else if (/Android/.test(ua)) os = 'Android'
  else if (/Mac OS X|Macintosh/.test(ua)) os = 'macOS'
  else if (/CrOS/.test(ua)) os = 'ChromeOS'
  else if (/Linux/.test(ua)) os = 'Linux'
  const summary = [browser, os].filter(Boolean).join(' · ')
  return summary || ua.slice(0, 40)
}

/** A display name "닉네임 (아이디)", falling back to whichever exists. */
export function accountLabel(nickname: string | null | undefined, username: string | null | undefined): string {
  if (nickname && username) return `${nickname} (${username})`
  return nickname || username || '—'
}

/** How a 카트 시티 node was chosen (NodeChoice.rule, CityServer.next.rule). */
export const cityRuleLabels: Record<string, string> = {
  setting: '관리자 지정',
  crowd: '시티 인원이 가장 많은 노드',
  last: '시티가 비어 있어 직전 입장 플레이어 노드 따라가기',
  latency: '시티가 비어 있어 입장 플레이어 지연 시간 기준 선택(미측정 시 최소 부하 노드)',
}

/** Why the 카트 시티 node set in the console could not take a player. */
export const cityExcludedLabels: Record<string, string> = {
  offline: '오프라인',
  protocol: '프로토콜 버전 불일치',
  full: '정원 초과',
}
