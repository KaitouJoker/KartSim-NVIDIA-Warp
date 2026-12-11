import { formatTime, isPermanent } from '../utils/time'

// The admin API client. The session token lives only in this module (no
// localStorage, sessionStorage or cookies), like the old console: reloading
// the page signs the admin out.

let token: string | null = null
let unauthorized: ((message: string) => void) | null = null

export function setToken(value: string | null): void {
  token = value
}

export function hasToken(): boolean {
  return token !== null
}

/**
 * Registers what happens when an API call answers 401, or 403
 * ADMIN_REQUIRED (the admin flag was taken away): back to login.
 */
export function onUnauthorized(handler: (message: string) => void): void {
  unauthorized = handler
}

const messages: Record<string, string> = {
  NETWORK: '데이터 서비스에 연결할 수 없습니다',
  TRANSLATION_KEY_REQUIRED: '먼저 DeepSeek API Key를 입력하고 저장해 주세요',
  TRANSLATION_UNAVAILABLE: '번역 서비스를 사용할 수 없습니다. API 키, 계정 잔액 및 모델을 확인하거나 잠시 후 다시 시도해 주세요',
  INVALID_CREDENTIALS: '아이디 또는 비밀번호가 올바르지 않습니다',
  TOO_MANY_ATTEMPTS: '시도 횟수가 너무 많습니다. 잠시 후 다시 시도해 주세요',
  LOGIN_REQUIRED: '로그인이 만료되었습니다. 다시 로그인해 주세요',
  SESSION_REPLACED: '다른 곳에서 이 계정으로 로그인했습니다. 다시 로그인해 주세요',
  ADMIN_REQUIRED: '관리자 계정이 아닙니다',
  ACCOUNT_BANNED: '정지된 계정입니다',
  ACCOUNT_NOT_FOUND: '계정이 존재하지 않습니다',
  INVALID_ACCOUNT_ID: '유효하지 않은 계정 ID입니다',
  INVALID_GRANT: '유형 또는 수량이 올바르지 않습니다(수량은 0이 될 수 없으며 절댓값 10억 이하)',
  INVALID_NOTE: '비고를 입력해 주세요(최대 200자)',
  INVALID_QUERY: '검색 조건이 올바르지 않습니다(검색어 최대 64자, 지원하지 않는 정렬 또는 필터 필드)',
  INSUFFICIENT_FUNDS: '잔액이 부족합니다. 차감 후 음수가 될 수 없습니다',
  INSUFFICIENT_EXP: '경험치가 부족합니다. 차감 후 음수가 될 수 없습니다',
  BALANCE_LIMIT: '잔액이 상한을 초과했습니다',
  REQUEST_ID_CONFLICT: '이미 다른 지급에 사용된 요청 ID입니다. 다시 제출해 주세요',
  INVALID_REQUEST_ID: '유효하지 않은 요청 ID입니다. 다시 제출해 주세요',
  SERVER_BUSY: '서버가 혼잡합니다. 잠시 후 다시 시도해 주세요',
  DATA_SERVICE_UNAVAILABLE: '데이터 서비스를 일시적으로 사용할 수 없습니다',
  INTERNAL_ERROR: '서버 내부 오류',
  INVALID_ACTIVITY: '유효하지 않은 이벤트입니다',
  INVALID_ECONOMY_SETTINGS: '금액이 올바르지 않습니다(각 항목 0~1,000,000,000 사이의 정수)',
  INVALID_REQUEST: '설정이 올바르지 않습니다(종료 시간은 시작 시간 이후여야 하며, 일일 아이템은 등록된 아이템이어야 하고 수량 1~1000, 최대 8종)',
  INVALID_GIFT: '선물 설정이 올바르지 않습니다(등록된 아이템, 수량 1~1000000, 기간 0~3650일, 설명 최대 60자)',
  INVALID_NOTICE: '공지 내용이 올바르지 않습니다(제목 1~40자, 내용 1~400자, 종료 시간은 시작 시간 이후)',
  INVALID_NOTICE_ID: '유효하지 않은 공지 ID입니다',
  INVALID_FEATURED: '리그 리플레이 정보가 올바르지 않습니다(제목 1~60자, 설명 최대 200자)',
  FEATURED_NOT_FOUND: '해당 리그 리플레이가 존재하지 않거나 삭제되었습니다',
  REPLAY_NOT_FOUND: '해당 랭킹 리플레이가 존재하지 않습니다(상위 10위권에서 밀려났을 수 있습니다)',
  INVALID_TRACK: '유효하지 않은 트랙입니다',
  TRACK_NOT_FOUND: '맵이 존재하지 않습니다. 맵 목록을 새로고침한 후 다시 시도해 주세요',
  TRACK_THEME_NOT_FOUND: '맵 테마가 존재하지 않습니다. 맵 목록을 새로고침한 후 다시 시도해 주세요',
  INVALID_TRACK_SETTINGS: '맵 활성화 설정이 올바르지 않습니다',
  VEHICLE_NOT_FOUND: '카트가 존재하지 않습니다. 카트 목록을 새로고침한 후 다시 시도해 주세요',
  VEHICLE_CATEGORY_NOT_FOUND: '카트 분류가 존재하지 않습니다. 카트 목록을 새로고침한 후 다시 시도해 주세요',
  INVALID_VEHICLE_SETTINGS: '카트 활성화 설정이 올바르지 않습니다',
  INVALID_VEHICLE_DETAILS: '카트 데이터가 올바르지 않습니다. 필드 형식, 수치 범위 및 최소/최대 기간을 확인해 주세요',
  VEHICLE_DETAILS_CONFLICT: '다른 관리자가 카트 데이터를 수정했거나 원본 데이터가 갱신되었습니다. 다시 불러온 후 저장해 주세요',
  VEHICLE_DISABLED: '비활성화된 카트입니다. 다른 카트로 변경해 주세요',
  NOTICE_NOT_FOUND: '공지가 존재하지 않거나 삭제되었습니다',
  NICKNAME_TAKEN: '이미 사용 중인 닉네임입니다',
  INVALID_NICKNAME: '닉네임이 올바르지 않습니다(1~16자, 앞뒤 공백 불가, < > 및 제어 문자 불가)',
  INVALID_ACCOUNT_FIELD: '계정 정보가 올바르지 않습니다(닉네임 1~16자, 비밀번호 8~128자, 정지 사유 최대 200자이며 줄바꿈·제어 문자 불가)',
  INVALID_ACCOUNT_FIELDS: '계정 정보가 올바르지 않습니다(닉네임 1~16자, 비밀번호 8~128자, 정지 사유 최대 200자이며 줄바꿈·제어 문자 불가)',
  CANNOT_MODIFY_SELF: '본인 계정에는 이 작업을 수행할 수 없습니다(관리자 해제, 정지 또는 강제 퇴장)',
  PROTECTED_ADMIN: 'KART_ADMIN_USERNAMES에 지정된 최고 관리자 계정은 본인만 수정할 수 있습니다',
  CLUB_NOT_FOUND: '클럽이 존재하지 않습니다',
  REQUEST_TOO_LARGE: '요청 내용이 너무 큽니다',
  INVALID_NODE: '노드 정보가 올바르지 않습니다(이름 1~32자, 노드 ID는 영문자·숫자·-·_만 가능, 외부 주소는 http(s)://호스트[:포트] 형식, 비고 최대 200자)',
  NODE_EXISTS: '이미 존재하는 노드 ID입니다',
  INVALID_CITY_SERVER: '카트 시티 서버 설정이 올바르지 않습니다(노드를 선택하거나 자동을 선택해 주세요)',
  NODE_NOT_FOUND: '노드가 존재하지 않거나 삭제되었습니다',
  MAP_NOT_FOUND: '맵이 존재하지 않거나 삭제되었습니다',
  INVALID_LOBBY_PROMOS: '홍보 설정이 올바르지 않습니다(캐러셀 최대 8장 및 각 항목 이미지 필수, 간격 2~60초, 링크는 http(s):// URL 또는 /로 시작하는 경로, 제목 최대 40자)',
  INVALID_PROMO_IMAGE: '이미지가 올바르지 않습니다(PNG, JPEG, GIF, WebP만 지원, 가로·세로 최대 4096픽셀)',
  PROMO_IMAGE_TOO_LARGE: '이미지가 너무 큽니다(최대 4 MB)',
  PROMO_IMAGE_NOT_FOUND: '이미지가 존재하지 않거나 정리되었습니다. 다시 업로드해 주세요',
  PROMO_IMAGE_LIMIT: '이미지 라이브러리가 가득 찼습니다(100장). 잠시 후 다시 시도해 주세요',
  NOT_FOUND: 'API가 존재하지 않습니다(데이터 서비스 버전이 오래되었을 수 있습니다)',
  METHOD_NOT_ALLOWED: '지원하지 않는 요청 메서드입니다',
  HTTP_401: '로그인이 만료되었습니다. 다시 로그인해 주세요',
  HTTP_403: '권한이 없습니다',
  HTTP_404: 'API가 존재하지 않습니다(데이터 서비스 버전이 오래되었을 수 있습니다)',
  HTTP_502: '데이터 서비스를 일시적으로 사용할 수 없습니다',
  HTTP_503: '데이터 서비스를 일시적으로 사용할 수 없습니다',
  HTTP_504: '데이터 서비스 응답 시간이 초과되었습니다',
}

/** The Korean message of an error code. */
export function describe(code: string): string {
  return messages[code] ?? `요청 실패 (${code})`
}

export class ApiError extends Error {
  readonly code: string
  readonly status: number
  readonly data: Record<string, unknown> | null

  constructor(code: string, status: number, data: Record<string, unknown> | null, message = describe(code)) {
    super(message)
    this.name = 'ApiError'
    this.code = code
    this.status = status
    this.data = data
  }
}

/** The message to show for any thrown value. */
export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message
  return String(error)
}

export type QueryValue = string | number | boolean | null | undefined
export type Query = Record<string, QueryValue>

/** ?a=1&b=x from the set values; false, null, undefined and '' are left out, true is 1. */
export function buildQuery(query?: Query): string {
  if (!query) return ''
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null || value === false || value === '') continue
    params.set(key, value === true ? '1' : String(value))
  }
  const text = params.toString()
  return text ? '?' + text : ''
}

export interface CallOptions {
  /**
   * false: a 401 or 403 ADMIN_REQUIRED is an ordinary error and does not
   * sign the admin out (the login itself).
   */
  auth?: boolean
}

/** Ends a session the console gives up on; failures do not matter. */
function dropSession(stale: string): void {
  void fetch('/multiplayer/auth/logout', {
    method: 'POST',
    headers: { Accept: 'application/json', Authorization: 'Bearer ' + stale },
    cache: 'no-store',
    credentials: 'omit',
  }).catch(() => {})
}

function bannedMessage(data: Record<string, unknown> | null): string {
  let text = describe('ACCOUNT_BANNED')
  const until = typeof data?.until === 'number' ? data.until : 0
  const reason = typeof data?.reason === 'string' ? data.reason : ''
  const details: string[] = []
  // A ban to 2099 or later is 영구, as in the account list and the game client.
  if (until) details.push(isPermanent(until) ? '영구' : `${formatTime(until)}까지`)
  if (reason) details.push('사유: ' + reason)
  if (details.length) text += ' (' + details.join(', ') + ')'
  return text
}

export async function call<T>(method: string, path: string, body?: unknown, options: CallOptions = {}): Promise<T> {
  const headers: Record<string, string> = { Accept: 'application/json' }
  if (token) headers['Authorization'] = 'Bearer ' + token
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  let response: Response
  try {
    response = await fetch(path, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: 'no-store',
      credentials: 'omit',
    })
  } catch {
    throw new ApiError('NETWORK', 0, null)
  }
  let data: unknown = null
  try {
    data = await response.json()
  } catch {
    data = null
  }
  if (!response.ok) throw failure(response, data, options)
  return data as T
}

/** The error of a failed response whose body (JSON or null) is data. */
function failure(response: Response, data: unknown, options: CallOptions): ApiError {
  const record = data && typeof data === 'object' ? (data as Record<string, unknown>) : null
  const code = typeof record?.error === 'string' ? record.error : 'HTTP_' + response.status
  const error = code === 'ACCOUNT_BANNED'
    ? new ApiError(code, response.status, record, bannedMessage(record))
    : new ApiError(code, response.status, record)
  // A 401 means the session is gone; a 403 ADMIN_REQUIRED means another
  // admin took this account's admin flag mid-session. Either way the
  // console goes back to login (the 403's session is still live, so it
  // is ended too).
  const revoked = response.status === 403 && code === 'ADMIN_REQUIRED'
  if ((response.status === 401 || revoked) && options.auth !== false && token) {
    if (revoked) dropSession(token)
    token = null
    unauthorized?.(error.message)
  }
  return error
}

/**
 * A picture the API serves only to an admin session (a map's card), as a
 * data: URL: an <img> cannot send the Authorization header, and the page's
 * CSP allows data: images but not blob: ones. The browser may cache the
 * answer (the server marks it private).
 */
export async function fetchPicture(path: string): Promise<string> {
  const headers: Record<string, string> = {}
  if (token) headers['Authorization'] = 'Bearer ' + token
  let response: Response
  try {
    response = await fetch(path, { headers, credentials: 'omit' })
  } catch {
    throw new ApiError('NETWORK', 0, null)
  }
  if (!response.ok) {
    let data: unknown = null
    try {
      data = await response.json()
    } catch {
      data = null
    }
    throw failure(response, data, {})
  }
  let blob: Blob
  try {
    blob = await response.blob()
  } catch {
    throw new ApiError('NETWORK', 0, null)
  }
  return await new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(new ApiError('NETWORK', 0, null))
    reader.readAsDataURL(blob)
  })
}

/**
 * POSTs a file as the request body (its own Content-Type) and reads the
 * JSON answer, like call.
 */
export async function upload<T>(path: string, file: Blob): Promise<T> {
  const headers: Record<string, string> = { Accept: 'application/json' }
  if (token) headers['Authorization'] = 'Bearer ' + token
  headers['Content-Type'] = file.type || 'application/octet-stream'
  let response: Response
  try {
    response = await fetch(path, { method: 'POST', headers, body: file, cache: 'no-store', credentials: 'omit' })
  } catch {
    throw new ApiError('NETWORK', 0, null)
  }
  let data: unknown = null
  try {
    data = await response.json()
  } catch {
    data = null
  }
  if (!response.ok) throw failure(response, data, {})
  return data as T
}

export const api = {
  get: <T>(path: string, query?: Query) => call<T>('GET', path + buildQuery(query)),
  post: <T>(path: string, body?: unknown) => call<T>('POST', path, body),
  put: <T>(path: string, body?: unknown) => call<T>('PUT', path, body),
  patch: <T>(path: string, body?: unknown) => call<T>('PATCH', path, body),
  del: <T>(path: string) => call<T>('DELETE', path),
}
