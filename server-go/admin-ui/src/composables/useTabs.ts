import { computed, inject, onBeforeUnmount, onMounted, provide, ref, type ComputedRef, type InjectionKey, type Ref } from 'vue'

// The console's tabs: which one is active (synced with location.hash) and
// what the header's 새로고침 button does for each.

export interface TabDefinition {
  name: string
  label: string
}

export const TABS: TabDefinition[] = [
  { name: 'overview', label: '개요' },
  { name: 'users', label: '사용자 관리' },
  { name: 'tracks', label: '맵 관리' },
  { name: 'vehicles', label: '카트 관리' },
  { name: 'logins', label: '로그인 기록' },
  { name: 'anti-cheat', label: '안티치트 기록' },
  { name: 'online', label: '접속 중인 플레이어' },
  { name: 'nodes', label: '서버 노드' },
  { name: 'ledger', label: '재화 내역' },
  { name: 'grants', label: '지급 기록' },
  { name: 'races', label: '경기 기록' },
  { name: 'purchases', label: '구매 기록' },
  { name: 'draws', label: '뽑기 및 상자' },
  { name: 'clubs', label: '클럽' },
  { name: 'lottery', label: '뽑기 이벤트' },
  { name: 'economy', label: '경제 설정' },
  { name: 'translation', label: 'AI 채팅 번역' },
  { name: 'lobby-promos', label: '로비 홍보' },
  { name: 'reward-box', label: '보상함' },
  { name: 'notices', label: '공지사항' },
  { name: 'replays', label: '리그 리플레이' },
  { name: 'maps', label: '커스텀 맵' },
  { name: 'invites', label: '초대 코드' },
]

interface TabContext {
  active: Ref<string>
  refreshers: Map<string, () => void>
}

const key: InjectionKey<TabContext> = Symbol('tabs')

function hashTab(): string {
  const name = decodeURIComponent(location.hash.replace(/^#/, ''))
  return TABS.some((tab) => tab.name === name) ? name : TABS[0]!.name
}

/** Provides the tab state to the console's views; call once in the layout. */
export function provideTabs() {
  const active = ref(hashTab())
  const refreshers = new Map<string, () => void>()
  provide(key, { active, refreshers })

  const onHash = () => {
    active.value = hashTab()
  }
  onMounted(() => window.addEventListener('hashchange', onHash))
  onBeforeUnmount(() => window.removeEventListener('hashchange', onHash))

  function select(name: string) {
    active.value = name
    if (location.hash !== '#' + name) history.replaceState(null, '', '#' + name)
  }

  function refresh() {
    refreshers.get(active.value)?.()
  }

  return { active, select, refresh }
}

/**
 * Registers a view as the tab `name`: the header's 새로고침 calls refresh while
 * it is active, and `active` tells the view whether it is on screen (tabs
 * stay mounted once opened, so they keep their search state).
 */
export function useTab(name: string, refresh?: () => void): { active: ComputedRef<boolean> } {
  const context = inject(key, null)
  if (context && refresh) {
    context.refreshers.set(name, refresh)
    onBeforeUnmount(() => {
      if (context.refreshers.get(name) === refresh) context.refreshers.delete(name)
    })
  }
  return { active: computed(() => context?.active.value === name) }
}
