import { ElMessage } from 'element-plus'
import { api } from '../api/client'
import type { KickResult } from '../api/types'
import { isSelf } from '../session'
import { accountLabel } from './format'
import { confirmAction, showError } from './ui'

/**
 * Asks, then ends the account's sessions and disconnects it from its game
 * node. The admin's own account cannot be kicked (409 CANNOT_MODIFY_SELF):
 * the console's session would end with it.
 */
export async function kickAccount(account: { id: string; username?: string | null; nickname?: string | null }): Promise<boolean> {
  if (isSelf(account.id)) {
    ElMessage.warning('본인 계정은 강제 퇴장할 수 없습니다')
    return false
  }
  const who = accountLabel(account.nickname, account.username)
  if (!await confirmAction(`${who} 계정을 강제 퇴장하시겠습니까? 해당 계정의 모든 세션이 만료되며 게임 연결이 종료됩니다.`, '강제 퇴장',
    { danger: true, confirmText: '강제 퇴장' })) {
    return false
  }
  try {
    const result = await api.post<KickResult>(`/api/admin/accounts/${encodeURIComponent(account.id)}/kick`)
    ElMessage.success(`${who} 계정을 강제 퇴장했습니다: 세션 ${result.sessions ?? 0}개 만료` +
      (result.game ? ', 게임 노드에 연결 종료를 요청했습니다' : ''))
    return true
  } catch (error) {
    showError(error)
    return false
  }
}
