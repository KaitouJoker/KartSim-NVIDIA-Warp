// JSON-serializable diagnostics; findings are evidence limits, not certification.
export function createDiagnosticReport() {
  const records = new Map();
  const add = ({ code, severity = 'warning', message, sections = [], stage = 'surface' }) => {
    const key = JSON.stringify([code, severity, message, stage]);
    if (!records.has(key)) records.set(key, { code, severity, stage, message, sections: new Set() });
    for (const id of sections) records.get(key).sections.add(id);
  };
  const snapshot = () => [...records.values()].map(r => ({ ...r, sections: [...r.sections] }));
  return { add, snapshot };
}

export function auditSectionSurface(report, segment, layout, surface, reachable) {
  const add = (code, severity, message) => report.add({ code, severity, message, sections: [segment.id] });
  if (layout.sampleBreak) add('REMOTE_SAMPLE_JUMP', 'skip', '양쪽 게이트에서 멀리 떨어진 원거리 샘플 점프를 격리했습니다. 전체 원본 데이터는 계속 볼 수 있습니다.');
  if (!layout.entries.length || !layout.exits.length)
    add('INCOMPLETE_GATE_BOUNDARY', 'skip', '입구 또는 출구 경계가 없어 원본 경로만 유지하며 노면 구간을 추정하지 않습니다.');
  if (!layout.finishTail && [...layout.entries, ...layout.exits].some(g => g.remote))
    add('REMOTE_GATE_UNCLASSIFIED', 'warning', '게이트와 국소 샘플의 높이 차이가 커서 토폴로지 인접을 연속 주행 노면으로 간주하지 않았습니다.');
  if (!reachable) add('UNREACHABLE_SECTION', 'skip', '도달 불가능한 원본 노드를 유지하며 주행 노면을 할당하지 않았습니다.');
  else if (surface.skipped) add(surface.skipped, 'skip', '이 구간의 노면 추정을 건너뛰었으며 원본 씬과 경로 데이터는 유지됩니다.');
  else if (!surface.points.length) add('SURFACE_EMPTY', 'warning', '확정된 국소 노면을 둘러싸지 못했습니다. 도로가 없다는 의미는 아닙니다.');
  if (surface.alternateIslands) add('ALTERNATE_SURFACE_CANDIDATE', 'warning', '독립 충돌면 또는 단절된 면 그룹에 제한된 입·출구가 대응합니다. 후보 우회로만 표시되며 통행 및 구간 귀속은 미확정입니다.');
  if (surface.candidateRoutes?.length) add('INTERRUPTED_ALTERNATE_CANDIDATE', 'warning', '여러 실제 충돌면 그룹으로 구성된 단절 우회로 후보를 발견했습니다. 점선은 단절 관계만 나타내며 점프 검증이나 실제 노면·토폴로지 변 생성은 하지 않습니다.');
  if (surface.candidateSearchSkipped) add(surface.candidateSearchSkipped, 'skip', '단절 우회로 후보 탐색이 예산을 초과해 기존 확정 영역과 연속 후보만 유지했습니다.');
  if (surface.envelopeSearchSkipped) add(surface.envelopeSearchSkipped, 'warning',
    surface.envelopeSearchSkipped === 'SURFACE_ENVELOPE_AMBIGUOUS'
      ? '연결 노면이 국소 탐색 경계에 도달했습니다. 코너나 분기에서 인접 도로로 자동 확장하지 않고 기존 추정을 유지하며, 경계 밖이 주행 불가라는 뜻은 아닙니다.'
      : '연결 노면이 국소 탐색 경계에 도달했거나 확장이 예산을 초과했습니다. 직전 성공 영역을 유지하며, 경계 밖이 주행 불가라는 뜻은 아닙니다.');
  if (surface.guideExtended) add('SURFACE_GUIDE_EXTENDED', 'warning', '원본 샘플이 짧아 표시용 추정을 출구까지 연장했습니다. 원본 샘플과 구간 길이는 변경되지 않았습니다.');
  if (surface.endpointCapped) add('POST_FINISH_REMOTE_LINK', 'info', '결승선 이후의 원거리 토폴로지 연결은 연속 노면으로 취급하지 않고 국소 샘플 끝단에서 잘랐습니다.');
  if (layout.entries.length > 1 || layout.exits.length > 1)
    add('BRANCH_SURFACE_ESTIMATE', 'warning', '분기·합류 노면은 게이트 영역의 합집합으로 추정했으며, 선후 구간 연결은 원본 토폴로지를 유지합니다.');
}

export function auditNativeRuntime(report, runtime) {
  report.add({ code: 'ESTIMATED_SURFACE_OWNERSHIP', severity: 'info', stage: 'runtime',
    message: '노면 하이라이트는 추정치입니다. 로드 성공이 전체 검증 통과를 뜻하지 않으며, 카트 점프·기믹·착지 지점은 시뮬레이션하지 않습니다.' });
  if (runtime.movingRoadTriangles?.length || runtime.deferredRoadTriangles?.length)
    report.add({ code: 'DYNAMIC_ROAD_NOT_SIMULATED', stage: 'runtime',
      message: `동적/지연 노면 ${runtime.movingRoadTriangles?.length ?? 0}/${runtime.deferredRoadTriangles?.length ?? 0}개 삼각형: 고정 시점 기준 정적 추정이므로 일부가 불완전할 수 있습니다.` });
  for (const [name, items] of [['roadIssues', runtime.roadIssues], ['runtimeIssues', runtime.runtimeIssues]]) {
    if (items?.length) report.add({ code: 'NATIVE_RUNTIME_ISSUES', stage: 'runtime',
      message: `네이티브 로더 ${name}에서 ${items.length}건 보고됨: ${items.slice(0, 3).map(i => i.reason || i.message || '사유 미기재').join(' / ')}` });
  }
}
