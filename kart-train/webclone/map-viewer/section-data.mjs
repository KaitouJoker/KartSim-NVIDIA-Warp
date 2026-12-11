// Keep reference estimates separate from the game's authoritative route/mesh.
export function validateReference(reference, runtime) {
  if (typeof reference.track !== 'string' || !reference.track || reference.track !== runtime.trackId)
    throw new Error('트랙과 참조 데이터가 일치하지 않습니다.');
  if (reference.segments.length !== runtime.sections.length)
    throw new Error(`구간 데이터와 게임 section 수가 일치하지 않습니다(내보내기 ${reference.segments.length}, 게임 ${runtime.sections.length}). 참조 데이터를 업데이트해 주세요.`);
  const close = (a, b) => a.length === b.length && a.every((v, i) =>
    Number.isFinite(v) && Number.isFinite(b[i]) && Math.abs(v - b[i]) <= 0.025);
  const vec = p => [p.x, p.y, p.z];
  const seen = new Set();
  const sortedTargets = edges => edges.map(e => e.section).sort((a, b) => a - b).join(',');
  for (const segment of reference.segments) {
    if (segment.sectionIds.length !== 1 || seen.has(segment.sectionIds[0]))
      throw new Error('구간과 원본 section이 일대일 매핑되지 않았습니다.');
    const index = segment.sectionIds[0];
    seen.add(index);
    const source = runtime.sections[index];
    if (!source || source.frames.length !== segment.frames3d.length ||
        source.frames.some((frame, i) => !close(vec(frame.position), segment.frames3d[i])))
      throw new Error(`${segment.id}의 3D 샘플이 게임 데이터와 일치하지 않습니다.`);
    for (const [side, exported] of [['outgoing', 'exitGates'], ['incoming', 'entryGates']]) {
      if (sortedTargets(source[side]) !== sortedTargets(segment[exported]))
        throw new Error(`${segment.id}의 gate 토폴로지가 게임 데이터와 일치하지 않습니다.`);
      const remaining = [...segment[exported]];
      for (const edge of source[side]) {
        const points = edge.gate.triangles.flat().map(vec);
        const match = remaining.findIndex(({ section, gate }) => section === edge.section &&
          gate.triangles3d.length === points.length && points.every((p, i) => close(p, gate.triangles3d[i])) &&
          close(vec(edge.gate.normal), gate.normal) && !!edge.gate.final === !!gate.final && edge.gate.name === gate.name);
        if (match < 0)
          throw new Error(`${segment.id}의 3D gate가 게임 데이터와 일치하지 않습니다.`);
        remaining.splice(match, 1);
      }
    }
  }
  const triangles = runtime.collisionTriangles.filter(t => Math.abs(t.normal.y) > 0.5);
  const patches = reference.surfacePartition.patches;
  const segmentIds = new Set(reference.segments.map(s => s.id));
  if (triangles.length !== patches.length) throw new Error('충돌 삼각형 수가 참조 데이터와 일치하지 않습니다.');
  patches.forEach((patch, i) => {
    const points = [triangles[i].a, triangles[i].b, triangles[i].c].map(vec);
    if (patch.triangleIndex !== i || patch.vertices3d.length !== 3 ||
        points.some((p, j) => !close(p, patch.vertices3d[j])) ||
        (patch.segmentId !== null && !segmentIds.has(patch.segmentId)))
      throw new Error(`충돌 삼각형 ${i}번이 참조 데이터와 일치하지 않습니다.`);
  });
  return triangles;
}

export function segmentLabel(id) { return id.split(':').at(-1); }

export function sectionBounds(segment, patches, triangles) {
  const points = segment.frames3d.map(p => [...p]);
  patches.forEach((patch, i) => {
    if (patch.segmentId === segment.id)
      points.push(...[triangles[i].a, triangles[i].b, triangles[i].c].map(p => [p.x, p.y, p.z]));
  });
  for (const edge of [...segment.entryGates, ...segment.exitGates])
    points.push(...edge.gate.triangles3d);
  if (!points.length) throw new Error(`${segment.id}에 포커스할 지오메트리가 없습니다.`);
  return { min: [0, 1, 2].map(k => Math.min(...points.map(p => p[k]))),
    max: [0, 1, 2].map(k => Math.max(...points.map(p => p[k]))) };
}
