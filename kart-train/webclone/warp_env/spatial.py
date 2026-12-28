"""NVIDIA Warp spatial query layer: dual static LBVHs, strict/fast rays,
exact p3553 OBB SAT with JS (row, col, cell_slot) contact ordering, and
shared node-local obstacle wp.Mesh handles.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from .asset_cache import WarpTrackAssets

# Constants bit-exact with client/src/world/static-track-surface.ts & ray-grid.ts
PARALLEL_EPSILON = wp.constant(0.00010000000474974513)
FLOOR_NORMAL_Y = wp.constant(0.6499999761581421)
HEIGHT_EPSILON = wp.constant(0.01)
INF_F32 = wp.constant(1.0e30)
OBB_WINDOW = wp.constant(32)


# Node uses Math.fround after each multiply and add. Warp inlines device
# functions into the *launching kernel's* module, so every physics module
# installs these options once, before compilation. Scene creation must never
# change compilation options for other live scenes or captured graphs.
PHYSICS_OPTIONS = {"enable_backward": False, "fast_math": False, "fuse_fp": False}
wp.set_module_options(PHYSICS_OPTIONS)


# ---------------------------------------------------------------------------
# KartSim float32 vector arithmetic (x, z, y dot summation order)
# ---------------------------------------------------------------------------

@wp.func
def k_dot(a: wp.vec3, b: wp.vec3) -> float:
    return (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1]


@wp.func
def k_len(a: wp.vec3) -> float:
    return wp.sqrt(k_dot(a, a))


@wp.func
def k_cross(a: wp.vec3, b: wp.vec3) -> wp.vec3:
    return wp.vec3(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@wp.func
def cell_coord(value: float) -> int:
    if not wp.isfinite(value):
        return 0
    return int(wp.trunc(wp.clamp(value, -1.0e6, 1.0e6) * 0.25))


# ---------------------------------------------------------------------------
# Exact KartSim full-segment Moller-Trumbore ray-triangle intersection
# ---------------------------------------------------------------------------

@wp.func
def _ray_offset(origin: wp.vec3, vertex: wp.vec3) -> wp.vec3:
    return origin - vertex


@wp.func
def _ray_offset(origin: wp.vec3d, vertex: wp.vec3) -> wp.vec3:
    # RayGrid accumulates sensor positions as JS numbers and applies fround
    # only after subtracting the vertex. Physics rays already use float32.
    return wp.vec3(origin - wp.vec3d(vertex))


@wp.func
def ray_tri_fraction_f32(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    origin: Any,
    movement: wp.vec3,
) -> float:
    ab = b - a
    ac = c - a
    px = movement[1] * ac[2] - movement[2] * ac[1]
    py = movement[2] * ac[0] - movement[0] * ac[2]
    pz = movement[0] * ac[1] - movement[1] * ac[0]
    det = (ab[0] * px + ab[1] * py) + ab[2] * pz
    if det > -PARALLEL_EPSILON and det < PARALLEL_EPSILON:
        return INF_F32
    inv = 1.0 / det
    offset = _ray_offset(origin, a)
    sx = offset[0]
    sy = offset[1]
    sz = offset[2]
    u = ((sx * px + sy * py) + sz * pz) * inv
    if u < 0.0 or u > 1.0:
        return INF_F32
    cx = sy * ab[2] - sz * ab[1]
    cy = sz * ab[0] - sx * ab[2]
    cz = sx * ab[1] - sy * ab[0]
    v = ((movement[0] * cx + movement[1] * cy) + movement[2] * cz) * inv
    if v < 0.0 or (u + v) > 1.0:
        return INF_F32
    frac = ((ac[0] * cx + ac[1] * cy) + ac[2] * cz) * inv
    if frac >= 0.0 and frac <= 1.0:
        return frac
    return INF_F32


@wp.func
def ray_tri_fraction_vertical_f32(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    origin: Any,
    dy: float,
) -> float:
    """Bit-exact vertical specialization of ray_tri_fraction_f32 for movement=(0, dy, 0)."""
    ab = b - a
    ac = c - a
    px = dy * ac[2]
    pz = -dy * ac[0]
    det = ab[0] * px + ab[2] * pz
    if det > -PARALLEL_EPSILON and det < PARALLEL_EPSILON:
        return INF_F32
    inv = 1.0 / det
    offset = _ray_offset(origin, a)
    sx = offset[0]
    sy = offset[1]
    sz = offset[2]
    u = (sx * px + sz * pz) * inv
    if u < 0.0 or u > 1.0:
        return INF_F32
    cy = sz * ab[0] - sx * ab[2]
    v = (dy * cy) * inv
    if v < 0.0 or (u + v) > 1.0:
        return INF_F32
    cx = sy * ab[2] - sz * ab[1]
    cz = sx * ab[1] - sy * ab[0]
    frac = ((ac[0] * cx + ac[1] * cy) + ac[2] * cz) * inv
    if frac >= 0.0 and frac <= 1.0:
        return frac
    return INF_F32


# ---------------------------------------------------------------------------
# Static ray queries: fast (wp.mesh_query_ray LBVH) & strict (CSR cell exact)
# ---------------------------------------------------------------------------

@wp.func
def query_static_ray_fast(
    mesh_all_id: wp.uint64,
    mesh_floor_id: wp.uint64,
    has_floor: int,
    floor_to_orig: wp.array(dtype=int),
    origin: wp.vec3,
    movement: wp.vec3,
    include_walls: int,
) -> wp.vec2:
    """Returns vec2(fraction, orig_face_idx_as_float); fraction >= 1e20 means miss."""
    seg_len = wp.sqrt(
        movement[0] * movement[0] + movement[1] * movement[1] + movement[2] * movement[2]
    )
    if seg_len <= 1.0e-12:
        return wp.vec2(INF_F32, -1.0)
    if include_walls == 0 and has_floor == 0:
        return wp.vec2(INF_F32, -1.0)
    inv_len = 1.0 / seg_len
    direction = wp.vec3(movement[0] * inv_len, movement[1] * inv_len, movement[2] * inv_len)
    t = float(0.0)
    u = float(0.0)
    v = float(0.0)
    sign = float(0.0)
    n = wp.vec3(0.0, 0.0, 0.0)
    f_idx = int(-1)
    # Slight max_t pad preserves fraction == 1.0 boundary hits
    max_t = seg_len + 1.0e-4
    mesh_id = mesh_all_id if include_walls != 0 else mesh_floor_id
    hit = wp.mesh_query_ray(mesh_id, origin, direction, max_t, t, u, v, sign, n, f_idx)
    if not hit:
        return wp.vec2(INF_F32, -1.0)
    frac = t * inv_len
    if frac < 0.0 or frac > 1.00001:
        return wp.vec2(INF_F32, -1.0)
    if frac > 1.0:
        frac = 1.0
    orig_f = f_idx if include_walls != 0 else floor_to_orig[f_idx]
    return wp.vec2(frac, float(orig_f))


@wp.func
def query_static_ray_strict(
    tri_verts: wp.array(dtype=wp.vec3),
    tri_normals: wp.array(dtype=wp.vec3),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    cell_min_y: wp.array(dtype=float),
    cell_max_y: wp.array(dtype=float),
    origin: Any,
    movement: wp.vec3,
    include_walls: int,
) -> wp.vec2:
    """Bit-exact JS StaticTrackSurface.queryBest over boundless GPU CSR 4m cell grid."""
    if cell_w <= 0 or cell_h <= 0:
        return wp.vec2(INF_F32, -1.0)
    start_point = wp.vec3(origin)
    end_point = start_point + movement
    if not (
        wp.isfinite(start_point[0])
        and wp.isfinite(start_point[1])
        and wp.isfinite(start_point[2])
        and wp.isfinite(end_point[0])
        and wp.isfinite(end_point[1])
        and wp.isfinite(end_point[2])
    ):
        return wp.vec2(INF_F32, -1.0)
    ray_min_y = wp.min(start_point[1], end_point[1]) - HEIGHT_EPSILON
    ray_max_y = wp.max(start_point[1], end_point[1]) + HEIGHT_EPSILON

    min_x = wp.max(cell_coord(wp.min(start_point[0], end_point[0])), cell_x0) - cell_x0
    max_x = wp.min(cell_coord(wp.max(start_point[0], end_point[0])), cell_x0 + cell_w - 1) - cell_x0
    min_y = wp.max(cell_coord(-wp.max(start_point[2], end_point[2])), cell_y0) - cell_y0
    max_y = wp.min(cell_coord(-wp.min(start_point[2], end_point[2])), cell_y0 + cell_h - 1) - cell_y0
    if min_x > max_x or min_y > max_y:
        return wp.vec2(INF_F32, -1.0)

    best_frac = INF_F32
    best_tri = int(-1)
    for cy in range(min_y, max_y + 1):
        row_base = cy * cell_w
        for cx in range(min_x, max_x + 1):
            cell = row_base + cx
            if cell_max_y[cell] < ray_min_y or ray_max_y < cell_min_y[cell]:
                continue
            start = cell_offsets[cell]
            end = cell_offsets[cell + 1]
            for j in range(start, end):
                ti = cell_tris[j]
                if ti == best_tri:
                    continue
                if include_walls == 0:
                    ny = tri_normals[ti][1]
                    if wp.abs(ny) < FLOOR_NORMAL_Y:
                        continue
                a = tri_verts[ti * 3 + 0]
                b = tri_verts[ti * 3 + 1]
                c = tri_verts[ti * 3 + 2]
                frac = ray_tri_fraction_f32(a, b, c, origin, movement)
                if frac > 1.0 or frac > best_frac:
                    continue
                # Node stamps each triangle on first visit. A later *new*
                # triangle wins an exact tie, a duplicate in another cell
                # must not undo that choice. Only scan for duplicates on ties.
                if frac == best_frac and (cy != min_y or cx != min_x):
                    key = first_cell_key_in_rect(
                        ti, min_x, max_x, min_y, max_y, cell_w, cell_offsets, cell_tris
                    )
                    if key != pack_cell_key(cy - min_y, cx - min_x, j - start):
                        continue
                best_frac = frac
                best_tri = ti
    return wp.vec2(best_frac, float(best_tri))


@wp.func
def query_static_ray_strict_yb(
    tri_verts: wp.array(dtype=wp.vec3),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_min_y: wp.array(dtype=float),
    tri_max_y: wp.array(dtype=float),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    cell_min_y: wp.array(dtype=float),
    cell_max_y: wp.array(dtype=float),
    origin: Any,
    movement: wp.vec3,
    include_walls: int,
) -> wp.vec2:
    """Bit-exact JS StaticTrackSurface.queryBest with tri_min_y/tri_max_y prefilter."""
    if cell_w <= 0 or cell_h <= 0:
        return wp.vec2(INF_F32, -1.0)
    start_point = wp.vec3(origin)
    end_point = start_point + movement
    if not (
        wp.isfinite(start_point[0])
        and wp.isfinite(start_point[1])
        and wp.isfinite(start_point[2])
        and wp.isfinite(end_point[0])
        and wp.isfinite(end_point[1])
        and wp.isfinite(end_point[2])
    ):
        return wp.vec2(INF_F32, -1.0)
    ray_min_y = wp.min(start_point[1], end_point[1]) - HEIGHT_EPSILON
    ray_max_y = wp.max(start_point[1], end_point[1]) + HEIGHT_EPSILON

    min_x = wp.max(cell_coord(wp.min(start_point[0], end_point[0])), cell_x0) - cell_x0
    max_x = wp.min(cell_coord(wp.max(start_point[0], end_point[0])), cell_x0 + cell_w - 1) - cell_x0
    min_y = wp.max(cell_coord(-wp.max(start_point[2], end_point[2])), cell_y0) - cell_y0
    max_y = wp.min(cell_coord(-wp.min(start_point[2], end_point[2])), cell_y0 + cell_h - 1) - cell_y0
    if min_x > max_x or min_y > max_y:
        return wp.vec2(INF_F32, -1.0)

    best_frac = INF_F32
    best_tri = int(-1)
    for cy in range(min_y, max_y + 1):
        row_base = cy * cell_w
        for cx in range(min_x, max_x + 1):
            cell = row_base + cx
            if cell_max_y[cell] < ray_min_y or ray_max_y < cell_min_y[cell]:
                continue
            start = cell_offsets[cell]
            end = cell_offsets[cell + 1]
            for j in range(start, end):
                ti = cell_tris[j]
                if ti == best_tri:
                    continue
                if tri_max_y[ti] < ray_min_y or ray_max_y < tri_min_y[ti]:
                    continue
                if include_walls == 0:
                    ny = tri_normals[ti][1]
                    if wp.abs(ny) < FLOOR_NORMAL_Y:
                        continue
                a = tri_verts[ti * 3 + 0]
                b = tri_verts[ti * 3 + 1]
                c = tri_verts[ti * 3 + 2]
                frac = ray_tri_fraction_f32(a, b, c, origin, movement)
                if frac > 1.0 or frac > best_frac:
                    continue
                if frac == best_frac and (cy != min_y or cx != min_x):
                    key = first_cell_key_in_rect(
                        ti, min_x, max_x, min_y, max_y, cell_w, cell_offsets, cell_tris
                    )
                    if key != pack_cell_key(cy - min_y, cx - min_x, j - start):
                        continue
                best_frac = frac
                best_tri = ti
    return wp.vec2(best_frac, float(best_tri))


@wp.func
def query_static_ray_floor_strict(
    tri_verts: wp.array(dtype=wp.vec3),
    tri_min_y: wp.array(dtype=float),
    tri_max_y: wp.array(dtype=float),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    floor_cell_offsets: wp.array(dtype=int),
    floor_cell_tris: wp.array(dtype=int),
    floor_cell_min_y: wp.array(dtype=float),
    floor_cell_max_y: wp.array(dtype=float),
    origin: Any,
    movement: wp.vec3,
) -> wp.vec2:
    """Bit-exact include_walls=0 ray query over prefiltered floor-only CSR grid."""
    if cell_w <= 0 or cell_h <= 0:
        return wp.vec2(INF_F32, -1.0)
    start_point = wp.vec3(origin)
    end_point = start_point + movement
    if not (
        wp.isfinite(start_point[0])
        and wp.isfinite(start_point[1])
        and wp.isfinite(start_point[2])
        and wp.isfinite(end_point[0])
        and wp.isfinite(end_point[1])
        and wp.isfinite(end_point[2])
    ):
        return wp.vec2(INF_F32, -1.0)
    ray_min_y = wp.min(start_point[1], end_point[1]) - HEIGHT_EPSILON
    ray_max_y = wp.max(start_point[1], end_point[1]) + HEIGHT_EPSILON

    min_x = wp.max(cell_coord(wp.min(start_point[0], end_point[0])), cell_x0) - cell_x0
    max_x = wp.min(cell_coord(wp.max(start_point[0], end_point[0])), cell_x0 + cell_w - 1) - cell_x0
    min_y = wp.max(cell_coord(-wp.max(start_point[2], end_point[2])), cell_y0) - cell_y0
    max_y = wp.min(cell_coord(-wp.min(start_point[2], end_point[2])), cell_y0 + cell_h - 1) - cell_y0
    if min_x > max_x or min_y > max_y:
        return wp.vec2(INF_F32, -1.0)

    best_frac = INF_F32
    best_tri = int(-1)
    for cy in range(min_y, max_y + 1):
        row_base = cy * cell_w
        for cx in range(min_x, max_x + 1):
            cell = row_base + cx
            if floor_cell_max_y[cell] < ray_min_y or ray_max_y < floor_cell_min_y[cell]:
                continue
            start = floor_cell_offsets[cell]
            end = floor_cell_offsets[cell + 1]
            for j in range(start, end):
                ti = floor_cell_tris[j]
                if ti == best_tri:
                    continue
                if tri_max_y[ti] < ray_min_y or ray_max_y < tri_min_y[ti]:
                    continue
                a = tri_verts[ti * 3 + 0]
                b = tri_verts[ti * 3 + 1]
                c = tri_verts[ti * 3 + 2]
                frac = ray_tri_fraction_f32(a, b, c, origin, movement)
                if frac > 1.0 or frac > best_frac:
                    continue
                if frac == best_frac and (cy != min_y or cx != min_x):
                    key = first_cell_key_in_rect(
                        ti, min_x, max_x, min_y, max_y, cell_w, floor_cell_offsets, floor_cell_tris
                    )
                    if key != pack_cell_key(cy - min_y, cx - min_x, j - start):
                        continue
                best_frac = frac
                best_tri = ti
    return wp.vec2(best_frac, float(best_tri))


@wp.func
def query_static_ray_floor_vertical_strict(
    tri_verts: wp.array(dtype=wp.vec3),
    tri_min_y: wp.array(dtype=float),
    tri_max_y: wp.array(dtype=float),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    floor_cell_offsets: wp.array(dtype=int),
    floor_cell_tris: wp.array(dtype=int),
    floor_cell_min_y: wp.array(dtype=float),
    floor_cell_max_y: wp.array(dtype=float),
    origin: Any,
    dy: float,
) -> wp.vec2:
    """Bit-exact vertical include_walls=0 ray query (movement=(0, dy, 0)) over floor-only CSR."""
    if cell_w <= 0 or cell_h <= 0:
        return wp.vec2(INF_F32, -1.0)
    start_point = wp.vec3(origin)
    end_y = start_point[1] + dy
    if not (
        wp.isfinite(start_point[0])
        and wp.isfinite(start_point[1])
        and wp.isfinite(start_point[2])
        and wp.isfinite(end_y)
    ):
        return wp.vec2(INF_F32, -1.0)
    cx = cell_coord(start_point[0]) - cell_x0
    cy = cell_coord(-start_point[2]) - cell_y0
    if cx < 0 or cx >= cell_w or cy < 0 or cy >= cell_h:
        return wp.vec2(INF_F32, -1.0)
    ray_min_y = wp.min(start_point[1], end_y) - HEIGHT_EPSILON
    ray_max_y = wp.max(start_point[1], end_y) + HEIGHT_EPSILON
    cell = cy * cell_w + cx
    if floor_cell_max_y[cell] < ray_min_y or ray_max_y < floor_cell_min_y[cell]:
        return wp.vec2(INF_F32, -1.0)
    start = floor_cell_offsets[cell]
    end = floor_cell_offsets[cell + 1]
    best_frac = INF_F32
    best_tri = int(-1)
    for j in range(start, end):
        ti = floor_cell_tris[j]
        if ti == best_tri:
            continue
        if tri_max_y[ti] < ray_min_y or ray_max_y < tri_min_y[ti]:
            continue
        a = tri_verts[ti * 3 + 0]
        b = tri_verts[ti * 3 + 1]
        c = tri_verts[ti * 3 + 2]
        frac = ray_tri_fraction_vertical_f32(a, b, c, origin, dy)
        if frac > 1.0 or frac > best_frac:
            continue
        best_frac = frac
        best_tri = ti
    return wp.vec2(best_frac, float(best_tri))


@wp.func
def query_static_ray(
    strict_mode: int,
    mesh_all_id: wp.uint64,
    mesh_floor_id: wp.uint64,
    has_floor: int,
    floor_to_orig: wp.array(dtype=int),
    tri_verts: wp.array(dtype=wp.vec3),
    tri_normals: wp.array(dtype=wp.vec3),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    cell_min_y: wp.array(dtype=float),
    cell_max_y: wp.array(dtype=float),
    origin: wp.vec3,
    movement: wp.vec3,
    include_walls: int,
) -> wp.vec2:
    if strict_mode != 0:
        return query_static_ray_strict(
            tri_verts, tri_normals,
            cell_x0, cell_y0, cell_w, cell_h,
            cell_offsets, cell_tris, cell_min_y, cell_max_y,
            origin, movement, include_walls,
        )
    return query_static_ray_fast(
        mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
        origin, movement, include_walls,
    )


# ---------------------------------------------------------------------------
# Exact p3553 SAT: triangleIntersectsOrientedBox & orientedBoxBounds
# Mirrors client/src/driving/collision-geometry.ts:51-200 line-for-line
# ---------------------------------------------------------------------------

@wp.func
def _proj_v(x: float, z: float, y: float, axis: wp.vec3, flip_second: int) -> float:
    ax = -axis[0] if flip_second != 0 else axis[0]
    az = axis[2] if flip_second != 0 else -axis[2]
    ay = -axis[1] if flip_second != 0 else axis[1]
    return ((ax * x) + (az * z)) + (ay * y)


@wp.func
def _sep_interval(min_a: float, max_a: float, limit: float) -> int:
    low = min_a if max_a > min_a else max_a
    high = max_a if max_a > min_a else min_a
    if low > limit or (-limit) > high:
        return 1
    return 0


@wp.func
def _edge_x(ey: float, ez: float, ay: float, az: float, by: float, bz: float, hy: float, hz: float) -> int:
    return _sep_interval(
        ez * ay - ey * az,
        ez * by - ey * bz,
        wp.abs(ez) * hy + wp.abs(ey) * hz,
    )


@wp.func
def _edge_y(ex: float, ez: float, ax: float, az: float, bx: float, bz: float, hx: float, hz: float) -> int:
    return _sep_interval(
        (-ez) * ax + ex * az,
        (-ez) * bx + ex * bz,
        wp.abs(ez) * hx + wp.abs(ex) * hz,
    )


@wp.func
def _edge_z(ex: float, ey: float, ax: float, ay: float, bx: float, by: float, hx: float, hy: float) -> int:
    return _sep_interval(
        ey * ax - ex * ay,
        ey * bx - ex * by,
        wp.abs(ey) * hx + wp.abs(ex) * hy,
    )


@wp.func
def _dot_xyz(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> float:
    return ((x0 * x1) + (y0 * y1)) + (z0 * z1)


@wp.func
def triangle_intersects_obb(
    va: wp.vec3,
    vb: wp.vec3,
    vc: wp.vec3,
    center: wp.vec3,
    axis0: wp.vec3,
    axis1: wp.vec3,
    axis2: wp.vec3,
    half_ext: wp.vec3,
) -> int:
    hx = half_ext[0]
    hy = half_ext[1]
    hz = half_ext[2]

    ax0 = va[0] - center[0]
    az0 = (-va[2]) - (-center[2])
    ay0 = va[1] - center[1]
    bx0 = vb[0] - center[0]
    bz0 = (-vb[2]) - (-center[2])
    by0 = vb[1] - center[1]
    cx0 = vc[0] - center[0]
    cz0 = (-vc[2]) - (-center[2])
    cy0 = vc[1] - center[1]

    axp = _proj_v(ax0, az0, ay0, axis0, 0)
    ayp = _proj_v(ax0, az0, ay0, axis1, 1)
    azp = _proj_v(ax0, az0, ay0, axis2, 0)
    bxp = _proj_v(bx0, bz0, by0, axis0, 0)
    byp = _proj_v(bx0, bz0, by0, axis1, 1)
    bzp = _proj_v(bx0, bz0, by0, axis2, 0)
    cxp = _proj_v(cx0, cz0, cy0, axis0, 0)
    cyp = _proj_v(cx0, cz0, cy0, axis1, 1)
    czp = _proj_v(cx0, cz0, cy0, axis2, 0)

    if wp.min(wp.min(axp, bxp), cxp) > hx or (-hx) > wp.max(wp.max(axp, bxp), cxp):
        return 0
    if wp.min(wp.min(ayp, byp), cyp) > hy or (-hy) > wp.max(wp.max(ayp, byp), cyp):
        return 0
    if wp.min(wp.min(azp, bzp), czp) > hz or (-hz) > wp.max(wp.max(azp, bzp), czp):
        return 0

    abx = bxp - axp
    aby = byp - ayp
    abz = bzp - azp
    bcx = cxp - bxp
    bcy = cyp - byp
    bcz = czp - bzp
    cax = axp - cxp
    cay = ayp - cyp
    caz = azp - czp

    if _edge_x(aby, abz, ayp, azp, cyp, czp, hy, hz) != 0:
        return 0
    if _edge_y(abx, abz, axp, azp, cxp, czp, hx, hz) != 0:
        return 0
    if _edge_z(abx, aby, bxp, byp, cxp, cyp, hx, hy) != 0:
        return 0
    if _edge_x(bcy, bcz, ayp, azp, cyp, czp, hy, hz) != 0:
        return 0
    if _edge_y(bcx, bcz, axp, azp, cxp, czp, hx, hz) != 0:
        return 0
    if _edge_z(bcx, bcy, axp, ayp, bxp, byp, hx, hy) != 0:
        return 0
    if _edge_x(cay, caz, ayp, azp, byp, bzp, hy, hz) != 0:
        return 0
    if _edge_y(cax, caz, axp, azp, bxp, bzp, hx, hz) != 0:
        return 0
    if _edge_z(cax, cay, bxp, byp, cxp, cyp, hx, hy) != 0:
        return 0

    nx = aby * bcz - abz * bcy
    ny = abz * bcx - abx * bcz
    nz = abx * bcy - aby * bcx
    plane_off = -_dot_xyz(nx, ny, nz, axp, ayp, azp)
    near_x = -hx if nx > 0.0 else hx
    near_y = -hy if ny > 0.0 else hy
    near_z = -hz if nz > 0.0 else hz
    if (_dot_xyz(nx, ny, nz, near_x, near_y, near_z) + plane_off) > 0.0:
        return 0
    if (_dot_xyz(nx, ny, nz, -near_x, -near_y, -near_z) + plane_off) >= 0.0:
        return 1
    return 0


@wp.func
def obb_physics_bounds(
    center: wp.vec3,
    axis0: wp.vec3,
    axis1: wp.vec3,
    axis2: wp.vec3,
    half_ext: wp.vec3,
) -> wp.mat22:
    """Computes p3553 orientedBoxBounds; returns (min_x, min_py, min_y, max_x, max_py, max_y)
    via two helper functions below. Kept explicit for client/physics coord mapping."""
    return wp.mat22(0.0, 0.0, 0.0, 0.0)


@wp.struct
class ObbBounds:
    bmin: wp.vec3
    bmax: wp.vec3


@wp.func
def obb_bounds(
    center: wp.vec3,
    axis0: wp.vec3,
    axis1: wp.vec3,
    axis2: wp.vec3,
    half_ext: wp.vec3,
) -> ObbBounds:
    """Returns physics-coord lower/upper bounds matching collision-geometry.ts."""
    hx = half_ext[0]
    hy = half_ext[1]
    hz = half_ext[2]
    cx = center[0]
    cy = -center[2]
    cz = center[1]
    xX = axis0[0]
    xY = -axis1[0]
    xZ = axis2[0]
    yX = -axis0[2]
    yY = axis1[2]
    yZ = -axis2[2]
    zX = axis0[1]
    zY = -axis1[1]
    zZ = axis2[1]
    mn_x = float(1.0e30)
    mn_y = float(1.0e30)
    mn_z = float(1.0e30)
    mx_x = float(-1.0e30)
    mx_y = float(-1.0e30)
    mx_z = float(-1.0e30)
    for corner in range(8):
        x = hx if (corner & 4) != 0 else -hx
        y = hy if (corner & 2) != 0 else -hy
        z = hz if (corner & 1) != 0 else -hz
        wx = (((xX * x) + (xY * y)) + (xZ * z)) + cx
        wy = (((yX * x) + (yY * y)) + (yZ * z)) + cy
        wz = (((zX * x) + (zY * y)) + (zZ * z)) + cz
        if wx < mn_x:
            mn_x = wx
        if wy < mn_y:
            mn_y = wy
        if wz < mn_z:
            mn_z = wz
        if wx > mx_x:
            mx_x = wx
        if wy > mx_y:
            mx_y = wy
        if wz > mx_z:
            mx_z = wz
    out = ObbBounds()
    out.bmin = wp.vec3(mn_x, mn_y, mn_z)
    out.bmax = wp.vec3(mx_x, mx_y, mx_z)
    return out


@wp.func
def obb_bounds_min(
    center: wp.vec3,
    axis0: wp.vec3,
    axis1: wp.vec3,
    axis2: wp.vec3,
    half_ext: wp.vec3,
) -> wp.vec3:
    """Returns physics-coord lower bound (min_x, min_neg_z, min_y) matching collision-geometry.ts."""
    return obb_bounds(center, axis0, axis1, axis2, half_ext).bmin


@wp.func
def obb_bounds_max(
    center: wp.vec3,
    axis0: wp.vec3,
    axis1: wp.vec3,
    axis2: wp.vec3,
    half_ext: wp.vec3,
) -> wp.vec3:
    """Returns physics-coord upper bound (max_x, max_neg_z, max_y) matching collision-geometry.ts."""
    return obb_bounds(center, axis0, axis1, axis2, half_ext).bmax


@wp.func
def pack_cell_key(row_rel: int, col_rel: int, slot: int) -> wp.uint64:
    """Pack deterministic JS StaticTrackSurface.queryObb visit order into uint64.
    Bit layout: [row_rel: 16 bits][col_rel: 16 bits][slot: 32 bits].
    """
    return (
        (wp.uint64(row_rel & 0xFFFF) << wp.uint64(48))
        | (wp.uint64(col_rel & 0xFFFF) << wp.uint64(32))
        | wp.uint64(slot & 0xFFFFFFFF)
    )


@wp.func
def first_cell_key_in_rect(
    tri_idx: int,
    min_x: int,
    max_x: int,
    min_y: int,
    max_y: int,
    cell_w: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
) -> wp.uint64:
    """Find the FIRST (row, col, slot) occurrence of ``tri_idx`` in [min_x..max_x] x [min_y..max_y].
    Exactly reproduces JS StaticTrackSurface.queryObb visited-set deduplication order!
    """
    for cy in range(min_y, max_y + 1):
        row_base = cy * cell_w
        row_rel = cy - min_y
        for cx in range(min_x, max_x + 1):
            cell = row_base + cx
            start = cell_offsets[cell]
            end = cell_offsets[cell + 1]
            for j in range(start, end):
                if cell_tris[j] == tri_idx:
                    return pack_cell_key(row_rel, cx - min_x, j - start)
    return wp.uint64(0xFFFFFFFFFFFFFFFF)


@wp.func
def collect_ordered_obb_window(
    mesh_all_id: wp.uint64,
    tri_verts: wp.array(dtype=wp.vec3),
    tri_obb_ignored: wp.array(dtype=wp.uint8),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    center: wp.vec3,
    axis0: wp.vec3,
    axis1: wp.vec3,
    axis2: wp.vec3,
    half_ext: wp.vec3,
    cursor_after_key: wp.uint64,
    has_cursor: int,
    env_idx: int,
    out_tris: wp.array2d(dtype=int),
    out_keys: wp.array2d(dtype=wp.uint64),
    overflow_counter: wp.array(dtype=int),
) -> wp.vec2i:
    """Collect up to OBB_WINDOW (32) hitting triangles with visit key > cursor_after_key,
    sorted strictly ascending by JS (row, col, slot) visit order!

    Returns vec2i(count, has_more):
      - count: number of sorted hits written to out_tris[0..count-1, env_idx] (SoA (32, B))
      - has_more: 1 if additional hits exist beyond out_keys[count-1, env_idx] (caller loops!)
    """
    if cell_w <= 0 or cell_h <= 0:
        return wp.vec2i(0, 0)
    bounds = obb_bounds(center, axis0, axis1, axis2, half_ext)
    bmin = bounds.bmin
    bmax = bounds.bmax
    if not (
        wp.isfinite(bmin[0])
        and wp.isfinite(bmin[1])
        and wp.isfinite(bmin[2])
        and wp.isfinite(bmax[0])
        and wp.isfinite(bmax[1])
        and wp.isfinite(bmax[2])
    ):
        return wp.vec2i(0, 0)
    # Convert physics bounds (x, -z, y) -> client AABB (x, y, z)
    aabb_lo = wp.vec3(bmin[0], bmin[2], -bmax[1])
    aabb_hi = wp.vec3(bmax[0], bmax[2], -bmin[1])

    min_x = wp.max(cell_coord(bmin[0]), cell_x0) - cell_x0
    max_x = wp.min(cell_coord(bmax[0]), cell_x0 + cell_w - 1) - cell_x0
    min_y = wp.max(cell_coord(bmin[1]), cell_y0) - cell_y0
    max_y = wp.min(cell_coord(bmax[1]), cell_y0 + cell_h - 1) - cell_y0
    if min_x > max_x or min_y > max_y:
        return wp.vec2i(0, 0)

    count = int(0)
    has_more = int(0)
    query = wp.mesh_query_aabb(mesh_all_id, aabb_lo, aabb_hi)
    ti = int(0)
    while wp.mesh_query_aabb_next(query, ti):
        if tri_obb_ignored[ti] != wp.uint8(0):
            continue
        va = tri_verts[ti * 3 + 0]
        vb = tri_verts[ti * 3 + 1]
        vc = tri_verts[ti * 3 + 2]
        # Exact JS StaticTrackSurface Y-overlap prefilter
        tri_max_y = wp.max(wp.max(va[1], vb[1]), vc[1])
        tri_min_y = wp.min(wp.min(va[1], vb[1]), vc[1])
        if tri_max_y < bmin[2] or bmax[2] < tri_min_y:
            continue
        if triangle_intersects_obb(va, vb, vc, center, axis0, axis1, axis2, half_ext) == 0:
            continue
        key = first_cell_key_in_rect(
            ti, min_x, max_x, min_y, max_y, cell_w, cell_offsets, cell_tris
        )
        # Skip triangles outside the cell rectangle (matches JS cell grid domain)
        if key == wp.uint64(0xFFFFFFFFFFFFFFFF):
            continue
        if has_cursor != 0 and key <= cursor_after_key:
            continue

        # Maintain sorted top-K (K = OBB_WINDOW = 32) smallest keys strictly > cursor_after_key
        # SoA (32, B) layout coalesces accesses across adjacent env threads.
        if count < OBB_WINDOW:
            pos = count
            while pos > 0 and out_keys[pos - 1, env_idx] > key:
                out_keys[pos, env_idx] = out_keys[pos - 1, env_idx]
                out_tris[pos, env_idx] = out_tris[pos - 1, env_idx]
                pos -= 1
            out_keys[pos, env_idx] = key
            out_tris[pos, env_idx] = ti
            count += 1
        else:
            has_more = 1
            if key < out_keys[OBB_WINDOW - 1, env_idx]:
                pos = OBB_WINDOW - 1
                while pos > 0 and out_keys[pos - 1, env_idx] > key:
                    out_keys[pos, env_idx] = out_keys[pos - 1, env_idx]
                    out_tris[pos, env_idx] = out_tris[pos - 1, env_idx]
                    pos -= 1
                out_keys[pos, env_idx] = key
                out_tris[pos, env_idx] = ti

    if has_more != 0:
        wp.atomic_add(overflow_counter, 0, 1)
    return wp.vec2i(count, has_more)


# ---------------------------------------------------------------------------
# WarpScene: owns dual static LBVHs + CSR grid + shared node-local obstacle meshes
# ---------------------------------------------------------------------------

class WarpScene:
    """GPU-resident static + dynamic obstacle scene backed by NVIDIA Warp wp.Mesh LBVHs."""

    # Contact points feed back into the next suspension step. Always use
    # Node's segment fractions and tie order here, even with fast sensors.
    physics_ray_mode = 1

    def __init__(
        self,
        assets: WarpTrackAssets,
        device: str = "cuda:0",
        parity_mode: str = "fast",
        physics_ray_mode: int = 1,
    ):
        self.assets = assets
        self.device = device
        self.parity_mode = parity_mode
        self.strict_mode = 1 if parity_mode == "strict" else 0
        # Opt-in 0 routes physics rays through wp.mesh_query_ray (two-sided Woop LBVH;
        # no JS tie-order guarantee). Default stays 1 (strict CSR).
        mode_val = 1 if int(physics_ray_mode) != 0 else 0
        if self.strict_mode != 0 and mode_val == 0:
            raise ValueError("physics_ray_mode=0 (LBVH) cannot be combined with parity_mode='strict'")
        self.physics_ray_mode = mode_val
        arr = assets.arrays
        meta = assets.meta

        # Static triangle arrays
        verts_np = np.ascontiguousarray(arr["tri_verts"], dtype=np.float32)
        all_idx_np = np.ascontiguousarray(arr["tri_indices"], dtype=np.int32)
        floor_idx_np = np.ascontiguousarray(arr["floor_indices"], dtype=np.int32)
        floor_to_orig_np = np.ascontiguousarray(arr["floor_to_orig"], dtype=np.int32)

        self.num_triangles = int(arr["tri_normals"].shape[0])
        self.wp_verts = wp.array(verts_np, dtype=wp.vec3, device=device)
        self.wp_all_indices = wp.array(all_idx_np, dtype=wp.int32, device=device)
        self.mesh_all = wp.Mesh(points=self.wp_verts, indices=self.wp_all_indices)

        self.has_floor = 1 if floor_idx_np.size > 0 else 0
        if self.has_floor:
            self.wp_floor_indices = wp.array(floor_idx_np, dtype=wp.int32, device=device)
            self.wp_floor_to_orig = wp.array(floor_to_orig_np, dtype=wp.int32, device=device)
            self.mesh_floor = wp.Mesh(points=self.wp_verts, indices=self.wp_floor_indices)
        else:
            dummy_pts = wp.array(
                np.array([[1e9, 1e9, 1e9], [1e9 + 1.0, 1e9, 1e9], [1e9, 1e9, 1e9 + 1.0]], dtype=np.float32),
                dtype=wp.vec3,
                device=device,
            )
            dummy_idx = wp.array(np.array([0, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)
            self._dummy_floor_pts = dummy_pts
            self.wp_floor_indices = dummy_idx
            self.wp_floor_to_orig = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=device)
            self.mesh_floor = wp.Mesh(points=dummy_pts, indices=dummy_idx)

        tri_normals_np = np.ascontiguousarray(arr["tri_normals"], dtype=np.float32)
        self.tri_normals = wp.array(tri_normals_np, dtype=wp.vec3, device=device)
        if self.num_triangles > 0:
            verts_f = verts_np.reshape(self.num_triangles, 3, 3)
            tri_min_y_np = np.ascontiguousarray(verts_f[:, :, 1].min(axis=1), dtype=np.float32)
            tri_max_y_np = np.ascontiguousarray(verts_f[:, :, 1].max(axis=1), dtype=np.float32)
        else:
            tri_min_y_np = np.zeros(1, dtype=np.float32)
            tri_max_y_np = np.zeros(1, dtype=np.float32)
        self.tri_min_y = wp.array(tri_min_y_np, dtype=wp.float32, device=device)
        self.tri_max_y = wp.array(tri_max_y_np, dtype=wp.float32, device=device)
        self.tri_aux = wp.array(np.ascontiguousarray(arr["tri_aux"], dtype=np.float32), dtype=wp.vec3, device=device)
        self.tri_surface_code = wp.array(np.ascontiguousarray(arr["tri_surface_code"], dtype=np.int32), dtype=wp.int32, device=device)
        self.tri_road_factor = wp.array(np.ascontiguousarray(arr["tri_road_factor"], dtype=np.float32), dtype=wp.float32, device=device)
        self.tri_road_cmd_kind = wp.array(np.ascontiguousarray(arr["tri_road_cmd_kind"], dtype=np.int32), dtype=wp.int32, device=device)
        self.tri_road_cmd_params = wp.array(np.ascontiguousarray(arr["tri_road_cmd_params"], dtype=np.float32), dtype=wp.float32, device=device)
        self.tri_rail_id = wp.array(np.ascontiguousarray(arr["tri_rail_id"], dtype=np.int32), dtype=wp.int32, device=device)
        self.tri_obb_ignored = wp.array(np.ascontiguousarray(arr["tri_obb_ignored"], dtype=np.uint8), dtype=wp.uint8, device=device)

        # CSR 4m cell grid for exact OBB ordering and strict ray mode
        grid = meta["grid"]
        self.cell_x0 = int(grid["x0"]) if grid["w"] > 0 else 0
        self.cell_y0 = int(grid["y0"]) if grid["h"] > 0 else 0
        self.cell_w = int(grid["w"])
        self.cell_h = int(grid["h"])
        raw_offsets_np = np.ascontiguousarray(arr["cell_offsets"], dtype=np.int32)
        self.cell_offsets = wp.array(raw_offsets_np, dtype=wp.int32, device=device)
        raw_cell_tris_np = np.ascontiguousarray(arr["cell_tris"], dtype=np.int32)
        cell_tris_np = raw_cell_tris_np if raw_cell_tris_np.size > 0 else np.zeros(1, dtype=np.int32)
        self.cell_tris = wp.array(cell_tris_np, dtype=wp.int32, device=device)
        cell_min_y_np = np.ascontiguousarray(arr["cell_min_y"], dtype=np.float32)
        cell_max_y_np = np.ascontiguousarray(arr["cell_max_y"], dtype=np.float32)
        if cell_min_y_np.size == 0:
            cell_min_y_np = np.array([1e30], dtype=np.float32)
            cell_max_y_np = np.array([-1e30], dtype=np.float32)
        self.cell_min_y = wp.array(cell_min_y_np, dtype=wp.float32, device=device)
        self.cell_max_y = wp.array(cell_max_y_np, dtype=wp.float32, device=device)

        # Floor-only CSR grid (abs(ny) >= FLOOR_NORMAL_Y) preserving per-cell slot order
        n_cells = self.cell_w * self.cell_h
        if n_cells > 0 and raw_cell_tris_np.size > 0 and raw_offsets_np.size == n_cells + 1:
            cell_counts = np.diff(raw_offsets_np)
            cell_ids = np.repeat(np.arange(n_cells, dtype=np.int32), cell_counts)
            if raw_cell_tris_np.size > 1:
                packed_cr = (cell_ids.astype(np.int64) << 32) | raw_cell_tris_np.astype(np.uint32).astype(np.int64)
                packed_cr.sort()
                self.cell_has_same_cell_dups = int(np.any(packed_cr[1:] == packed_cr[:-1]))
            else:
                self.cell_has_same_cell_dups = 0
            floor_eps = np.float32(0.6499999761581421)
            is_floor_np = (
                np.abs(tri_normals_np[:, 1]) >= floor_eps
                if self.num_triangles > 0
                else np.zeros(0, dtype=bool)
            )
            keep_floor = is_floor_np[raw_cell_tris_np]
            floor_tris_np = np.ascontiguousarray(raw_cell_tris_np[keep_floor], dtype=np.int32)
            floor_cell_ids = cell_ids[keep_floor]
            floor_counts = np.bincount(floor_cell_ids, minlength=n_cells).astype(np.int32)
            floor_offsets_np = np.empty(n_cells + 1, dtype=np.int32)
            floor_offsets_np[0] = 0
            np.cumsum(floor_counts, out=floor_offsets_np[1:])
            floor_min_y_np = np.full(n_cells, np.float32(np.inf), dtype=np.float32)
            floor_max_y_np = np.full(n_cells, np.float32(-np.inf), dtype=np.float32)
            if floor_tris_np.size > 0:
                np.minimum.at(floor_min_y_np, floor_cell_ids, tri_min_y_np[floor_tris_np])
                np.maximum.at(floor_max_y_np, floor_cell_ids, tri_max_y_np[floor_tris_np])
            if floor_tris_np.size == 0:
                floor_tris_np = np.zeros(1, dtype=np.int32)
        else:
            self.cell_has_same_cell_dups = 0
            floor_offsets_np = np.zeros(max(1, n_cells + 1), dtype=np.int32)
            floor_tris_np = np.zeros(1, dtype=np.int32)
            floor_min_y_np = np.full(max(1, n_cells), np.float32(np.inf), dtype=np.float32)
            floor_max_y_np = np.full(max(1, n_cells), np.float32(-np.inf), dtype=np.float32)
        self.floor_cell_offsets = wp.array(floor_offsets_np, dtype=wp.int32, device=device)
        self.floor_cell_tris = wp.array(floor_tris_np, dtype=wp.int32, device=device)
        self.floor_cell_min_y = wp.array(floor_min_y_np, dtype=wp.float32, device=device)
        self.floor_cell_max_y = wp.array(floor_max_y_np, dtype=wp.float32, device=device)

        caps = meta["capabilities"]
        self.has_special = bool(caps.get("hasSpecial", False))
        self.has_rails = bool(caps.get("hasRails", False))
        self.has_road_cmds = bool(caps.get("hasRoadCmds", False))

        # Shared static node-local obstacle wp.Mesh LBVHs
        self._init_obstacles(meta, arr, device)

    def _init_obstacles(self, meta: dict[str, Any], arr: dict[str, np.ndarray], device: str) -> None:
        obs_meta = meta.get("obstacles") or {"animators": [], "meshes": []}
        self.num_animators = len(obs_meta["animators"])
        self.num_obs_meshes = len(obs_meta["meshes"])
        self._obs_mesh_objs: list[wp.Mesh] = []
        self._obs_vert_arrs: list[wp.array] = []
        self._obs_idx_arrs: list[wp.array] = []

        obs_verts_all = np.ascontiguousarray(arr["obs_local_verts"], dtype=np.float32)
        mesh_ids = []
        mesh_tri_offsets = []
        mesh_tri_counts = []
        mesh_anim_idx = []
        mesh_node_global_idx = []

        # Flatten node hierarchy across all animators into global node index space
        anim_node_offset = []
        anim_node_count = []
        anim_vel_factor = []
        anim_press_mode = []
        anim_mesh_start = []
        anim_mesh_count = []

        node_parent = []
        node_base_pos = []
        node_base_scale = []
        node_base_basis = []
        node_has_bounds = []
        node_bounds_min = []
        node_bounds_max = []

        # Flat PRS tables (each node optionally has pos/rot/scale key ranges)
        node_has_prs = []
        node_prs_phase = []
        node_prs_freq = []
        node_prs_cycle = []
        # Channel descriptors: [offset, count, type, range_start, range_stop]
        prs_pos_desc = []
        prs_scl_desc = []
        prs_rot_kind = []  # 0=none, 2=quat, 3=euler_xyz
        prs_rot_range = []
        prs_rot_q_desc = []  # [offset, count, type]
        prs_rot_e_desc = []  # 3 axes x [offset, count, type]

        vec3_times: list[int] = []
        vec3_vals: list[list[float]] = []
        quat_times: list[int] = []
        quat_vals: list[list[float]] = []
        sc_times: list[int] = []
        sc_vals: list[float] = []
        sc_in: list[float] = []
        sc_out: list[float] = []

        global_node_base = 0

        def _append_node(nd: dict[str, Any], node_base: int) -> None:
            p = int(nd["parent"])
            node_parent.append(node_base + p if p >= 0 else -1)
            node_base_pos.append(nd["basePosition"])
            node_base_scale.append(nd["baseScale"])
            node_base_basis.append(nd["baseBasis"])
            node_has_bounds.append(1 if nd["hasBounds"] else 0)
            node_bounds_min.append(nd["boundsMin"])
            node_bounds_max.append(nd["boundsMax"])

            prs = nd.get("prs")
            if prs is None:
                node_has_prs.append(0)
                node_prs_phase.append(0)
                node_prs_freq.append(1.0)
                node_prs_cycle.append(0)
                prs_pos_desc.append([0, 0, 0, 0, 0])
                prs_scl_desc.append([0, 0, 0, 0, 0])
                prs_rot_kind.append(0)
                prs_rot_range.append([0, 0])
                prs_rot_q_desc.append([0, 0, 0])
                prs_rot_e_desc.append([0, 0, 0, 0, 0, 0, 0, 0, 0])
            else:
                node_has_prs.append(1)
                base = prs["base"]
                node_prs_phase.append(int(base["phaseWord"]))
                node_prs_freq.append(float(base["frequency"]))
                node_prs_cycle.append(int(base["cycleMode"]))

                p_ch = prs.get("position")
                if p_ch and len(p_ch["times"]) > 0:
                    off = len(vec3_times)
                    for k, tm in enumerate(p_ch["times"]):
                        vec3_times.append(int(tm))
                        vec3_vals.append(p_ch["values"][k * 3:k * 3 + 3])
                    prs_pos_desc.append([off, len(p_ch["times"]), int(p_ch["type"]), int(p_ch["range"][0]), int(p_ch["range"][1])])
                else:
                    prs_pos_desc.append([0, 0, 0, 0, 0])

                s_ch = prs.get("scale")
                if s_ch and len(s_ch["times"]) > 0:
                    off = len(vec3_times)
                    for k, tm in enumerate(s_ch["times"]):
                        vec3_times.append(int(tm))
                        vec3_vals.append(s_ch["values"][k * 3:k * 3 + 3])
                    prs_scl_desc.append([off, len(s_ch["times"]), int(s_ch["type"]), int(s_ch["range"][0]), int(s_ch["range"][1])])
                else:
                    prs_scl_desc.append([0, 0, 0, 0, 0])

                r_ch = prs.get("rotation")
                if r_ch and r_ch.get("kind") == 2 and len(r_ch["times"]) > 0:
                    off = len(quat_times)
                    for k, tm in enumerate(r_ch["times"]):
                        quat_times.append(int(tm))
                        quat_vals.append(r_ch["values"][k * 4:k * 4 + 4])
                    prs_rot_kind.append(2)
                    prs_rot_range.append([int(r_ch["range"][0]), int(r_ch["range"][1])])
                    prs_rot_q_desc.append([off, len(r_ch["times"]), int(r_ch["type"])])
                    prs_rot_e_desc.append([0, 0, 0, 0, 0, 0, 0, 0, 0])
                elif r_ch and r_ch.get("kind") == 3:
                    prs_rot_kind.append(3)
                    prs_rot_range.append([int(r_ch["range"][0]), int(r_ch["range"][1])])
                    prs_rot_q_desc.append([0, 0, 0])
                    edesc: list[int] = []
                    for ax in r_ch["axes"]:
                        off = len(sc_times)
                        for k, tm in enumerate(ax["times"]):
                            sc_times.append(int(tm))
                            sc_vals.append(float(ax["values"][k]))
                            sc_in.append(float(ax["incoming"][k]))
                            sc_out.append(float(ax["outgoing"][k]))
                        edesc.extend([off, len(ax["times"]), int(ax["type"])])
                    prs_rot_e_desc.append(edesc)
                else:
                    prs_rot_kind.append(0)
                    prs_rot_range.append([0, 0])
                    prs_rot_q_desc.append([0, 0, 0])
                    prs_rot_e_desc.append([0, 0, 0, 0, 0, 0, 0, 0, 0])

        for anim in obs_meta["animators"]:
            anim_node_offset.append(global_node_base)
            nodes = anim["nodes"]
            anim_node_count.append(len(nodes))
            anim_vel_factor.append(float(anim["velFactor"]))
            anim_press_mode.append(int(anim["pressMode"]))
            anim_mesh_start.append(int(anim["meshStart"]))
            anim_mesh_count.append(int(anim["meshCount"]))
            for nd in nodes:
                _append_node(nd, global_node_base)
            global_node_base += len(nodes)

        self.num_obs_only_nodes = global_node_base

        # Append MovingTrackSurface nodes into the same PRS node table (even when n_anim == 0)
        mr_meta = meta.get("movingRoads") or {"triCount": 0, "nodeCount": 0, "baseNodeIdx": global_node_base, "nodes": []}
        mr_nodes = mr_meta.get("nodes") or []
        mr_base_idx = int(mr_meta.get("baseNodeIdx", global_node_base))
        if mr_nodes and mr_base_idx != global_node_base:
            raise ValueError(
                f"movingRoads.baseNodeIdx ({mr_base_idx}) != obsNodeCount ({global_node_base})"
            )
        for nd in mr_nodes:
            _append_node(nd, global_node_base)
        global_node_base += len(mr_nodes)

        self.num_mr_nodes = len(mr_nodes)

        # Append ToMovableObject:type=event nodes into the same PRS node table
        ev_meta = meta.get("events") or {
            "count": 0,
            "triCount": 0,
            "mptCount": 0,
            "nodeCount": 0,
            "baseNodeIdx": global_node_base,
            "hasScaleEvents": False,
            "nodes": [],
        }
        ev_nodes = ev_meta.get("nodes") or []
        ev_base_idx = int(ev_meta.get("baseNodeIdx", global_node_base))
        if ev_nodes and ev_base_idx != global_node_base:
            raise ValueError(
                f"events.baseNodeIdx ({ev_base_idx}) != obs+mrNodeCount ({global_node_base})"
            )
        for nd in ev_nodes:
            _append_node(nd, global_node_base)
        global_node_base += len(ev_nodes)

        self.num_ev_nodes = len(ev_nodes)
        self.num_obs_nodes = global_node_base

        for m in obs_meta["meshes"]:
            tri_off = int(m["triOffset"])
            tri_cnt = int(m["triCount"])
            sub_verts = np.ascontiguousarray(obs_verts_all[tri_off * 3:(tri_off + tri_cnt) * 3], dtype=np.float32)
            sub_idx = np.arange(tri_cnt * 3, dtype=np.int32)
            wp_v = wp.array(sub_verts, dtype=wp.vec3, device=device)
            wp_i = wp.array(sub_idx, dtype=wp.int32, device=device)
            wp_m = wp.Mesh(points=wp_v, indices=wp_i)
            self._obs_vert_arrs.append(wp_v)
            self._obs_idx_arrs.append(wp_i)
            self._obs_mesh_objs.append(wp_m)
            mesh_ids.append(wp_m.id)
            mesh_tri_offsets.append(tri_off)
            mesh_tri_counts.append(tri_cnt)
            a_i = int(m["animatorIdx"])
            mesh_anim_idx.append(a_i)
            mesh_node_global_idx.append(anim_node_offset[a_i] + int(m["nodeIdx"]))

        def _arr(lst, dtype, fallback_shape):
            a = np.asarray(lst, dtype=dtype)
            if a.size == 0:
                a = np.zeros(fallback_shape, dtype=dtype)
            return wp.array(np.ascontiguousarray(a), device=device)

        self.obs_local_verts = wp.array(
            obs_verts_all if obs_verts_all.size > 0 else np.zeros((3, 3), dtype=np.float32),
            dtype=wp.vec3, device=device,
        )
        self.obs_mesh_ids = _arr(mesh_ids, np.uint64, (1,))
        self.obs_mesh_tri_off = _arr(mesh_tri_offsets, np.int32, (1,))
        self.obs_mesh_tri_cnt = _arr(mesh_tri_counts, np.int32, (1,))
        self.obs_mesh_anim_idx = _arr(mesh_anim_idx, np.int32, (1,))
        self.obs_mesh_node_idx = _arr(mesh_node_global_idx, np.int32, (1,))

        self.anim_node_offset = _arr(anim_node_offset, np.int32, (1,))
        self.anim_node_count = _arr(anim_node_count, np.int32, (1,))
        self.anim_vel_factor = _arr(anim_vel_factor, np.float32, (1,))
        self.anim_press_mode = _arr(anim_press_mode, np.int32, (1,))
        self.anim_mesh_start = _arr(anim_mesh_start, np.int32, (1,))
        self.anim_mesh_count = _arr(anim_mesh_count, np.int32, (1,))

        self.node_parent = _arr(node_parent, np.int32, (1,))
        self.node_base_pos = wp.array(
            np.ascontiguousarray(node_base_pos if node_base_pos else np.zeros((1, 3)), dtype=np.float32),
            dtype=wp.vec3, device=device,
        )
        self.node_base_scale = wp.array(
            np.ascontiguousarray(node_base_scale if node_base_scale else np.ones((1, 3)), dtype=np.float32),
            dtype=wp.vec3, device=device,
        )
        self.node_base_basis = _arr(node_base_basis, np.float32, (1, 9))
        self.node_has_bounds = _arr(node_has_bounds, np.int32, (1,))
        self.node_bounds_min = wp.array(
            np.ascontiguousarray(node_bounds_min if node_bounds_min else np.zeros((1, 3)), dtype=np.float32),
            dtype=wp.vec3, device=device,
        )
        self.node_bounds_max = wp.array(
            np.ascontiguousarray(node_bounds_max if node_bounds_max else np.zeros((1, 3)), dtype=np.float32),
            dtype=wp.vec3, device=device,
        )
        self.node_has_prs = _arr(node_has_prs, np.int32, (1,))
        self.node_prs_phase = _arr(node_prs_phase, np.uint32, (1,))
        self.node_prs_freq = _arr(node_prs_freq, np.float32, (1,))
        self.node_prs_cycle = _arr(node_prs_cycle, np.int32, (1,))
        self.prs_pos_desc = _arr(prs_pos_desc, np.int32, (1, 5))
        self.prs_scl_desc = _arr(prs_scl_desc, np.int32, (1, 5))
        self.prs_rot_kind = _arr(prs_rot_kind, np.int32, (1,))
        self.prs_rot_range = _arr(prs_rot_range, np.int32, (1, 2))
        self.prs_rot_q_desc = _arr(prs_rot_q_desc, np.int32, (1, 3))
        self.prs_rot_e_desc = _arr(prs_rot_e_desc, np.int32, (1, 9))

        self.prs_vec3_times = _arr(vec3_times, np.int32, (1,))
        self.prs_vec3_vals = wp.array(
            np.ascontiguousarray(vec3_vals if vec3_vals else np.zeros((1, 3)), dtype=np.float32),
            dtype=wp.vec3, device=device,
        )
        self.prs_quat_times = _arr(quat_times, np.int32, (1,))
        self.prs_quat_vals = wp.array(
            np.ascontiguousarray(quat_vals if quat_vals else np.zeros((1, 4)), dtype=np.float32),
            dtype=wp.vec4, device=device,
        )
        self.prs_sc_times = _arr(sc_times, np.int32, (1,))
        self.prs_sc_vals = _arr(sc_vals, np.float32, (1,))
        self.prs_sc_in = _arr(sc_in, np.float32, (1,))
        self.prs_sc_out = _arr(sc_out, np.float32, (1,))

        # Stage 4a MovingTrackSurface static tables (dummy length-1 arrays when M == 0)
        mr_node_idx_np = np.ascontiguousarray(arr.get("mr_tri_node_idx", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
        n_mr = int(mr_node_idx_np.shape[0])
        self.num_mr_tris = n_mr
        self.has_mr = 1 if n_mr > 0 else 0
        if n_mr > 0:
            self.mr_tri_node_idx = wp.array(mr_node_idx_np, dtype=wp.int32, device=device)
            mr_lv = np.ascontiguousarray(arr["mr_local_verts"], dtype=np.float32).reshape(n_mr, 3, 3)
            self.mr_local_verts = wp.array(mr_lv, dtype=wp.vec3, device=device)
            self.mr_tri_aux = wp.array(np.ascontiguousarray(arr["mr_tri_aux"], dtype=np.float32).reshape(n_mr, 3), dtype=wp.vec3, device=device)
            self.mr_tri_surf_code = wp.array(np.ascontiguousarray(arr["mr_tri_surf_code"], dtype=np.int32), dtype=wp.int32, device=device)
            self.mr_tri_road_factor = wp.array(np.ascontiguousarray(arr["mr_tri_road_factor"], dtype=np.float32), dtype=wp.float32, device=device)
            self.mr_tri_rail_id = wp.array(np.ascontiguousarray(arr["mr_tri_rail_id"], dtype=np.int32), dtype=wp.int32, device=device)
            self.mr_tri_cmd_kind = wp.array(np.ascontiguousarray(arr["mr_tri_cmd_kind"], dtype=np.int32), dtype=wp.int32, device=device)
            self.mr_tri_cmd_params = wp.array(np.ascontiguousarray(arr["mr_tri_cmd_params"], dtype=np.float32).reshape(n_mr, 4), dtype=wp.float32, device=device)
        else:
            self.mr_tri_node_idx = wp.zeros(1, dtype=wp.int32, device=device)
            self.mr_local_verts = wp.zeros((1, 3), dtype=wp.vec3, device=device)
            self.mr_tri_aux = wp.zeros(1, dtype=wp.vec3, device=device)
            self.mr_tri_surf_code = wp.zeros(1, dtype=wp.int32, device=device)
            self.mr_tri_road_factor = wp.ones(1, dtype=wp.float32, device=device)
            self.mr_tri_rail_id = wp.zeros(1, dtype=wp.int32, device=device)
            self.mr_tri_cmd_kind = wp.zeros(1, dtype=wp.int32, device=device)
            self.mr_tri_cmd_params = wp.zeros((1, 4), dtype=wp.float32, device=device)

        # Stage 4b-1 ToMovableObject:type=event static tables (dummy length-1 arrays when E == 0)
        ev_node_off_np = np.ascontiguousarray(arr.get("ev_node_offset", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
        n_ev = int(ev_node_off_np.shape[0])
        ev_tri_node_np = np.ascontiguousarray(arr.get("ev_tri_node_idx", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
        n_ev_tris = int(ev_tri_node_np.shape[0])
        ev_mpt_node_np = np.ascontiguousarray(arr.get("ev_mpt_node_idx", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
        n_ev_mpts = int(ev_mpt_node_np.shape[0])
        self.num_events = n_ev
        self.num_ev_tris = n_ev_tris
        self.num_ev_mpts = n_ev_mpts
        self.has_events = 1 if n_ev > 0 else 0
        if n_ev > 0:
            ev_scale_pct_np = np.ascontiguousarray(arr["ev_scale_pct"], dtype=np.int32)
            self.has_scale_events = 1 if (
                bool(ev_meta.get("hasScaleEvents", False))
                or bool(np.any((ev_scale_pct_np > 0) & (ev_scale_pct_np != 100)))
            ) else 0
            self.ev_node_offset = wp.array(ev_node_off_np, dtype=wp.int32, device=device)
            self.ev_node_count = wp.array(np.ascontiguousarray(arr["ev_node_count"], dtype=np.int32), dtype=wp.int32, device=device)
            self.ev_tri_offset = wp.array(np.ascontiguousarray(arr["ev_tri_offset"], dtype=np.int32), dtype=wp.int32, device=device)
            self.ev_tri_count = wp.array(np.ascontiguousarray(arr["ev_tri_count"], dtype=np.int32), dtype=wp.int32, device=device)
            self.ev_mpt_offset = wp.array(np.ascontiguousarray(arr["ev_mpt_offset"], dtype=np.int32), dtype=wp.int32, device=device)
            self.ev_mpt_count = wp.array(np.ascontiguousarray(arr["ev_mpt_count"], dtype=np.int32), dtype=wp.int32, device=device)
            self.ev_scale_pct = wp.array(ev_scale_pct_np, dtype=wp.int32, device=device)
            self.ev_gravity_div = wp.array(np.ascontiguousarray(arr["ev_gravity_div"], dtype=np.float32), dtype=wp.float32, device=device)
            if n_ev_tris > 0:
                self.ev_tri_node_idx = wp.array(ev_tri_node_np, dtype=wp.int32, device=device)
                self.ev_tri_local = wp.array(
                    np.ascontiguousarray(arr["ev_tri_local"], dtype=np.float32).reshape(n_ev_tris, 3, 3),
                    dtype=wp.vec3, device=device,
                )
            else:
                self.ev_tri_node_idx = wp.zeros(1, dtype=wp.int32, device=device)
                self.ev_tri_local = wp.zeros((1, 3), dtype=wp.vec3, device=device)
            if n_ev_mpts > 0:
                self.ev_mpt_node_idx = wp.array(ev_mpt_node_np, dtype=wp.int32, device=device)
                self.ev_mpt_local = wp.array(
                    np.ascontiguousarray(arr["ev_mpt_local"], dtype=np.float32).reshape(n_ev_mpts, 3),
                    dtype=wp.vec3, device=device,
                )
            else:
                self.ev_mpt_node_idx = wp.zeros(1, dtype=wp.int32, device=device)
                self.ev_mpt_local = wp.zeros(1, dtype=wp.vec3, device=device)
        else:
            self.has_scale_events = 0
            self.ev_node_offset = wp.zeros(1, dtype=wp.int32, device=device)
            self.ev_node_count = wp.zeros(1, dtype=wp.int32, device=device)
            self.ev_tri_offset = wp.zeros(1, dtype=wp.int32, device=device)
            self.ev_tri_count = wp.zeros(1, dtype=wp.int32, device=device)
            self.ev_mpt_offset = wp.zeros(1, dtype=wp.int32, device=device)
            self.ev_mpt_count = wp.zeros(1, dtype=wp.int32, device=device)
            self.ev_scale_pct = wp.full(1, -1, dtype=wp.int32, device=device)
            self.ev_gravity_div = wp.zeros(1, dtype=wp.float32, device=device)
            self.ev_tri_node_idx = wp.zeros(1, dtype=wp.int32, device=device)
            self.ev_tri_local = wp.zeros((1, 3), dtype=wp.vec3, device=device)
            self.ev_mpt_node_idx = wp.zeros(1, dtype=wp.int32, device=device)
            self.ev_mpt_local = wp.zeros(1, dtype=wp.vec3, device=device)
