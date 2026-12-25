"""Botanical 3D majestic wide-crowned Japanese Sakura tree, stones, blossoms & petal physics."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class BranchSeg:
    p0: np.ndarray        # (3,)
    p1: np.ndarray        # (3,)
    r0: float
    r1: float
    depth: int            # 0=trunk, 1=primary, 2=secondary, 3=tertiary, 4=twig, 5=root
    grow_start: float     # normalized [0..1] in skeleton phase
    grow_end: float
    height_norm: float    # [0..1] for upward solidification wave
    seed: float


@dataclass
class RockPoly:
    verts: np.ndarray     # (V, 3)
    faces: np.ndarray     # (F, 3) int
    edges: np.ndarray     # (E, 2) int
    normals: np.ndarray   # (F, 3)
    center: np.ndarray    # (3,)
    dist_norm: float      # [0..1] radial reveal order
    shade_bias: float


@dataclass
class SakuraSceneData:
    branches: List[BranchSeg]
    branch_p0: np.ndarray        # (B, 3)
    branch_p1: np.ndarray        # (B, 3)
    branch_r0: np.ndarray        # (B,)
    branch_r1: np.ndarray        # (B,)
    branch_depth: np.ndarray     # (B,)
    branch_gs: np.ndarray        # (B,)
    branch_ge: np.ndarray        # (B,)
    branch_hn: np.ndarray        # (B,)
    branch_seed: np.ndarray      # (B,)
    rocks: List[RockPoly]

    # Blossom canopy cloud (~19,000 crisp sprites)
    blossom_pos: np.ndarray      # (N, 3)
    blossom_size: np.ndarray     # (N,)
    blossom_color: np.ndarray    # (N, 3) linear RGB [0..1.4]
    blossom_order: np.ndarray    # (N,) [0..1] radial blooming wave
    blossom_kind: np.ndarray     # (N,) int 0=5-petal hero, 1=soft cluster, 2=sparkle bud
    blossom_angle: np.ndarray    # (N,) rad
    blossom_sway: np.ndarray     # (N,) weight for wind sway
    blossom_layer: np.ndarray    # (N,) [0..1] 0=inner warm deep, 1=outer crisp bright

    # Swirling falling petals (~820 3D tumbling petals)
    petal_origin: np.ndarray     # (P, 3)
    petal_t0: np.ndarray         # (P,) launch time in seconds
    petal_speed: np.ndarray      # (P,) fall speed
    petal_phase: np.ndarray      # (P,)
    petal_swirl_r: np.ndarray    # (P,)
    petal_spin: np.ndarray       # (P, 3) angular velocity
    petal_color: np.ndarray      # (P, 3) linear RGB
    petal_size: np.ndarray       # (P,)
    petal_kind: np.ndarray       # (P,) 0=air swirl, 1=foreground bokeh, 2=ground resting

    # Twinkling stars & rising ambient motes
    star_dir: np.ndarray         # (S, 3)
    star_bright: np.ndarray      # (S,)
    star_phase: np.ndarray       # (S,)
    mote_base: np.ndarray        # (M, 3)
    mote_phase: np.ndarray       # (M,)
    mote_speed: np.ndarray       # (M,)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / max(n, 1e-8)


def _ortho_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a = _normalize(axis)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(a[0]) < 0.8 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u = _normalize(np.cross(a, ref))
    v = _normalize(np.cross(a, u))
    return u, v


def _make_icosphere_rock(
    rng: np.random.Generator,
    center: np.ndarray,
    rx: float,
    ry: float,
    rz: float,
    yaw: float,
) -> RockPoly:
    """Create a faceted low-poly garden basalt boulder matching the reference aesthetic."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    base_v = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float32)
    base_v /= np.linalg.norm(base_v, axis=1, keepdims=True)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)

    # Organic facet perturbation
    scale = rng.uniform(0.76, 1.18, size=(len(base_v), 1)).astype(np.float32)
    verts = base_v * scale
    # Flatten bottom slightly so rocks sit solidly on ground y=0
    verts[:, 1] = np.where(verts[:, 1] < -0.25, verts[:, 1] * 0.42 - 0.14, verts[:, 1])
    verts *= np.array([rx, ry, rz], dtype=np.float32)
    # Shift bottom cleanly onto y = -0.04
    verts[:, 1] -= verts[:, 1].min() + 0.04

    cy, sy = math.cos(yaw), math.sin(yaw)
    rot = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    verts = verts @ rot.T + center[None, :]

    # Unique edges
    edge_set = set()
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            edge_set.add((int(min(u, v)), int(max(u, v))))
    edges = np.array(sorted(edge_set), dtype=np.int32)

    # Outward face normals
    normals = np.zeros((len(faces), 3), dtype=np.float32)
    rc = verts.mean(axis=0)
    for fi, (a, b, c) in enumerate(faces):
        n = np.cross(verts[b] - verts[a], verts[c] - verts[a])
        nn = _normalize(n)
        fc = (verts[a] + verts[b] + verts[c]) / 3.0
        if np.dot(nn, fc - rc) < 0:
            nn = -nn
        normals[fi] = nn

    dist = float(np.linalg.norm(center[[0, 2]]))
    return RockPoly(
        verts=verts,
        faces=faces,
        edges=edges,
        normals=normals,
        center=verts.mean(axis=0),
        dist_norm=float(np.clip((dist - 0.55) / 2.0, 0.0, 1.0)),
        shade_bias=float(rng.uniform(-0.08, 0.10)),
    )


def build_sakura_scene(seed: int = 2026) -> SakuraSceneData:
    rng = np.random.default_rng(seed)
    branches: List[BranchSeg] = []
    twig_tips: List[Tuple[np.ndarray, float, np.ndarray]] = []  # (pos, depth_factor, dir)
    cluster_nodes: List[Tuple[np.ndarray, float, float]] = []  # (pos, radius, crown_height_norm)

    def add_curved_chain(
        start: np.ndarray,
        dir0: np.ndarray,
        length: float,
        r_start: float,
        r_end: float,
        n_segs: int,
        depth: int,
        gs: float,
        ge: float,
        curl_vec: np.ndarray,
        droop: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        p = start.astype(np.float32).copy()
        d = _normalize(dir0.astype(np.float32))
        seg_len = length / n_segs
        for s in range(n_segs):
            u0 = s / n_segs
            u1 = (s + 1) / n_segs
            # Smooth curve + gravity droop at outer ends
            step_d = _normalize(
                d
                + curl_vec * (0.28 * (0.5 + 0.5 * u1))
                + np.array([0.0, -droop * (u1 ** 1.3), 0.0], dtype=np.float32)
            )
            p_next = p + step_d * seg_len
            if p_next[1] < 0.02 and depth != 5:
                p_next[1] = 0.02
            ra = r_start + (r_end - r_start) * (u0 ** 0.85)
            rb = r_start + (r_end - r_start) * (u1 ** 0.85)
            ts0 = gs + (ge - gs) * u0
            ts1 = gs + (ge - gs) * u1
            hn = float(np.clip(0.5 * (p[1] + p_next[1]) / 5.75, 0.0, 1.0))
            branches.append(BranchSeg(
                p0=p.copy(), p1=p_next.copy(), r0=float(ra), r1=float(rb),
                depth=depth, grow_start=float(ts0), grow_end=float(ts1),
                height_norm=hn, seed=float(rng.uniform(0.0, 100.0)),
            ))
            p = p_next
            d = step_d
        return p, d

    # --- 1. FLARED SURFACE ROOTS (depth=5) ---
    n_roots = 7
    for ri in range(n_roots):
        ang = ri * (2.0 * math.pi / n_roots) + float(rng.uniform(-0.22, 0.22))
        rad_dir = np.array([math.cos(ang), -0.52, math.sin(ang)], dtype=np.float32)
        curl = np.array([-math.sin(ang) * rng.uniform(-0.22, 0.22), -0.22, math.cos(ang) * rng.uniform(-0.22, 0.22)], dtype=np.float32)
        r_len = float(rng.uniform(0.80, 1.24))
        add_curved_chain(
            np.array([math.cos(ang) * 0.18, 0.30, math.sin(ang) * 0.18], dtype=np.float32),
            rad_dir, r_len, 0.15, 0.04, 4, depth=5, gs=0.14, ge=0.30, curl_vec=curl, droop=0.25
        )

    # --- 2. MAJESTIC GNARLED TRUNK (depth=0) ---
    # Taller sculptural slight S-curve rising cleanly so trunk stands heroically under the full dome!
    trunk_pts = [
        np.array([0.00, 0.00, 0.00], dtype=np.float32),
        np.array([-0.08, 0.56, 0.04], dtype=np.float32),
        np.array([-0.14, 1.15, 0.07], dtype=np.float32),
        np.array([-0.06, 1.78, 0.03], dtype=np.float32),
        np.array([0.06, 2.34, -0.03], dtype=np.float32),
        np.array([0.04, 2.78, -0.02], dtype=np.float32),
    ]
    trunk_r = [0.44, 0.33, 0.28, 0.26, 0.24, 0.21]
    for s in range(len(trunk_pts) - 1):
        u0 = s / (len(trunk_pts) - 1)
        u1 = (s + 1) / (len(trunk_pts) - 1)
        hn = float(np.clip(0.5 * (trunk_pts[s][1] + trunk_pts[s + 1][1]) / 6.3, 0.0, 1.0))
        branches.append(BranchSeg(
            p0=trunk_pts[s], p1=trunk_pts[s + 1],
            r0=trunk_r[s], r1=trunk_r[s + 1],
            depth=0, grow_start=0.18 + 0.18 * u0, grow_end=0.18 + 0.18 * u1,
            height_norm=hn, seed=float(rng.uniform(0.0, 100.0)),
        ))

    crown_base = trunk_pts[-1]
    low_anchor = trunk_pts[3]

    # --- 3. RECURSIVE WIDE-CROWN UMBRELLA DOME (8 balanced boughs!) ---
    def grow_branch(
        start: np.ndarray,
        dir0: np.ndarray,
        length: float,
        r0: float,
        depth: int,
        gs: float,
        span: float,
    ) -> None:
        if depth > 4:
            twig_tips.append((start.copy(), 1.0, _normalize(dir0)))
            cluster_nodes.append((start.copy(), float(rng.uniform(0.36, 0.62)), float(np.clip(start[1] / 6.3, 0.0, 1.0))))
            return

        n_segs = {1: 4, 2: 3, 3: 2, 4: 2}[depth]
        horiz = np.array([dir0[0], 0.0, dir0[2]], dtype=np.float32)
        if np.linalg.norm(horiz) < 0.05:
            ang = float(rng.uniform(0, 2 * math.pi))
            horiz = np.array([math.cos(ang), 0.0, math.sin(ang)], dtype=np.float32)
        horiz = _normalize(horiz)
        perp = np.array([-horiz[2], 0.0, horiz[0]], dtype=np.float32)
        curl = perp * float(rng.uniform(-0.28, 0.28)) + np.array([0.0, float(rng.uniform(0.02, 0.26)), 0.0], dtype=np.float32)
        droop = 0.03 if depth == 1 else (0.08 if depth == 2 else (0.16 if depth == 3 else 0.24))
        r1 = r0 * (0.64 if depth < 3 else 0.56)
        ge = min(0.98, gs + span)

        end, end_dir = add_curved_chain(start, dir0, length, r0, r1, n_segs, depth, gs, ge, curl, droop=droop)

        if depth >= 3:
            cluster_nodes.append((end.copy(), float(rng.uniform(0.42, 0.72)), float(np.clip(end[1] / 6.3, 0.0, 1.0))))
            twig_tips.append((end.copy(), depth / 4.0, end_dir))

        if depth == 1:
            n_children = 3
        elif depth == 2:
            n_children = 3 if rng.random() < 0.52 else 2
        elif depth == 3:
            n_children = 3 if rng.random() < 0.36 else 2
        else:
            n_children = 2

        u_ax, v_ax = _ortho_basis(end_dir)
        base_phi = float(rng.uniform(0.0, 2.0 * math.pi))
        for ci in range(n_children):
            phi = base_phi + ci * (2.0 * math.pi / n_children) + float(rng.uniform(-0.30, 0.30))
            spread = {1: 0.52, 2: 0.58, 3: 0.64, 4: 0.68}[depth] * float(rng.uniform(0.78, 1.12))
            child_d = end_dir + (math.cos(phi) * u_ax + math.sin(phi) * v_ax) * spread
            outward = np.array([end[0], 0.0, end[2]], dtype=np.float32)
            out_n = np.linalg.norm(outward)
            if out_n > 0.35:
                child_d += (outward / out_n) * (0.18 if depth <= 2 else 0.09)
            # Pull inner branches gently upward to build an unbroken FULL rounded umbrella dome!
            if out_n < 1.8 and end[1] < 5.3:
                child_d[1] += 0.34
            if end[1] > 5.75:
                child_d[1] -= 0.45
            elif end[1] < 3.45:
                child_d[1] += 0.44
            else:
                child_d[1] += float(rng.uniform(-0.04, 0.24))

            child_len = length * float(rng.uniform(0.66, 0.78))
            child_r = r1 * float(rng.uniform(0.82, 0.95))
            grow_branch(end, _normalize(child_d), child_len, child_r, depth + 1, ge - span * 0.12, span * 0.80)

    # 6 radially balanced primary boughs + 2 central crown dome leaders + 1 gentle mid-left arm
    primary_specs = [
        (16.0,  0.64, 1.56, 0.150, crown_base),
        (76.0,  0.80, 1.52, 0.145, crown_base),
        (136.0, 0.68, 1.58, 0.155, crown_base),
        (196.0, 0.62, 1.54, 0.148, crown_base),
        (256.0, 0.82, 1.50, 0.142, crown_base),
        (316.0, 0.70, 1.56, 0.150, crown_base),
        # Tall lush center-dome leaders filling the classic rounded top silhouette!
        (40.0,  1.55, 1.58, 0.140, crown_base + np.array([0.0, 0.06, 0.0], dtype=np.float32)),
        (215.0, 1.48, 1.52, 0.135, crown_base + np.array([0.0, 0.06, 0.0], dtype=np.float32)),
        # Subtle mid-left sculptural bough
        (170.0, 0.56, 1.28, 0.110, low_anchor + np.array([-0.06, 0.42, 0.02], dtype=np.float32)),
    ]
    for idx, (az_deg, elev, plen, pr, origin) in enumerate(primary_specs):
        az = math.radians(az_deg + float(rng.uniform(-6.0, 6.0)))
        d = _normalize(np.array([math.cos(az), elev, math.sin(az)], dtype=np.float32))
        gs = 0.34 + (0.04 if idx == 8 else 0.015 * (idx % 3))
        grow_branch(origin, d, plen, pr, depth=1, gs=gs, span=0.16)

    # Extra delicate filigree twigs tucked cleanly inside canopy volume (never poking below eaves!)
    extra_twigs = []
    for pos, _, dvec in list(twig_tips):
        if pos[1] > 3.25 and rng.random() < 0.55:
            for _ in range(2):
                td = _normalize(dvec + rng.normal(0.0, 0.48, 3).astype(np.float32) + np.array([0.0, 0.12, 0.0], dtype=np.float32))
                tlen = float(rng.uniform(0.22, 0.38))
                end = pos + td * tlen
                if end[1] < 3.15:
                    continue
                hn = float(np.clip(end[1] / 6.3, 0.0, 1.0))
                extra_twigs.append(BranchSeg(
                    p0=pos.copy(), p1=end, r0=0.014, r1=0.005, depth=4,
                    grow_start=float(rng.uniform(0.76, 0.88)), grow_end=float(rng.uniform(0.88, 0.99)),
                    height_norm=hn, seed=float(rng.uniform(0.0, 100.0)),
                ))
    branches.extend(extra_twigs)

    # Pack branches into contiguous arrays
    branch_p0 = np.stack([b.p0 for b in branches]).astype(np.float32)
    branch_p1 = np.stack([b.p1 for b in branches]).astype(np.float32)
    branch_r0 = np.array([b.r0 for b in branches], dtype=np.float32)
    branch_r1 = np.array([b.r1 for b in branches], dtype=np.float32)
    branch_depth = np.array([b.depth for b in branches], dtype=np.int32)
    branch_gs = np.array([b.grow_start for b in branches], dtype=np.float32)
    branch_ge = np.array([b.grow_end for b in branches], dtype=np.float32)
    branch_hn = np.array([b.height_norm for b in branches], dtype=np.float32)
    branch_seed = np.array([b.seed for b in branches], dtype=np.float32)

    # --- 4. GARDEN BASALT ROCKS (ring around flared roots) ---
    rocks: List[RockPoly] = []
    rock_specs = [
        (-1.45, 0.55, 0.34, 0.25, 0.30),
        (-1.05, 1.15, 0.42, 0.30, 0.36),
        (-0.38, 1.32, 0.28, 0.20, 0.25),
        (0.45, 1.18, 0.38, 0.27, 0.34),
        (1.12, 0.82, 0.48, 0.34, 0.40),
        (1.52, 0.08, 0.30, 0.22, 0.27),
        (1.25, -0.78, 0.36, 0.25, 0.32),
        (0.55, -1.25, 0.44, 0.32, 0.36),
        (-0.48, -1.28, 0.32, 0.22, 0.28),
        (-1.26, -0.82, 0.40, 0.28, 0.34),
        (-1.68, -0.18, 0.24, 0.17, 0.22),
        (0.88, 1.48, 0.22, 0.15, 0.20),
        (-0.78, 1.60, 0.21, 0.14, 0.19),
    ]
    for rx_p, rz_p, sx, sy, sz in rock_specs:
        rocks.append(_make_icosphere_rock(
            rng,
            np.array([rx_p + rng.uniform(-0.08, 0.08), 0.0, rz_p + rng.uniform(-0.08, 0.08)], dtype=np.float32),
            sx, sy, sz, float(rng.uniform(0, 2 * math.pi)),
        ))

    # --- 5. OPULENT LAYERED SAKURA BLOSSOM CANOPY (~15,000 richly shaded sprites) ---
    # Deep velvet plum-magenta shadows -> vibrant sakura rose -> luminous blush -> moonlit ivory peaks!
    pal_shadow = np.array([0.24, 0.022, 0.078], dtype=np.float32)   # deep berry shadow pocket
    pal_deep = np.array([0.52, 0.060, 0.175], dtype=np.float32)     # #c1446c underside
    pal_rose = np.array([0.82, 0.165, 0.345], dtype=np.float32)     # #ea6d9a rich pink
    pal_pink = np.array([0.96, 0.355, 0.545], dtype=np.float32)     # #ff9ebb classic sakura
    pal_blush = np.array([1.00, 0.64, 0.76], dtype=np.float32)      # #ffd1e1 pale blush
    pal_ivory = np.array([1.00, 0.89, 0.93], dtype=np.float32)      # #fff5f8 sunlit crown peak

    crown_center = np.array([0.0, 4.72, 0.0], dtype=np.float32)
    nodes_arr = np.array([n[0] for n in cluster_nodes], dtype=np.float32)
    radii_arr = np.array([n[1] for n in cluster_nodes], dtype=np.float32)
    n_nodes = len(nodes_arr)

    N_BLOSSOMS = 15200
    picks = rng.integers(0, n_nodes, size=N_BLOSSOMS)
    u_dir = rng.normal(0.0, 1.0, size=(N_BLOSSOMS, 3)).astype(np.float32)
    u_dir /= np.maximum(np.linalg.norm(u_dir, axis=1, keepdims=True), 1e-6)
    shell = (rng.random(N_BLOSSOMS) ** 0.56).astype(np.float32)
    rad_scale = radii_arr[picks] * shell * 1.15
    offsets = u_dir * rad_scale[:, None]
    offsets[:, 1] *= 0.72
    offsets[:, 1] -= np.maximum(0.0, -u_dir[:, 1]) * 0.10

    pos = nodes_arr[picks] + offsets
    # Keep canopy elevated gracefully above the heroic dark trunk!
    pos[:, 1] = np.maximum(pos[:, 1], 2.88)

    rel = pos - crown_center[None, :]
    rel_dist = np.linalg.norm(rel * np.array([0.90, 1.10, 0.90], dtype=np.float32), axis=1)
    d_norm = np.clip((rel_dist - 0.50) / 3.25, 0.0, 1.0)
    b_order_arr = np.clip(d_norm * 0.76 + rng.uniform(0.0, 0.24, size=N_BLOSSOMS), 0.0, 1.0).astype(np.float32)

    # Rich 3D volumetric shading so billowing blossom clouds have deep shadows & glowing peaks!
    sun_dir = _normalize(np.array([0.30, 0.88, 0.36], dtype=np.float32))
    out_n = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
    lit = np.clip(0.50 + 0.50 * (out_n @ sun_dir), 0.0, 1.0)
    local_up = np.clip(0.5 + 0.5 * u_dir[:, 1], 0.0, 1.0)
    h_fac = np.clip((pos[:, 1] - 2.85) / 3.55, 0.0, 1.0)
    ao = np.clip(0.22 + 0.78 * d_norm, 0.0, 1.0)
    lum = (0.36 * lit + 0.26 * local_up + 0.28 * h_fac + 0.10 * shell) * (0.35 + 0.72 * ao)
    lum = np.clip(lum + rng.normal(0.0, 0.055, N_BLOSSOMS), 0.0, 1.0).astype(np.float32)

    col = np.zeros((N_BLOSSOMS, 3), dtype=np.float32)
    m0 = lum < 0.22
    m1 = (lum >= 0.22) & (lum < 0.44)
    m2 = (lum >= 0.44) & (lum < 0.66)
    m3 = (lum >= 0.66) & (lum < 0.85)
    m4 = lum >= 0.85
    t0 = (lum[m0] / 0.22)[:, None]
    col[m0] = pal_shadow * (1.0 - t0) + pal_deep * t0
    t1 = ((lum[m1] - 0.22) / 0.22)[:, None]
    col[m1] = pal_deep * (1.0 - t1) + pal_rose * t1
    t2 = ((lum[m2] - 0.44) / 0.22)[:, None]
    col[m2] = pal_rose * (1.0 - t2) + pal_pink * t2
    t3 = ((lum[m3] - 0.66) / 0.19)[:, None]
    col[m3] = pal_pink * (1.0 - t3) + pal_blush * t3
    t4 = ((lum[m4] - 0.85) / 0.15)[:, None]
    col[m4] = pal_blush * (1.0 - t4) + pal_ivory * t4
    # Velvet dynamic range: darker moody shadow base, luminous glowing crown crest!
    col *= (0.48 + 0.82 * (lum ** 1.45))[:, None]

    kind_roll = rng.random(N_BLOSSOMS)
    kind = np.ones(N_BLOSSOMS, dtype=np.int32)
    outer_mask = (shell > 0.54) | (d_norm > 0.55)
    kind[outer_mask & (kind_roll < 0.46)] = 0
    kind[(~outer_mask) & (kind_roll < 0.16)] = 0
    kind[kind_roll > 0.94] = 2

    size = np.where(
        kind == 0, rng.uniform(0.095, 0.175, N_BLOSSOMS),
        np.where(kind == 1, rng.uniform(0.130, 0.255, N_BLOSSOMS), rng.uniform(0.045, 0.088, N_BLOSSOMS)),
    ).astype(np.float32)
    angle = rng.uniform(0.0, 2.0 * math.pi, N_BLOSSOMS).astype(np.float32)
    sway = np.clip(0.30 + 0.85 * d_norm, 0.2, 1.25).astype(np.float32)
    layer = np.clip(0.5 * d_norm + 0.5 * lum, 0.0, 1.0).astype(np.float32)

    # --- 6. SWIRLING 3D TUMBLING PETALS (~680 refined, airy petals!) ---
    N_AIR = 490
    N_BOKEH = 26
    N_GROUND = 165
    P = N_AIR + N_BOKEH + N_GROUND

    p_src = rng.integers(0, N_BLOSSOMS, size=P)
    petal_origin = pos[p_src].copy()
    petal_t0 = np.zeros(P, dtype=np.float32)
    petal_speed = np.zeros(P, dtype=np.float32)
    petal_phase = rng.uniform(0.0, 2.0 * math.pi, P).astype(np.float32)
    petal_swirl_r = rng.uniform(0.42, 1.85, P).astype(np.float32)
    petal_spin = rng.uniform(-3.6, 3.6, size=(P, 3)).astype(np.float32)
    petal_size = np.zeros(P, dtype=np.float32)
    petal_kind = np.zeros(P, dtype=np.int32)
    petal_color = np.zeros((P, 3), dtype=np.float32)

    petal_t0[:N_AIR] = np.concatenate([
        rng.uniform(13.6, 15.5, 70),
        rng.uniform(15.5, 17.8, 220),
        rng.uniform(17.8, 20.8, N_AIR - 290),
    ]).astype(np.float32)
    petal_speed[:N_AIR] = rng.uniform(0.46, 1.08, N_AIR).astype(np.float32)
    petal_size[:N_AIR] = rng.uniform(0.056, 0.106, N_AIR).astype(np.float32)
    petal_kind[:N_AIR] = 0
    for i in range(N_AIR):
        mix = rng.random()
        petal_color[i] = pal_pink * (1.0 - mix) + pal_ivory * mix
        petal_color[i] *= float(rng.uniform(0.88, 1.24))

    # Subtle smaller foreground bokeh petals (never distracting blobs on edge!)
    s_b = N_AIR
    e_b = s_b + N_BOKEH
    petal_origin[s_b:e_b, 0] = rng.uniform(-4.2, 4.2, N_BOKEH)
    petal_origin[s_b:e_b, 1] = rng.uniform(2.0, 6.4, N_BOKEH)
    petal_origin[s_b:e_b, 2] = rng.uniform(4.4, 6.8, N_BOKEH)
    petal_t0[s_b:e_b] = rng.uniform(15.8, 20.8, N_BOKEH)
    petal_speed[s_b:e_b] = rng.uniform(0.55, 1.15, N_BOKEH)
    petal_size[s_b:e_b] = rng.uniform(0.075, 0.135, N_BOKEH)
    petal_kind[s_b:e_b] = 1
    petal_color[s_b:e_b] = pal_blush * 0.90

    # Ground resting petals around outer dark obsidian mirror ring (keeps trunk clear!)
    s_g = e_b
    ang_g = rng.uniform(0.0, 2.0 * math.pi, N_GROUND)
    rad_g = (rng.random(N_GROUND) ** 0.56) * 3.8 + 1.05
    petal_origin[s_g:, 0] = np.cos(ang_g) * rad_g
    petal_origin[s_g:, 1] = 0.025
    petal_origin[s_g:, 2] = np.sin(ang_g) * rad_g
    petal_t0[s_g:] = rng.uniform(14.8, 20.5, N_GROUND)
    petal_speed[s_g:] = 0.0
    petal_size[s_g:] = rng.uniform(0.052, 0.095, N_GROUND)
    petal_kind[s_g:] = 2
    for i in range(s_g, P):
        mix = rng.random()
        petal_color[i] = (pal_rose * 0.45 + pal_pink * 0.55) * (1.0 - mix) + pal_blush * mix
        petal_color[i] *= float(rng.uniform(0.60, 0.92))

    # --- 7. TWINKLING STARS & AMBIENT RISING MOTES ---
    S = 260
    s_az = rng.uniform(0.0, 2.0 * math.pi, S)
    s_el = rng.uniform(0.05, 0.92, S)  # above horizon
    star_dir = np.stack([
        np.cos(s_el) * np.cos(s_az),
        np.sin(s_el),
        np.cos(s_el) * np.sin(s_az),
    ], axis=1).astype(np.float32)
    star_bright = (rng.random(S) ** 2.4 * 0.92 + 0.08).astype(np.float32)
    star_phase = rng.uniform(0.0, 2.0 * math.pi, S).astype(np.float32)

    M = 110
    m_az = rng.uniform(0.0, 2.0 * math.pi, M)
    m_rad = rng.uniform(0.6, 3.8, M)
    mote_base = np.stack([
        np.cos(m_az) * m_rad,
        rng.uniform(0.15, 5.4, M),
        np.sin(m_az) * m_rad,
    ], axis=1).astype(np.float32)
    mote_phase = rng.uniform(0.0, 2.0 * math.pi, M).astype(np.float32)
    mote_speed = rng.uniform(0.22, 0.58, M).astype(np.float32)

    return SakuraSceneData(
        branches=branches,
        branch_p0=branch_p0,
        branch_p1=branch_p1,
        branch_r0=branch_r0,
        branch_r1=branch_r1,
        branch_depth=branch_depth,
        branch_gs=branch_gs,
        branch_ge=branch_ge,
        branch_hn=branch_hn,
        branch_seed=branch_seed,
        rocks=rocks,
        blossom_pos=pos,
        blossom_size=size,
        blossom_color=col,
        blossom_order=b_order_arr,
        blossom_kind=kind,
        blossom_angle=angle,
        blossom_sway=sway,
        blossom_layer=layer,
        petal_origin=petal_origin,
        petal_t0=petal_t0,
        petal_speed=petal_speed,
        petal_phase=petal_phase,
        petal_swirl_r=petal_swirl_r,
        petal_spin=petal_spin,
        petal_color=petal_color,
        petal_size=petal_size,
        petal_kind=petal_kind,
        star_dir=star_dir,
        star_bright=star_bright,
        star_phase=star_phase,
        mote_base=mote_base,
        mote_phase=mote_phase,
        mote_speed=mote_speed,
    )


if __name__ == "__main__":
    s = build_sakura_scene()
    print(
        f"Sakura built: {len(s.branches)} branch segs, "
        f"{len(s.rocks)} rocks, {len(s.blossom_pos)} blossoms, "
        f"{len(s.petal_origin)} petals"
    )
    print(
        f"Canopy span X=[{s.blossom_pos[:,0].min():.2f}, {s.blossom_pos[:,0].max():.2f}], "
        f"Y=[{s.blossom_pos[:,1].min():.2f}, {s.blossom_pos[:,1].max():.2f}], "
        f"Z=[{s.blossom_pos[:,2].min():.2f}, {s.blossom_pos[:,2].max():.2f}]"
    )
