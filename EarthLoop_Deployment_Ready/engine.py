"""EarthLoop: desktop-grade prototype for surface-to-surface earthworks analysis.

All internal coordinates and volume values are SI (m, m^3). A scan's origin is
NOT guaranteed to match another scan's origin; users must register the files
against unchanged reference markers/frames before claiming measured quantities.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

MAX_INPUT_POINTS = 450_000


@dataclass(frozen=True)
class ScanTransform:
    unit: str = "m"
    vertical: str = "Z"
    inverted: bool = False
    shift_x: float = 0.0
    shift_y: float = 0.0
    shift_z: float = 0.0
    yaw_deg: float = 0.0


def decode_scan(content: bytes, filename: str) -> np.ndarray:
    """Returns Nx3 source-coordinate points from CSV/XYZ/PTS/OBJ/PLY/STL/GLB/GLTF.

    Meshes are sampled on faces to improve surface coverage; point clouds are
    read from vertices. Visual textures are ignored.
    """
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(BytesIO(content), sep=None, engine="python")
        df.columns = [str(c).strip().lower() for c in df.columns]
        if not set(("x", "y", "z")).issubset(df.columns):
            raise ValueError("CSV에는 x, y, z 열이 필요합니다. 예제 파일 형식을 확인하세요.")
        points = df[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    elif ext in (".xyz", ".txt", ".pts"):
        # Accept whitespace separated x y z, ignoring occasional headers/comment lines.
        rows = []
        for line in content.decode("utf-8-sig", errors="replace").splitlines():
            vals = line.replace(",", " ").split()
            if len(vals) < 3 or vals[0].startswith("#"):
                continue
            try:
                rows.append((float(vals[0]), float(vals[1]), float(vals[2])))
            except ValueError:
                continue
        if not rows:
            raise ValueError("XYZ/PTS 파일에서 X Y Z 좌표를 읽지 못했습니다.")
        points = np.asarray(rows, dtype=np.float64)
    elif ext in (".obj", ".ply", ".stl", ".glb", ".gltf"):
        import trimesh
        # glTF with external buffers won't work as a standalone file; recommend GLB.
        geometry = trimesh.load(BytesIO(content), file_type=ext.lstrip("."), process=False)
        if isinstance(geometry, trimesh.Scene):
            if not geometry.geometry:
                raise ValueError("3D 파일에 기하 데이터가 없습니다.")
            geometry = geometry.to_geometry()
        if hasattr(geometry, "faces") and len(geometry.faces) > 0:
            n = min(MAX_INPUT_POINTS, max(60_000, min(240_000, len(geometry.faces) * 3)))
            points, _ = trimesh.sample.sample_surface(geometry, n)
        elif hasattr(geometry, "vertices"):
            points = np.asarray(geometry.vertices, dtype=np.float64)
        else:
            raise ValueError("해당 3D 파일에는 읽을 수 있는 메시/점군이 없습니다.")
    else:
        raise ValueError("지원하는 파일: CSV, XYZ, TXT, PTS, OBJ, PLY, STL, GLB, GLTF")
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("좌표 데이터의 형식이 잘못되었습니다.")
    points = points[:, :3]
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 16:
        raise ValueError("유효한 3차원 측정점이 16개 이상 필요합니다.")
    if len(points) > MAX_INPUT_POINTS:
        # Deterministic fixed sampling to constrain RAM/CPU.
        index = np.linspace(0, len(points) - 1, MAX_INPUT_POINTS, dtype=np.int64)
        points = points[index]
    return points


def transform_scan(points: np.ndarray, tr: ScanTransform) -> np.ndarray:
    ratio = {"m": 1.0, "cm": 0.01, "mm": 0.001}[tr.unit]
    pts = points.astype(np.float64, copy=True) * ratio
    if tr.vertical == "X":
        pts = pts[:, [1, 2, 0]]
    elif tr.vertical == "Y":
        pts = pts[:, [0, 2, 1]]
    if tr.inverted:
        pts[:, 2] *= -1
    ang = math.radians(tr.yaw_deg)
    if abs(ang) > 1e-10:
        ca, sa = math.cos(ang), math.sin(ang)
        # Rotate around local (0, 0) because shift must be a transparent rigid transform.
        xy = pts[:, :2].copy()
        pts[:, 0] = xy[:, 0] * ca - xy[:, 1] * sa
        pts[:, 1] = xy[:, 0] * sa + xy[:, 1] * ca
    pts += np.array([tr.shift_x, tr.shift_y, tr.shift_z], dtype=np.float64)
    return pts


def valid_bounds(points: np.ndarray) -> tuple[float, float, float, float]:
    xy = points[:, :2]
    left, bottom = np.quantile(xy, 0.01, axis=0)
    right, top = np.quantile(xy, 0.99, axis=0)
    return float(left), float(right), float(bottom), float(top)


def make_grid(bounds: tuple[float, float, float, float], nx: int, ny: int):
    x0, x1, y0, y1 = bounds
    if x1 <= x0 or y1 <= y0:
        raise ValueError("측정 영역 범위가 잘못되었습니다.")
    xc = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    yc = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    return xc, yc


def heightmap(points: np.ndarray, bounds: tuple[float, float, float, float],
              nx: int, ny: int, max_hole_cells: float = 1.8):
    """Return top-surface height grid, measured coverage %, and a data-valid mask.

    Upper quartile suppresses occasional underside/bed points but is NOT a
    substitute for clipping the scan to a soil-only top surface.
    """
    x0, x1, y0, y1 = bounds
    gx = np.floor((points[:, 0] - x0) / (x1 - x0) * nx).astype(int)
    gy = np.floor((points[:, 1] - y0) / (y1 - y0) * ny).astype(int)
    keep = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
    if not np.any(keep):
        raise ValueError("스캔에 측정 영역 내부 데이터가 없습니다. 좌표와 범위를 점검하세요.")
    ids = gy[keep] * nx + gx[keep]
    vals = points[keep, 2]
    frame = pd.DataFrame({"id": ids, "z": vals})
    quantiles = frame.groupby("id")["z"].quantile(0.75)
    flat = np.full(nx * ny, np.nan, dtype=float)
    flat[quantiles.index.to_numpy(dtype=int)] = quantiles.to_numpy()
    surface = flat.reshape(ny, nx)
    valid_raw = np.isfinite(surface)
    raw_coverage = float(valid_raw.mean())
    if not valid_raw.any():
        raise ValueError("유효한 지표면 격자를 만들지 못했습니다.")
    distance, near_indices = distance_transform_edt(~valid_raw, return_indices=True)
    fillable = (~valid_raw) & (distance <= max_hole_cells)
    surface[fillable] = surface[tuple(idx[fillable] for idx in near_indices)]
    return surface, raw_coverage, np.isfinite(surface)


def volumes_delta(earlier: np.ndarray, later: np.ndarray, bounds, valid: np.ndarray,
                  noise_cm: float = 0.0):
    """Given earlier/later grids: removal = earlier > later, addition = later > earlier."""
    dy, dx = earlier.shape
    x0, x1, y0, y1 = bounds
    area = ((x1 - x0) / dx) * ((y1 - y0) / dy)
    diff = later - earlier
    threshold = max(0.0, noise_cm) / 100.0
    clean = np.where(np.abs(diff) >= threshold, diff, 0.0)
    clean = np.where(valid, clean, np.nan)
    cut = float(np.nansum(np.maximum(0, -clean)) * area)
    fill = float(np.nansum(np.maximum(0, clean)) * area)
    return {"cut_m3": cut, "fill_m3": fill, "diff": clean, "cell_area_m2": area}


def plan_remaining(current: np.ndarray, design: np.ndarray, bounds, valid, noise_cm=0.0):
    result = volumes_delta(current, design, bounds, valid, noise_cm=noise_cm)
    return result


@dataclass(frozen=True)
class Rates:
    excavation: float = 5000.0  # per m3 bank
    placement: float = 3500.0  # per m3 compacted
    internal_haul: float = 3500.0  # per m3 compacted moved within site
    import_fill: float = 20000.0  # per m3 compacted delivered
    export_cut: float = 15000.0  # per m3 bank exported
    eligible_pct: float = 90.0  # share of excavated material suitable to reuse
    compacted_yield: float = 0.85  # m3 compacted per m3 in-situ reusable cut


def compare_costs(cut_bank_m3: float, fill_compacted_m3: float, rates: Rates) -> dict:
    """Two valid *simplified* alternatives (same fixed cut and fill work).

    No reuse: export all cut, import all fill.
    Reuse: move suitable local cut into fill first, import any shortfall,
    export everything else. The user controls yield and suitability.
    """
    if min(cut_bank_m3, fill_compacted_m3) < 0:
        raise ValueError("토공량은 음수가 될 수 없습니다.")
    if not (0 <= rates.eligible_pct <= 100 and rates.compacted_yield > 0):
        raise ValueError("유용 가능 비율 또는 토량 환산계수가 올바르지 않습니다.")
    suitable_bank = cut_bank_m3 * rates.eligible_pct / 100.0
    max_reuse_fill = suitable_bank * rates.compacted_yield
    reuse_fill = min(max_reuse_fill, fill_compacted_m3)
    used_bank = reuse_fill / rates.compacted_yield
    imported = max(0.0, fill_compacted_m3 - reuse_fill)
    exported = max(0.0, cut_bank_m3 - used_bank)
    fixed_work = cut_bank_m3 * rates.excavation + fill_compacted_m3 * rates.placement
    no_reuse = fixed_work + cut_bank_m3 * rates.export_cut + fill_compacted_m3 * rates.import_fill
    reuse = (fixed_work + reuse_fill * rates.internal_haul +
             imported * rates.import_fill + exported * rates.export_cut)
    return {
        "cut_bank_m3": cut_bank_m3,
        "fill_compacted_m3": fill_compacted_m3,
        "reused_fill_m3": reuse_fill,
        "imported_fill_m3": imported,
        "exported_bank_m3": exported,
        "no_reuse_krw": no_reuse,
        "reuse_krw": reuse,
        "estimated_avoidance_krw": no_reuse - reuse,
        "fixed_work_krw": fixed_work,
        "suitable_bank_m3": suitable_bank,
        "assumptions": asdict(rates),
    }


def material_balance(observed_cut_bank: float, observed_fill_compacted: float,
                     imported_compacted: float, exported_bank: float,
                     yield_factor: float) -> dict:
    """Balance measured surface changes against manually logged outside flows.

    A survey alone can't identify origin/destination. In-situ cut volume turned
    into compacted fill must be converted with the user's volume yield factor.
    Positive stockpile bank can be valid (unmodeled storage); negative balance
    means recorded inflows are insufficient to explain placed material.
    """
    if yield_factor <= 0:
        raise ValueError("올바른 다짐 체적 환산계수가 필요합니다.")
    if min(observed_cut_bank, observed_fill_compacted, imported_compacted, exported_bank) < 0:
        raise ValueError("반출입 수량은 0 이상이어야 합니다.")
    internally_placed_fill = observed_fill_compacted - imported_compacted
    internally_used_bank = internally_placed_fill / yield_factor
    unaccounted_bank = observed_cut_bank - exported_bank - internally_used_bank
    return {
        "internal_placement_compacted_m3": internally_placed_fill,
        "internal_reuse_bank_m3": internally_used_bank,
        "remaining_bank_m3": unaccounted_bank,
        "inconsistent_import": internally_placed_fill < -1e-10,
        "material_deficit": unaccounted_bank < -1e-10,
    }


def zone_actions(current: np.ndarray, design: np.ndarray, valid: np.ndarray,
                 bounds, max_items: int = 4, noise_cm: float = 0.0) -> list[dict]:
    """Simple transparent prioritized local actions, not ML-generated quantities."""
    result = plan_remaining(current, design, bounds, valid, noise_cm)
    diff = result["diff"]
    x, y = make_grid(bounds, diff.shape[1], diff.shape[0])
    area = result["cell_area_m2"]
    actions = []
    for kind, amount in (("절토", np.maximum(-diff, 0)), ("성토", np.maximum(diff, 0))):
        flat = np.nan_to_num(amount, nan=0.0).ravel()
        if not flat.any():
            continue
        inds = np.argsort(flat)[-max_items:][::-1]
        for ind in inds:
            if flat[ind] <= 0:
                continue
            i, j = np.unravel_index(int(ind), diff.shape)
            actions.append({"action":kind, "x_m":round(float(x[j]),3),
                            "y_m":round(float(y[i]),3),
                            "height_delta_cm":round(float(flat[ind]*100),2),
                            "cell_volume_m3":round(float(flat[ind]*area),6)})
    return actions


def recommend_text(cost: dict, actions: list[dict]) -> str:
    cut = cost["cut_bank_m3"]
    fill = cost["fill_compacted_m3"]
    top_c = next((a for a in actions if a["action"]=="절토"), None)
    top_f = next((a for a in actions if a["action"]=="성토"), None)
    out = ["### 다음 작업 제안 — 계산 규칙 기반"]
    if top_c:
        out.append(f"- **굴착 우선 확인:** X={top_c['x_m']}m, Y={top_c['y_m']}m 인근 격자에서 잔여 절토 높이 약 {top_c['height_delta_cm']}cm.")
    if top_f:
        out.append(f"- **성토 우선 확인:** X={top_f['x_m']}m, Y={top_f['y_m']}m 인근 격자에서 잔여 성토 높이 약 {top_f['height_delta_cm']}cm.")
    if cut <= 1e-12 and fill <= 1e-12:
        out.append("- 입력된 계획면과 현재면이 측정 임계값 이내에서 일치합니다.")
    else:
        if cost["reused_fill_m3"] > 0:
            out.append(f"- **현장 유용토 우선 검토:** 다짐 후 체적 기준 {cost['reused_fill_m3']:.4f}m³를 재사용할 수 있다고 계산됩니다. 토질 적합성 검증 필요.")
        if cost["imported_fill_m3"] > 0:
            out.append(f"- **외부 반입 필요:** 다짐 후 체적 기준 {cost['imported_fill_m3']:.4f}m³.")
        if cost["exported_bank_m3"] > 0:
            out.append(f"- **외부 반출 필요:** 원지반 체적 기준 {cost['exported_bank_m3']:.4f}m³.")
    out.append(f"- 입력 단가 기준 전량 외부 처리 대비 **추정 회피 비용 {cost['estimated_avoidance_krw']:,.0f}원**입니다. 실제 절감액이 아닙니다.")
    return "\n".join(out)


def grid_export_csv(x: np.ndarray, y: np.ndarray, before, after, design=None, verified=None):
    xx, yy = np.meshgrid(x, y)
    output = {"x_m": xx.ravel(), "y_m": yy.ravel(),
              "before_z_m":before.ravel(), "after_z_m":after.ravel(),
              "delta_after_minus_before_m":(after-before).ravel()}
    if design is not None:
        output["design_z_m"] = design.ravel()
        output["remaining_design_minus_after_m"] = (design-after).ravel()
    if verified is not None:
        output["verified_z_m"] = verified.ravel()
    return pd.DataFrame(output).to_csv(index=False).encode("utf-8-sig")


def report_json(cost: dict, change: dict, bounds, meta: dict) -> bytes:
    clean = {"metadata":meta,"bounds_m": list(bounds),
             "measured_change": {"cut_m3":change["cut_m3"],"fill_m3":change["fill_m3"]},
             "estimate":cost,
             "disclaimer":"축소 모형/실증용 비용 추정. 기성·정산·측량 성과로 직접 사용 금지."}
    return json.dumps(clean, indent=2, ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------
# A/B/C box transport planner (educational, manual volumes).
# This is a separate, deterministic least-distance allocation:
# it does NOT infer individual box volumes from a combined scan.
# All values are measured-model liters, not actual site quantities.
# ---------------------------------------------------------
def plan_box_transfers(net_liters: dict[str, float],
                       distances_m: dict[str, float],
                       won_per_liter_meter: float = 0.0) -> dict:
    """Allocate available model soil between A/B/C at minimum L*m.

    net_liters: positive = surplus soil (supply), negative = shortage
                relative to each box's design level. Same volume state
                and 1:1 reuse are ASSUMED for this classroom model.
    distances_m: direct travel distances AB, AC, BC in metres.
    Cost is a *user-supplied example tariff* per L*m, not site pricing.
    """
    from scipy.optimize import linprog

    labels = ('A', 'B', 'C')
    if set(net_liters) != set(labels):
        raise ValueError('상자 A, B, C의 순 잉여량을 모두 입력해야 합니다.')
    numbers = [*net_liters.values(), *distances_m.values(), won_per_liter_meter]
    if not all(math.isfinite(float(x)) for x in numbers):
        raise ValueError('입력값은 유한한 숫자여야 합니다.')
    if not all(k in distances_m for k in ('AB', 'AC', 'BC')):
        raise ValueError('거리 AB, AC, BC가 필요합니다.')
    if any(float(distances_m[k]) < 0 for k in ('AB', 'AC', 'BC')):
        raise ValueError('거리는 0 이상이어야 합니다.')
    if won_per_liter_meter < 0:
        raise ValueError('운반 단가는 0 이상이어야 합니다.')

    supply = {k: max(0.0, float(net_liters[k])) for k in labels}
    demand = {k: max(0.0, -float(net_liters[k])) for k in labels}
    sources = [k for k in labels if supply[k] > 1e-9]
    sinks = [k for k in labels if demand[k] > 1e-9]
    pairs = [(s, t) for s in sources for t in sinks if s != t]
    total_supply = sum(supply.values())
    total_demand = sum(demand.values())
    target = min(total_supply, total_demand)
    route_rows = []
    if target > 1e-9 and pairs:
        distances = [float(distances_m[''.join(sorted((s,t)))]) for s,t in pairs]
        # Inequalities prevent exceeding supply or demand; equality ships
        # the largest feasible total. Objective minimizes sum(L * distance).
        a_ub = []
        b_ub = []
        for s in sources:
            a_ub.append([float(ss == s) for ss, _ in pairs])
            b_ub.append(supply[s])
        for t in sinks:
            a_ub.append([float(tt == t) for _, tt in pairs])
            b_ub.append(demand[t])
        result = linprog(
            c=distances,
            A_ub=a_ub, b_ub=b_ub,
            A_eq=[[1.0] * len(pairs)], b_eq=[target],
            bounds=(0, None), method='highs',
        )
        if not result.success:
            raise ValueError('운반 배분을 계산하지 못했습니다: ' + result.message)
        for (s, t), liters, distance in zip(pairs, result.x, distances):
            volume = max(0.0, float(liters))
            if volume <= 1e-8:
                continue
            route_rows.append({
                '출발': s,
                '도착': t,
                '운반량(L)': volume,
                '거리(m)': distance,
                '운반량×거리(L·m)': volume * distance,
                '예상비용(원)': volume * distance * won_per_liter_meter,
            })

    transported = sum(row['운반량(L)'] for row in route_rows)
    weighted_distance = sum(row['운반량×거리(L·m)'] for row in route_rows)
    return {
        'routes': route_rows,
        'available_l': total_supply,
        'needed_l': total_demand,
        'transported_l': transported,
        'unmet_l': max(0.0, total_demand - transported),
        'unused_l': max(0.0, total_supply - transported),
        'weighted_distance_l_m': weighted_distance,
        'cost_krw': weighted_distance * won_per_liter_meter,
    }
