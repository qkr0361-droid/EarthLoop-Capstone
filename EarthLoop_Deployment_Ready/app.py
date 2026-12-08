"""EarthLoop — local Streamlit prototype for capstone earthworks simulation.
Run: python -m streamlit run app.py
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from dataclasses import asdict
import math
import pandas as pd

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from engine import (
    Rates, ScanTransform, compare_costs, decode_scan, grid_export_csv,
    heightmap, make_grid, material_balance, plan_remaining, recommend_text, report_json,
    transform_scan, valid_bounds, volumes_delta, zone_actions, plan_box_transfers,
)

from standard_cost import CUT, FILL, SOIL, ROAD, haul
from integrated_plan import calculate_plan
from results_visuals import cost_summary, cost_figure, soil_breakdown, soil_figure, zone_flows, scan_flows, flow_figure, external_distance_requirements

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="MCJ EarthLoop", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1040px; padding-bottom: 2rem;}
h1,h2,h3 {letter-spacing: -.035em;}
.st-key-el_set_d_buy__auto:has(input:disabled) [data-testid="stWidgetLabel"],
.st-key-el_set_d_dump__auto:has(input:disabled) [data-testid="stWidgetLabel"] {opacity: .55;}
div[data-testid="stMetric"] {padding: 12px 14px; border: 1px solid #8b96a333; border-radius: 9px;}
[data-testid="stMetricValue"] {font-weight: 650; font-size: clamp(1.25rem, 3vw, 1.85rem);}
[data-testid="stMetricLabel"] {font-size: .86rem;}
@media (max-width: 600px) {.block-container {padding-left: 1rem; padding-right: 1rem;}}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False, max_entries=12)
def read_scan(file_bytes: bytes, filename: str):
    return decode_scan(file_bytes, filename)


def st_file_or_demo(upload, demo_file):
    if upload is None:
        return read_scan((HERE / "demo" / demo_file).read_bytes(), demo_file)
    return read_scan(upload.getvalue(), upload.name)


def plot_surface(z, delta, bounds, label="실측 지형"):
    x, y = make_grid(bounds, z.shape[1], z.shape[0])
    visible = np.where(np.isfinite(delta), delta, np.nan)
    lim = max(0.01, float(np.nanmax(np.abs(visible))) if np.any(np.isfinite(visible)) else 0.01)
    fig = go.Figure(go.Surface(x=x, y=y, z=z, surfacecolor=visible,
                               colorscale="RdBu", cmin=-lim, cmax=lim,
                               colorbar={"title":"높이 변화 (m)","thickness":14},
                               contours={"z":{"show":True,"usecolormap":False,"color":"rgba(0,0,0,0.12)","width":1}},
                               hovertemplate="X %{x:.3f}m<br>Y %{y:.3f}m<br>Z %{z:.3f}m<extra></extra>"))
    fig.update_layout(title=label, height=340, margin=dict(l=0,r=0,t=40,b=0),
                      scene=dict(xaxis_title="X (m)",yaxis_title="Y (m)",zaxis_title="높이 Z (m)",
                                 aspectmode="data", camera=dict(eye=dict(x=1.6,y=-1.6,z=1.1))),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def plot_map(diff, bounds, title="변화 위치 지도"):
    x, y = make_grid(bounds, diff.shape[1], diff.shape[0])
    max_abs = max(0.01, float(np.nanmax(np.abs(diff))) if np.isfinite(diff).any() else 0.01)
    fig = go.Figure(go.Heatmap(x=x, y=y, z=diff, colorscale="RdBu", zmin=-max_abs, zmax=max_abs,
                               colorbar=dict(title="변화 (m)"),
                               hovertemplate="X %{x:.3f}m<br>Y %{y:.3f}m<br>높이 변화 %{z:.4f}m<extra></extra>"))
    fig.update_layout(title=title, height=350, margin=dict(l=40,r=0,t=40,b=40),
                      xaxis_title="X (m)", yaxis_title="Y (m)",
                      yaxis_scaleanchor="x", plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig



def show_soil_chart(cut, internal, local, exports, stockpile, imports, density, *, scan=False):
    st.markdown("##### 토사 처리 비율")
    parts=soil_breakdown(cut,internal,local,exports,stockpile)
    if scan:parts=[("현장 재사용" if n=="구역 간 재사용" else n,v,c) for n,v,c in parts]
    fig=soil_figure(cut,parts)
    if fig is None:
        st.caption("절토량이 없거나 토량 수지가 일치하지 않아 비율을 표시하지 않습니다.")
    else:
        a,b=st.columns([1,1])
        a.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False},key="soil_scan" if scan else "soil_abc")
        with b:
            for name,v,color in parts:
                st.markdown(f"<span style='color:{color};font-size:1.15em'>●</span> **{name} · {100*v/cut:.1f}%**",unsafe_allow_html=True)
                st.caption(f"{v:,.2f}m³ · {v*density:,.2f}톤")
            st.caption("전체 절토량 대비 비율 · 원지반 환산 기준")
    if imports>1e-9:st.caption(f"별도 외부 반입 {imports:,.2f}m³ ({imports*density:,.2f}톤) — 절토량의 처리 비율에는 포함하지 않습니다.")


def show_flow_chart(flows, *, scan=False, local=0.):
    st.markdown("##### 토사 이동 흐름")
    fig=flow_figure(flows)
    if fig is None:
        st.info("추가 구역 간 운반·외부 반입·반출 또는 적치 배정이 없습니다.")
    else:
        st.caption("출발 → 도착 방향의 개념도입니다. 연결선 중앙 숫자는 원지반 환산 운반량(m³)입니다. 실제 지도나 도로 경로가 아닙니다.")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False},key="flow_scan" if scan else "flow_abc")
        colors=[("#16836D","현장 재사용"),("#3D79C5","외부 반입"),("#D38A39","외부 반출"),("#929BA8","임시 적치 배정")]
        present={f['kind'] for f in flows}
        keys=[bool(present & {'내부','현장 재사용'}),'외부 반입' in present,'외부 반출' in present,'현장 임시 적치' in present]
        st.markdown("　".join(f"<span style='color:{c}'>●</span> {label}" for (c,label),active in zip(colors,keys) if active),unsafe_allow_html=True)
        if '현장 임시 적치' in present:
            st.caption("임시 적치 화살표는 잔여토의 처리 배정량입니다. 실제 적치장 위치·이동거리·운행 횟수·비용은 산정하지 않습니다.")
        if scan:st.caption("3D 목표 지형 계획은 현장 전체 토량 기준으로 표시하며 구역별 위치를 자동 식별하지 않습니다.")
    if local>1e-9:st.caption(f"동일 구역 내 재사용 {local:,.2f}m³는 별도 덤프트럭 이동이 없다고 가정하여 화살표에서 제외합니다.")


def show_cost_chart(baseline,current,*,stockpile=False):
    st.markdown("##### 시공 방식별 비용 비교")
    summary=cost_summary(baseline,current)
    if summary is None:
        st.info("현장 임시 적치 방식에서는 이동·적치비가 별도이므로 전량 외부 처리 방식과의 비용 절감액·절감률을 표시하지 않습니다." if stockpile else "장비경비와 현장 조건 확인 후 시공 방식별 비용 비교를 표시합니다.")
        return
    difference=summary['difference']; percent=summary['percent']
    st.plotly_chart(cost_figure(baseline,current),use_container_width=True,config={"displayModeBar":False},key="cost_comparison")
    a,b=st.columns(2)
    a.metric("비용 차이" if difference==0 else "비용 절감액" if difference>0 else "비용 증가액",f"{abs(difference):,.0f}원")
    b.metric("비용 증가율" if difference<0 and percent is not None else "비용 절감률","산정 불가" if percent is None else f"{abs(percent):.1f}%")
    st.caption("비교 기준: 전량 외부 반출 후 필요한 흙을 전량 외부 반입하는 방식 대비 현장 재사용 우선 방식. 동일한 절토·성토 조건의 직접 작업비 일부 비교입니다. 입력된 공사 조건을 기준으로 산정한 비교 결과이며 실제 시공비와 차이가 발생할 수 있습니다.")
    if percent is None:st.caption("전량 외부 처리 비용이 0원이므로 비용 절감률을 계산할 수 없습니다.")
    else:st.caption("비용 절감률 = (전량 외부 처리 비용 − 내부 재사용 우선 비용) ÷ 전량 외부 처리 비용 × 100. 음수이면 비용 증가율로 표시합니다.")


def analyze_scan_geometry():
    try:
        raw = {
            "before": st_file_or_demo(before_file, "01_before.csv"),
            "after": st_file_or_demo(after_file, "02_current.csv"),
        }
        if demo or design_file is not None:
            raw["design"] = st_file_or_demo(design_file, "03_design.csv")
        if demo or verify_file is not None:
            raw["verify"] = st_file_or_demo(verify_file, "04_verified.csv")

        parsed = {}
        for key, pts in raw.items():
            adj = adjustments.get(key, (0.0,0.0,0.0,0.0))
            parsed[key] = transform_scan(pts, ScanTransform(
                unit=unit, vertical=vertical, inverted=inverted,
                shift_x=adj[0], shift_y=adj[1], shift_z=adj[2], yaw_deg=adj[3]
            ))
        bounds_by = {k:valid_bounds(v) for k,v in parsed.items()}
        bb = bounds_by["before"]
        # A common overlap ROI avoids extrapolating into unmeasured areas. The user
        # must still register matching fixed reference points prior to computing.
        common = (max(p[0] for p in bounds_by.values()), min(p[1] for p in bounds_by.values()),
                  max(p[2] for p in bounds_by.values()), min(p[3] for p in bounds_by.values()))
        if common[1] <= common[0] or common[3] <= common[2]:
            st.error("스캔 간 X/Y 좌표 영역이 겹치지 않습니다. 측량 기준점 및 좌표 정합부터 확인해주세요.")
            return None
        overlap = ((common[1]-common[0])*(common[3]-common[2]) /
                   max(1e-15,(bb[1]-bb[0])*(bb[3]-bb[2])))
        with st.expander("측정 영역 설정 · 필요할 때만", expanded=False):
            st.caption("모든 스캔의 공통 영역을 기본으로 사용합니다. 가장자리/상자 벽은 제외하고 **흙 상부 표면만** 포함하세요.")
            c1,c2,c3,c4=st.columns(4)
            with c1: x0=st.number_input("X 최소(m)", value=float(round(common[0],4)), format="%.4f", key=f"roi_x0_{common}")
            with c2: x1=st.number_input("X 최대(m)", value=float(round(common[1],4)), format="%.4f", key=f"roi_x1_{common}")
            with c3: y0=st.number_input("Y 최소(m)", value=float(round(common[2],4)), format="%.4f", key=f"roi_y0_{common}")
            with c4: y1=st.number_input("Y 최대(m)", value=float(round(common[3],4)), format="%.4f", key=f"roi_y1_{common}")
        # If expander controls have not been evaluated they still exist because Streamlit executes them.
        bounds = (x0,x1,y0,y1)
        if x1<=x0 or y1<=y0:
            st.error("측정 영역의 최대값은 최소값보다 커야 합니다.")
            return None
        surfaces = {}
        coverage = {}
        validity = {}
        for key, cloud in parsed.items():
            z, cover, mask = heightmap(cloud, bounds, nx, nx)
            surfaces[key] = z
            coverage[key] = cover
            validity[key] = mask
        shared = np.logical_and.reduce(list(validity.values()))
        shared_coverage = float(shared.mean())
        if shared_coverage < 0.05:
            st.error("공통 유효 격자가 거의 없습니다. 스캔 정합, 메시 자르기 또는 측정 범위를 점검하세요.")
            return None
        before = np.where(shared, surfaces["before"], np.nan)
        after = np.where(shared, surfaces["after"], np.nan)
        design = np.where(shared, surfaces["design"], np.nan) if "design" in surfaces else None
        verified = np.where(shared, surfaces["verify"], np.nan) if "verify" in surfaces else None
        changed = volumes_delta(before,after,bounds,shared,noise_cm)
        remaining = plan_remaining(after,design,bounds,shared,noise_cm) if design is not None else None
        at_verified = plan_remaining(verified,design,bounds,shared,noise_cm) if (design is not None and verified is not None) else None
    except Exception as exc:
        st.error(f"데이터 분석 중 오류가 발생했습니다: {exc}")
        st.info("먼저 예제 모드에서 정상 작동을 확인하고, 실제 파일은 흙 상부만 잘라서 GLB/OBJ/PLY/CSV로 내보내 주세요.")
        return None

    vol_factor = float(scale)**3
    return (bounds, overlap, coverage, shared_coverage, shared, before, after, design, verified, changed, remaining, at_verified, vol_factor)


def attach_scan_costs(geometry):
    if geometry is None:
        return None
    remaining, at_verified, vol_factor = geometry[-3:]
    rates = Rates(float(excavation), float(placement), float(internal_haul),
                  float(import_fill), float(export_cut), float(eligible_pct), float(yield_ratio))
    cost = compare_costs(remaining["cut_m3"]*vol_factor,
                         remaining["fill_m3"]*vol_factor, rates) if remaining is not None else None
    cost_verified = compare_costs(at_verified["cut_m3"]*vol_factor,
                                 at_verified["fill_m3"]*vol_factor, rates) if at_verified is not None else None

    return (*geometry, cost, cost_verified)

st.title("MCJ EarthLoop")
st.caption("명지전문대 토목공학과 캡스톤 · 토공량 분석 및 운반 계획")
st.caption("실증용 시제품 | 좌표 정합과 실측 검증 필요 · 실제 기성·정산용 수량 아님")
view_input, view_analysis, view_transport = st.tabs(["01 데이터 입력", "02 토공량 분석", "03 운반 계획"])

with view_input:
    st.subheader("스캔 데이터 입력")
    mode = st.radio("데이터 선택", ["예제로 바로 시작", "아이폰 스캔 파일 업로드"], horizontal=True)
    demo = mode == "예제로 바로 시작"
    before_file = after_file = design_file = verify_file = None
    if demo:
        st.info("가상 예제 데이터 4개를 사용합니다. 실제 측정 결과가 아닙니다.")
    else:
        st.caption("같은 구역을 촬영한 전후 파일을 넣으세요. 흙 상부 표면만 포함해야 합니다.")
        types = ["csv","xyz","txt","pts","obj","ply","stl","glb","gltf"]
        p1,p2 = st.columns(2)
        with p1:
            before_file = st.file_uploader("최초 지형 (필수)", type=types, key="f_before")
        with p2:
            after_file = st.file_uploader("현재 지형 (필수)", type=types, key="f_after")
        p3,p4 = st.columns(2)
        with p3:
            design_file = st.file_uploader("목표 지형 (선택 · 잔여량 계산)", type=types, key="f_design")
        with p4:
            verify_file = st.file_uploader("작업 후 재측정 (선택)", type=types, key="f_verify")
        st.caption("OBJ, CSV(x,y,z), XYZ, PTS, TXT, PLY, STL, GLB, GLTF 지원. 외부 버퍼가 없는 GLB 권장.")
    ready = demo or (before_file is not None and after_file is not None)
    st.markdown("#### 기본 측정 설정")
    p1,p2,p3 = st.columns(3)
    with p1:
        unit = st.selectbox("파일 좌표 단위", ["m","cm","mm"], index=0)
    with p2:
        vertical = st.selectbox("높이 방향 (수직축)", ["Z","Y","X"], index=0)
    with p3:
        display_unit = st.selectbox("체적 표시 단위", ["L (모형)", "m³ (현장)"])
    inverted = st.checkbox("높이 방향 반전", value=False)
    st.caption("고정 기준점으로 원점·높이·방향을 맞추고 실제 치수를 확인하세요. 자동 정합이 아닙니다.")
    with st.expander("정합 보정 · 필요할 때만"):
        adjustments = {}
        for key, name in [("after","현재"),("design","목표"),("verify","재측정")]:
            st.markdown(f"**{name} 지형**")
            a,b,c,d=st.columns(4)
            adjustments[key] = (
                a.number_input("X 이동(m)", value=0.0, step=0.01, format="%.3f", key=f"dx_{key}"),
                b.number_input("Y 이동(m)", value=0.0, step=0.01, format="%.3f", key=f"dy_{key}"),
                c.number_input("Z 이동(m)", value=0.0, step=0.01, format="%.3f", key=f"dz_{key}"),
                d.number_input("Z축 회전(°)", value=0.0, step=1.0, format="%.2f", key=f"yaw_{key}"),
            )
    with st.expander("격자·오차·가상 축척 설정"):
        nx = st.slider("격자 해상도", 12, 90, 40, step=2)
        noise_cm = st.slider("무시할 높이 변화 (cm)", 0.0, 8.0, 0.0 if demo else 1.0, step=0.5, key=f"noise_{demo}")
        scale = st.number_input("모형 → 가상 현장 선형 축척 1:N", min_value=1, max_value=1000, value=10 if demo else 1, step=1, key=f"scale_{demo}", help="N=10이면 체적은 1,000배. 실제 현장 측정은 1을 선택하세요.")
    if ready:
        st.caption("파일 준비 완료. 위의 ‘02 토공량 분석’에서 결과를 확인하세요.")
    else:
        st.info("최초·현재 지형 파일을 넣으면 토공량이 계산됩니다. 운반 계획의 수동 입력은 파일 없이도 사용할 수 있습니다.")

# Resolve geometry before rendering the distance widgets. Cost calculation still
# runs after all conditions are entered, using the same geometry and formulas.
with view_input:
    scan_geometry = analyze_scan_geometry() if ready else None

with view_transport:
    st.subheader("토사 운반 계획 및 비용 산정")
    st.caption("굴착기·로더 상차 → 덤프트럭 기계 운반 | 현장 내부 재사용 우선 → 부족토 반입 / 잔여토 반출")
    plan_mode=st.radio("계획 대상",["A·B·C 현장 계획", "3D 스캔 목표 지형 계획"],horizontal=True)
    scan_mode=plan_mode.startswith("3D")
    example=st.checkbox("가상 현장 시연값 사용",value=True,key="site_example")
    if example:
        st.info("시연용 가상 조건입니다. 장비 경비·토사 가격·밀도·거리 등은 가정값이며 공식 단가나 실측값이 아닙니다.")
    st.markdown("#### ① 공사 및 운반 조건")
    setting_mode=st.radio("기준 적용 방식",["기준값 자동 적용","현장 조건에 맞게 직접 설정"],horizontal=True,key="el_mode")
    custom=setting_mode.startswith("현장")
    def reset_conditions():
        # Executed before the following rerun, never mutate an instantiated widget.
        for k in list(st.session_state):
            if (k.startswith("el_set_") and not k.startswith(("el_set_qty_","el_set_dist_","el_set_d_in_","el_set_d_buy_","el_set_d_dump_"))) or k.startswith("el_confirm_"):
                del st.session_state[k]
    st.button("기준값으로 초기화",on_click=reset_conditions,key="el_reset",help="현재 선택한 공종·토질·차종·도로 기준의 숫자 기본값으로 복구합니다. 입력한 수량·거리는 유지합니다.")
    st.caption("자동 적용에서는 공종 단가·토량변화율·차량 정격·주행속도·품셈 시간/효율을 불러옵니다. 밀도·재사용률·장비 경비·수량·거리 등 현장별 입력은 두 모드 모두 수정할 수 있습니다. 직접 설정에서는 모든 계산 입력값을 수정할 수 있습니다. 선택 조건을 바꾸면 해당 기준값을 다시 불러옵니다.")
    audit=[]
    def field(box,name,ident,default,*,source="시연용 가정값 / 현장 확인 필요",locked=False,context="",lo=0.,hi=1e9,step=1.,fmt="%.2f",inactive=False):
        default=float(default)
        editable=custom or not locked
        key=f"el_set_{ident}_{context}_{'custom' if custom and locked else 'auto'}"
        value=box.number_input(name,min_value=float(lo),max_value=float(hi),value=default,step=float(step),format=fmt,key=key,disabled=not editable or inactive)
        value=float(value) if editable else default
        changed=not math.isclose(value,default,rel_tol=1e-10,abs_tol=1e-10)
        audit.append(dict(항목=name,기준값=default,적용값=value,출처="사용자 입력값" if changed else source,기준_출처=source,변경=changed))
        if changed:box.caption(f"수정됨 · 기준 {default:g} → 적용 {value:g}")
        return value
    market="2026 하반기 표준시장단가"
    manual="2026 표준품셈"
    assumed="시연용 가정값 / 현장 확인 필요"
    a,b=st.columns(2)
    cut_choice=a.selectbox("절토 공종 · 공사 규모",list(CUT))
    fill_choice=b.selectbox("성토 공종 · 다짐 조건",list(FILL))
    cut_ref,cut_code=CUT[cut_choice]; fill_ref,fill_code=FILL[fill_choice]
    excavation=field(a,"절토 단가 (원/원지반m³)","cutrate",cut_ref,source=f"{market} {cut_code}",locked=True,context=cut_code,step=100.,fmt="%.2f")
    placement=field(b,"성토·다짐 단가 (원/다짐m³)","fillrate",fill_ref,source=f"{market} {fill_code}",locked=True,context=fill_code,step=100.,fmt="%.2f")
    st.caption(f"공식 참조: {cut_code} {cut_ref:,}원/원지반m³ · {fill_code} {fill_ref:,}원/다짐m³. 적용 조건 및 중복 계상 여부 확인 필요.")
    a,b,c=st.columns(3)
    soil=a.selectbox("토질 (토량변화율)",list(SOIL))
    truck_specs={5.:3.,8.:5.,15.:10.,20.:12.,24.:15.,25.:16.,32.:20.}
    truck_choice=b.selectbox("덤프트럭 종류",list(truck_specs)+(["기타 규격"] if custom else []),index=2,format_func=lambda x:f"{x:g}톤" if isinstance(x,(int,float)) else x)
    rated=15. if truck_choice=="기타 규격" else truck_choice
    truck_context=str(truck_choice)
    eligible_pct=field(c,"재사용 가능 비율(%)","reuse",90,hi=100.,step=1.)
    l0,l1,c0,c1=SOIL[soil]
    a,b=st.columns(2)
    road=a.selectbox("내부 도로 조건",list(ROAD),index=2)
    ext_road=b.selectbox("외부 도로 조건",list(ROAD),index=5)
    with st.expander("토질·적재·장비경비 상세 설정",expanded=custom or not example):
        st.caption("L·C는 표준품셈 범위의 중간값입니다. 토질시험 결과를 우선 적용하며, 공종과 토질의 적합성을 확인하세요. 차량 정격과 적재함 기본값은 예시이며 실제 허용 적재량을 우선합니다.")
        a,b=st.columns(2)
        L=field(a,"흐트러진 체적 L","L",round((l0+l1)/2,3),source=f"{manual} 공통 8~9쪽 범위 중간값",locked=True,context=soil,lo=.1,hi=3.,step=.005,fmt="%.3f")
        yield_ratio=field(b,"다짐 체적 C","C",round((c0+c1)/2,3),source=f"{manual} 공통 8~9쪽 범위 중간값",locked=True,context=soil,lo=.1,hi=3.,step=.005,fmt="%.3f")
        a,b,c=st.columns(3)
        density=field(a,"원지반 습윤밀도(t/m³)","density",1.7,lo=.1,hi=10.,step=.1)
        payload=field(b,"차량 허용 적재중량(t)","payload",rated,source="기타 규격 입력용 임시값" if truck_choice=="기타 규격" else "선택 차량 정격 / 실제 허용량 확인",locked=True,context=truck_context,lo=.1,hi=100. if truck_choice=="기타 규격" else rated,step=.5)
        body=field(c,"차량 적재함 허용체적(m³)","body",truck_specs[rated],context=truck_context,lo=.1,hi=100.,step=.5)
        if truck_choice=="기타 규격":st.warning("기타 규격은 실제 차량의 허용 적재중량과 적재함 용적을 반드시 입력하세요. 과적을 허용하는 기능이 아닙니다.")
        a,b=st.columns(2)
        efficiency=field(a,"덤프트럭 작업효율 E (0~1)","efficiency",.9,source=f"{manual} 공통 180쪽",locked=True,lo=.01,hi=1.,step=.01)
        utilization=field(b,"실제 적재율 (0~1)","utilization",1.,source="프로그램 가정: 허용 적재량 대비 실제 적재 비율",locked=True,lo=.01,hi=1.,step=.05)
        st.caption("실제 적재율은 중량·용적 한도 중 작은 값에 곱하는 별도 현장 가정입니다. 품셈의 체적환산계수 f=1/L와 다릅니다.")
        st.markdown("**주행 속도 (km/h)**")
        a,b,c,d=st.columns(4)
        speeds=(field(a,"내부 적재","speed_il",ROAD[road][0],source=f"{manual} 공통 180쪽",locked=True,context=road,lo=.1,hi=120.),field(b,"내부 공차","speed_ie",ROAD[road][1],source=f"{manual} 공통 180쪽",locked=True,context=road,lo=.1,hi=120.))
        ext_speeds=(field(c,"외부 적재","speed_el",ROAD[ext_road][0],source=f"{manual} 공통 180쪽",locked=True,context=ext_road,lo=.1,hi=120.),field(d,"외부 공차","speed_ee",ROAD[ext_road][1],source=f"{manual} 공통 180쪽",locked=True,context=ext_road,lo=.1,hi=120.))
        st.markdown("**상차·하차 및 대기 시간**")
        a,b=st.columns(2)
        loader_type=a.selectbox("상차 장비",["굴착기","로더","기타 상차 장비"])
        load_min=field(b,"1회 상차시간(분)","load",4.,context=loader_type,lo=.1,hi=1440.,step=.5)
        a,b=st.columns(2)
        unload_group=a.selectbox("하차 토질",["모래·역·호박돌","점질토·점토","기타(직접 입력)"])
        condition=b.selectbox("하차 작업조건",["양호","보통","불량"],index=1)
        ci=["양호","보통","불량"].index(condition)
        unload_default=([.5,.8,1.1] if unload_group=="모래·역·호박돌" else [.6,1.05,1.5] if unload_group=="점질토·점토" else [1.,1.,1.])[ci]
        a,b=st.columns(2)
        unload_min=field(a,"하차시간(분)","unload",unload_default,source=assumed if unload_group.startswith("기타") else f"{manual} 공통 181쪽",locked=not unload_group.startswith("기타"),context=f"{unload_group}_{condition}",hi=1440.,step=.05)
        wait_choice=b.selectbox("적재장 진입 조건",["넓음 (0.15분)","보통 (0.42분)","협소 (0.70분)"],index=1)
        wait_min=field(b,"적재장 진입 대기(분)","wait",dict(zip(["넓음 (0.15분)","보통 (0.42분)","협소 (0.70분)"],[.15,.42,.70]))[wait_choice],source=f"{manual} 공통 181쪽",locked=True,context=wait_choice,hi=1440.,step=.01)
        a,b=st.columns(2)
        cover_choice=a.selectbox("적재함 덮개 방식",["자동","인력","해당 없음 (확인 필요)"])
        cover_min=field(b,"덮개 설치·해체(분)","cover",{"자동":.5,"인력":3.77,"해당 없음 (확인 필요)":0.}[cover_choice],source=assumed if cover_choice.startswith("해당") else f"{manual} 공통 181쪽",locked=True,context=cover_choice,hi=1440.,step=.05)
        a,b=st.columns(2)
        wi=a.checkbox("내부 운반 세륜 필요",value=False)
        we=b.checkbox("외부 운반 세륜 필요",value=True)
        wash_internal=field(a,"내부 세륜시간(분)","wash_i",1.5 if wi else 0.,source=f"{manual} 공통 181쪽" if wi else "세륜 없음 가정",locked=True,context=str(wi),hi=1440.,step=.1)
        wash_external=field(b,"외부 세륜시간(분)","wash_e",1.5 if we else 0.,source=f"{manual} 공통 181쪽" if we else "세륜 없음 가정",locked=True,context=str(we),hi=1440.,step=.1)
        st.markdown("**장비 경비 및 토사 가격 (현장별 입력)**")
        st.caption("시간당 경비는 기계손료·운전경비 등을 포함한 확인된 합계액을 입력하세요. 실제 모드에서 0은 미입력 기본값이며 확인 전 총액은 표시하지 않습니다.")
        a,b=st.columns(2)
        price_source=assumed if example else "미입력 기본값 / 현장 확인 필요"
        truck_hour=field(a,"덤프트럭 시간당 경비(원/h)","truck_hour",80000 if example else 0,source=price_source,context=f"{example}_{truck_context}",step=1000.)
        loader_hour=field(b,"상차 장비 시간당 경비(원/h)","loader_hour",100000 if example else 0,source=price_source,context=f"{example}_{loader_type}",step=1000.)
        a,b=st.columns(2)
        purchase=field(a,"토사 구입비(원/원지반m³)","purchase",12000 if example else 0,source=price_source,context=str(example),step=1000.)
        disposal=field(b,"사토장 처리비(원/원지반m³)","disposal",5000 if example else 0,source=price_source,context=str(example),step=1000.)
    kw=dict(payload=payload,density=density,L=L,body=body,speeds=speeds,load_min=load_min,unload_min=unload_min,wait_min=wait_min,cover_min=cover_min,wash_min=wash_internal,truck_hour=truck_hour,loader_hour=loader_hour,efficiency=efficiency,utilization=utilization)
    kw_ext=dict(kw,speeds=ext_speeds,wash_min=wash_external)
    capacity=haul(0,**kw)
    st.caption(f"L={L:.3f} · C={yield_ratio:.3f} · 1회 실제 적재 {capacity['loose_per_trip']:.2f}m³(운반 상태), {capacity['bank_per_trip']*density:.2f}t · 내부 {speeds[0]:g}/{speeds[1]:g} km/h · 외부 {ext_speeds[0]:g}/{ext_speeds[1]:g} km/h · E={efficiency:.2f}")
    st.markdown("#### ② 토량 및 운반거리")
    if scan_mode:
        st.caption("02 분석의 현재→목표 절토·성토량을 사용합니다. 스캔 수량 자체는 여기서 변경하지 않으며, 직접 수량을 입력하려면 A·B·C 현장 계획을 선택하세요.")
        d_in=field(st,"추가 내부 운반 편도(km)","d_in",.2,hi=1000.,step=.1)
    else:
        st.caption("구역별 원지반 절토량 및 목표 다짐 성토량을 입력합니다. 스캔에서 구역을 자동 분리하지 않습니다.")
        zones={}
        for z,co,fi in [('A',50.,0.),('B',0.,52.5),('C',40.,0.)]:
            a,b=st.columns(2)
            zones[z]=(field(a,f"{z} 절토(원지반m³)",f"qty_cut_{z}",co if example else 0.,context=str(example),step=1.),field(b,f"{z} 성토(다짐m³)",f"qty_fill_{z}",fi if example else 0.,context=str(example),step=1.))
        st.caption("현장 내부 편도거리 (실제 통행 가능한 거리)")
        dist={pair:field(col,f"{pair[0]} ↔ {pair[1]} (m)",f"dist_{pair}",val,lo=.01,hi=1e6,step=10.) for pair,col,val in zip(('AB','AC','BC'),st.columns(3),(200.,500.,300.))}
        d_in=0.
    export_surplus=True if scan_mode else st.radio("남는 토사 처리",["외부 사토장 반출","현장 임시 적치(이동·적치비 별도)"],horizontal=True)=="외부 사토장 반출"
    # A disabled input retains its last value (including a non-default distance).
    # That value remains available for the all-external comparison, never creates
    # an actual route, and is editable again as soon as a route is needed.
    if scan_mode:
        remaining_geometry=scan_geometry[-3] if scan_geometry is not None else None
        if remaining_geometry is None:
            need_buy,need_dump=False,False
            quantities_known=False
        else:
            factor=scan_geometry[-1]
            need_buy,need_dump=external_distance_requirements(remaining_geometry['cut_m3']*factor,remaining_geometry['fill_m3']*factor,yield_ratio,eligible_pct,True)
            quantities_known=True
    else:
        need_buy,need_dump=external_distance_requirements(sum(c for c,f in zones.values()),sum(f for c,f in zones.values()),yield_ratio,eligible_pct,export_surplus)
        quantities_known=True
    a,b=st.columns(2)
    d_buy=field(a,"외부 토취장 편도(km)","d_buy",2.,lo=.01,hi=1000.,step=.1,inactive=not need_buy)
    d_dump=field(b,"외부 사토장 편도(km)","d_dump",1.5,lo=.01,hi=1000.,step=.1,inactive=not need_dump)
    a.caption("목표 지형 수량 확인 필요" if not quantities_known else "외부 반입 필요 · 거리 입력 가능" if need_buy else "외부 반입 불필요 · 입력 비활성화")
    b.caption("목표 지형 수량 확인 필요" if not quantities_known else "현장 임시 적치 선택 · 입력 비활성화" if not export_surplus else "외부 반출 필요 · 거리 입력 가능" if need_dump else "외부 반출 불필요 · 입력 비활성화")
    st.caption("거리 기본값은 가상 조건이며 각 구역에서 외부 토취장·사토장까지 같은 거리로 가정합니다. 반입·반출토도 같은 밀도·환산계수로 가정합니다. 운반량이 0인 경로는 비용과 흐름도에서 제외합니다. 비활성화된 거리는 삭제하지 않으며 전량 외부 처리 비교의 기준 거리로 사용합니다.")
    if scan_mode:st.caption("3D 목표 지형 계획은 기존과 같이 잔여토 외부 반출 방식입니다. 임시 적치는 A·B·C 현장 계획에서 선택할 수 있습니다.")
    if not example:
        signature=hashlib.sha256(json.dumps([audit,cut_choice,fill_choice,soil,truck_choice,road,ext_road,loader_type,plan_mode,export_surplus,setting_mode],ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:20]
        confirmed=st.checkbox("실제 현장 조건 및 경비를 확인했습니다 (0원 구입·처리비 포함)",value=False,key=f"el_confirm_{signature}")
    else:confirmed=True
    cost_ready=confirmed and truck_hour>0 and loader_hour>0
    if not cost_ready:st.info("장비 시간당 경비와 현장 조건을 확인하면 운반 비용 및 총액을 표시합니다. 조건 변경 시 실제 모드 확인을 다시 해야 합니다.")
    changed_count=sum(item['변경'] for item in audit)
    st.caption(f"적용 기준: {setting_mode} · 기본값 대비 수정 {changed_count}개")
    with st.expander("적용 수치 · 출처 · 변경값 확인",expanded=False):
        st.caption("변경은 현재 기준값과의 차이를 뜻합니다(시간순 편집 이력 아님). 사용자 입력값의 실제 현장 적합성은 별도 검증해야 합니다. 공식 수치와 시연용 가정값을 구분합니다.")
        st.dataframe(pd.DataFrame(audit),hide_index=True,use_container_width=True)
        st.download_button("적용 조건 CSV 저장",pd.DataFrame(audit).to_csv(index=False).encode('utf-8-sig'),"earthloop_conditions.csv","text/csv")
    h_in=haul(d_in,**kw); h_buy=haul(d_buy,**kw_ext); h_dump=haul(d_dump,**kw_ext)
    internal_haul=h_in['rate']/yield_ratio if d_in>0 else 0.
    import_fill=(h_buy['rate']+purchase)/yield_ratio; export_cut=h_dump['rate']+disposal
    cost_meta=dict(source="2026 하반기 표준시장단가 토목18·33; 2026 표준품셈 공통8~9,167,179~181",plan_mode=plan_mode,setting_mode=setting_mode,example=example,cut_code=cut_code,fill_code=fill_code,cut_rate=excavation,fill_rate=placement,soil=soil,truck_choice=truck_choice,truck_rated_t=None if truck_choice=="기타 규격" else rated,loader_type=loader_type,road=road,external_road=ext_road,L=L,C=yield_ratio,eligible_pct=eligible_pct,haul_settings=kw,external_haul_settings=kw_ext,distances_km=[d_in,d_buy,d_dump],purchase=purchase,disposal=disposal,cost_ready=cost_ready,scan_cost_ready=cost_ready and scan_mode,condition_audit=audit,changed_count=changed_count,confirmed=confirmed)

def fmt_volume(v, factor=1.0):
    # Display only; engine calculations stay in SI.
    v = float(v) * factor
    if display_unit == "L (모형)":
        return f"{v*1000:,.2f} L"
    return f"{v:,.4f} m³" if abs(v)<1 else f"{v:,.2f} m³"

result = attach_scan_costs(scan_geometry)

if result is not None:
    (bounds, overlap, coverage, shared_coverage, shared, before, after, design, verified, changed, remaining, at_verified, vol_factor, cost, cost_verified) = result

with view_analysis:
    if result is None:
        st.info("‘01 데이터 입력’에서 스캔 파일과 좌표 설정을 확인하세요.")
    else:
        st.subheader("토공량 분석 결과")
        if demo:
            st.caption("가상 예제 · 실제 측정값 아님")
        else:
            st.warning("실측 검증 전 수량입니다. 고정 지형 반복 스캔과 실제 치수·기준점 확인이 필요합니다.")
        if overlap < 0.80:
            st.warning(f"공통 XY 영역 {overlap:.0%} · 기준점을 재정렬하세요.")
        if shared_coverage < 0.85:
            st.warning(f"공통 유효 격자 {shared_coverage:.0%} · 빈 영역 제외됨.")
        if min(coverage.values()) < 0.65:
            st.warning("일부 스캔의 직접 측정 격자가 65% 미만입니다. 보간 영향을 확인하세요.")
        st.markdown("**지금까지 작업한 양 · 최초 → 현재**")
        a,b=st.columns(2)
        a.metric("현재까지 절토", fmt_volume(changed['cut_m3']))
        b.metric("현재까지 성토", fmt_volume(changed['fill_m3']))
        if remaining is not None:
            st.markdown("**앞으로 필요한 양 · 현재 → 목표**")
            a,b=st.columns(2)
            a.metric("잔여 절토", fmt_volume(remaining['cut_m3']))
            b.metric("잔여 성토", fmt_volume(remaining['fill_m3']))
        else:
            st.caption("목표 지형을 추가하면 앞으로 필요한 절토·성토량을 계산할 수 있습니다.")
        st.caption(f"공통 분석 격자 {shared_coverage:.0%} · 분석 영역 {bounds[1]-bounds[0]:.3f}m × {bounds[3]-bounds[2]:.3f}m · 표시값은 스캔 체적(축척 미적용). 공통 격자는 정확도 지표가 아닙니다.")
        st.markdown("#### 절토·성토 위치")
        st.caption("빨강 = 절토 / 파랑 = 성토. 아래 지도는 목표 지형이 있으면 잔여 작업, 없으면 전후 변화입니다.")
        st.plotly_chart(plot_map(remaining['diff'] if remaining is not None else changed['diff'], bounds, "잔여 작업 지도" if remaining is not None else "작업 전후 변화 지도"), use_container_width=True)
        with st.expander("3D 지형 및 전후 변화 상세 보기"):
            st.plotly_chart(plot_surface(after,changed['diff'],bounds,"현재 지형 — 최초 대비 변화"),use_container_width=True)
            if remaining is not None:
                st.plotly_chart(plot_map(changed['diff'],bounds,"최초 대비 작업 변화"),use_container_width=True)
            st.caption("2.5D 표면 분석으로 수직 벽체·동굴·급경사에는 적합하지 않습니다.")
        if remaining is not None:
            actions=zone_actions(after,design,shared,bounds,noise_cm=noise_cm)
            with st.expander("작업 우선 위치 · 상세 좌표"):
                st.markdown(recommend_text(cost,actions) if (cost_ready and scan_mode) else recommend_text(cost,actions).rsplit("\n",1)[0])
                if actions:
                    st.dataframe(pd.DataFrame(actions).rename(columns={"action":"작업","x_m":"X(m)","y_m":"Y(m)","height_delta_cm":"높이차(cm)","cell_volume_m3":"셀 체적(m³)"}), use_container_width=True,hide_index=True)
                st.caption("규칙 기반 추천이며 상위 격자 위치를 보여줍니다. 실제 작업구역 및 안전성은 별도 검토 필요.")
            with st.expander("선택 기능: OpenAI API로 추천 이유를 한국어로 설명",expanded=False):
                st.info("API 키는 사용자가 직접 입력합니다. 누르기 전에는 외부 전송하지 않습니다. API 사용료가 발생할 수 있습니다.")
                api_key=st.text_input("OpenAI API 키",type="password",value="",placeholder="sk-...",key="openai_key")
                api_model=st.text_input("API 모델",value="gpt-4.1-mini")
                if st.button("AI 분석 설명 생성",disabled=not bool(api_key)):
                    try:
                        from openai import OpenAI
                        client=OpenAI(api_key=api_key,timeout=35.0)
                        summary={"현황":{k:round(v,6) for k,v in changed.items() if k in ("cut_m3","fill_m3")},
                                 "잔여":{k:round(v,6) for k,v in remaining.items() if k in ("cut_m3","fill_m3")},
                                 "비용":{k:round(v,2) for k,v in cost.items() if isinstance(v,(int,float)) and ((cost_ready and scan_mode) or not k.endswith("_krw"))},
                                 "최대_작업위치":actions[:5],"모형_축척":scale}
                        completion=client.chat.completions.create(model=api_model,
                            messages=[
                                {"role":"system","content":"당신은 토공량 분석 보고서 보조자입니다. 제공한 JSON 외 수치나 측정사실은 만들지 마세요. 토질 적합성/원지반·다짐체적/정합오차/안전검토 제약을 한 문장씩 언급하세요. 300자 이내 한국어로 가장 실행 가능한 다음 작업과 검증 방법을 설명하세요. 실제 공사비 절감으로 단정하지 마세요."},
                                {"role":"user","content":json.dumps(summary,ensure_ascii=False)}],
                            temperature=0.1,max_tokens=400)
                        st.success(completion.choices[0].message.content)
                    except Exception as e:
                        st.error(f"API 호출에 실패했습니다. 모델명, 키, 요금/네트워크 설정을 확인하세요. 상세: {str(e)[:300]}")
        with st.expander("재측정 및 결과 파일 다운로드"):
            if verified is None:
                st.info("④ 추천 작업 후 스캔을 입력하면 전후 변화를 검증할 수 있습니다.")
            else:
                verify_delta=volumes_delta(after,verified,bounds,shared,noise_cm)
                st.subheader("추천 후 실제 지형 변화")
                v1,v2,v3=st.columns(3)
                v1.metric("추가 굴착",fmt_volume(verify_delta['cut_m3']))
                v2.metric("추가 성토",fmt_volume(verify_delta['fill_m3']))
                if at_verified is not None and (cost_ready and scan_mode):
                    v3.metric("재측정 후 산정 잔여 작업비",f"{cost_verified['reuse_krw']:,.0f} 원")
                    st.metric("잔여 작업비 산정액 변화 (기존 - 재측정)",
                              f"{cost['reuse_krw']-cost_verified['reuse_krw']:,.0f} 원",
                              help="실제 실현 수익이 아니라 잔여 작업량 변화에 따른 산정액 차이입니다. 수행된 작업 비용은 별도 기록해야 합니다.")
                st.plotly_chart(plot_map(verify_delta["diff"],bounds,"추천 작업 수행 후 재측정 변화"),use_container_width=True)
                work_spend=st.number_input("추천 작업 수행에 실제 사용한 비용(원, 선택)",min_value=0,value=0,step=1000)
                if (cost_ready and scan_mode) and cost is not None and cost_verified is not None:
                    forecast_final=work_spend+cost_verified["reuse_krw"]
                    st.metric("실제 수행비 + 산정 잔여 작업비",f"{forecast_final:,.0f} 원")
                    st.caption("이 값은 입력된 실제 수행비와 남은 작업의 단순 추정비의 합입니다. 추천하지 않은 대안과의 실제 차익을 의미하지 않습니다.")
            x,y=make_grid(bounds,nx,nx)
            st.download_button("📥 격자별 측정·계획 데이터 CSV",data=grid_export_csv(x,y,before,after,design,verified),
                               file_name="earthloop_grid_result.csv",mime="text/csv")
            meta={"demo":demo,"unit":unit,"axis":vertical,"grid":nx,"noise_cm":noise_cm,
                  "scale_ratio":scale,"common_coverage":shared_coverage,"cost_basis":cost_meta}
            report_cost = ({k:v for k,v in cost.items() if (cost_ready and scan_mode) or (not k.endswith("_krw") and k!="assumptions")} if cost is not None else {})
            st.download_button("📥 결과·단가 설정 JSON", data=report_json(report_cost,changed,bounds,meta),
                               file_name="earthloop_report.json",mime="application/json")


with view_transport:
    st.markdown("#### ③ 운반 계획 및 비용 산정")
    def won(v):return f"{v:,.0f}원" if v is not None else "경비 미확정"
    if not scan_mode:
        try:
            plan=calculate_plan(zones,dist,C=yield_ratio,eligible_pct=eligible_pct,d_buy=d_buy,d_dump=d_dump,kw_internal=kw,kw_external=kw_ext,excavation=excavation,placement=placement,purchase=purchase,disposal=disposal,export_surplus=export_surplus,cost_ready=cost_ready)
        except ValueError as exc:st.error(str(exc))
        else:
            a,b,c=st.columns(3)
            a.metric("현장 내부 구역 간 운반",f"{plan['internal']:.2f} m³",f"{plan['internal']*density:.2f} t",delta_color="off")
            b.metric("외부 반입",f"{plan['imports']:.2f} m³",f"{plan['imports']*density:.2f} t",delta_color="off")
            c.metric("외부 반출" if export_surplus else "현장 잔여 적치",f"{plan['exports']+plan['stockpile']:.2f} m³",f"{(plan['exports']+plan['stockpile'])*density:.2f} t",delta_color="off")
            st.caption(f"모두 원지반 환산량. 동일 구역 내 재사용 {plan['local']:.2f}m³는 추가 덤프트럭 운반 없음으로 가정. 절토 {plan['cut']:.2f}m³ / 다짐 성토 {plan['fill']:.2f}m³.")
            a,b=st.columns(2); a.metric("전체 적재 운행 횟수(추정)",f"{plan['trips']}회"); b.metric("산정 직접 작업비(일부)",won(plan['total']))
            show_soil_chart(plan['cut'],plan['internal'],plan['local'],plan['exports'],plan['stockpile'],plan['imports'],density)
            show_flow_chart(zone_flows(plan,zones,yield_ratio,eligible_pct),local=plan['local'])
            if plan['rows']:
                table=pd.DataFrame(plan['rows'])
                for r in plan['rows']:
                    st.markdown(f"**{r['구분']} | {r['출발']} → {r['도착']}**　{r['원지반 환산(m³)']:.2f}m³ · {r['중량(t)']:.2f}t · {r['편도거리(m)']:,.0f}m · {r['적재 운행(회)']}회")
                with st.expander("구역별 운반 상세 및 CSV 저장"):
                    st.dataframe(table.round(2),hide_index=True,use_container_width=True)
                    st.download_button("운반 계획 CSV 저장",table.to_csv(index=False).encode('utf-8-sig'),"earthloop_site_plan.csv","text/csv")
            a,b=st.columns(2);a.metric("절토·성토 작업비",won(plan['fixed']));b.metric("운반·상차·구입·처리비",won(plan['haul_total']))
            show_cost_chart(plan['baseline'],plan['total'],stockpile=not export_surplus)
            if not export_surplus:st.warning("현장 적치 장소까지의 이동·적치 비용은 계산에서 제외합니다.")
            st.download_button("계획 및 산정 근거 JSON 저장",json.dumps(dict(conditions=cost_meta,zone_quantities=zones,zone_distances_m=dist,plan=plan),ensure_ascii=False,indent=2).encode('utf-8'),"earthloop_site_plan.json","application/json")
    elif result is None or cost is None:
        st.info("01에서 최초·현재·목표 지형을 입력하세요. 목표 지형이 없으면 앞으로의 운반량을 계산할 수 없습니다.")
    else:
        st.caption("가상 축척 환산값 · 실제 현장 수량 아님" if scale>1 or demo else "스캔 체적 기반 · 실측 검증 전")
        quantities=[cost['reused_fill_m3']/yield_ratio,cost['imported_fill_m3']/yield_ratio,cost['exported_bank_m3']]
        for col,label,v in zip(st.columns(3),["현장 재사용","외부 반입","외부 반출"],quantities):col.metric(label,f"{v:.3f} m³",f"{v*density:.3f} t",delta_color="off")
        trips=sum(math.ceil(v/h['bank_per_trip']-1e-12) for v,h in zip(quantities,[h_in,h_buy,h_dump]) if v>1e-9 and (h is not h_in or d_in>0))
        st.caption("모두 원지반 환산량. 내부 거리가 0이면 추가 차량 운반을 하지 않는 것으로 가정합니다.")
        a,b=st.columns(2);a.metric("전체 적재 운행(추정)",f"{trips}회");b.metric("절토·성토 작업비",won(cost['fixed_work_krw']))
        show_soil_chart(cost['cut_bank_m3'],quantities[0],0.,quantities[2],0.,quantities[1],density,scan=True)
        show_flow_chart(scan_flows(quantities,density,[d_in,d_buy,d_dump],[h_in,h_buy,h_dump]),scan=True)
        show_cost_chart(cost['no_reuse_krw'] if cost_ready else None,cost['reuse_krw'] if cost_ready else None)
    with st.expander("계산 기준 및 적용 범위"):
        st.write("2026년 하반기 표준시장단가 토목 18·33쪽(흙깎기·흙쌓기), 2026년 표준품셈 공통 8~9·167·179~181쪽(토량변화율·기계경비·덤프트럭).")
        st.write("1회 원지반 적재량 = min(적재중량/원지반 밀도, 적재함 용적/L) × 실제 적재율. Q = 60 × 1회 원지반 적재량 × 작업효율 E / 왕복 싸이클시간(분). 품셈 E 기본값 0.9, 체적환산계수 f=1/L(원지반 기준). 운반비 = 덤프트럭 시간당 경비/Q + 상차 장비 시간당 경비 × 상차시간/(60 × 1회 원지반 적재량).")
        st.write("표준시장단가 흙운반은 총 운반량 10,000m³ 이상 공사 적용 기준이므로 본 시제품은 표준품셈 작업능력 기반으로 추정합니다. 상차시간·경비·밀도·도로 등은 현장 확인 필요. 흙깎기에 포함된 집토·소운반은 중복 계상하지 않아야 합니다.")
        st.write("구역 간 원지반 환산 토량×편도거리 최소화(비용 자체 최소화 아님). 운반 횟수는 경로별 올림, 비용은 평균 작업능력 기반입니다. 부가세·간접비·장비 반입·최소 임대시간·상차 장비 대기비 등 제외. 단일 토질, 단일 차량 종류 가정.")
    if result is not None:
        with st.expander("별도 기록: 이미 이동한 토사 수지 확인"):
            st.caption("앞으로의 계획과 구분되는 최초→현재 스캔 기록입니다. 외부 반입·반출 여부는 스캔만으로 식별할 수 없습니다. 입력은 모형/스캔 원래 체적(m³) 기준입니다.")
            a,b=st.columns(2)
            logged_import=a.number_input("기록한 외부 반입(다짐m³)",min_value=0.,value=0.,step=.001,format="%.4f")
            logged_export=b.number_input("기록한 외부 반출(원지반m³)",min_value=0.,value=0.,step=.001,format="%.4f")
            balance=material_balance(changed['cut_m3'],changed['fill_m3'],logged_import,logged_export,yield_ratio)
            st.metric("미확인 잔량(원지반 환산)",f"{balance['remaining_bank_m3']:.4f} m³")
            if balance['material_deficit']:st.warning("반입 기록, 토량변화율 또는 스캔 오차를 확인하세요.")
            if balance['inconsistent_import']:st.warning("반입 기록이 성토 변화량보다 큽니다. 적치 등 추가 기록을 확인하세요.")
            st.caption("잔량이 양수이면 적치 또는 측정 범위 밖 이동 가능성이 있습니다. 과거 비용은 미래 거리로 추정하지 않습니다.")

st.divider()
st.caption("MCJ EarthLoop · 2026 공사비 기준 참조 · 교육용 시제품 | 업로드 파일은 실행 서버에서 분석됩니다. 선택적 AI 설명 기능 사용 시 요약 수치가 API 제공자로 전송됩니다.")
