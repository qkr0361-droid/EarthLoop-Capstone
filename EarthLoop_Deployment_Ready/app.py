"""EarthLoop — local Streamlit prototype for capstone earthworks simulation.
Run: python -m streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path
from dataclasses import asdict

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from engine import (
    Rates, ScanTransform, compare_costs, decode_scan, grid_export_csv,
    heightmap, make_grid, material_balance, plan_remaining, recommend_text, report_json,
    transform_scan, valid_bounds, volumes_delta, zone_actions, plan_box_transfers,
)

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="EarthLoop | 스마트 토공", page_icon="🪨", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.6rem; max-width:1240px}
h1,h2,h3{letter-spacing:-.04em}
div[data-testid="stMetric"]{border-radius:14px;padding:16px 18px;background:#f3f6fa;border:1px solid #e2e8f0}
[data-testid="stMetricLabel"]{font-size:13px}
[data-testid="stMetricValue"]{font-weight:700}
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
    fig.update_layout(title=label, height=440, margin=dict(l=0,r=0,t=40,b=0),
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
    fig.update_layout(title=title, height=430, margin=dict(l=40,r=0,t=40,b=40),
                      xaxis_title="X (m)", yaxis_title="Y (m)",
                      yaxis_scaleanchor="x", plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


st.title("🪨 EarthLoop")
st.caption("iPhone 3D 스캔 → 굴착/성토 위치·체적 계산 → 토공비 비교 → 다음 작업 추천 → 재측정 검증")
st.info("**실증용 시제품:** 스캔 파일의 좌표·높이 정합 및 기준점 검증 없이는 측정 수량을 신뢰할 수 없습니다. 비용은 입력 단가를 적용한 예측치이며 실제 공사비/기성 수량이 아닙니다.", icon="ℹ️")

with st.sidebar:
    st.header("① 데이터")
    mode = st.radio("데이터 불러오기", ["예제로 바로 시작", "아이폰 스캔 파일 업로드"], index=0)
    demo = mode == "예제로 바로 시작"
    if demo:
        st.success("모형 예제 4개 지형이 자동으로 적용됩니다.")
        before_file = after_file = design_file = verify_file = None
    else:
        st.caption("지원 파일: CSV(x,y,z), XYZ, PTS, TXT, OBJ, PLY, STL, GLB, GLTF. GLB는 1개 파일로 내보내는 것을 권장합니다.")
        before_file = st.file_uploader("① 최초 지형 (필수)", type=["csv","xyz","txt","pts","obj","ply","stl","glb","gltf"], key="f_before")
        after_file = st.file_uploader("② 현재 지형 (필수)", type=["csv","xyz","txt","pts","obj","ply","stl","glb","gltf"], key="f_after")
        design_file = st.file_uploader("③ 계획 지형 (AI 작업 추천용)", type=["csv","xyz","txt","pts","obj","ply","stl","glb","gltf"], key="f_design")
        verify_file = st.file_uploader("④ 추천 작업 후 재측정 (선택)", type=["csv","xyz","txt","pts","obj","ply","stl","glb","gltf"], key="f_verify")
        if before_file is None or after_file is None:
            st.warning("첫 번째와 두 번째 스캔 파일을 넣어주세요. 지금은 예제 모드를 이용할 수 있습니다.")
            st.stop()
    st.header("② 스캔 좌표 설정")
    unit = st.selectbox("파일 좌표 단위", ["m","cm","mm"], index=0,
                        help="앱에서 내보낸 3D 파일이 m, cm, mm 중 무엇인지 확인하세요. STL 파일은 단위를 저장하지 않습니다.")
    vertical = st.selectbox("지표면 수직축", ["Z","Y","X"], index=0)
    inverted = st.checkbox("높이 방향 반전", value=False)
    st.caption("각 스캔에서 고정된 기준판/기준점을 이용해 동일한 좌표로 정렬해야 합니다.")
    with st.expander("전후/계획/검증 개별 정합 보정", expanded=False):
        st.caption("입력값 단위는 m/도입니다. 두 스캔의 좌표 원점과 방향 차이를 먼저 정합한 뒤 조정하세요.")
        adjustments = {}
        for key, name in [("after","② 현재"),("design","③ 계획"),("verify","④ 재측정")]:
            st.markdown(f"**{name}**")
            adjustments[key] = (
                st.number_input(f"X 이동(m) {key}", value=0.0, step=0.01, format="%.3f", key=f"dx_{key}"),
                st.number_input(f"Y 이동(m) {key}", value=0.0, step=0.01, format="%.3f", key=f"dy_{key}"),
                st.number_input(f"Z 이동(m) {key}", value=0.0, step=0.01, format="%.3f", key=f"dz_{key}"),
                st.number_input(f"Z축 회전(°) {key}", value=0.0, step=1.0, format="%.2f", key=f"yaw_{key}"),
            )
    st.header("③ 측정/표시 설정")
    nx = st.slider("격자 해상도", min_value=12, max_value=90, value=40, step=2)
    noise_cm = st.slider("무시할 높이 변화 (cm)", min_value=0.0, max_value=8.0, value=0.0 if demo else 1.0, step=0.5)
    scale = st.number_input("모형 ↔ 가상 현장 선형 축척 1:N", min_value=1, max_value=1000,
                            value=10 if demo else 1, step=1, help="N=10이면 부피는 1,000배. 이는 실험용 가상 환산이며 실제 현장 수량이 아닙니다.")
    st.header("④ 공사비 입력")
    excavation = st.number_input("절토 작업 (원/원지반m³)", min_value=0, value=5000, step=1000)
    placement = st.number_input("성토·다짐 (원/다짐m³)", min_value=0, value=3500, step=500)
    internal_haul = st.number_input("현장 내부 운반 (원/다짐m³)", min_value=0, value=3500, step=500)
    import_fill = st.number_input("외부 반입 (원/다짐m³)", min_value=0, value=20000, step=1000)
    export_cut = st.number_input("외부 반출·처리 (원/원지반m³)", min_value=0, value=15000, step=1000)
    eligible_pct = st.slider("현장 토사 재사용 가능 비율(%)", 0, 100, 90, 5)
    yield_ratio = st.number_input("원지반 1m³당 다짐 체적(m³)", min_value=0.1, max_value=2.0, value=0.85,
                                  step=0.05, format="%.2f")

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
        st.stop()
    overlap = ((common[1]-common[0])*(common[3]-common[2]) /
               max(1e-15,(bb[1]-bb[0])*(bb[3]-bb[2])))
    with st.expander("📐 측정 영역(ROI) 확인 및 직접 조정", expanded=False):
        st.caption("모든 스캔의 공통 영역을 기본으로 사용합니다. 가장자리/상자 벽은 제외하고 **흙 상부 표면만** 포함하세요.")
        c1,c2,c3,c4=st.columns(4)
        with c1: x0=st.number_input("X 최소(m)", value=float(round(common[0],4)), format="%.4f")
        with c2: x1=st.number_input("X 최대(m)", value=float(round(common[1],4)), format="%.4f")
        with c3: y0=st.number_input("Y 최소(m)", value=float(round(common[2],4)), format="%.4f")
        with c4: y1=st.number_input("Y 최대(m)", value=float(round(common[3],4)), format="%.4f")
    # If expander controls have not been evaluated they still exist because Streamlit executes them.
    bounds = (x0,x1,y0,y1)
    if x1<=x0 or y1<=y0:
        st.error("측정 영역의 최대값은 최소값보다 커야 합니다.")
        st.stop()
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
        st.stop()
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
    st.stop()

rates = Rates(float(excavation), float(placement), float(internal_haul),
              float(import_fill), float(export_cut), float(eligible_pct), float(yield_ratio))
vol_factor = float(scale)**3
cost = compare_costs(remaining["cut_m3"]*vol_factor,
                     remaining["fill_m3"]*vol_factor, rates) if remaining is not None else None
cost_verified = compare_costs(at_verified["cut_m3"]*vol_factor,
                             at_verified["fill_m3"]*vol_factor, rates) if at_verified is not None else None

if overlap < 0.80:
    st.warning(f"스캔 데이터의 공통 XY 영역이 기준 스캔의 약 {overlap:.0%}입니다. 자동 영역 교집합은 **좌표 정합이 아니므로** 고정 기준점으로 재정렬해야 합니다.")
if shared_coverage < 0.85:
    st.warning(f"전체 분석 격자의 공통 측정 범위가 {shared_coverage:.0%}입니다. 빈 영역은 계산에서 제외되었습니다. 스캔 범위를 보완하세요.")
if min(coverage.values()) < 0.65:
    st.warning("일부 스캔은 직접 측정된 격자가 65% 미만입니다. 결측 보간이 결과에 큰 영향을 줄 수 있습니다.")
if not demo:
    st.warning("실제 스캔은 스마트폰의 위치/방향이 달라질 수 있습니다. **고정 지형을 2번 연속 스캔했을 때 가짜 토공량이 얼마나 나오는지** 먼저 확인하세요.")

st.subheader("현황 — 최초 스캔과 현재 스캔 비교")
c1,c2,c3,c4=st.columns(4)
c1.metric("현재까지 굴착(절토)", f"{changed['cut_m3']*1000:,.2f} L")
c2.metric("현재까지 추가(성토)", f"{changed['fill_m3']*1000:,.2f} L")
c3.metric("공통 분석 격자", f"{shared_coverage:.0%}")
c4.metric("실험상 모형 → 현장", f"1:{scale}" if scale>1 else "실측 1:1")
st.caption("모형 체적은 리터(L, 1L = 0.001m³)로 표시합니다. 실제 시공비 계산에는 원지반/다짐 체적 기준을 구분해야 합니다.")

if remaining is not None:
    c1,c2,c3,c4=st.columns(4)
    c1.metric("잔여 절토 (환산)", f"{remaining['cut_m3']*vol_factor:.4f} m³")
    c2.metric("잔여 성토 (환산)", f"{remaining['fill_m3']*vol_factor:.4f} m³")
    c3.metric("토사 재사용 예상비", f"{cost['reuse_krw']:,.0f} 원")
    c4.metric("외부 처리 대비 회피비", f"{cost['estimated_avoidance_krw']:,.0f} 원")

view1,view2,view3,view4,view5=st.tabs(["🗺️ 3D · 위치", "💸 토공비 분석", "🤖 다음 작업 추천", "🔁 재측정 · 결과 다운로드", "🚚 A·B·C 운반 계획"])
with view1:
    a,b=st.columns([1.1,1])
    with a:
        st.plotly_chart(plot_surface(after,changed["diff"],bounds,"현재 지형 — 최초 대비 높이 변화"),use_container_width=True)
    with b:
        st.plotly_chart(plot_map(changed["diff"],bounds,"파낸 위치(빨강) / 쌓은 위치(파랑)"),use_container_width=True)
    if remaining is not None:
        st.plotly_chart(plot_map(remaining["diff"],bounds,"앞으로 할 일: 잔여 절토(빨강) / 성토(파랑)"),use_container_width=True)
    st.caption("메시 정점과 점군을 XY 격자로 변환한 2.5D 표면 분석입니다. 수직 벽체·동굴·급경사는 분석 대상에 적합하지 않습니다.")
with view2:
    st.markdown("#### 현장에서 이미 이동한 흙 — 실제 반입·반출 기록")
    st.caption("스캔에서는 파고 쌓은 위치와 체적만 알 수 있습니다. **외부에서 가져왔는지**는 별도 작업 기록이 있어야 식별 가능합니다.")
    q1,q2=st.columns(2)
    with q1:
        import_l=st.number_input("외부 반입으로 기록한 흙(L, 모형 기준)",min_value=0.0,
                                 value=0.0, step=0.5, format="%.2f")
    with q2:
        export_l=st.number_input("외부 반출로 기록한 흙(L, 모형 기준)",min_value=0.0,
                                 value=0.0, step=0.5, format="%.2f")
    past_cut=changed['cut_m3']*vol_factor
    past_fill=changed['fill_m3']*vol_factor
    logged_import=import_l/1000*vol_factor
    logged_export=export_l/1000*vol_factor
    balance=material_balance(past_cut,past_fill,logged_import,logged_export,yield_ratio)
    estimated_done=(past_cut*excavation+past_fill*placement+
                    max(0.,balance['internal_placement_compacted_m3'])*internal_haul+
                    logged_import*import_fill+logged_export*export_cut)
    q3,q4=st.columns(2)
    q3.metric("이동 기록에 따른 추정 작업비",f"{estimated_done:,.0f} 원")
    q4.metric("미확인 토사 잔량(원지반 환산)",f"{balance['remaining_bank_m3']:.4f} m³")
    if balance['inconsistent_import']:
        st.error("반입 기록량이 실제 성토 변화량보다 큽니다. 반입 후 현장 적치/반출 등 추가 이동 기록을 확인하세요.")
    if balance['material_deficit']:
        st.warning("실측 성토량을 설명할 현장 굴착토가 부족합니다. 외부 반입 기록, 체적환산계수, 스캔 오차를 확인하세요.")
    st.caption("미확인 잔량이 +이면 현장 내 적치 또는 측정 범위 밖 반출 가능성이 있습니다. 이는 질량 보존 검증을 대체하지 않습니다.")
    st.divider()
    st.markdown("#### 앞으로 남은 작업의 예상 비용")
    if cost is None:
        st.info("③ 계획 지형을 입력하면 앞으로 필요한 절토·성토 작업비를 계산할 수 있습니다.")
    else:
        cc1,cc2=st.columns(2)
        with cc1:
            st.metric("전량 외부 반출·반입 시",f"{cost['no_reuse_krw']:,.0f} 원")
            st.metric("현장 유용토 우선 시",f"{cost['reuse_krw']:,.0f} 원")
        with cc2:
            st.metric("절감 가능액 (단순 시나리오)",f"{cost['estimated_avoidance_krw']:,.0f} 원")
            st.metric("재사용하는 성토 물량",f"{cost['reused_fill_m3']:.4f} m³")
        fig=go.Figure(go.Bar(x=["현장 유용 없음", "유용토 우선"],
                             y=[cost["no_reuse_krw"],cost["reuse_krw"]],
                             marker_color=["#8898aa","#217a73"],
                             text=[f"{cost['no_reuse_krw']:,.0f}원",f"{cost['reuse_krw']:,.0f}원"],textposition="outside"))
        fig.update_layout(height=340,yaxis_title="비용 (원)",margin=dict(l=20,r=20,t=20,b=20),
                          paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
        d1,d2,d3=st.columns(3)
        d1.metric("유용토 (다짐 m³)",f"{cost['reused_fill_m3']:.4f}")
        d2.metric("외부 반입 (다짐 m³)",f"{cost['imported_fill_m3']:.4f}")
        d3.metric("외부 반출 (원지반 m³)",f"{cost['exported_bank_m3']:.4f}")
        st.warning("토질 적합성, 토량변화율, 원지반·느슨한·다짐 상태, 운반 거리, 실제 노무·장비·단가는 현장 검토가 필요합니다. 일단 입력 계수만으로 비교하는 교육용 계산입니다.")
with view3:
    if remaining is None:
        st.info("추천을 보려면 ③ 계획 지형을 넣어주세요. 현재 지형과 계획면의 차이가 기준입니다.")
    else:
        actions=zone_actions(after,design,shared,bounds,noise_cm=noise_cm)
        st.markdown(recommend_text(cost,actions))
        if actions:
            import pandas as pd
            st.dataframe(pd.DataFrame(actions).rename(columns={"action":"작업","x_m":"X(m)","y_m":"Y(m)","height_delta_cm":"높이차(cm)","cell_volume_m3":"셀 체적(m³)"}),
                         use_container_width=True,hide_index=True)
        st.caption("위 작업은 규칙 기반 자동 추천입니다. 생성형 AI를 사용하지 않아도 비용과 수량 근거를 검증할 수 있습니다.")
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
                             "비용":{k:round(v,2) for k,v in cost.items() if isinstance(v,(int,float))},
                             "최대_작업위치":actions[:5],"모형_축척":scale}
                    completion=client.chat.completions.create(model=api_model,
                        messages=[
                            {"role":"system","content":"당신은 토공량 분석 보고서 보조자입니다. 제공한 JSON 외 수치나 측정사실은 만들지 마세요. 토질 적합성/원지반·다짐체적/정합오차/안전검토 제약을 한 문장씩 언급하세요. 300자 이내 한국어로 가장 실행 가능한 다음 작업과 검증 방법을 설명하세요. 실제 공사비 절감으로 단정하지 마세요."},
                            {"role":"user","content":json.dumps(summary,ensure_ascii=False)}],
                        temperature=0.1,max_tokens=400)
                    st.success(completion.choices[0].message.content)
                except Exception as e:
                    st.error(f"API 호출에 실패했습니다. 모델명, 키, 요금/네트워크 설정을 확인하세요. 상세: {str(e)[:300]}")
with view4:
    if verified is None:
        st.info("④ 추천 작업 후 스캔을 입력하면 전후 변화를 검증할 수 있습니다.")
    else:
        verify_delta=volumes_delta(after,verified,bounds,shared,noise_cm)
        st.subheader("추천 후 실제 지형 변화")
        v1,v2,v3=st.columns(3)
        v1.metric("추가 굴착(모형)",f"{verify_delta['cut_m3']*1000:.2f} L")
        v2.metric("추가 성토(모형)",f"{verify_delta['fill_m3']*1000:.2f} L")
        if at_verified is not None:
            v3.metric("재측정 후 잔여 작업비",f"{cost_verified['reuse_krw']:,.0f} 원")
            st.metric("재측정으로 확인된 잔여 예상비의 변화 (기존 - 새 예측)",
                      f"{cost['reuse_krw']-cost_verified['reuse_krw']:,.0f} 원",
                      help="실제 실현 수익이 아니라 잔여 작업량 변화에 따른 예상비 차이입니다. 수행된 작업 비용은 별도 기록해야 합니다.")
        st.plotly_chart(plot_map(verify_delta["diff"],bounds,"추천 작업 수행 후 재측정 변화"),use_container_width=True)
        work_spend=st.number_input("추천 작업 수행에 실제 사용한 비용(원, 선택)",min_value=0,value=0,step=1000)
        if cost is not None and cost_verified is not None:
            forecast_final=work_spend+cost_verified["reuse_krw"]
            st.metric("수행비 + 앞으로 남은 예상비",f"{forecast_final:,.0f} 원")
            st.caption("이 값은 입력된 실제 수행비와 남은 작업의 단순 추정비의 합입니다. 추천하지 않은 대안과의 실제 차익을 의미하지 않습니다.")
    x,y=make_grid(bounds,nx,nx)
    st.download_button("📥 격자별 측정·계획 데이터 CSV",data=grid_export_csv(x,y,before,after,design,verified),
                       file_name="earthloop_grid_result.csv",mime="text/csv")
    meta={"demo":demo,"unit":unit,"axis":vertical,"grid":nx,"noise_cm":noise_cm,
          "scale_ratio":scale,"common_coverage":shared_coverage}
    report_cost = cost if cost is not None else {}
    st.download_button("📥 결과·단가 설정 JSON", data=report_json(report_cost,changed,bounds,meta),
                       file_name="earthloop_report.json",mime="application/json")


with view5:
    st.subheader("🚚 A·B·C 흙 상자 운반 계획 — 교육용")
    st.info("이 탭은 상자별로 **직접 측정·검증한 잔여 토공량(L)**을 입력합니다. 기존 3D 스캔 한 장에서 A·B·C를 자동 인식하거나 분리하지 않습니다.")
    st.markdown("**상자별 순 잔여량 입력**  ·  +는 남는 흙(절토 후 확보 가능한 양), −는 부족한 흙(성토 필요량)")
    b1, b2, b3 = st.columns(3)
    with b1:
        net_a = st.number_input("A 상자 잔여량(L)", value=1.8, step=0.1, format="%.2f", key="abc_a", help="예시값: +1.8L, 실제 측정값으로 바꿔주세요")
    with b2:
        net_b = st.number_input("B 상자 잔여량(L)", value=-2.7, step=0.1, format="%.2f", key="abc_b", help="예시값: -2.7L, 실제 측정값으로 바꿔주세요")
    with b3:
        net_c = st.number_input("C 상자 잔여량(L)", value=0.9, step=0.1, format="%.2f", key="abc_c", help="예시값: +0.9L, 실제 측정값으로 바꿔주세요")
    st.caption("처음 보이는 1.8 / -2.7 / 0.9L는 **가상 시연값**입니다. 실제 실험 데이터가 아닙니다. 상자 내 잉여/부족량이 함께 있다면 내부에서 먼저 상쇄한 순량을 입력하세요.")
    st.markdown("**상자 사이 실제 이동거리**를 입력하세요. 직선거리보다 흙을 옮기는 이동 경로 길이를 사용하는 편이 적절합니다.")
    d1, d2, d3 = st.columns(3)
    with d1:
        dist_ab = st.number_input("A ↔ B 거리(m)", min_value=0.0, value=1.0, step=0.1, key="abc_dab")
    with d2:
        dist_ac = st.number_input("A ↔ C 거리(m)", min_value=0.0, value=1.0, step=0.1, key="abc_dac")
    with d3:
        dist_bc = st.number_input("B ↔ C 거리(m)", min_value=0.0, value=1.0, step=0.1, key="abc_dbc")
    price = st.number_input("실험용 운반 단가 (원 / L·m)", min_value=0.0, value=0.0, step=10.0,
                            help="실제 운반비가 아닌 교육용 가정 단가입니다. 0원이면 거리·물량만 비교합니다.", key="abc_cost")
    try:
        planner = plan_box_transfers(
            {'A': net_a, 'B': net_b, 'C': net_c},
            {'AB': dist_ab, 'AC': dist_ac, 'BC': dist_bc}, price,
        )
    except ValueError as exc:
        st.error(f"A·B·C 운반 배분 계산 실패: {exc}")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("운반 추천량", f"{planner['transported_l']:.2f} L")
        m2.metric("남은 부족량", f"{planner['unmet_l']:.2f} L")
        m3.metric("남는 잔량", f"{planner['unused_l']:.2f} L")
        m4.metric("운반 비용(가정)", f"{planner['cost_krw']:,.0f} 원")
        st.caption(f"선정 경로의 Σ(운반량×거리) = {planner['weighted_distance_l_m']:.2f} L·m · 같은 체적 상태, 토사 재사용 100%, 체적 환산 1:1을 가정한 **교육용 모델**입니다.")
        if planner['routes']:
            import pandas as pd
            table = pd.DataFrame(planner['routes'])
            table = table.round({'운반량(L)': 3, '거리(m)': 2, '운반량×거리(L·m)': 3, '예상비용(원)': 1})
            st.markdown("#### 추천 운반 경로")
            st.dataframe(table, use_container_width=True, hide_index=True)
            st.download_button("📥 A·B·C 운반 계획 CSV 저장", data=table.to_csv(index=False).encode('utf-8-sig'),
                               file_name='earthloop_abc_transport.csv', mime='text/csv')
            srcs = [r['출발'] for r in planner['routes']]
            dsts = [r['도착'] for r in planner['routes']]
            nodes = sorted(set(srcs + dsts))
            left = [s for s in nodes if s in srcs]
            right = [t for t in nodes if t in dsts]
            names = [f"{s} (남는 흙)" for s in left] + [f"{t} (부족한 흙)" for t in right]
            src_ids = [left.index(r['출발']) for r in planner['routes']]
            dst_ids = [len(left) + right.index(r['도착']) for r in planner['routes']]
            fig = go.Figure(go.Sankey(
                node=dict(label=names, pad=18, thickness=16),
                link=dict(source=src_ids, target=dst_ids,
                          value=[r['운반량(L)'] for r in planner['routes']],
                          customdata=[f"{r['거리(m)']:.2f}m" for r in planner['routes']],
                          hovertemplate="운반량 %{value:.2f}L / 이동거리 %{customdata}<extra></extra>")))
            fig.update_layout(title="흙 이동 흐름 (너비 = 운반량)", height=300,
                              margin=dict(l=12,r=12,t=48,b=15),
                              paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("현재 입력값으로는 상자 사이에 옮길 흙이 없습니다. 각 상자의 +잔여량과 −부족량을 확인하세요.")
        if planner['unmet_l'] > 1e-8:
            st.warning(f"부족한 흙 {planner['unmet_l']:.2f}L는 상자 간 이동만으로 채울 수 없습니다. 별도 반입 또는 계획고 조정이 필요합니다.")
        if planner['unused_l'] > 1e-8:
            st.info(f"남는 흙 {planner['unused_l']:.2f}L는 임시 적치 또는 별도 처리 계획이 필요합니다.")
        st.warning("**검증 범위:** 입력한 상자별 체적과 거리를 기준으로 *물량×거리 합계*가 작은 운반 배분안을 계산합니다. 현장 차량 동선 탐색, AI 학습, 실제 토질·다짐·운반비 최적화나 공사비 검증을 수행한 것은 아닙니다.")

st.divider()
st.caption("EarthLoop v0.1 · 교육용 프로토타입 · 파일은 현재 실행 중인 로컬 PC에서 처리 (AI API 버튼 사용 시 요약 수치가 API 제공자로 전송됨).")
