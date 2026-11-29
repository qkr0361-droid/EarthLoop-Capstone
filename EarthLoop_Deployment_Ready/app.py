"""EarthLoop — local Streamlit prototype for capstone earthworks simulation.
Run: python -m streamlit run app.py
"""
from __future__ import annotations

import json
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

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="MCJ EarthLoop", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1040px; padding-bottom: 2rem;}
h1,h2,h3 {letter-spacing: -.035em;}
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


def analyze_scans():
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

    rates = Rates(float(excavation), float(placement), float(internal_haul),
                  float(import_fill), float(export_cut), float(eligible_pct), float(yield_ratio))
    vol_factor = float(scale)**3
    cost = compare_costs(remaining["cut_m3"]*vol_factor,
                         remaining["fill_m3"]*vol_factor, rates) if remaining is not None else None
    cost_verified = compare_costs(at_verified["cut_m3"]*vol_factor,
                                 at_verified["fill_m3"]*vol_factor, rates) if at_verified is not None else None

    return (bounds, overlap, coverage, shared_coverage, shared, before, after, design, verified, changed, remaining, at_verified, vol_factor, cost, cost_verified)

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

with view_transport:
    st.subheader("토사 운반 및 비용 계획")
    with st.expander("비용·토질 조건 설정"):
        st.caption("초기 단가는 예시입니다. 현장 견적과 토량변화율을 확인해 수정하세요.")
        excavation = st.number_input("절토 작업 (원/원지반m³)", min_value=0, value=5000, step=1000)
        placement = st.number_input("성토·다짐 (원/다짐m³)", min_value=0, value=3500, step=500)
        internal_haul = st.number_input("현장 내부 운반 (원/다짐m³)", min_value=0, value=3500, step=500)
        import_fill = st.number_input("외부 반입 (원/다짐m³)", min_value=0, value=20000, step=1000)
        export_cut = st.number_input("외부 반출·처리 (원/원지반m³)", min_value=0, value=15000, step=1000)
        eligible_pct = st.slider("현장 토사 재사용 가능 비율(%)", 0, 100, 90, 5)
        yield_ratio = st.number_input("원지반 1m³당 다짐 체적(m³)", min_value=0.1, max_value=2.0, value=0.85, step=0.05, format="%.2f")

def fmt_volume(v, factor=1.0):
    # Display only; engine calculations stay in SI.
    v = float(v) * factor
    if display_unit == "L (모형)":
        return f"{v*1000:,.2f} L"
    return f"{v:,.4f} m³" if abs(v)<1 else f"{v:,.2f} m³"

with view_input:
    result = analyze_scans() if ready else None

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
                st.markdown(recommend_text(cost,actions))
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
        with st.expander("재측정 및 결과 파일 다운로드"):
            if verified is None:
                st.info("④ 추천 작업 후 스캔을 입력하면 전후 변화를 검증할 수 있습니다.")
            else:
                verify_delta=volumes_delta(after,verified,bounds,shared,noise_cm)
                st.subheader("추천 후 실제 지형 변화")
                v1,v2,v3=st.columns(3)
                v1.metric("추가 굴착",fmt_volume(verify_delta['cut_m3']))
                v2.metric("추가 성토",fmt_volume(verify_delta['fill_m3']))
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


with view_transport:
    if result is None or cost is None:
        st.info("스캔 기반 운반량과 비용을 보려면 최초·현재·목표 지형이 필요합니다. 아래 구역별 운반 계획은 직접 입력할 수 있습니다.")
    else:
        st.markdown("#### 목표 지형 기준 예상 운반량")
        st.caption(f"{'가상 축척 1:'+str(scale)+' 환산값 · 실제 현장 수량 아님' if scale>1 else '스캔 체적 기준 · 실측 검증 전'} / 재사용 가능 비율 {eligible_pct}% / 다짐 환산계수 {yield_ratio:.2f}")
        a,b,c=st.columns(3)
        a.metric("현장 재사용 (다짐)",fmt_volume(cost['reused_fill_m3']))
        b.metric("외부 반입 (다짐)",fmt_volume(cost['imported_fill_m3']))
        c.metric("외부 반출 (원지반)",fmt_volume(cost['exported_bank_m3']))
        st.markdown("#### 예상 작업비 비교")
        a,b,c=st.columns(3)
        a.metric("전량 외부 처리",f"{cost['no_reuse_krw']:,.0f} 원")
        b.metric("현장 재사용 우선",f"{cost['reuse_krw']:,.0f} 원")
        c.metric("예상 비용 차이",f"{cost['estimated_avoidance_krw']:,.0f} 원")
        st.caption("입력 단가를 적용한 시나리오 비교입니다. 실제 절감액이나 차량 운행 비용은 아닙니다. 토질·다짐·운반거리와 장비 조건 검토 필요.")
        with st.expander("비용 비교 그래프"):
            fig=go.Figure(go.Bar(x=["전량 외부 처리", "현장 재사용 우선"],y=[cost['no_reuse_krw'],cost['reuse_krw']], marker_color=["#9aa6b4","#344d65"]))
            fig.update_layout(height=280,yaxis_title="비용 (원)",margin=dict(l=20,r=20,t=15,b=20))
            st.plotly_chart(fig,use_container_width=True)
    if result is not None:
        with st.expander("이미 이동한 토사 기록 및 수지 확인"):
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
    st.markdown("#### 구역별 운반 계획 (A·B·C)")
    st.caption("상자 또는 구역별로 검증한 순 잔여량을 직접 입력합니다. +는 남는 흙, −는 부족한 흙입니다. 스캔에서 구역을 자동 분리하지 않습니다.")
    abc_demo=st.checkbox("가상 시연값 사용",value=demo,key=f"abc_example_{demo}")
    abc_unit=st.radio("운반량 입력 단위",["L", "m³"],horizontal=True,key="abc_unit")
    multiplier=1000.0 if abc_unit=="m³" else 1.0
    defaults=(1.8,-2.7,0.9) if abc_demo else (0.0,0.0,0.0)
    if abc_demo:
        st.caption("가상 시연값을 표시 중입니다. 실제 측정값이 아닙니다. m³ 시연값은 모형과 별개의 현장 시나리오입니다.")
    cols=st.columns(3)
    nets={name: col.number_input(f"{name} 구역 잔여량 ({abc_unit})",value=float(default),step=0.1,format="%.3f",key=f"simple_{name}_{abc_unit}_{abc_demo}") for name,col,default in zip("ABC",cols,defaults)}
    cols=st.columns(3)
    dist={pair:col.number_input(f"{pair[0]} ↔ {pair[1]} 이동거리 (m)",min_value=0.0,value=1.0 if abc_demo else 0.0,step=0.1,key=f"simple_{pair}_{abc_demo}") for pair,col in zip(("AB","AC","BC"),cols)}
    price=st.number_input(f"가정 운반 단가 (원/{abc_unit}·m)",min_value=0.0,value=0.0,step=10.0,key=f"simple_price_{abc_unit}")
    st.caption("같은 체적 상태, 전량 재사용 가능 및 체적 환산 1:1을 가정합니다. 거리 입력값은 통행 가능한 실제 이동거리여야 합니다.")
    if any(x>0 for x in nets.values()) and any(x<0 for x in nets.values()) and any(dist[''.join(sorted((s,t)))]<=0 for s in nets for t in nets if nets[s]>0 and nets[t]<0):
        st.warning("남는 구역과 부족한 구역 사이 이동거리를 0보다 크게 입력하세요.")
    else:
        try:
            planner=plan_box_transfers({k:v*multiplier for k,v in nets.items()},dist,price/multiplier)
        except ValueError as exc:
            st.error(f"운반 배분 실패: {exc}")
        else:
            a,b,c=st.columns(3)
            a.metric("내부 운반량",f"{planner['transported_l']/multiplier:,.3f} {abc_unit}")
            b.metric("남은 부족량",f"{planner['unmet_l']/multiplier:,.3f} {abc_unit}")
            c.metric("남는 잔량",f"{planner['unused_l']/multiplier:,.3f} {abc_unit}")
            if planner['routes']:
                st.markdown("**추천 운반 경로 · 구역 간 배분**")
                for r in planner['routes']:
                    st.markdown(f"**{r['출발']} → {r['도착']}**　{r['운반량(L)']/multiplier:,.3f} {abc_unit}　·　{r['거리(m)']:,.2f} m")
                if price>0:
                    st.metric("예상 운반비 (가정)",f"{planner['cost_krw']:,.0f} 원")
                else:
                    st.caption("운반 단가가 미입력(0)이므로 비용은 표시하지 않습니다.")
                with st.expander("구역별 운반 상세 및 CSV 저장"):
                    table=pd.DataFrame(planner['routes'])
                    table['운반량(L)']/=multiplier
                    table['운반량×거리(L·m)']/=multiplier
                    table=table.rename(columns={'운반량(L)':f'운반량({abc_unit})','운반량×거리(L·m)':f'운반량×거리({abc_unit}·m)'})
                    st.dataframe(table,use_container_width=True,hide_index=True)
                    st.download_button("운반 계획 CSV 저장",data=table.to_csv(index=False).encode('utf-8-sig'),file_name='earthloop_transport.csv',mime='text/csv')
                    st.caption(f"물량×거리 합계: {planner['weighted_distance_l_m']/multiplier:,.3f} {abc_unit}·m")
            else:
                st.caption("현재 입력값으로는 구역 사이에 옮길 흙이 없습니다.")
            if planner['unmet_l']>1e-8:
                st.warning("부족량은 별도 반입 또는 계획고 조정 검토가 필요합니다.")
            if planner['unused_l']>1e-8:
                st.info("남는 토사는 임시 적치 또는 반출 계획이 필요합니다.")
            if abc_unit=="m³" and planner['routes']:
                with st.expander("차량 운반 횟수 (선택)"):
                    cap=st.number_input("차량 1회 실제 적재 가능 체적 (m³)",min_value=0.1,value=5.0,step=0.5)
                    loose=st.number_input("입력 체적 1m³당 운반 상태 체적 (m³)",min_value=0.1,value=1.0,step=0.05,format="%.2f")
                    trips=sum(math.ceil(r['운반량(L)']/1000.0*loose/cap-1e-12) for r in planner['routes'])
                    st.metric("구역 간 적재 운행 횟수 (추정)",f"{trips}회")
                    st.caption("각 구역 간 운반량을 운반 상태 체적으로 환산한 후 적재량으로 나누어 올림한 합계입니다. 적재중량·밀도·통행 및 차량 조건은 별도 검토해야 합니다.")
    st.caption("구역별 계산은 물량×거리 합계를 최소화하는 교육용 배분입니다. 도로망 경로 탐색·실제 비용 최적화·AI 학습 기능은 아닙니다.")

st.divider()
st.caption("MCJ EarthLoop · 간소화 UI · 교육용 시제품 | 업로드 파일은 실행 서버에서 분석됩니다. 선택적 AI 설명 기능 사용 시 요약 수치가 API 제공자로 전송됩니다.")
