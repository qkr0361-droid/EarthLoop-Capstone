"""Display-only charts for EarthLoop. No changes to earthwork or cost formulas."""
from __future__ import annotations
import math
import plotly.graph_objects as go

EPS = 1e-9
COLORS = {
    '내부': '#16836D', '외부 반입': '#3D79C5', '외부 반출': '#D38A39',
    '현장 임시 적치': '#929BA8', '동일 구역 재사용': '#70B9A3',
    '현장 재사용': '#16836D',
}
LINK_COLORS = {
    '내부': 'rgba(22,131,109,0.58)', '외부 반입': 'rgba(61,121,197,0.58)',
    '외부 반출': 'rgba(211,138,57,0.60)', '현장 임시 적치': 'rgba(146,155,168,0.58)',
    '현장 재사용': 'rgba(22,131,109,0.58)',
}



def external_distance_requirements(cut, fill_compacted, C, eligible_pct, export_surplus=True):
    """UI-only availability, in bank-equivalent m³. Same maximum reuse
    assumption as the existing allocation and scan cost calculations.
    No distance, price or transport calculation is changed here.
    """
    demand = fill_compacted / C
    reused = min(cut * eligible_pct / 100., demand)
    return demand - reused > EPS, bool(export_surplus and cut - reused > EPS)


def cost_summary(baseline, current):
    """Return difference and signed rate only when comparable and defined."""
    if baseline is None or current is None:
        return None
    baseline, current = float(baseline), float(current)
    if not all(math.isfinite(x) and x >= 0 for x in (baseline, current)):
        return None
    diff = baseline-current
    if abs(diff) < 1e-7:
        diff = 0.
    return {'difference': diff, 'percent': 100*diff/baseline if baseline > 0 else None}


def cost_figure(baseline, current):
    if cost_summary(baseline, current) is None:
        return None
    values = [baseline, current]
    fig = go.Figure(go.Bar(
        x=values, y=['전량 외부 처리', '현장 내부 재사용 우선'], orientation='h',
        marker_color=['#929BA8', '#16836D'],
        text=[f'{v:,.0f}원' for v in values], textposition='outside',
        cliponaxis=False, hovertemplate='%{y}<br>%{x:,.0f}원<extra></extra>'
    ))
    fig.update_layout(height=215, margin=dict(l=8,r=20,t=10,b=35),
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      showlegend=False, bargap=.46,
                      xaxis=dict(range=[0,max(1.,*values)*1.4], title='산정 직접 작업비(일부, 원)',
                                 tickformat=',.0f', zeroline=False, showgrid=True),
                      yaxis=dict(autorange='reversed', tickfont=dict(size=13)))
    return fig


def soil_breakdown(cut, internal, local, exports, stockpile):
    """Only dispositions of excavated soil; imported material is excluded."""
    if cut <= EPS:
        return []
    parts = [('구역 간 재사용', internal, COLORS['내부']),
             ('동일 구역 재사용', local, COLORS['동일 구역 재사용']),
             ('외부 반출', exports, COLORS['외부 반출']),
             ('현장 임시 적치', stockpile, COLORS['현장 임시 적치'])]
    return [(name,float(v),color) for name,v,color in parts if v > EPS]


def soil_figure(cut, parts):
    if not parts:
        return None
    values = [v for _,v,_ in parts]
    if not math.isclose(sum(values),cut,rel_tol=1e-8,abs_tol=1e-7):
        return None  # never silently normalize an inconsistent material balance
    fig = go.Figure(go.Pie(labels=[n for n,_,_ in parts], values=values,
                           marker=dict(colors=[c for _,_,c in parts],line=dict(color='rgba(255,255,255,.45)',width=1)),
                           hole=.58, sort=False, direction='clockwise',
                           textinfo='percent', textposition='inside',
                           hovertemplate='%{label}<br>%{value:,.3f} m³<br>%{percent}<extra></extra>'))
    fig.add_annotation(x=.5,y=.5,text=f'<b>{cut:,.2f} m³</b><br>전체 절토량',showarrow=False,font=dict(size=14))
    fig.update_layout(height=285, margin=dict(l=10,r=10,t=10,b=15),
                      showlegend=False, paper_bgcolor='rgba(0,0,0,0)')
    return fig


def zone_flows(plan, zones, C, eligible_pct):
    """Build display routes from calculated rows; stockpile allocations are not truck routes."""
    flows = []
    for r in plan['rows']:
        v = float(r['원지반 환산(m³)'])
        if v <= EPS:
            continue
        flows.append(dict(kind=r['구분'], source=r['출발'], target=r['도착'], volume=v,
                          mass=r['중량(t)'], distance=r['편도거리(m)'], trips=r['적재 운행(회)']))
    if plan['stockpile'] > EPS:
        # The existing engine reports aggregate stockpile only. Per-zone balance:
        # excavated - same-zone reuse - outgoing internal soil = remaining on-site.
        outgoing = {z:sum(f['volume'] for f in flows if f['kind']=='내부' and f['source']==z) for z in zones}
        remaining = {z:max(0.,c-min(c*eligible_pct/100.,f/C)-outgoing[z]) for z,(c,f) in zones.items()}
        if not math.isclose(sum(remaining.values()),plan['stockpile'],rel_tol=1e-8,abs_tol=1e-7):
            remaining = {'현장 잔여토':plan['stockpile']}
        for z,v in remaining.items():
            if v > EPS:
                flows.append(dict(kind='현장 임시 적치',source=z,target='임시 적치장',volume=v,
                                  mass=None,distance=None,trips=None))
    return flows


def scan_flows(quantities, density, distances_km, haul_results):
    """Aggregate schematic for scan planning (not automatic spatial zone segmentation)."""
    routes = [('현장 재사용','현장 절토','현장 성토'),('외부 반입','토취장','현장 성토'),('외부 반출','현장 절토','사토장')]
    flows=[]
    for v,d,h,(kind,s,t) in zip(quantities,distances_km,haul_results,routes):
        if v <= EPS:
            continue
        trips=0 if kind=='현장 재사용' and d==0 else math.ceil(v/h['bank_per_trip']-1e-12)
        flows.append(dict(kind=kind,source=s,target=t,volume=v,mass=v*density,distance=d*1000,trips=trips))
    return flows


def flow_figure(flows):
    """Circular endpoint diagram; fixed stroke/arrow size, on-line quantity labels.

    Origins and destinations are separate even when a zone occurs on both sides.
    The diagram uses existing computed flows, not geographic positions.
    """
    active = [f for f in flows if f['volume'] > EPS]
    if not active:
        return None
    order = {'A':0,'B':1,'C':2,'현장 절토':3,'현장 성토':4,'토취장':5,'사토장':6,'임시 적치장':7}
    sources = sorted(dict.fromkeys(f['source'] for f in active), key=lambda n:order.get(n,9))
    targets = sorted(dict.fromkeys(f['target'] for f in active), key=lambda n:order.get(n,9))
    def title(n):
        return f'{n} 구역' if n in ('A','B','C') else ('외부 '+n if n in ('토취장','사토장') else n)
    def node_color(n, side):
        if n=='토취장': return COLORS['외부 반입']
        if n=='사토장': return '#A45F20'
        if n=='임시 적치장': return '#697586'
        return '#536A80' if side=='출발' else COLORS['내부']
    # Space nodes vertically by a fixed 132 screen pixels. x is responsive.
    height = max(310, 132*max(len(sources),len(targets))+76)
    plot_h = height-48
    def positions(names):
        return {n:plot_h/2+(len(names)-1-2*i)*66 for i,n in enumerate(names)}
    sy,ty=positions(sources),positions(targets)
    left,right=.15,.85
    fig=go.Figure()
    occupied=[]
    badges=[]
    # Standoff is in pixels, independent of the size of a quantity.
    # Quantity badges lie directly on each straight segment. Choose from several
    # positions near its center to keep crossing links' badges separated.
    for f in active:
        a,b=sy[f['source']],ty[f['target']]
        color=COLORS[f['kind']]
        is_stock=f['kind']=='현장 임시 적치'
        hover=f"{f['kind']} · {title(f['source'])} → {title(f['target'])}<br>원지반 환산 {f['volume']:,.3f}m³"
        if f['mass'] is not None: hover+=f" · {f['mass']:,.2f}톤"
        if f['distance'] is not None: hover+=f"<br>편도 {f['distance']:,.0f}m · 적재 운행 {f['trips']}회"
        else: hover+='<br>적치 배정량 · 이동거리·횟수·비용 미산정'
        fig.add_annotation(x=right,y=b,ax=left,ay=a,xref='x',yref='y',axref='x',ayref='y',
                           text='',showarrow=True,arrowhead=2,arrowsize=1,arrowwidth=2.5,
                           arrowcolor=color,standoff=52,startstandoff=52,opacity=.95)
        label=f"{f['volume']:,.2f} m³".replace('.00 ', ' ')
        # Use estimated desktop pixel distances, and separate nearby labels in y.
        def point(t): return (left+(right-left)*t,a+(b-a)*t)
        def clearance(t):
            x,y=point(t)
            label_gap=min((max(abs(x-ox)*720/92,abs(y-oy)/29) for ox,oy in occupied),default=100.)
            # Keep a label clear of other segments, including their intersection.
            # Check the entire approximate label width, not just its midpoint.
            line_gap=100.
            for other in active:
                if other is f: continue
                oa,ob=sy[other['source']],ty[other['target']]
                spread=32/(720*(right-left))
                gap=min(abs(y-(oa+(ob-oa)*u)) for u in (t-spread,t,t+spread))
                if (y-(oa+(ob-oa)*(t-spread)))*(y-(oa+(ob-oa)*(t+spread)))<=0:gap=0.
                line_gap=min(line_gap,gap/21)
            return min(label_gap,line_gap)
        candidates=[.50,.37,.63,.30,.70,.25,.75,.43,.57,.20,.80]
        t=next((t for t in candidates if clearance(t)>1.0),max(candidates,key=clearance))
        x,y=point(t); occupied.append((x,y))
        # Draw all badges after all arrows so no later line can cover a number.
        badges.append(dict(x=x,y=y,xref='x',yref='y',text=f'<b>{label}</b>',showarrow=False,
                           bgcolor={'외부 반출':'#A45F20','외부 반입':'#315F9C','현장 임시 적치':'#566273'}.get(f['kind'],color),borderpad=4,
                           font=dict(size=12,color='white'),captureevents=True,hovertext=hover,
                           hoverlabel=dict(bgcolor='#253344',font=dict(color='white'))))
        # Hover targets at sample points allow route details away from the badge too.
        samples=[point(t) for t in [.23,.30,.40,.50,.60,.70,.77]]
        fig.add_trace(go.Scatter(x=[p[0] for p in samples],y=[p[1] for p in samples],
                                 mode='markers',marker=dict(size=16,color='rgba(0,0,0,0)'),
                                 text=[hover]*len(samples),hovertemplate='%{text}<extra></extra>',
                                 showlegend=False, name=''))
    for badge in badges: fig.add_annotation(**badge)
    for side,names,key,x,ys in [('출발',sources,'source',left,sy),('도착',targets,'target',right,ty)]:
        volumes=[sum(f['volume'] for f in active if f[key]==n) for n in names]
        labels=[f'<b>{title(n)}</b><br>{v:,.2f}m³'.replace('.00m³','m³') for n,v in zip(names,volumes)]
        fig.add_trace(go.Scatter(x=[x]*len(names),y=[ys[n] for n in names],mode='markers+text',
            marker=dict(symbol='circle',size=100,color=[node_color(n,side) for n in names],
                        line=dict(width=1.5,color='rgba(150,170,190,.85)')),
            text=labels,textposition='middle center',textfont=dict(color='white',size=12),
            customdata=[f'{side} / {title(n)}<br>배분량 {v:,.3f}m³' for n,v in zip(names,volumes)],
            hovertemplate='%{customdata}<extra></extra>',showlegend=False,name=''))
        fig.add_annotation(x=x,y=1.025,xref='x',yref='paper',text=f'<b>{side}</b>',showarrow=False,font=dict(size=13))
    fig.update_layout(height=height,margin=dict(l=8,r=8,t=34,b=14),
        paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',showlegend=False,
        xaxis=dict(range=[0,1],visible=False,fixedrange=True),
        yaxis=dict(range=[0,plot_h],visible=False,fixedrange=True),
        hovermode='closest',dragmode=False)
    return fig
