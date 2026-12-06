"""EarthLoop unified zone planning. All allocation uses bank-equivalent m³."""
import math
from standard_cost import haul
from engine import plan_box_transfers


def calculate_plan(zones, distances_m, *, C, eligible_pct, d_buy, d_dump,
                   kw_internal, kw_external, excavation, placement, purchase,
                   disposal, export_surplus=True, cost_ready=False):
    if set(zones) != set('ABC') or C<=0 or not 0<=eligible_pct<=100:
        raise ValueError('구역 및 토량 환산 조건을 확인하세요.')
    if any(not math.isfinite(v) or v<0 for pair in zones.values() for v in pair):
        raise ValueError('절토·성토량은 0 이상의 유한한 숫자여야 합니다.')
    if any(distances_m[p]<=0 for p in ('AB','AC','BC')) or min(d_buy,d_dump)<=0:
        raise ValueError('운반거리는 0보다 커야 합니다.')
    cut=sum(x[0] for x in zones.values()); fill=sum(x[1] for x in zones.values())
    local={}; net={}; unsuitable={}
    for z,(c,f) in zones.items():
        eligible=c*eligible_pct/100; demand=f/C
        local[z]=min(eligible,demand) # in-zone reuse, no additional truck movement assumed
        net[z]=eligible-demand
        unsuitable[z]=c-eligible
    p=plan_box_transfers({z:v*1000 for z,v in net.items()},distances_m)
    rows=[]; outgoing={z:0.0 for z in zones}; incoming={z:0.0 for z in zones}
    def route(kind,s,t,v,d,kw,material=0):
        if v<=1e-9:return
        h=haul(d/1000,**kw)
        rows.append({'구분':kind,'출발':s,'도착':t,'원지반 환산(m³)':v,'운반 상태(m³)':v*kw['L'],
                     '중량(t)':v*kw['density'],'편도거리(m)':d,'적재 운행(회)':math.ceil(v/h['bank_per_trip']-1e-12),
                     '왕복 1회(분)':h['cycle_min'],'작업능력(m³/h)':h['Q'],
                     '운반·상차비(원)':v*h['rate'] if cost_ready else None,
                     '구입·처리비(원)':v*material if cost_ready else None,
                     '합계(원)':v*(h['rate']+material) if cost_ready else None})
    for r in p['routes']:
        s,t,v=r['출발'],r['도착'],r['운반량(L)']/1000
        outgoing[s]+=v; incoming[t]+=v
        route('내부',s,t,v,r['거리(m)'],kw_internal)
    imports=exports=0.0
    for z in zones:
        need=max(0,-net[z]-incoming[z]); surplus=max(0,net[z]-outgoing[z])+unsuitable[z]
        imports+=need; exports+=surplus
        route('외부 반입','토취장',z,need,d_buy*1000,kw_external,purchase)
        if export_surplus:route('외부 반출',z,'사토장',surplus,d_dump*1000,kw_external,disposal)
    internal=p['transported_l']/1000
    reused=sum(local.values())+internal
    fixed=cut*excavation+fill*placement
    haul_total=sum(r['합계(원)'] for r in rows) if cost_ready else None
    # All-external comparison uses the same site-level external distance assumptions.
    baseline=None
    if cost_ready and export_surplus:
        baseline=fixed+cut*(haul(d_dump,**kw_external)['rate']+disposal)+fill/C*(haul(d_buy,**kw_external)['rate']+purchase)
    return dict(cut=cut,fill=fill,local=sum(local.values()),internal=internal,reused=reused,
                imports=imports,exports=exports if export_surplus else 0.,stockpile=0. if export_surplus else exports,
                fixed=fixed,rows=rows,trips=sum(r['적재 운행(회)'] for r in rows),
                haul_total=haul_total,total=fixed+haul_total if cost_ready else None,baseline=baseline,
                weighted_distance=p['weighted_distance_l_m']/1000)
