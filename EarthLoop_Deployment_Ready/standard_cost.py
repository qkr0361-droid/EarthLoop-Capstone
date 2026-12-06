"""2026 Korean public works reference rates; direct earthwork estimate only.
Sources: 2026 H2 standard market unit rates pp.23,38 (printed civil 18,33);
2026 standard estimating manual printed pp.8–9,167,179–181 (PDF 64–65,223,235–237).
"""
import math
CUT = {
 '보통토사 / 소규모': (3548,'DD100.00000'), '보통토사 / 중규모': (1798,'DD100.10000'), '보통토사 / 대규모': (1345,'DD100.20000'),
 '혼합토사 / 소규모': (4391,'DD110.00000'), '혼합토사 / 중규모': (2505,'DD110.10000'), '혼합토사 / 대규모': (2083,'DD110.20000'),
 '풍화암': (20301,'DD210.00000'), '연암': (25535,'DD310.00000'), '보통암': (38069,'DD320.00000'), '경암': (49988,'DD330.00000')}
FILL = {'토사 / 30cm · 90% 이상':(2400,'DG100.10000'), '토사 / 20cm · 95% 이상':(3148,'DG100.20000'), '암 / 60cm':(2888,'DG110.10000')}
SOIL = {'모래질 흙':(1.20,1.30,.85,.90),'모래':(1.10,1.20,.85,.95),'점질토':(1.25,1.35,.85,.95),'점토':(1.20,1.45,.85,.95),'역질토':(1.15,1.20,.90,1.00),'풍화암':(1.30,1.35,1.00,1.15),'연암':(1.30,1.50,1.00,1.30),'보통암':(1.55,1.70,1.20,1.40),'경암':(1.70,2.00,1.30,1.50)}
ROAD={'열악한 토취장·사토장':(7,8),'교차 어려운 산간·제방도로':(10,15),'교차 가능한 미포장도로':(15,20),'2차로 이상 공사용도로':(30,35),'교통량 많은 시가지 포장도로':(20,25),'일반 시가지 포장도로 (품셈 조건 확인)':(25,30),'교통량 적은 교외 포장도로 (품셈 조건 확인)':(35,35), '교통량 많은 교외 포장도로 (품셈 조건 확인)':(30,35),'고속도로 (품셈 조건 확인)':(50,55),'4차로 고속도로 (품셈 조건 확인)':(60,60)}

def haul(distance_km, *, payload, density, L, body, speeds, load_min, unload_min, wait_min, cover_min, wash_min, truck_hour, loader_hour, efficiency=.9, utilization=1.):
    """Natural bank volume basis; average cost, not a discrete truck hire quote.
    Loader cost only during loading; separate from truck cycle including loading.
    Speeds km/h; travel minutes = 60*d/v. E defaults to 0.9 per manual.
    utilization is a user loading fraction (not the volume conversion f=1/L).
    """
    values=(distance_km,payload,density,L,body,*speeds,load_min,unload_min,wait_min,cover_min,wash_min,truck_hour,loader_hour,efficiency,utilization)
    if (len(speeds)!=2 or not all(math.isfinite(v) for v in values)
        or min(payload,density,L,body,*speeds,load_min)<=0
        or min(distance_km,unload_min,wait_min,cover_min,wash_min,truck_hour,loader_hour)<0
        or not 0<efficiency<=1 or not 0<utilization<=1):
        raise ValueError('운반 조건을 확인하세요.')
    q=min(payload/density*L,body)*utilization
    bank=q/L
    travel=60*distance_km*(1/speeds[0]+1/speeds[1])
    cycle=load_min+travel+unload_min+wait_min+cover_min+wash_min
    Q=60*bank*efficiency/cycle
    truck_rate=truck_hour/Q
    loader_rate=loader_hour*load_min/(60*bank)
    return dict(loose_per_trip=q,bank_per_trip=bank,cycle_min=cycle,Q=Q,truck_rate=truck_rate,loader_rate=loader_rate,rate=truck_rate+loader_rate)
