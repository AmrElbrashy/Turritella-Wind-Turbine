"""Deterministic energy-balance and financial calculations for Turritella rotor.
Run: python Supplementary_Code.py --output <directory>
Requires numpy, scipy, matplotlib. No experimental or MSC ADAMS raw data are simulated.
Published Cp points and reported modal frequencies are transcribed from the manuscript.
"""
import argparse, csv, math
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=dict(mean=6.5,k=2.,cp=.28,eta=.9,capex=11055.,om=.017,tariff=.35,r=.0668,years=20,area=7.7,rho=1.225,rated=1.5,cutin=3.5,cutout=20.)
def econ(**kwargs):
    p=BASE|kwargs; r=p['r']; N=p['years']; crf=r/(1-(1+r)**(-N)); a=p['mean']/gamma(1+1/p['k']); k=p['k']
    def integrand(v):
        power=min(p['eta']*.5*p['rho']*p['area']*p['cp']*v**3/1000,p['rated'])
        return power*(k/a)*(v/a)**(k-1)*math.exp(-(v/a)**k)
    e=8760*quad(integrand,p['cutin'],p['cutout'],epsabs=1e-10)[0]; om=p['capex']*p['om']; rev=e*p['tariff']; flow=rev-om; npv=flow/crf-p['capex']; lcoe=p['capex']*(crf+p['om'])/e
    sp=p['capex']/flow if flow>0 else None
    dp=-math.log(1-r*p['capex']/flow)/math.log(1+r) if flow>r*p['capex'] else None
    if dp is not None and dp>N:dp=None
    return dict(aep_kwh=e,capacity_factor_percent=100*e/(8760*p['rated']),lcoe_usd_per_kwh=lcoe,revenue_usd=rev,net_cashflow_usd=flow,npv_usd=npv,simple_payback_years=sp,discounted_payback_years=dp,crf=crf)
def write(path, rows):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run(out):
    out.mkdir(parents=True,exist_ok=True); plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':8,'xtick.labelsize':9,'ytick.labelsize':9,'figure.dpi':150,'savefig.dpi':600,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,n):
        fig.savefig(out/f'Figure {n:02d}.png',dpi=600,bbox_inches='tight',facecolor='white');plt.close(fig)
    v=np.arange(4.,11.); pw=.5*1.225*7.7*v**3/1000; pm=.28*pw; w=2.5*v/1.2; f=w/(2*np.pi); torque=1000*pm/w; betz=16/27*pw
    wind=[dict(wind_speed_m_s=x,available_power_kw=y,betz_power_kw=z,mechanical_power_kw=m,angular_speed_rad_s=o,torque_nm=t,f1_hz=q,f2_hz=2*q,f3_hz=3*q) for x,y,z,m,o,t,q in zip(v,pw,betz,pm,w,torque,f)]
    write(out/'Supplementary_Data_1_Wind_sweep.csv',wind)
    lam=np.linspace(0,5.5,221); cp=.28*np.exp(-((lam-2.5)/.9)**2)
    write(out/'Supplementary_Data_2_Assumed_envelope.csv',[dict(tip_speed_ratio=x,assumed_cp=y) for x,y in zip(lam,cp)])
    pts=[('Abdelghafar et al.',2.2,.305,'published value'),('Hamid and Abd El Maksoud',2.5,.267,'approximate published value'),('Akhlaghi et al. straight',4,.255,'approximate from Fig. 13'),('Akhlaghi et al. 30 deg helix',4,.225,'approximate from Fig. 13'),('Akhlaghi et al. 60 deg helix',4,.205,'approximate from Fig. 13'),('Akhlaghi et al. optimized straight',4,.285,'published optimized value; TSR approximate')]
    write(out/'Supplementary_Data_3_Literature_points.csv',[dict(study=s,tip_speed_ratio=x,cp=y,basis=b) for s,x,y,b in pts])
    fig,ax=plt.subplots(figsize=(6.6,4));ax.plot(lam,cp,label='Assumed Turritella envelope',lw=2);ax.scatter([2.2,2.5],[.305,.267],marker='^',label='Seashell horizontal-axis rotors');ax.scatter([4]*3,[.255,.225,.205],marker='s',label='Darrieus variants (approx.)');ax.scatter([4],[.285],marker='D',label='Optimized straight Darrieus');ax.axhline(16/27,ls='--',color='gray',label='Betz limit');ax.set(xlabel='Tip-speed ratio',ylabel='Power coefficient',ylim=(0,.65));ax.legend(loc='upper right');fig.tight_layout();save(fig,1)
    modes=[12.4,22.1,35.7,48.3,62.5];write(out/'Supplementary_Data_4_Reported_modal_values.csv',[dict(mode=i,reported_natural_frequency_hz=x,basis='reported model output; raw file not supplied') for i,x in enumerate(modes,1)])
    fig,ax=plt.subplots(figsize=(6.6,4));ax.axhspan(f[0],3*f[-1],alpha=.18,color='teal',label='Calculated 1P–3P envelope');ax.bar(range(1,6),modes,label='Reported natural frequency',color='#345B80');ax.bar_label(ax.containers[0],fmt='%.1f',padding=3);ax.set(xlabel='Mode number',ylabel='Frequency (Hz)',xticks=range(1,6),ylim=(0,72));ax.legend(loc='upper left');fig.tight_layout();save(fig,2)
    fig,axs=plt.subplots(2,2,figsize=(8,6));
    for ax,y,label,panel in zip(axs.flat[:3],[pm,torque,w],['Mechanical power (kW)','Torque (N m)','Angular speed (rad/s)'],['(a)','(b)','(c)']):ax.plot(v,y,'o-',ms=3);ax.set(xlabel='Wind speed (m/s)',ylabel=label,title=panel,xticks=v)
    ax=axs.flat[3];
    for j in [1,2,3]:ax.plot(v,j*f,'o-',ms=3,label=f'{j}P')
    ax.axhline(12.4,ls='--',color='gray',label='First natural frequency');ax.set(xlabel='Wind speed (m/s)',ylabel='Frequency (Hz)',title='(d)',xticks=v);ax.legend(loc='upper left',fontsize=7);fig.tight_layout();save(fig,3)
    fig,ax=plt.subplots(figsize=(6.6,4));
    for y,lab in [(pw,'Available wind power'),(betz,'Betz-limit power'),(pm,'Estimated mechanical power')]:ax.plot(v,y,'o-',ms=4,label=lab)
    ax.set(xlabel='Wind speed (m/s)',ylabel='Power (kW)',xticks=v);ax.legend();fig.tight_layout();save(fig,4)
    speeds=[4.5,5,5.5,6,6.5,7,8,9,10]; scenarios=[dict(mean_wind_speed_m_s=x,**econ(mean=x)) for x in speeds];write(out/'Supplementary_Data_5_Economic_scenarios.csv',scenarios)
    ranges={'capex':[8844,11055,13266],'cp':[.224,.28,.336],'eta':[.8,.9,.95],'om':[.01,.017,.025],'tariff':[.25,.35,.45],'mean':[6,6.5,7],'k':[1.5,2,2.5]};rows=[]
    for key,vals in ranges.items():
        for case,value in zip(['low','baseline','high'],vals):rows.append(dict(parameter=key,case=case,value=value,**econ(**{key:value})))
    write(out/'Supplementary_Data_6_Sensitivity.csv',rows)
    write(out/'Supplementary_Data_7_Normalized_benchmark.csv',[dict(case='Turritella assumed',cp=.28,**econ(cp=.28)),dict(case='Optimized straight Darrieus literature',cp=.285,**econ(cp=.285))])
    fig,axs=plt.subplots(2,3,figsize=(10,6));x=np.array(speeds); get=lambda key:np.array([s[key] if s[key] is not None else np.nan for s in scenarios]);
    for ax,key,label,panel in [(axs[0,0],'lcoe_usd_per_kwh','Cost (USD/kWh)','(a)'),(axs[0,1],'aep_kwh','Annual energy (kWh)','(b)'),(axs[0,2],'npv_usd','Net present value (USD)','(c)'),(axs[1,1],'capacity_factor_percent','Capacity factor (%)','(e)')]:ax.plot(x,get(key),'o-',ms=3);ax.set(xlabel='Mean wind speed (m/s)',ylabel=label,title=panel)
    axs[0,0].axhline(.35,ls='--',color='gray',label='Electricity value');axs[0,0].legend();axs[0,2].axhline(0,ls='--',color='gray');ax=axs[1,0];ax.plot(x,get('revenue_usd'),'o-',ms=3,label='Revenue');ax.plot(x,get('net_cashflow_usd'),'s-',ms=3,label='Net cash flow');ax.set(xlabel='Mean wind speed (m/s)',ylabel='USD/year',title='(d)');ax.legend();ax=axs[1,2];ax.plot(x,get('simple_payback_years'),'o-',ms=3,label='Simple');ax.plot(x,get('discounted_payback_years'),'s-',ms=3,label='Discounted');ax.axhline(20,ls='--',color='gray',label='Project lifetime');ax.set(xlabel='Mean wind speed (m/s)',ylabel='Payback (years)',title='(f)');ax.legend();fig.tight_layout();save(fig,5)
    return scenarios,rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('.'));run(p.parse_args().output)
