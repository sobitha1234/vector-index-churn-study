import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
U='../results/'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def save(n): plt.tight_layout(); plt.savefig(n,dpi=300); plt.close()
d=pd.read_csv(U+'sift50k_seed_results.csv')
plt.figure(figsize=(6.3,3.6))
for col,lab,m in [('Average Recall','Mean Recall@10','o'),('P1 Recall','1st-percentile (p1) recall','s')]:
    g=d.groupby('Churn (%)')[col]; y=g.mean(); h=stats.t.ppf(.975,9)*g.sem()
    plt.errorbar(y.index,y,yerr=h,marker=m,capsize=3,label=lab)
plt.axhline(.9,ls='--',c='gray',label='Failure threshold'); plt.ylim(.7,1.0)
plt.xlabel('Churn rate (%)'); plt.ylabel('Recall@10'); plt.legend(frameon=False,loc='center left'); save('Figure1.png')
a=pd.read_csv(U+'sift50k_auc_summary.csv')
plt.figure(figsize=(6.3,3.4))
plt.errorbar(a.churn_percent,a.mean_auc,yerr=[a.mean_auc-a.ci_lower,a.ci_upper-a.mean_auc],marker='o',capsize=3)
plt.ylim(.85,1.0); plt.xlabel('Churn rate (%)'); plt.ylabel('AUC'); save('Figure2.png')
plt.figure(figsize=(6.3,3.6))
e=[50,75,100,150]
plt.plot(e,[3.17,.57,.17,.03],'o-',label='Uniform')
plt.plot([150],[1.00],'s',ms=9,label='Selective (two-probe)')
plt.plot([100],[.67],'^',ms=9,label='Distance heuristic')
plt.xlabel('Total ef setting per query'); plt.ylabel('Failing queries (%)'); plt.ylim(0,3.5); plt.legend(frameon=False); save('Figure3.png')
