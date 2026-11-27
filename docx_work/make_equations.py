from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['mathtext.fontset']='stix'
rcParams['font.family']='STIXGeneral'
OUT=Path('/Users/sienna/research/docx_work/equations')
EQ={
'2_1':r'\mathcal{M}_2=(\mathcal{S},\mathcal{A},\mathcal{T},\mathcal{O},\mathcal{Z},c,\gamma,H)',
'2_2':r's_n=(t,s,\boldsymbol{\ell}_t,\mathbf{R}_t,\mathcal{Q}_n,\mathbf{B}^{\mathrm{true}}_n,B_{0,n},\widehat{\mathbf{B}}_n,\mathcal{P}_n,K_n,\boldsymbol{\mu}_n,\boldsymbol{\nu}_n)',
'2_3':r'S_{ij}=T_{ij}^{\mathrm{net}}+\max\{T_{ij}^{\mathrm{comp}},T_{ij}^{\mathrm{io}}\}+0.2\min\{T_{ij}^{\mathrm{comp}},T_{ij}^{\mathrm{io}}\}',
'2_4':r'C_j=\max\{\tau_n,B^{\mathrm{true}}_{i,n}\}+S_{ij}(\mathbf{x}_{i,t}),\quad B^{\mathrm{true}}_{i,n+1}=C_j',
'2_5':r'b_{n+1}(s\prime)=\frac{\mathcal{Z}(o_{n+1}|s\prime,a_n)\int\mathcal{T}(s\prime|s,a_n)b_n(s)\,\mathrm{d}s}{\int\mathcal{Z}(o_{n+1}|\bar{s},a_n)\int\mathcal{T}(\bar{s}|s,a_n)b_n(s)\,\mathrm{d}s\,\mathrm{d}\bar{s}}',
'2_6':r'K_{n+1}=K_n-\mathbf{1}\{q_n\neq0\},\quad \sum_{n=0}^{Hd-1}\mathbf{1}\{q_n\neq0\}\leq K',
'2_7':r'\widehat{p}_{ij,n}=\min\{\widehat{p}^{h}_{ij,n},\widehat{p}^{T}_{ij,n}\},\quad \widehat{\mathcal{F}}_j(n)=\{i:\widehat{p}_{ij,n}\geq1-\varepsilon\}',
'2_8':r'L_{ij}=\sum_{k\in\mathcal{K}_j}\omega_{jk}\left(\lambda^-_{jk}\frac{[\theta_{jk}-\mu_{ik}]_+}{\max(\theta_{jk},\epsilon_\theta)}+\lambda^+_{jk}\frac{[\mu_{ik}-\theta_{jk}]_+}{\max(1-\theta_{jk},\epsilon_\theta)}\right)+0.35(1-\kappa_i)',
'2_9':r'J(\pi)=\mathbb{E}_\pi\left[\sum_{n=0}^{Hd-1}\gamma^n c_n\right]',
'2_10':r'P_{\mathrm{on}}=(1-P_{\mathrm{rej}})(1-P_{\mathrm{vio}})',
'2_11':r'h_n=\mathrm{GRU}_\theta(e_n,h_{n-1}),\quad e_n=\tanh(W_eo_n+b_e)',
'2_12':r'L_{\mathrm{clip}}=\widehat{\mathbb{E}}_n\left[\min\left(\rho_n A_n,\mathrm{clip}(\rho_n,1-\epsilon,1+\epsilon)A_n\right)\right]',
}
for key,formula in EQ.items():
    fig=plt.figure(figsize=(12,0.75),dpi=240)
    fig.text(0.5,0.47,'$'+formula+'$',ha='center',va='center',fontsize=20,color='black')
    fig.patch.set_alpha(0)
    fig.savefig(OUT/f'eq_{key}.png',transparent=True,bbox_inches='tight',pad_inches=0.06)
    plt.close(fig)
