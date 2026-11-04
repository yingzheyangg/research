# 研究二：部分可观测条件下的主动探测与风险敏感调度

本节承接研究一输出的节点评分、可信度和缓存年龄接口，在不读取隐藏真实状态的前提下，建立带主动探测的部分可观测马尔可夫决策过程（POMDP），并将任务级端到端违约风险写成约束 CMDP。GRU 用于近似信念状态，PPO 仅作为策略优化器；研究二的机制性贡献由异步主动探测、机会准入、需求锚定的非对称匹配和 CVaR 约束共同构成。

## 2.1 符号与接口

设离散决策步为 \(t=0,1,\ldots,H-1\)，步长为 \(\delta>0\) s，物理时刻为

\[
\tau_t=t\delta .
\]

任务、节点、指标和默认路径集合分别记为 \(\mathcal J,\mathcal M,\mathcal K,\mathcal P_0\)。任务 \(j\) 的到达时刻为 \(A_j\)，允许的端到端时限为 \(D_j>0\)，完成时刻为 \(C_j\)。任务完成时间、减速比和违约成本统一定义为

\[
F_j=C_j-A_j,
\qquad
S_j=\frac{F_j}{T_j^{\rm ref}+\epsilon_T},
\qquad
V_j=\frac{[F_j-D_j]_+}{D_j+\epsilon_D},
\tag{R2-1}
\]

其中 \(T_j^{\rm ref}>0\) 是与调度策略无关的单独执行参照时间，\([x]_+=\max\{x,0\}\)，\(\epsilon_T,\epsilon_D>0\) 为具有相应时间单位的稳定项。仿真在 \(\tau_H=H\delta\) 结束时，仍未完成的任务按右删失规则取 \(C_j=\tau_H\)，并单独报告删失率。

研究一已经在公开节点集合上完成了计算、通信和存储资源的统一归一化与综合度量，并输出节点侧接口

\[
\mathcal I_{iu}^{(1)}(t)=
\left(a_{iu}^{\mathrm{pub}},\mathbf z_i(t),s_i(t),
c_i(t),\tau_i(t),R_i(t),\mathbf w^{\star}\right),
\tag{R2-2}
\]

其中 \(a_{iu}^{\mathrm{pub}}\) 表示节点 \(i\) 相对于调度主体 \(u\) 是否公开，\(\mathbf z_i(t)\) 为归一化资源向量，\(s_i(t)\) 为固定参考空间下的 TOPSIS 综合能力得分，\(c_i(t)\) 为分数可信度，\(\tau_i(t)\) 为缓存年龄，\(R_i(t)\) 为基础观测指示，\(\mathbf w^{\star}\) 为全部有效指标的一次博弈组合权重。若节点当前不可见，\(s_i(t)=\bot\) 或 \(\mathbf z_i(t)=\bot\)；\(\bot\) 表示未知，不得当作数值零参与运算。研究二仅使用默认路径的聚合链路状态，不把研究三的链路级路径变量提前引入。

任务需求作为研究一至研究二的接口保留，但任务匹配不在研究一中完成。对任务 \(j\)，定义

\[
\mathbf d_j=
\left(
\{d_{jk}^{\min}\}_{k\in\mathcal K_j^+},
\{d_{jk}^{\max}\}_{k\in\mathcal K_j^-},
D_j,B_j^{\rightarrow},B_j^{\leftarrow},g_j
\right),
\tag{R2-2a}
\]

其中，\(d_{jk}^{\min}\) 和 \(d_{jk}^{\max}\) 是原始物理单位下的资源约束，\(D_j>0\) 是任务截止时间，\(B_j^{\rightarrow}\) 与 \(B_j^{\leftarrow}\) 分别是输入数据量和结果返回数据量，\(g_j\) 是任务类型或硬件兼容性要求。任务需求采用与节点资源指标一致的指标编号和物理单位；需求归一化、候选集构造和匹配排序在本研究二中定义。

## 2.2 POMDP 状态、观测与信念

### 2.2.1 扩展状态与记忆

真实扩展状态定义为

\[
s_t=\bigl(X_t,Q_t,L_{t}^{0,*},M_t,
X_t^{\rm cache},s_t^{\rm last},c_t,\tau_t^{\rm cache},
P_t,B_t^{\rm probe},J_t,\phi_t\bigr)\in\mathcal S .
\tag{R2-3}
\]

各分量含义如下：\(X_t\) 为节点资源占用，\(Q_t\) 为节点队列，\(L_t^{0,*}\) 为默认路径聚合链路的真实状态，\(M_t\) 为节点基础观测掩码，\(X_t^{\rm cache},s_t^{\rm last},c_t,\tau_t^{\rm cache}\) 为缓存值、缓存分数、分数可信度和缓存年龄，\(P_t\) 为尚未返回的探测请求集合，\(B_t^{\rm probe}\) 为剩余探测预算，\(J_t\) 为当前任务集合，\(\phi_t\) 为真实负载轨迹相位。

缓存和 pending 请求是保证过程具有 Markov 性所必需的扩展状态。策略不能直接读取 \(s_t\)，而只能依据历史观测形成记忆

\[
\mu_t=\bigl(X_t^{\rm cache},s_t^{\rm last},c_t,
\tau_t^{\rm cache},P_t,B_t^{\rm probe}\bigr),
\qquad
\mu_{t+1}=U_\mu(\mu_t,a_t,o_{t+1}).
\tag{R2-4}
\]

研究二的有限时域 POMDP 写为

\[
\mathcal M_2=(\mathcal S,\mathcal A,\mathcal T,\mathcal R,
\mathcal O,\mathcal Z),
\tag{R2-5}
\]

其中 \(\mathcal T(s'|s,a)\) 是包含资源、队列、链路、掩码及 pending 状态更新的转移核，\(\mathcal Z(o|s',a)\) 是观测核，折扣因子单独记为 \(\gamma\in(0,1]\)。初始信念 \(b_0\) 由训练窗口估计的负载相位分布、掩码稳态分布、空缓存标志和预分配预算 \(B_0^{\rm probe}\) 联合确定；仿真只从 \(s_0\sim b_0\) 采样，在线策略不使用该真实样本。

### 2.2.2 观测向量

每个决策事件只对固定 FCFS 规则选出的当前任务 \(j_t\) 作出调度决策。其任务观测为

\[
o_t^{\rm task}=\bigl(d_{j_t},\operatorname{age}_{j_t},
D_{j_t}^{\rm rem},B_{j_t}^{\rightarrow},B_{j_t}^{\leftarrow},
(G_{mj_t})_{m\in\mathcal M}\bigr),
\tag{R2-6}
\]

其中 \(G_{mj_t}\) 表示节点 \(m\) 是否满足任务类型或硬件兼容性要求，

\[
\operatorname{age}_j(t)=\tau_t-A_j,
\qquad
D_{j}^{\rm rem}(t)=D_j-\operatorname{age}_j(t).
\tag{R2-7}
\]

默认路径的聚合链路观测定义为

\[
o_t^L=\bigl(\min_{e\in\mathcal P_0}b_{e,t},
\max_{e\in\mathcal P_0}\ell_{e,t},
\operatorname{agg\_loss}_t,
\operatorname{age}_t^L,
\operatorname{gran}_t^L\bigr).
\tag{R2-8}
\]

对节点 \(m\)，基础观测指示 \(R_{mt}\) 由研究一的掩码产生。若 \(R_{mt}=1\)，连续观测服从

\[
o_{mt}\mid s_t,R_{mt}=1
\sim
\mathcal N\!\left(X_{mt},\Sigma_{mt}^{\rm obs}\right),
\tag{R2-9}
\]

若 \(R_{mt}=0\)，则 \(o_{mt}=\bot\)。观测协方差的可复现构造为

\[
\bigl[\Sigma_{mt}^{\rm obs}\bigr]_{kk}
=\bigl(\sigma_{mt,k}^{\rm noise}\bigr)^2
+\sigma_{k,0}^2a_c(1-c_{mt})^2
+a_\tau\bar\tau_{mt}^{2}
+\epsilon_{\Sigma,k},
\tag{R2-10}
\]

其中 \(\bar{\tau}_{mt}=\operatorname{clip}_{[0,1]}(\tau_{mt}/\tau_0)\)，从未见过节点额外使用 never_seen 指示变量，\(\epsilon_{\Sigma,k}>0\) 的单位为指标 \(k\) 的平方。式（R2-10）将研究一输出的可信度和年龄转化为观测噪声，但不读取 oracle 分数误差。

令 \(e_t^q\) 表示本步到达的探测响应事件集合，则完整观测为

\[
o_t=\bigl(o_t^{\rm task},o_t^L,(o_{mt})_{m\in\mathcal M},e_t^q\bigr).
\tag{R2-11}
\]

若条件独立性用于实现，可写联合观测核为

\[
\mathcal Z(o_{t+1}|s_{t+1},a_t)
=Z_L(o_{t+1}^L|L_{t+1}^{0,*})
 Z_q(e_{t+1}^q|P_{t+1},a_t)
\prod_{m\in\mathcal M}Z_m(o_{m,t+1}|X_{m,t+1},R_{m,t+1}).
\tag{R2-12}
\]

若节点观测或链路观测存在相关噪声，则直接以仿真器生成的联合样本估计 \(\mathcal Z\)，不强行分解式（R2-12）。

### 2.2.3 贝叶斯信念更新

给定时刻 \(t\) 的信念 \(b_t(s)=\Pr(s_t=s|o_{0:t},a_{0:t-1})\)，执行 \(a_t\) 并获得 \(o_{t+1}\) 后，离散状态的后验为

\[
b_{t+1}(s')
=\frac{\mathcal Z(o_{t+1}|s',a_t)
\sum_{s\in\mathcal S}\mathcal T(s'|s,a_t)b_t(s)}
{\sum_{\bar s\in\mathcal S}\mathcal Z(o_{t+1}|\bar s,a_t)
\sum_{s\in\mathcal S}\mathcal T(\bar s|s,a_t)b_t(s)}.
\tag{R2-13}
\]

连续状态时将求和替换为积分。分母为零表示该观测在当前模型下不可能，此时使用预测信念

\[
\mathcal P_{t+1}(b_t)(s')
=\sum_{s\in\mathcal S}\mathcal T(s'|s,a_t)b_t(s),
\tag{R2-14}
\]

并记录一次无效观测事件。工程实现使用 GRU 近似式（R2-13）：

\[
h_t=\operatorname{GRU}_\vartheta\bigl(h_{t-1},[\psi(o_t),a_{t-1}]\bigr),
\qquad
\hat b_t=\operatorname{softmax}(W_hh_t+b_h).
\tag{R2-15}
\]

只有在资源状态预先离散化或摘要化，并同时报告 belief NLL、Brier 分数和资源占用 MAE 时，\(\hat b_t\) 才解释为近似信念；仿真真实状态不能进入在线筛选或动作网络。

## 2.3 联合调度与主动探测动作

### 2.3.1 动作空间与掩码

调度动作和探测动作分别为 \(a_t^{\rm sch}\) 与 \(q_t\)：

\[
a_t=(a_t^{\rm sch},q_t),
\qquad
q_t=(q_{mt}^{\rm probe})_{m\in\mathcal M}
\in\{0,1\}^{|\mathcal M|}.
\tag{R2-16}
\]

若当前候选节点集合为 \(\mathcal F_{j_t,u}(t)\)，则

\[
\mathcal A_t^{\rm sch}
=\{\operatorname{place}(\ell):\ell=1,\ldots,|\mathcal F_{j_t,u}(t)|\}
\cup\{\operatorname{defer},\operatorname{reject},\operatorname{local}\}.
\tag{R2-17}
\]

固定动作向量的掩码满足

\[
q_{mt}^{\rm probe}=0,\quad m\in\operatorname{nodes}(P_t)\cup(\mathcal M\setminus\mathcal U_t),
\tag{R2-18}
\]

\[
\sum_{m\in\mathcal M}c_m^q q_{mt}^{\rm probe}\le B_t^{\rm probe},
\qquad
\sum_{m\in\mathcal M}q_{mt}^{\rm probe}\le Q_{\max}.
\tag{R2-19}
\]

其中 \(\mathcal U_t\) 是当前可寻址节点集合，\(c_m^q\) 是单次探测消耗，\(Q_{\max}\) 是单步请求数上限。被屏蔽动作的策略概率固定为零，并在 PPO 新旧策略概率比中使用同一时刻的掩码。

### 2.3.2 探测成功、延迟和失败

每个请求记录为 \(r=(m,t_r,c_m^q,G_m^q,L_m^q)\)。对 \(q_{mt}^{\rm probe}=1\)，定义

\[
G_{mt}^q\sim\operatorname{Bernoulli}(p_m^q),
\qquad
\Pr(L_{mt}^q=\ell)=\nu_{m\ell},
\quad \ell=1,\ldots,L_{\max},
\quad \sum_{\ell=1}^{L_{\max}}\nu_{m\ell}=1.
\tag{R2-20}
\]

若 \(q_{mt}^{\rm probe}=0\)，约定 \(G_{mt}^q=0,L_{mt}^q=+\infty\)。响应时采样语义为

\[
o_{m,t+\ell}^q\mid(G_{mt}^q=1,X_{m,t+\ell})
\sim\mathcal N\!\left(X_{m,t+\ell},\Sigma_m^q\right).
\tag{R2-21}
\]

也就是说，请求在 \(t\) 发起，成功后在 \(t+\ell\) 读取并返回当时的资源状态。若仿真器采用发起时采样，必须将模型整体改写为“发起时采样 + 年龄传播”，不能混用式（R2-21）的响应时采样语义。

本步响应事件写为

\[
e_{t+\ell}^q\ni(m,G_{mt}^q,\ell,o_{m,t+\ell}^q)
\Longleftrightarrow
q_{mt}^{\rm probe}=1,\ L_{mt}^q=\ell, t+\ell\le H .
\tag{R2-22}
\]

pending 集合和预算按

\[
P_{t+1}=\{r\in P_t:t_r+L_r^q>t+1\}
\cup\{(m,t,c_m^q,G_{mt}^q,L_{mt}^q):q_{mt}^{\rm probe}=1, t+L_{mt}^q>t+1\},
\tag{R2-23}
\]

\[
B_{t+1}^{\rm probe}=B_t^{\rm probe}-\sum_{m\in\mathcal M}c_m^q q_{mt}^{\rm probe},
\qquad B_0^{\rm probe}=B^{\rm probe}.
\tag{R2-24}
\]

若 \(t+L_{mt}^q>H\)，请求记为超时删失且不产生返回事件。成功响应到达后才更新缓存：

\[
X_{m,t+\ell}^{\rm cache}\leftarrow o_{m,t+\ell}^q,
\quad \tau_{m,t+\ell}^q\leftarrow0,
\quad R_{m,t+\ell}^q\leftarrow1,
\qquad (G_{mt}^q=1).
\tag{R2-25}
\]

失败或超时只消耗预算，不更新缓存；基础掩码仍按研究一的 \(M_{m,t}\) 转移，\(R_{m,t}^q\) 也不改写为基础观测指示。

探测缓存使用独立校准器

\[
c_{mt}^q=\sigma\!\left((\beta_0^q+(\beta^q)^\top\varphi^q(\chi_{mt}^q))/T_c^q\right),
\quad
\chi_{mt}^q=(\tau_{mt}^q,\operatorname{source}=q,G_m^{\rm grp},
\operatorname{diag}(\Sigma_m^q),\pi_{mt},n_{\rm eff,t}),
\tag{R2-26}
\]

其中 \(\sigma(x)=(1+e^{-x})^{-1}\)，参数在独立探测校准块拟合并冻结。基础缓存和探测缓存的下游年龄取最近一次有效信息的年龄：

\[
\tau_{mt}=\min\{\tau_{mt}^{\rm base},\tau_{mt}^{q}\},
\qquad
c_{mt}=c_{mt}^{\rm source(m)},
\tag{R2-27}
\]

若两类缓存都不存在，则置 \(\operatorname{never\_seen}_{mt}=1,\tau_{mt}=\tau_{\max},c_{mt}=0\)。

### 2.3.3 主动探测的价值（VOI）

令 \(g_u\) 为与主回报同口径的无量纲即时成本，\(V_t^\pi(b)\) 为策略 \(\pi\) 从信念 \(b\) 出发的未来折扣成本：

\[
V_t^\pi(b)=\mathbb E_\pi\left[\sum_{u=t}^{H-1}\gamma^{u-t}g_u\mid b_t=b\right],
\qquad V_H^\pi(\cdot)=0.
\tag{R2-28}
\]

设探测在 \(t\) 发起，随机延迟为 \(L_i^q\)，\(\ell_i=\min\{L_i^q,H-t\}\)。将等待期间的延迟成本、失败成本和探测消耗写为

\[
C_{it}^{\rm probe}(L_i^q,G_i^q)
=\sum_{u=t}^{t+\ell_i-1}\gamma^{u-t}
\bigl(g_u^{\rm probe}+\kappa_L\bigr)
+\kappa_f(1-G_i^q).
\tag{R2-29}
\]

令 \(\pi_0\) 表示在同一当前状态、随机种子和调度策略下强制不探测的反事实策略，\(U_i(\ell_i)(b,o,e^q)\) 表示响应到达后的信念更新算子，则单节点的期望信息价值为

\[
\operatorname{VOI}_{it}
=V_t^{\pi_0}(b_t)
-\mathbb E_{L_i^q,G_i^q,o_i^q}
\left[
C_{it}^{\rm probe}(L_i^q,G_i^q)
+\gamma^{\ell_i}V_{t+\ell_i}^{\pi}
\!\left(U_i(\ell_i)(b_t,o_i^q,e^q)\right)
\right]
-\kappa_{\rm probe}\frac{c_i^q}{B^{\rm probe}}.
\tag{R2-30}
\]

响应时采样下，后验更新的显式形式为

\[
U_i(\ell)(b,o,e^q)(s')
=\frac{Z_i^q(o,e^q|s',a_t,\ell)
\sum_sT_\pi^{(\ell)}(s'|s,a_t)b(s)}
{\sum_{\bar s}Z_i^q(o,e^q|\bar s,a_t,\ell)
\sum_sT_\pi^{(\ell)}(\bar s|s,a_t)b(s)}.
\tag{R2-31}
\]

若式（R2-31）的分母为零，改用延迟后的预测信念 \(\mathcal P_\pi^{(\ell)}b\)，并记录无效观测；超出 horizon 的请求同样只作预测传播，不更新缓存。只有满足

\[
B_t^{\rm probe}\ge c_i^q,\qquad i\notin\operatorname{nodes}(P_t),qquad
\operatorname{VOI}_{it}>0
\tag{R2-32}
\]

时，节点 \(i\) 才进入边际探测候选。批量 \(q_t\) 的真实联合 VOI 用联合响应事件的 Monte Carlo 估计；不能把单节点 VOI 简单相加当作精确联合价值。

## 2.4 机会准入与非对称需求匹配

### 2.4.1 端到端完成时间

对任务 \(j\) 放置到节点 \(m\)，随机完成时间分解为

\[
T_{jm}^{\rm finish}
=T_{jm}^{\rm wait}+T_{jm}^{\rm f,net}
+T_{jm}^{\rm exe}+T_{jm}^{\rm r,net}.
\tag{R2-33}
\]

其中四项分别为排队等待、前向传输、执行和结果返回时间；当 \(B_j^{\leftarrow}=0\) 时 \(T_{jm}^{\rm r,net}=0\)。\(C_{mk}^{\rm avail}\) 表示节点 \(m\) 的原始单位可用容量。

### 2.4.2 联合机会约束

以下将调度主体 \(u\) 在时刻 \(t\) 的信念记为 \(b_{u,t}\)。为简化后续记号，若调度主体已固定，可省略下标 \(u\)。任务需求中的软目标指标集合定义为

\[
\mathcal K_j=\mathcal K_j^+\cup\mathcal K_j^-
\subseteq\mathcal K^\circ,
\qquad
\theta_{jk}\in[0,1],
\qquad
\sum_{k\in\mathcal K_j}\omega_{jk}=1,
\tag{R2-34a}
\]

其中 \(\theta_{jk}\) 是在研究一冻结边界 \([L_k,U_k]\) 和指标方向下得到的无量纲需求锚点。以下默认研究一已将所有指标方向统一为“数值越大表示能力越好”；对容量下限和资源成本上限，分别定义

\[
\theta_{jk}=
\begin{cases}
\operatorname{clip}_{[0,1]}\!\left(\dfrac{d_{jk}^{\min}-L_k}{U_k-L_k}\right),&k\in\mathcal K_j^+,\\[8pt]
\operatorname{clip}_{[0,1]}\!\left(\dfrac{U_k-d_{jk}^{\max}}{U_k-L_k}\right),&k\in\mathcal K_j^-.
\end{cases}
\tag{R2-34b}
\]

上式要求 \(U_k>L_k\)；若指标列无区分能力，则该指标不进入 \(\mathcal K_j\)。

在当前信念 \(b_{u,t}\) 下，任务 \(j\) 的机会可行候选集定义为

\[
\begin{aligned}
\mathcal F_{ju}(t)=\bigl\{i\in\mathcal U_{u,t}:\;&a_{iu}^{\mathrm{pub}}=1,\ G_{ij}=1,\\
&\Pr_{b_{u,t}}\Bigl(\bigcap_{k\in\mathcal K_j^+}\{C_{ik}^{\rm avail}\ge d_{jk}^{\min}\}\cap\\
&\qquad\bigcap_{k\in\mathcal K_j^-}\{C_{ik}^{\rm avail}\le d_{jk}^{\max}\}\cap\\
&\qquad\{T_{ji}^{\rm finish}\le D_j^{\rm rem}(t)\}\Bigr)\ge1-\epsilon_j^{\rm ch}\bigr\}.
\end{aligned}
\tag{R2-34}
\]

这里 \(\epsilon_j^{\rm ch}\in(0,1)\) 是任务级机会违约容许度，不与数值求解的 feasibility tolerance 混用。

为得到可计算的保守筛选，为每个约束分配非负误差预算，满足

\[
\sum_{k\in\mathcal K_j^+}\epsilon_{C,jk}^-
+\sum_{k\in\mathcal K_j^-}\epsilon_{C,jk}^+
+\epsilon_{T,j}\le\epsilon_j^{\rm ch}.
\tag{R2-35}
\]

以 \(Q_p(X)\) 表示满足 \(\Pr(X\le Q_p(X))\ge p\) 的分位数，则采用

\[
Q_{\epsilon_{C,jk}^-}\!\left(C_{ik}^{\rm avail}|b_{u,t}\right)\ge d_{jk}^{\min},\quad k\in\mathcal K_j^+,
\tag{R2-36}
\]

\[
Q_{1-\epsilon_{C,jk}^+}\!\left(C_{ik}^{\rm avail}|b_{u,t}\right)\le d_{jk}^{\max},\quad k\in\mathcal K_j^- ,
\tag{R2-37}
\]

\[
Q_{1-\epsilon_{T,j}}\!\left(T_{ji}^{\rm finish}|b_{u,t}\right)\le D_j^{\rm rem}(t).
\tag{R2-38}
\]

由并集界，式（R2-36）至式（R2-38）保证联合可行概率至少为 \(1-\epsilon_j^{\rm ch}\)。实践中用 \(N_b\) 个 belief 样本估计分位数，报告 bootstrap 区间和候选误纳率；当 \(D_j^{\rm rem}(t)\le0\) 且不能证明立即完成时，直接令 \(\mathcal F_{ju}(t)=\varnothing\)。

### 2.4.3 需求锚定的非对称匹配与排序

对候选节点 \(i\)，以后验均值和后验综合能力得分作为软匹配输入：

\[
\bar z_{ikt}=\mathbb E_{b_{u,t}}[z_{ik}\mid o_{0:t}],
\qquad
\bar s_{it}=\mathbb E_{b_{u,t}}[s_i\mid o_{0:t}],
\qquad
\bar c_{it}=\mathbb E_{b_{u,t}}[c_i\mid o_{0:t}].
\tag{R2-39}
\]

其中 \(\bar z_{ikt}\) 只对 \(i\in\mathcal F_{ju}(t)\) 且 \(k\in\mathcal K_j\) 计算；若后验分量不可用，则该节点不能通过机会准入。欠供量和过供量分别定义为

\[
\Delta_{ijk}^{-}=[\theta_{jk}-\bar z_{ikt}]_+,
\qquad
\Delta_{ijk}^{+}=[\bar z_{ikt}-\theta_{jk}]_+.
\tag{R2-40}
\]

定义欠供重罚、过供轻罚的单指标非对称损失

\[
\ell_{ijk}(t)
=\lambda_{jk}^{-}
\frac{\Delta_{ijk}^{-}}{\max\{\theta_{jk},\epsilon_\theta\}}
+\lambda_{jk}^{+}
\frac{\Delta_{ijk}^{+}}{\max\{1-\theta_{jk},\epsilon_\theta\}},
\qquad
\lambda_{jk}^{-}>\lambda_{jk}^{+}\ge0.
\tag{R2-41}
\]

令 \(\omega_{jk}\) 为任务 \(j\) 在软指标 \(k\) 上的偏好权重，满足

\[
\omega_{jk}=\begin{cases}
\dfrac{w_k^{\star}}{\sum_{\ell\in\mathcal K_j}w_\ell^{\star}},&\sum_{\ell\in\mathcal K_j}w_\ell^{\star}>0,\\[8pt]
\dfrac{1}{|\mathcal K_j|},&\sum_{\ell\in\mathcal K_j}w_\ell^{\star}=0, |\mathcal K_j|>0,
\end{cases}
\qquad
\sum_{k\in\mathcal K_j}\omega_{jk}=1.
\tag{R2-42}
\]

若 \(\mathcal K_j=\varnothing\)，则不计算需求偏差，约定 \(L_{ij}(t)=0\)、\(m_{ij}(t)=1\)，此时排序只由综合能力分数和可信度门控决定。

节点 \(i\) 与任务 \(j\) 的匹配损失和匹配得分分别为

\[
L_{ij}(t)=\sum_{k\in\mathcal K_j}\omega_{jk}\ell_{ijk}(t),
\tag{R2-43}
\]

\[
m_{ij}(t)=1-\operatorname{clip}_{[0,1]}\!\left(L_{ij}(t)\right).
\tag{R2-44}
\]

其中 \(m_{ij}(t)\in[0,1]\)，数值越大表示节点能力越接近任务需求。综合能力分数与需求匹配得分，定义基础排序效用

\[
U_{ij}(t)=\beta_j\bar s_{it}+(1-\beta_j)m_{ij}(t),
\qquad 0\le\beta_j\le1.
\tag{R2-45}
\]

在完全可见且无观测噪声的特例下，\(\bar s_{it}=s_i(t)\)，上式退化为基于当前节点分数和需求匹配得分的确定性排序效用。

可信度只作为独立的风险门控项，不改变匹配损失的物理含义。令

\[
\widetilde U_{ij}(t)
=U_{ij}(t)-\beta_c\left[1-\operatorname{clip}_{[\epsilon_c,1]}(\bar c_{it})\right],
\qquad \beta_c\ge0.
\tag{R2-45a}
\]

先由式（R2-34a）至式（R2-34）得到 \(\mathcal F_{ju}(t)\)，再在该集合内按 \(\widetilde U_{ij}(t)\) 降序排列，并以节点 ID 作为固定并列规则。排序双射定义为

\[
r_{ju,t}:\mathcal F_{ju}(t)\to\{1,\ldots,|\mathcal F_{ju}(t)|\},
\qquad
r_{ju,t}(i)=\operatorname{rank}_{\downarrow}\!\left(\widetilde U_{ij}(t),i\right).
\tag{R2-45b}
\]

策略输出 \(\operatorname{place}(\ell)\) 时，实际放置节点为 \(i=r_{ju,t}^{-1}(\ell)\)。当 \(\mathcal F_{ju}(t)=\varnothing\) 时，只保留 defer、reject 和满足本地约束的 local 动作；每个 rollout 必须保存当时的 \(r_{ju,t}\)，以便 PPO 概率比复现相同动作映射。

## 2.5 回报、CVaR 约束与 PPO 优化

### 2.5.1 即时成本与任务级风险

令 \(\mathcal J_t^{\rm alive}\) 为本步开始时已到达且未完成的任务集合，\(n_t^{\rm viol}\) 为本步新确认的违约任务数，\(n_t^{\rm rej}\) 和 \(n_t^{\rm def}\) 分别为本步新选择拒绝和延迟的任务数，\(n_H^{\rm unfin}\) 为 episode 末未完成任务数。对预先按负载类型固定的 \(N_{\rm norm}\ge1\)，定义

\[
\begin{aligned}
g_t={}&\frac{\delta}{N_{\rm norm}}
\sum_{j\in\mathcal J_t^{\rm alive}}
\frac{1}{T_j^{\rm ref}+\epsilon_T}
+\lambda_q\frac{\sum_{m\in\mathcal M}c_m^q q_{mt}^{\rm probe}}{B^{\rm probe}}\\
&+\lambda_v\frac{n_t^{\rm viol}}{N_{\rm norm}}
+\lambda_r\frac{n_t^{\rm rej}}{N_{\rm norm}}
+\lambda_d\frac{n_t^{\rm def}}{N_{\rm norm}}
+\mathbf1_{\{t=H-1\}}\lambda_u\frac{n_H^{\rm unfin}}{N_{\rm norm}},
\end{aligned}
\tag{R2-46}
\]

其中所有 \(\lambda_q,\lambda_v,\lambda_r,\lambda_d,\lambda_u\ge0\) 为预注册的无量纲系数，动作掩码已对预算约束进行逐 episode 硬执行。即时回报为

\[
R(s_t,a_t,s_{t+1})=-g_t.
\tag{R2-47}
\]

episode 级尾部风险取

\[
V_{\rm ep}=\begin{cases}
\max_{j\in\mathcal J_e}V_j,&|\mathcal J_e|>0,\\
0,&|\mathcal J_e|=0,
\end{cases}
\qquad
Q_{\rm ep}=\sum_{t=0}^{H-1}\sum_{m\in\mathcal M}
\frac{c_m^q q_{mt}^{\rm probe}}{B^{\rm probe}}.
\tag{R2-48}
\]

端到端 slowdown 只作为报告指标：

\[
J_S(\pi)=\mathbb E_\pi\left[
\frac{1}{N_{\rm norm}}
\sum_{j\in\mathcal J_e}S_j\right].
\tag{R2-49}
\]

### 2.5.2 约束 CMDP 与 CVaR

训练主目标为即时成本的折扣期望

\[
J_0(\pi)=\mathbb E_\pi\left[
\sum_{t=0}^{H-1}\gamma^t g_t\right].
\tag{R2-50}
\]

风险敏感调度写成

\[
\begin{aligned}
\min_\pi\quad &J_0(\pi)\\
\text{s.t.}\quad &\operatorname{CVaR}_\alpha(V_{\rm ep})\le\zeta,\\
&Q_{\rm ep}\le1\quad\text{a.s.},
\end{aligned}
\tag{R2-51}
\]

其中 \(0\le\alpha<1\)，\(\zeta\) 为任务尾部风险阈值。上尾 CVaR 的 Rockafellar–Uryasev 表示为

\[
\operatorname{CVaR}_\alpha(V)
=\min_{\eta\in\mathbb R}
\left[\eta+\frac{1}{1-\alpha}\mathbb E(V-\eta)_+\right].
\tag{R2-52}
\]

预算也可写进 CMDP 约束，但实现中式（R2-19）已经逐 episode 硬执行；因此拉格朗日项只处理 CVaR：

\[
\mathcal L(\vartheta,\eta,\lambda_R)
=J_0(\vartheta)
+\lambda_R\left(C_\alpha(\vartheta,\eta)-\zeta\right),
\qquad \lambda_R\ge0,
\tag{R2-53}
\]

\[
C_\alpha(\vartheta,\eta)
=\eta+\frac{1}{(1-\alpha)n}
\sum_{r=1}^{n}(V_{\rm ep}^{(r)}-\eta)_+.
\tag{R2-54}
\]

联合更新阈值和风险乘子：

\[
\eta\leftarrow\eta-\eta_\eta\nabla_\eta C_\alpha,
\qquad
\lambda_R\leftarrow
\left[\lambda_R+\eta_\lambda(C_\alpha-\zeta)\right]_+ .
\tag{R2-55}
\]

仅当实际尾部样本数

\[
n_{\rm tail}=\sum_{r=1}^{n}\mathbf1\{V_{\rm ep}^{(r)}\ge\eta\}
\ge n_{\rm tail,min}
\tag{R2-56}
\]

时更新 \(\lambda_R\) 并报告 CVaR；\(n(1-\alpha)\) 只能作为事前样本量规划，不能代替式（R2-56）的实际尾部条件。

### 2.5.3 均值 critic、风险 critic 与 PPO

在 episode 末构造终端风险成本

\[
c_{R,r}=\eta+\frac{(V_{\rm ep}^{(r)}-\eta)_+}{1-\alpha},
\qquad
c_{R,t,r}=\begin{cases}0,&t<H-1,\\c_{R,r},&t=H-1.\end{cases}
\tag{R2-57}
\]

风险 critic 使用不折扣的终端风险回报（\(\gamma_R=1\)），均值成本 critic 使用原折扣因子 \(\gamma\)：

\[
\delta_{t,r}^{R}=c_{R,t,r}+V_R(h_{t+1,r})-V_R(h_{t,r}),
\qquad
\delta_{t,r}^{S}=g_{t,r}+\gamma V_S(h_{t+1,r})-V_S(h_{t,r}).
\tag{R2-58}
\]

对应 GAE 优势为

\[
A_{t,r}^{R}=\sum_{\ell\ge0}(\lambda_{\rm GAE}^{R})^\ell\delta_{t+\ell,r}^{R},
\qquad
A_{t,r}^{S}=\sum_{\ell\ge0}(\gamma\lambda_{\rm GAE})^\ell\delta_{t+\ell,r}^{S}.
\tag{R2-59}
\]

风险约束下的 actor 优势取

\[
A_t^{\lambda}=-A_t^S-\lambda_R A_t^R.
\tag{R2-60}
\]

对同一 rollout 保存的动作掩码和排序双射 \(r_{j,t}\)，PPO 概率比为

\[
\rho_t(\vartheta)=
\frac{\pi_\vartheta(a_t|h_t,\mathcal A_t)}
{\pi_{\vartheta_{\rm old}}(a_t|h_t,\mathcal A_t)}.
\tag{R2-61}
\]

裁剪目标为

\[
L_{\rm PPO}^{\rm clip}(\vartheta)
=\mathbb E_t\left[
\min\left(
\rho_tA_t^\lambda,
\operatorname{clip}(\rho_t,1-\epsilon_{\rm PPO},1+\epsilon_{\rm PPO})A_t^\lambda
\right)\right].
\tag{R2-62}
\]

actor 最大化式（R2-62），两个 critic 分别回归均值成本和风险成本。普通 PPO、GRU 或 CVaR 优化器本身不构成研究二的通用算法原创；结论必须同时报告 \(J_0,J_S\)、违约率、\(V_{\rm ep}\) 的 VaR/CVaR、探测次数、延迟、失败率、候选误纳率和删失率。

## 2.6 机制闭环与可证伪条件

研究二在一个决策事件中的闭环可写成

\[
b_t
\xrightarrow{\text{机会准入（R2-34a）--（R2-38）}}
\mathcal F_{j_t,u}(t)
\xrightarrow{\text{非对称匹配（R2-40）--（R2-45b）}}
r_{j_tu,t}
\xrightarrow{\text{PPO 调度 + VOI 探测}}
a_t
\xrightarrow{\mathcal T,\mathcal Z}
(s_{t+1},o_{t+1})
\xrightarrow{\text{Bayes/GRU 更新}}
b_{t+1}.
\tag{R2-63}
\]

在同一负载轨迹、掩码和随机种子下，设基线和所提方法的主成本分别为 \(J_{\rm base}(v,\rho)\) 与 \(J_{\rm prop}(v,\rho)\)，定义

\[
\Delta(v,\rho)=J_{\rm base}(v,\rho)-J_{\rm prop}(v,\rho).
\tag{R2-64}
\]

可见率趋势假设为

\[
v_1<v_2\Longrightarrow
\Delta(v_1,\rho)\ge\Delta(v_2,\rho),
\tag{R2-65}
\]

用有序趋势检验和配对 block bootstrap；完全可见等价性用

\[
|\Delta(1,\rho)|\le\delta_{\rm eq}
\tag{R2-66}
\]

并采用 TOST，而不是用“\(p>0.05\)”替代等价证据。至少设置完全可见 oracle、拥塞感知贪心、前馈 PPO、GRU-PPO、显式 Bayesian filter、无 probe、随机 probe、无机会准入、对称损失和置乱可信度 \(c\) 等对照。只有当主动探测相对于随机探测、机会准入相对于无筛选、非对称损失相对于对称损失以及真实可信度相对于置乱可信度均在统一式（R2-1）的端到端口径下产生可重复差异时，才能将相应机制作为研究二的实证结论。
