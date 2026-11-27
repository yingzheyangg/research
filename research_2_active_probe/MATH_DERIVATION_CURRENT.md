# 研究二：部分可观测条件下预算化探测与解耦调度的数学建模及求解

版本：2026-11-09。本文档以当前四张实验图对应的模型、训练过程及解耦控制器为对象。公式采用独立编号，供整合入论文第四章时统一重编号。

## 使用说明与建模口径

本文方法由“显式资源信念摘要—概率准入筛选—需求匹配排序—GRU调度—覆盖探测”组成。训练阶段联合学习调度头与探测头；当前论文主方法在部署时保留GRU调度头，将探测头替换为固定覆盖规则，不进行替换后的再次训练。

下文分别标明三种内容：**理想问题**定义希望求解的决策目标；**当前实现**对应已经产生实验结果的计算过程；**性质与限制**说明可以从公式推出的结论。理想约束不能直接写成现有算法已经满足的保证。

当前主实验不启用CVaR拉格朗日约束，不能将方法命名为已验证的“CVaR约束调度”。CVaR可作为评价指标；共享网络中保留的风险辅助损失需要说明，但不等于实施了风险约束。

## 1 问题定义与基本符号

### 1.1 调度场景

考虑由一个调度主体、一个可准确观测的本地执行服务器及远端异构节点集合 \(\mathcal M=\{1,\ldots,M\}\) 构成的系统。远端节点的资源状态随外生负载变化，调度主体只能间歇得到带噪声的基础观测，并可消耗有限预算主动探测节点。

系统按先到先服务规则取中心队列队首任务。每个决策事件选择远端放置、本地执行、拒绝或推迟，并在允许的物理时步发起至多一次探测。探测有随机延迟和失败概率，响应返回后才能改善后续决策的信息。探测不改变外生负载生成过程，但可通过改变后续调度影响节点队列。

本文研究的问题是：**在节点真实状态不可直接获得、探测预算有限且信息返回存在延迟的条件下，如何依据可用信息选择探测与调度动作，以降低任务服务成本，并在准时完成、接纳违约和拒绝之间取得可评价的权衡。**

### 1.2 物理时步与决策事件

令物理时步为 \(t=0,\ldots,H-1\)，每步长度为 \(\delta\) 秒，每步有 \(d\) 个决策槽 \(s=0,\ldots,d-1\)。定义

\[
n=td+s,\qquad T=Hd,\qquad \tau_n=\delta\left\lfloor\frac nd\right\rfloor.
\tag{1}
\]

其中 \(n\) 是神经网络和PPO使用的决策事件序号。只有本步最后一个槽结束后，物理时间才推进一次。探测仅允许在 \(s=0\) 的槽发起。

当前四种设置采用 \(H=32\)、\(\delta=60\) 秒，\(d\) 分别为1、1、2、4。按 \(n\) 折扣和按 \(t\) 折扣是不同约定；当前训练以每个决策事件为单位使用相同的 \(\gamma=0.99\)。因此不同 \(d\) 设置的单物理步折扣为 \(\gamma^d\)，不能声称四种设置的物理时间折扣完全相同。

### 1.3 任务描述

任务 \(j\in\mathcal J\) 定义为

\[
\xi_j=\bigl(A_j,D_j,\{W_j^r\}_{r\in\{c,g,n\}},V_j^{\rm mem},I_j,
B_j^{\rm in},B_j^{\rm out},m_j^{\min},d_j^{\min},g_j\bigr).
\tag{2}
\]

\(A_j\) 为到达时刻，\(D_j>0\) 为从到达起算的允许时长，\(W_j^r\) 为CPU/GPU/NPU工作量，\(V_j^{\rm mem}\) 为内存访问数据量，\(I_j\) 为存储I/O数据量，\(B_j^{\rm in},B_j^{\rm out}\) 为输入与输出数据量，\(m_j^{\min},d_j^{\min}\) 为内存和磁盘硬需求，\(g_j\) 为任务画像或加速器要求。

若任务在事件 \(n\) 被派发，其已等待时长和剩余端到端时限为

\[
w_j^{\rm cen}(n)=\tau_n-A_j,\qquad
D_j^{\rm rem}(n)=D_j-w_j^{\rm cen}(n).
\tag{3}
\]

当前主实验没有额外成组突发。令到达间隔为 \(g\)、每个到达槽的任务数为 \(a\)，任务按从1开始的编号有 \(A_j=\delta g\lfloor(j-1)/a\rfloor\)，每回合生成 \(N=\lfloor H/g\rfloor a\) 个任务。四种设置的 \((M,g,a,d,K)\) 依次为 \((5,2,1,1,12)\)、\((5,3,1,1,12)\)、\((10,2,2,2,24)\)、\((20,2,4,4,48)\)。这些是预定义场景，不是只改变节点数的单因素实验。

绝对截止时刻是 \(A_j+D_j\)，不能把 \(D_j\) 同时解释为绝对时刻。若 \(C_j\) 为最终完成时刻，则

\[
F_j=C_j-A_j,\qquad
v_j=\frac{[F_j-D_j]_+}{D_j+\epsilon_D}.
\tag{4}
\]

\([x]_+=\max(x,0)\)，\(\epsilon_D\) 是具有时间单位的数值稳定项。

### 1.4 节点资源与研究一接口

节点 \(i\) 的九维原始资源向量为

\[
\mathbf x_{it}=\bigl(c_{it}^{c},c_{it}^{g},c_{it}^{n},b_{it},q_{it}^{\rm net},
q_{it}^{\rm io},m_{it},q_{it}^{\rm mem},d_{it}\bigr).
\tag{5}
\]

计算速率、通信速率、I/O速率和容量分别使用与工作量、数据量一致的物理单位。当前九项均为效益型指标。研究一提供冻结的归一化边界 \(L_k,U_k\)、有效指标集合 \(\mathcal K^\circ\) 以及组合权重 \(w_k^\star\)。归一化及逆变换为

\[
z_{ikt}=\operatorname{clip}_{[0,1]}
\left(\frac{x_{ikt}-L_k}{U_k-L_k}\right),\qquad
\widehat x_k(z)=L_k+\operatorname{clip}_{[0,1]}(z)(U_k-L_k).
\tag{6}
\]

只有 \(U_k>L_k\) 的有效指标进入匹配。裁剪使逆变换成为近似恢复，不保证恢复超出冻结区间的真实资源值。当前调度排序直接使用资源信念与冻结权重，不额外混入TOPSIS综合分数；原稿中的“综合分数与匹配分数加权”并非当前结果采用的实现。

## 2 端到端服务与队列模型

### 2.1 单任务服务时长

对节点资源 \(\mathbf x_i\) 和任务 \(j\)，器件计算时间为

\[
T_{ij}^{\rm dev}=\sum_{r:W_j^r>0}\frac{W_j^r}{c_i^r+\epsilon_r},\qquad
T_{ij}^{\rm mem}=\frac{V_j^{\rm mem}}{q_i^{\rm mem}+\epsilon_{\rm mem}}.
\tag{7}
\]

用部分重叠模型描述计算与内存访问：

\[
T_{ij}^{\rm comp}=\max\{T_{ij}^{\rm dev},T_{ij}^{\rm mem}\}
+\rho_1\min\{T_{ij}^{\rm dev},T_{ij}^{\rm mem}\},\quad \rho_1=0.3.
\tag{8}
\]

传输与I/O时间为

\[
T_{ij}^{\rm net}=\frac{B_j^{\rm in}+B_j^{\rm out}}
{\min\{b_i,q_i^{\rm net}\}+\epsilon_b},\qquad
T_{ij}^{\rm io}=\frac{I_j}{q_i^{\rm io}+\epsilon_{\rm io}}.
\tag{9}
\]

单任务服务时长定义为

\[
S_{ij}(\mathbf x_i)=T_{ij}^{\rm net}
+\max\{T_{ij}^{\rm comp},T_{ij}^{\rm io}\}
+\rho_2\min\{T_{ij}^{\rm comp},T_{ij}^{\rm io}\},\quad\rho_2=0.2.
\tag{10}
\]

若 \(m_i<m_j^{\min}\)、\(d_i<d_j^{\min}\)，或有正工作量的器件计算能力不大于零，则置 \(S_{ij}=+\infty\)。稳定项 \(\epsilon_r,\epsilon_b,\ldots\) 分别具有相应速率的单位。

式（8）、（10）是当前仿真的服务模型设定，不是由通用硬件定律精确推导得到的系数。\(\rho=0\) 表示对应阶段完全重叠，\(\rho=1\) 表示完全串行，当前取值位于二者之间。该模型未引入链路级路由优化。

### 2.2 远端节点队列

令 \(B_{i,n}^{\rm true}\) 为节点真实的已排定工作完成时刻。任务于事件 \(n\) 派发至节点 \(i\) 时：

\[
W_{i,n}^{\rm true}=[B_{i,n}^{\rm true}-\tau_n]_+,\qquad
C_j=\max\{\tau_n,B_{i,n}^{\rm true}\}+S_{ij}(\mathbf x_{it}),
\tag{11}
\]

\[
B_{i,n+1}^{\rm true}=C_j.
\tag{12}
\]

未接收新任务的节点保留其原完成时刻。式（11）对应节点内单队列串行执行：当前任务不与队列中的其他任务并行。服务时长在派发时依据当时资源状态计算，之后不随执行期间的资源变化重新积分。因此它是派发时状态下的服务近似。

调度主体不能读取 \(B_{i,n}^{\rm true}\)，维护计划完成时刻 \(\widehat B_{i,n}\)。计划等待为

\[
\widehat W_{i,n}=[\widehat B_{i,n}-\tau_n]_+.
\tag{13}
\]

从资源信念采样得到 \(\widetilde T_{ij,n}^{(b)}=\widehat W_{i,n}+S_{ij}(\widetilde{\mathbf x}_{i,n}^{(b)})\)，并在有限样本中取中位数 \(\widehat T_{ij,n}\)。若没有有限样本，当前实现令 \(\widehat T_{ij,n}=H\delta\)。计划更新为

\[
\widehat S_{ij,n}=[\widehat T_{ij,n}-\widehat W_{i,n}]_+,\qquad
\widehat B_{i,n+1}=\min\{\max(\tau_n,\widehat B_{i,n})+
\widehat S_{ij,n},\,2H\delta\}.
\tag{14}
\]

探测返回的是节点资源，不会直接校正真实队列结束时刻。这是计划队列误差可能持续存在的原因。

### 2.3 本地执行

本地服务器具有可观测FIFO队列，完成时刻 \(B_{0,n}\) 可被调度主体准确读取。当前本地服务时长以远端节点1的当前物理资源作为参照，再乘慢速系数 \(\kappa_0=1.75\)：

\[
T_{0j,n}=[B_{0,n}-\tau_n]_++\kappa_0 S_{1j}(\mathbf x_{1t}),\qquad
C_j=\tau_n+T_{0j,n}.
\tag{15}
\]

这是仿真中本地服务器的代理设定，并非独立采集的本地硬件性能。严格对应代码的论文应如实交代，不能写成已经实测独立本地设备。

理想端到端准入要求 \(T_{0j,n}\le D_j^{\rm rem}(n)\)；当前实现使用 \(T_{0j,n}\le D_j\)。两者只有任务派发前没有中心等待时才一致。

## 3 部分可观测模型与显式资源信念

### 3.1 隐藏负载与观测掩码

当前外生负载按带均值回复与周期相位的过程演化：

\[
\ell_{i,t+1}=\operatorname{clip}_{[0.02,0.92]}
\bigl(\rho_\ell\ell_{it}+(1-\rho_\ell)(\bar\ell+\varphi_{t+1})+
\epsilon_{it}^{\ell}\bigr),
\tag{16}
\]

\[
\varphi_t=0.12\sin(2\pi t/H),\qquad
\epsilon_{it}^{\ell}\sim\mathcal N(0,0.075^2),\qquad
\mathbf x_{it}=\mathbf x_i^{\rm base}
\operatorname{clip}_{[0.08,1]}(1-\ell_{it}).
\tag{17}
\]

当前 \(\rho_\ell=0.86\)、\(\bar\ell=0.35\)。式（16）写的是物理时间推进后的更新；同一物理步内多个决策槽不重复推进负载。初始负载单独从有界均匀分布生成。

基础观测掩码满足

\[
R_{i,t+1}=\begin{cases}
R_{it},&\text{概率 }\rho_R,\\
\widetilde R_{i,t+1},&\text{概率 }1-\rho_R,
\end{cases}\qquad
\widetilde R_{i,t+1}\sim\operatorname{Bernoulli}(v).
\tag{18}
\]

因此 \(\Pr(R_{i,t+1}=1\mid R_{it})=\rho_RR_{it}+(1-\rho_R)v\)，平稳可见率为 \(v\)。当前 \(\rho_R=0.82\)、\(v=0.2\)。当 \(R_{it}=1\) 时

\[
\mathbf y_{it}^{\rm base}=\mathbf z_{it}+\boldsymbol\epsilon_{it}^{\rm base},
\qquad\boldsymbol\epsilon_{it}^{\rm base}\sim\mathcal N(0,\sigma_b^2I),\quad\sigma_b=0.10.
\tag{19}
\]

不可见时为缺失观测，不能将未知值当作零资源。当前模型中节点基础能力 \(\mathbf x_i^{\rm base}\) 是可用于预测的静态信息，动态负载不是在线策略的可读输入。

### 3.2 扩展POMDP

令完整状态包含

\[
s_n=(t,s,\boldsymbol\ell_t,\mathbf R_t,\mathcal Q_n^{\rm cen},
\mathbf B_n^{\rm true},B_{0,n},\widehat{\mathbf B}_n,
\mathcal P_n,K_n,\boldsymbol\mu_n,\boldsymbol\nu_n,\mathbf a_n,\mathbf u_n,
\text{任务流与已记录任务结局}).
\tag{20}
\]

\(\mathcal P_n\) 为在途探测，\(K_n\) 为剩余预算，\(\boldsymbol\mu_n,\boldsymbol\nu_n\) 为资源均值和对角方差摘要，\(a_{i,n}\) 为最近有效观测年龄，\(u_{i,n}\) 为从未观测标志。纳入时步、槽、队列及在途请求后，可写有限时域POMDP

\[
\mathcal M=(\mathcal S,\mathcal A,\mathcal T,\mathcal O,\mathcal Z,c,\gamma,T).
\tag{21}
\]

历史可用信息为 \(\mathcal H_n=(o_0,a_0,\ldots,o_{n-1},a_{n-1},o_n)\)。合法在线动作必须可由 \(\mathcal H_n\) 及其确定性摘要产生，不能读取隐藏资源、真实远端队列或未来任务。

理论上的完整信念为 \(b_n(s)=\Pr(s_n=s\mid\mathcal H_n)\)，其更新满足

\[
b_{n+1}(s')=\frac{\mathcal Z(o_{n+1}\mid s',a_n)
\int\mathcal T(s'\mid s,a_n)b_n(s)\,\mathrm ds}
{\int\mathcal Z(o_{n+1}\mid\bar s,a_n)
\int\mathcal T(\bar s\mid s,a_n)b_n(s)\,\mathrm ds\,\mathrm d\bar s}.
\tag{22}
\]

完整后验维数高且转移复杂，当前算法不精确求解式（22），而采用显式资源摘要与GRU历史记忆的组合。

### 3.3 资源摘要的预测—校正

对每个节点和指标，维护 \((\mu_{ik},\nu_{ik})\)。物理时间推进时，当前预测步骤为

\[
\mu_{ik}^{-}=0.88\mu_{ik}^{+}+0.12(0.65z_{ik}^{\rm base}),\qquad
\nu_{ik}^{-}=\min\{\nu_{ik}^{+}+0.018^2,0.25\}.
\tag{23}
\]

初始 \(\mu_{ik}=0.5\)、\(\nu_{ik}=0.18^2\)。注意式（23）是采用的近似预测规则，方差传播未按同一精确线性状态模型乘 \(0.88^2\)，因此不应称为对式（16）的精确卡尔曼滤波。

若观测 \(y_{ik}\) 的噪声标准差为 \(\sigma_o\)，由高斯先验与高斯似然相乘：

\[
\log p(z\mid y)=\mathrm{const}
-\tfrac12\left(\frac{(z-\mu^-)^2}{\nu^-}+
\frac{(y-z)^2}{\sigma_o^2}\right).
\tag{24}
\]

对二次项配方，得到

\[
\nu^+=\left((\nu^-)^{-1}+\sigma_o^{-2}\right)^{-1},\qquad
\mu^+=\nu^+\left(\frac{\mu^-}{\nu^-}+\frac y{\sigma_o^2}\right).
\tag{25}
\]

等价写成增益形式：

\[
G_{ik}=\frac{\nu_{ik}^{-}}{\nu_{ik}^{-}+\sigma_o^2},\qquad
\mu_{ik}^{+}=\operatorname{clip}_{[0,1]}
\{\mu_{ik}^{-}+G_{ik}(y_{ik}-\mu_{ik}^{-})\},\qquad
\nu_{ik}^{+}=\max\{(1-G_{ik})\nu_{ik}^{-},10^{-6}\}.
\tag{26}
\]

裁剪和方差下界是数值处理，使摘要不再是严格高斯后验。成功观测将 \(a_i\leftarrow0,u_i\leftarrow0\)；未更新节点在物理步推进时有 \(a_i\leftarrow\min(a_i+1,a_{\max})\)，当前 \(a_{\max}=12\)。

可信度特征为

\[
\kappa_i=\begin{cases}
0,&u_i=1,\\
\displaystyle\frac{e^{-a_i/6}}{1+20\overline\nu_i},&u_i=0,
\end{cases}\qquad
\overline\nu_i=\frac19\sum_{k=1}^9\nu_{ik}.
\tag{27}
\]

该量是由年龄与方差构成的启发式特征，不是经过独立概率校准的“状态正确概率”。

## 4 异步探测与预算约束

### 4.1 动作、延迟与响应

令 \(q_n\in\{0,1,\ldots,M\}\)，\(q_n=0\) 表示不探测，\(q_n=i\) 表示探测节点 \(i\)。约束为

\[
q_n\ne0\Rightarrow s=0,\quad K_n>0,\quad
i\notin\operatorname{nodes}(\mathcal P_n),\qquad
\sum_{n=0}^{T-1}\mathbf1\{q_n\ne0\}\le K.
\tag{28}
\]

每次请求消耗一个预算，成功与否均不退还：

\[
K_{n+1}=K_n-\mathbf1\{q_n\ne0\},\qquad K_0=K.
\tag{29}
\]

请求在物理步 \(t\) 发起，成功变量和延迟满足

\[
G_i^q\sim\operatorname{Bernoulli}(0.86),\qquad
\Pr(L_i^q=1,2,3)=(0.55,0.30,0.15).
\tag{30}
\]

成功响应在返回时读取当时资源：

\[
\mathbf y_{i,t+L_i^q}^{q}=\mathbf z_{i,t+L_i^q}
+\boldsymbol\epsilon_i^q,\qquad
\boldsymbol\epsilon_i^q\sim\mathcal N(0,\sigma_q^2I),\quad\sigma_q=0.025.
\tag{31}
\]

因此探测不是发起时采样，也不会给当前同一决策槽提供即时真值。失败请求到期移除但不更新摘要。当前控制过程只在 \(t<H\) 时交付响应；到达时刻不小于 \(H\) 的请求不会再进入后续调度。

在途集合按“加入新请求—物理时间推进—移除到期请求”更新。每次推进后先进行资源预测，再交付探测观测，之后处理基础观测。多次有效观测按式（26）依次校正。

### 4.2 探测为什么可能有用

在相同高斯先验、观测无偏和其他条件相同的情况下，由式（25）可得

\[
\sigma_q^2<\sigma_b^2
\Rightarrow
\frac{\nu^-\sigma_q^2}{\nu^-+\sigma_q^2}
<\frac{\nu^-\sigma_b^2}{\nu^-+\sigma_b^2}.
\tag{32}
\]

式（32）只说明更精确观测在该局部模型中产生更小的后验方差，不保证任何有限预算探测策略必然提高准时完成率。延迟、失败、错误队列估计、探测成本及错误的下游动作都可能抵消收益。

### 4.3 当前覆盖探测规则

令 \(\mathcal E_n=\mathcal M\setminus\operatorname{nodes}(\mathcal P_n)\)。部署规则为

\[
f_{\rm cov}(\mathcal H_n)=\begin{cases}
\displaystyle\arg\max_{i\in\mathcal E_n}(a_{i,n},-i),
&s=0,\ K_n>0,\ \mathcal E_n\ne\varnothing,\\
0,&\text{其他情况}.
\end{cases}
\tag{33}
\]

式（33）的二级排序表示年龄相同时选择最小节点编号。年龄是“距最近一次有效基础观测或探测观测的年龄”，不是独立记录的“距上次发起探测的年龄”。因此论文用“**最大观测年龄覆盖规则**”比“最久未探测规则”更准确。年龄达到12后饱和，也不提供严格轮转覆盖保证。

该规则不使用隐藏资源、真实队列或未来任务，不依赖当前任务的精确反事实信息价值。它主要抑制对在途节点的重复探测并优先更新陈旧信息；不能据此证明最优信息价值、全局最优覆盖或优于随机探测。

因为每物理步至多一次请求，有

\[
N_q\le\min\{K,H\}.
\tag{34}
\]

故R20虽然配置 \(K=48\)，其32个物理步至多发起32次请求。配置预算相同不代表不同控制器实际使用次数相同。

## 5 概率准入：理想约束与实际近似

### 5.1 理想端到端联合机会约束

设事件 \(E_{ij}^{\rm res}\) 表示硬资源及器件兼容性满足。理想候选集为

\[
\mathcal F_j^{\star}(n)=\left\{i:
\Pr_{b_n}\left(E_{ij}^{\rm res}\cap
\{W_{i,n}^{\rm true}+S_{ij}(\mathbf x_{it})\le D_j^{\rm rem}(n)\}\right)
\ge1-\varepsilon\right\}.
\tag{35}
\]

该式需要同时描述资源与真实队列的联合后验，当前算法没有精确实现。

### 5.2 资源样本与两个概率

当前实现对每节点独立生成两组对角高斯样本，并裁剪到归一化区间：

\[
\widetilde{\mathbf z}_{i,n}^{(b,h)},\widetilde{\mathbf z}_{i,n}^{(b,T)}
\sim\operatorname{clip}_{[0.001,1]}
\mathcal N\bigl(\boldsymbol\mu_{i,n},\operatorname{diag}(\boldsymbol\nu_{i,n})\bigr),
\quad b=1,\ldots,N_b.
\tag{36}
\]

当前 \(N_b=32\)。“裁剪高斯样本”不同于按截断分布重新归一化的“截断高斯”。式（36）样本经式（6）逆变换为原始资源单位。标准差校准仅在事后诊断中使用，主实验尺度为1。

当前硬资源条件是内存、磁盘以及任务主要器件的宽松算力下限：

\[
E_{ij}^{h}(\mathbf x)=\{m_i\ge m_j^{\min},\ d_i\ge d_j^{\min},\
c_i^{g_j}\ge0.01W_j^{g_j}/D_j\}.
\tag{37}
\]

有正工作量器件不大于零导致的不可执行性还由式（10）处理。当前样例没有额外资源成本上限；若推广到成本型硬约束，应在事件中另加相应条件。

两个样本频率为

\[
\widehat p_{ij,n}^{h}=\frac1{N_b}\sum_{b=1}^{N_b}
\mathbf1\{E_{ij}^{h}(\widetilde{\mathbf x}_{i,n}^{(b,h)})\},
\tag{38}
\]

\[
\widehat p_{ij,n}^{T}=\frac1{N_b}\sum_{b=1}^{N_b}
\mathbf1\{\widehat W_{i,n}+S_{ij}(\widetilde{\mathbf x}_{i,n}^{(b,T)})\le D_j\}.
\tag{39}
\]

当前候选集为

\[
\widehat p_{ij,n}=\min\{\widehat p_{ij,n}^{h},\widehat p_{ij,n}^{T}\},\qquad
\widehat{\mathcal F}_j(n)=\{i:\widehat p_{ij,n}\ge1-\varepsilon\}.
\tag{40}
\]

当前 \(\varepsilon=0.1\)，对应每组32个样本中至少29个通过，即实际频率门槛为 \(29/32=0.90625\)。

### 5.3 为什么式（40）不是联合概率保证

设精确边际概率为 \(p_h,p_T\)，则由集合关系和并集界

\[
\max\{0,p_h+p_T-1\}\le\Pr(E_h\cap E_T)\le\min\{p_h,p_T\}.
\tag{41}
\]

因此 \(\min(p_h,p_T)\) 是联合概率的上界，不是保守下界。即使两个精确边际均不低于 \(1-\varepsilon\)，一般也只能推出

\[
\Pr(E_h\cap E_T)\ge\max\{0,1-2\varepsilon\},
\tag{42}
\]

不能推出 \(1-\varepsilon\)。当前方法还存在样本估计误差、资源摘要误差、计划队列误差及完整时限替代剩余时限等因素，式（42）也不是对真实运行结局的保证。

若今后需要严格保守的**模型内**联合筛选，可选择：

1. 用同一组资源—队列联合样本直接估计 \(E_h\cap E_T\)，并使用联合成功概率的下置信界；
2. 分配 \(\varepsilon_h+\varepsilon_T\le\varepsilon\)，分别对两个边际采用下置信界筛选。

例如对固定节点、固定决策和独立同分布模型样本，Hoeffding界给出

\[
r_b=\sqrt{\frac{\log(4/\delta_b)}{2N_b}},\qquad
p_h\ge\widehat p_h-r_b,\quad p_T\ge\widehat p_T-r_b
\tag{43}
\]

同时成立的概率至少为 \(1-\delta_b\)。若这两个下界分别不低于 \(1-\varepsilon_h,1-\varepsilon_T\)，由并集界可获得模型内联合下界。有限样本界在 \(N_b=32\) 时可能很宽；多节点、多步同时保证还需分配 \(\delta_b\)。这些属于后续加强方案，不能追认为当前实验已经使用。

### 5.4 截止期的一致性边界

由式（3）、（11），真实端到端准时条件为

\[
C_j-A_j=(\tau_n-A_j)+W_{i,n}^{\rm true}+S_{ij}(\mathbf x_{it})\le D_j.
\tag{44}
\]

所以准入中原则上应使用 \(D_j^{\rm rem}(n)\)。当前式（39）使用完整 \(D_j\)，本地门控和派发时违约计数也采用同一完整时限。若任务未发生中心等待，两种口径一致；发生推迟或积压后，当前筛选可能偏乐观。原有结果可用于评价当前启发式筛选方法，但不能据此声称严格执行了端到端机会约束。

## 6 需求锚定的非对称匹配与动作构造

### 6.1 硬门槛与软服务需求

硬可行不等于服务配置合适。当前软需求水平为

\[
\begin{aligned}
d_{j,m}^{\rm soft}&=1.25m_j^{\min},&
d_{j,d}^{\rm soft}&=1.25d_j^{\min},\\
d_{j,c_r}^{\rm soft}&=W_j^r/(0.5D_j),&
d_{j,b}^{\rm soft}=d_{j,q_{net}}^{\rm soft}&=(B_j^{\rm in}+B_j^{\rm out})/(0.3D_j),\\
d_{j,q_{io}}^{\rm soft}&=I_j/(0.3D_j),&
d_{j,q_{mem}}^{\rm soft}&=V_j^{\rm mem}/(0.3D_j).
\end{aligned}
\tag{45}
\]

只对相关工作量为正的速率项生成相应软需求。将容量目标设为高于硬门槛，避免所有通过硬筛选的节点在容量欠供项上必然为零；速率目标由阶段时间预算得到，具有相应物理量纲。

用研究一冻结边界定义需求锚点

\[
\theta_{jk}=\operatorname{clip}_{[0,1]}
\left(\frac{d_{jk}^{\rm soft}-L_k}{U_k-L_k}\right),\quad k\in\mathcal K_j\subseteq\mathcal K^\circ.
\tag{46}
\]

### 6.2 非对称偏差与冻结权重

欠供量和过供量为

\[
\Delta_{ijk}^{-}=[\theta_{jk}-\mu_{ik}]_+,\qquad
\Delta_{ijk}^{+}=[\mu_{ik}-\theta_{jk}]_+.
\tag{47}
\]

单指标损失及归一化权重为

\[
\ell_{ijk}=\lambda_{jk}^{-}\frac{\Delta_{ijk}^{-}}{\max(\theta_{jk},\epsilon_\theta)}
+\lambda_{jk}^{+}\frac{\Delta_{ijk}^{+}}{\max(1-\theta_{jk},\epsilon_\theta)},
\quad\lambda_{jk}^{-}>\lambda_{jk}^{+}\ge0,
\tag{48}
\]

\[
\omega_{jk}=\frac{w_k^\star}{\sum_{l\in\mathcal K_j}w_l^\star},\qquad
L_{ij}=\sum_{k\in\mathcal K_j}\omega_{jk}\ell_{ijk}.
\tag{49}
\]

当前 \(\epsilon_\theta=10^{-3}\)，欠供系数取2–4、过供系数取0.2–0.6。权重和为零时，对有效相关指标采用等权。式（49）采用研究一的冻结权重，而非重新学习一套任务权重。

加上信息可信度惩罚：

\[
\widetilde L_{ij}=L_{ij}+\beta_\kappa(1-\kappa_i),\qquad\beta_\kappa=0.35.
\tag{50}
\]

式（48）表达欠供和过供的非对称代价；它不是物理运行时长，不能与秒直接相加。式（50）全部无量纲，可作为排序和网络特征。

固定需求锚点后，单指标损失在 \(\mu<\theta\) 的斜率为 \(-\lambda^-/\max(\theta,\epsilon_\theta)\)，在 \(\mu>\theta\) 的斜率为 \(\lambda^+/\max(1-\theta,\epsilon_\theta)\)。左斜率非正、右斜率非负，故损失关于 \(\mu\) 是分段线性凸函数，最小值在 \(\mu=\theta\) 取得；非负加权和仍为凸函数。这里仅指固定信念和候选条件下的匹配函数形状，并不意味着整个POMDP或神经网络优化为凸问题。

还应注意，\(\lambda^->\lambda^+\) 是对各自归一化相对偏差的非对称惩罚。由于两个分母不同，它不必然保证相同绝对资源偏差下欠供斜率总大于过供斜率；后者还要求 \(\lambda^-/\max(\theta,\epsilon_\theta)>\lambda^+/\max(1-\theta,\epsilon_\theta)\)。

### 6.3 排序双射与合法动作

在 \(\widehat{\mathcal F}_j(n)\) 内，按 \((\widetilde L_{ij},i)\) 升序排列，得到

\[
\varrho_{j,n}:\{1,\ldots,|\widehat{\mathcal F}_j(n)|\}
\longrightarrow\widehat{\mathcal F}_j(n).
\tag{51}
\]

策略选槽 \(r\) 时实际派发至 \(i=\varrho_{j,n}(r)\)。排序只是将节点组织成可解释的输入槽，不强制策略选择第一名。

调度动作集合为

\[
\mathcal A_n^{\rm sch}=\{\operatorname{place}(r):1\le r\le|\widehat{\mathcal F}_j(n)|\}
\cup\{\operatorname{reject},\operatorname{defer}\}
\cup\{\operatorname{local}:T_{0j,n}\le D_j\}.
\tag{52}
\]

当中心队列为空时，仅保留无操作含义的defer，且不收取有任务时的推迟成本。拒绝和远端/本地派发会移除队首任务；推迟保留任务。候选为空时仍可拒绝或推迟，本地动作取决于其门控条件。

## 7 优化目标：训练成本与评价指标

### 7.1 理想策略问题

在历史可测策略集合 \(\Pi\) 中，可将预算化部分可观测调度写为

\[
\begin{aligned}
\min_{\pi\in\Pi}\quad&J_{\rm train}(\pi)
=\mathbb E_\pi\left[\sum_{n=0}^{T-1}\gamma^nc_n\right],\\
\text{s.t.}\quad&a_n^{\rm sch}\in\mathcal A_n^{\rm sch},\quad
q_n\text{满足式（28）},\\
&K_n\ge0\quad\text{对每条采样轨迹成立}.
\end{aligned}
\tag{53}
\]

式（53）使用当前概率筛选形成的合法动作集合时，是一个预算硬约束、概率筛选的POMDP；只有替换为式（35）并满足模型条件，才对应严格的联合机会约束版本。当前没有 \(\operatorname{CVaR}\le\zeta\) 的有效训练约束。

### 7.2 当前每事件训练成本

令 \(N=|\mathcal J|\)，\(U_n\) 为当前动作执行后已到达但尚未派发/拒绝的任务数，\(I_n^{\rm adv}=\mathbf1\{s=d-1\}\)，\(n_n^{\rm rej},n_n^{\rm def}\) 为本事件拒绝、推迟数，\(n_n^{v,\rm disp}\) 为本事件在派发时发现的违约数。则

\[
\begin{aligned}
c_n={}&I_n^{\rm adv}\frac{U_n}{N}
+0.08\frac{\mathbf1\{q_n\ne0\}}{\max(K,1)}
+2\frac{n_n^{v,\rm disp}}N
+8\frac{n_n^{\rm rej}}N
+0.5\frac{n_n^{\rm def}}N\\
&+\mathbf1\{n=T-1\}\,8\frac{N^{\rm unserved}}N.
\end{aligned}
\tag{54}
\]

当前派发违约判据为服务不可执行，或 \(C_j-\tau_n>D_j\)。这不是发生中心等待时的完整端到端判据 \(C_j-A_j>D_j\)。该项作为模拟器产生的训练反馈，不意味着在线动作读取隐藏真值。

第一项是中心待派发队列的离散时间占用成本，只在每物理步末计一次。任务派发后，即使在远端队列或设备中尚未完成，也不再计入 \(U_n\)。因此不能将其解释为“所有未完成任务的总流时间积分”。

令任务离开中心队列的事件为 \(d_j^{\rm exit}\)，则不折扣情形有离散计数恒等式

\[
\sum_n I_n^{\rm adv}U_n
=\sum_j\#\{\text{任务}j\text{在物理步末仍留在中心队列的时步}\}.
\tag{55}
\]

式（55）说明该成本鼓励尽快派发/拒绝，不能与完整平均响应时间等同。完整训练成本还会受到拒绝、违约、推迟和未服务惩罚共同影响。

### 7.3 训练目标与报告成本的差别

当前训练使用式（53）的折扣成本；日志和实验中的回合成本为不折扣累加

\[
J_0^{\rm ep}=\sum_{n=0}^{T-1}c_n,\qquad
J_0^{q}=0.08\frac{N_q}{\max(K,1)},\qquad
J_0^{\rm svc}=J_0^{\rm ep}-J_0^q.
\tag{56}
\]

不能将 \(J_0^{\rm svc}\) 写成PPO直接、精确优化的唯一目标。它是用于评价的去探测费成本，训练还包含探测费、折扣和辅助损失。

### 7.4 三项主要评价指标

设 \(r_j\in\{0,1\}\) 为拒绝标志，\(u_j\) 为回合末未服务标志，\(o_j\) 为溢出标志。定义截断上限 \(C_{\max}=4H\delta\)：

\[
\overline C_j=\begin{cases}
C_{\max},&u_j=1\text{ 或 }o_j=1,\\
\min(C_j,C_{\max}),&\text{其他情况},
\end{cases}\qquad
\overline F_j=[\overline C_j-A_j]_+.
\tag{57}
\]

溢出包含已派发但完成时刻大于 \(C_{\max}\) 或不可执行。真实违约标志为

\[
\ell_j=(1-r_j)\mathbf1\{\overline F_j>D_j\text{ 或 }u_j=1\text{ 或 }o_j=1\}.
\tag{58}
\]

三个主要指标为

\[
P_{\rm on}=\frac1N\sum_j\bigl((1-r_j)-\ell_j\bigr),\qquad
P_{\rm vio}=\frac{\sum_j\ell_j}{\sum_j(1-r_j)},\qquad
P_{\rm rej}=\frac1N\sum_jr_j.
\tag{59}
\]

若无未拒绝任务，当前实现将 \(P_{\rm vio}\) 记为0；论文应同时给拒绝率以免产生歧义。这里“接纳任务”在代码中实际指所有未被拒绝任务，包含未服务任务，后者计违约。

对每个回合且分母非零时，有

\[
P_{\rm on}=(1-P_{\rm rej})(1-P_{\rm vio}).
\tag{60}
\]

证明：未拒绝任务共 \(N(1-P_{\rm rej})\) 个，其中按时比例为 \(1-P_{\rm vio}\)。由式（60），提高准时率可能来自拒绝减少、违约减少或二者共同变化，故必须联合报告三项指标。

窗口均值满足 \(\overline P_{\rm on}=\overline{(1-P_{\rm rej})(1-P_{\rm vio})}\)，一般不等于两个均值的乘积；相差一个协方差项。

### 7.5 CVaR作为报告指标

对全部到达任务定义

\[
v_j^{\rm all}=\begin{cases}
1,&r_j=1,\\
\displaystyle\frac{[\overline F_j-D_j]_+}{D_j+\epsilon_D},&r_j=0.
\end{cases}
\tag{61}
\]

拒绝赋值1是显式评价约定，并非拒绝任务真实完成时间。上尾风险定义为

\[
\operatorname{CVaR}_\alpha(V)=\min_{\eta\in\mathbb R}
\left\{\eta+\frac{\mathbb E[(V-\eta)_+]}{1-\alpha}\right\}.
\tag{62}
\]

当前 \(\alpha=0.8\)。对经验样本升序 \(v_{(1)}\le\cdots\le v_{(N)}\)，令 \(m=(1-\alpha)N\)、\(k=\lfloor m\rfloor\)、\(f=m-k\)，则

\[
\widehat{\operatorname{CVaR}}_\alpha
=\frac{\sum_{r=N-k+1}^{N}v_{(r)}+f\,v_{(N-k)}}m.
\tag{63}
\]

\(f=0\) 时省略第二项，\(k=0\) 时第一项为空和。分数尾质量可正确处理VaR处并列值。当前实验先在每回合计算CVaR再平均，通常不等于将所有窗口任务混合后计算一次CVaR。上限截断会压低超大延迟，不能把该指标解释为无限时域尾部保证。

## 8 GRU调度网络与两阶段解耦

### 8.1 决策输入

每个节点的14维基础行由下列特征构成：

\[
f_{i,n}=\left[\boldsymbol\mu_{i,n},\overline\nu_{i,n},\kappa_{i,n},
\min(a_{i,n}/a_{\max},1),p_{i,n}^{\rm pending},\widehat W_{i,n}/1200\right].
\tag{64}
\]

\(p_{i,n}^{\rm pending}\) 是在途请求剩余步数除以3并裁剪至1，无在途请求时为0。任务特征包括9维需求锚点、4维画像独热编码以及时限、输入/输出数据量、中心队列长度、剩余探测预算比例和当前物理时间比例等6个量。加上本地队列特征、逐节点预测完成时间与概率、决策槽位置以及排序槽块，构成

\[
o_n=\operatorname{concat}\left((f_{i,n})_{i=1}^M,f_{j,n}^{\rm task},
f_{0,n},(\widehat T_{ij,n}/D_j,\widehat p_{ij,n})_{i=1}^M,
s/(d-1),(\chi_{r,n})_{r=1}^M\right).
\tag{65}
\]

\(d=1\) 时省略槽位置项。网络中的时间、数据量、队列长度等按实现中的固定尺度归一化或裁剪；这里的 \(\widehat T\) 特征使用有限样本中位数，不是联合机会约束的分位数上界。空闲槽仍以最近到达任务的特征作为占位，但其调度掩码禁止真实放置。

有效排序槽 \(r\) 的特征 \(\chi_{r,n}\) 包括候选标志、裁剪后的匹配损失、对应节点的基础行、预测完成时间及可行概率，共18维；不足 \(M\) 的槽用零填充并屏蔽。原始排序依据未裁剪损失，裁剪只影响输入特征。

当前观测没有单独输入上一动作或任务的显式剩余时限。GRU可从历史及状态变化提取部分信息，但不能将其描述为已经显式接收了不存在的特征。按当前结构，观测维度为 \(34M+21+\mathbf1\{d>1\}\)。

### 8.2 循环记忆

先对观测编码，再递归更新隐藏状态：

\[
e_n=\tanh(W_eo_n+b_e),\qquad
h_n=\operatorname{GRU}_\theta(e_n,h_{n-1}),\qquad h_{-1}=0.
\tag{66}
\]

编码维数为128，隐藏维数为64。按当前PyTorch GRU约定，可展开为

\[
\begin{aligned}
r_n&=\sigma(W_{ir}e_n+b_{ir}+W_{hr}h_{n-1}+b_{hr}),\\
z_n^g&=\sigma(W_{iz}e_n+b_{iz}+W_{hz}h_{n-1}+b_{hz}),\\
\widetilde h_n&=\tanh\left(W_{ih}e_n+b_{ih}
+r_n\odot(W_{hh}h_{n-1}+b_{hh})\right),\\
h_n&=(1-z_n^g)\odot\widetilde h_n+z_n^g\odot h_{n-1}.
\end{aligned}
\tag{67}
\]

这里 \(r_n,z_n^g\) 分别为重置门和更新门。\(h_n\) 是可学习的历史表示，不是归一化概率分布；当前实现不存在 \(\operatorname{softmax}(W_hh_n)\) 输出完整状态后验的信念解码器。显式资源摘要 \((\mu,\nu)\) 与循环记忆 \(h_n\) 承担不同角色。

### 8.3 指针式调度头

对每个候选槽共享评分网络：

\[
u_{r,n}=w_2^\top\tanh\left(W_1[\chi_{r,n};h_n]+b_1\right)+b_2,
\qquad r=1,\ldots,M.
\tag{68}
\]

拒绝、推迟和本地执行的三个logit由 \(W_0h_n+b_0\) 给出。以 \(m_n^{\rm sch}(a)\) 表示动作掩码，调度策略为

\[
\pi_\theta^{\rm sch}(a\mid\mathcal H_n)
=\frac{m_n^{\rm sch}(a)\exp(u_{a,n})}
{\sum_{a'}m_n^{\rm sch}(a')\exp(u_{a',n})}.
\tag{69}
\]

掩码保证非法槽和未通过本地门控的动作概率为零。共享评分网络让调度头直接比较槽对应节点的特征，但整个编码器输入维数仍随节点数变化；当前四种规模分别训练，不能据此声称一个模型原生支持任意节点规模。

### 8.4 训练时的探测头与门控

训练探测logit为 \(v_n^q=W_qh_n+b_q\)，其动作分布同样采用掩码softmax：

\[
\pi_\theta^q(q\mid\mathcal H_n)
=\frac{m_n^q(q)\exp(v_{q,n}^q)}{\sum_{q'}m_n^q(q')\exp(v_{q',n}^q)}.
\tag{70}
\]

主训练中 \(\texttt{free\_probe\_targets=False}\)。除预算、槽和在途限制外，学习探测头还要求一个手工分数为正。令

\[
\begin{aligned}
u_j^{\rm urg}&=\operatorname{clip}_{[0.2,1]}(1-D_j/6000),\\
R_{ij}^{\rm rel}&=\exp\left(-\frac{[\widetilde L_{ij}-L_{\min}]_+}
{\max(\operatorname{std}_i\widetilde L_{ij},0.25)}\right),\\
\widehat V_{ij}^{q}&=(\sqrt{\overline\nu_i}+0.1u_i)(0.5+u_j^{\rm urg})R_{ij}^{\rm rel}
-\frac1{\max(K,1)},
\end{aligned}
\tag{71}
\]

其中 \(L_{\min}\) 为有限节点匹配损失的最小值。学习头仅能在 \(\widehat V_{ij}^{q}>0\) 的合法节点中选择，另保留不探测动作。式（71）是启发式门控分数，不是由反事实价值函数精确计算的VOI。

训练时两个动作条件于相同记忆独立抽样：

\[
\pi_\theta^{\rm joint}(a,q\mid\mathcal H_n)
=\pi_\theta^{\rm sch}(a\mid\mathcal H_n)
\pi_\theta^q(q\mid\mathcal H_n).
\tag{72}
\]

这是一种参数化因子分解，并不意味着两种动作对未来结局的作用相互独立。

### 8.5 部署时的解耦策略

训练完成后保留调度参数，并用式（33）替换探测选择：

\[
\pi_{\theta}^{\rm dec}(a,q\mid\mathcal H_n)
=\pi_\theta^{\rm sch}(a\mid\mathcal H_n)
\mathbf1\{q=f_{\rm cov}(\mathcal H_n)\}.
\tag{73}
\]

评价时调度动作使用式（69）的最大概率动作而非随机采样；式（73）表示一般的部署策略构造。覆盖规则绕过式（71）的正分数门控，但仍满足预算、单步一次及禁止对在途节点重复发起等约束。

两阶段过程应写为

\[
\theta^\star\approx\arg\min_\theta J_{\rm train}(\pi_\theta^{\rm joint}),\qquad
\pi^{\rm proposed}=\operatorname{ReplaceProbe}
(\pi_{\theta^\star}^{\rm joint},f_{\rm cov}).
\tag{74}
\]

当前没有求解 \(\arg\min_\theta J_{\rm train}(\pi_\theta^{\rm dec})\) 的再次训练。改变探测会改变观测历史和状态访问分布，故不能通过式（74）证明替换一定改进性能；是否改进由配对实验检验。

## 9 从POMDP到PPO的求解推导

### 9.1 信念状态Bellman方程

对理想完整信念状态，令 \(\bar c_n(b,a,q)\) 为条件期望成本，\(\mathcal U\) 为贝叶斯更新，有限时域最优递推为

\[
V_n^\star(b)=\min_{(a,q)\in\mathcal A(b)}
\left\{\bar c_n(b,a,q)+\gamma\mathbb E_o
V_{n+1}^\star\bigl(\mathcal U(b,a,q,o)\bigr)\right\},\quad V_T^\star=0.
\tag{75}
\]

真实状态和完整后验不可直接获取，候选排序又使动作集合随历史变化，精确动态规划难以直接计算。本文用式（66）–（72）的循环参数化策略与成本价值网络近似求解。

### 9.2 策略梯度

记完整轨迹为 \(\zeta\)，转移与观测核不含策略参数，则

\[
p_\theta(\zeta)=p(s_0,o_0)\prod_n
\pi_\theta^{\rm joint}(a_n,q_n\mid\mathcal H_n)
\mathcal T(s_{n+1}\mid s_n,a_n,q_n)
\mathcal Z(o_{n+1}\mid s_{n+1},a_n,q_n).
\tag{76}
\]

对成本期望用对数导数恒等式并去除过去成本项：

\[
\nabla_\theta J_{\rm train}
=\mathbb E_\theta\left[
\sum_n\gamma^n\nabla_\theta\log\pi_\theta^{\rm joint}(a_n,q_n\mid\mathcal H_n)
A_n^{c}\right],
\tag{77}
\]

其中 \(A_n^c=Q_n^c-V_n^c\)。基线 \(V_n^c\) 不依赖当前动作，因 \(\sum_a\pi(a)\nabla\log\pi(a)=0\) 而不改变精确期望梯度。网络参数共享时，策略损失中的优势目标在反向传播时视作常量。

当前实现对rollout事件均匀取平均，未显式再乘 \(\gamma^n\)，属于常见的折扣GAE-PPO代理更新；不应将该有限样本更新称为式（77）的完全无偏估计，更不能据此声称全局收敛。

### 9.3 成本critic与GAE

成本critic取 \(V_\phi^c(h_n)=w_c^\top h_n+b_c\)。旧策略rollout中的时序差分与GAE为

\[
\delta_n^c=c_n+\gamma V_{\phi_{\rm old}}^c(h_{n+1})
-V_{\phi_{\rm old}}^c(h_n),\qquad V^c(h_T)=0,
\tag{78}
\]

\[
\widehat A_n^c=\sum_{l=0}^{T-1-n}(\gamma\lambda_{\rm GAE})^l\delta_{n+l}^c,
\qquad\widehat R_n^c=\widehat A_n^c+V_{\phi_{\rm old}}^c(h_n).
\tag{79}
\]

等价反向递推为 \(\widehat A_n^c=\delta_n^c+\gamma\lambda_{\rm GAE}\widehat A_{n+1}^c\)，末端为0。当前 \(\lambda_{\rm GAE}=0.95\)。GAE在偏差与方差之间折中，critic近似和 \(\lambda<1\) 均可能引入估计偏差。

由于目标是最小化成本，而PPO形式通常最大化回报，当前actor优势为

\[
\widehat A_n^{\rm actor}=-\widehat A_n^c,\qquad
\widetilde A_n=\frac{\widehat A_n^{\rm actor}-\overline A}{s_A+10^{-6}}.
\tag{80}
\]

负号不可省略：高于基线的成本应降低相应动作概率。均值与标准差在整批rollout事件上计算。

### 9.4 重要性比率与PPO裁剪

对保存的观测序列、掩码、排序槽和实际动作，新旧策略比为

\[
\rho_n(\theta)=\exp\left[
\log\pi_\theta^{\rm sch}(a_n\mid h_n^\theta)
+\log\pi_\theta^q(q_n\mid h_n^\theta)
-\log\pi_{\theta_{\rm old}}^{\rm joint}(a_n,q_n\mid h_n^{\rm old})
\right].
\tag{81}
\]

新参数下的 \(h_n^\theta\) 由同一完整观测序列重新递推，不能不加区分地沿用旧隐藏状态。调度掩码与排序槽必须固定为当时采样的内容，不能在更新时按新策略重新排序环境节点。

PPO目标为

\[
L^{\rm clip}(\theta)=\widehat{\mathbb E}_n
\left[\min\left(\rho_n\widetilde A_n,
\operatorname{clip}(\rho_n,1-\epsilon_{\rm PPO},1+\epsilon_{\rm PPO})\widetilde A_n\right)\right],
\quad\epsilon_{\rm PPO}=0.2.
\tag{82}
\]

actor损失、成本价值损失和策略熵为

\[
L_{\rm actor}=-L^{\rm clip},\qquad
L_{V_c}=\widehat{\mathbb E}_n[(V_\phi^c(h_n)-\widehat R_n^c)^2],
\tag{83}
\]

\[
\mathcal H_n=-\sum_a\pi_\theta^{\rm sch}(a)\log\pi_\theta^{\rm sch}(a)
-\sum_q\pi_\theta^q(q)\log\pi_\theta^q(q).
\tag{84}
\]

非法动作不参与熵求和。PPO裁剪抑制单次策略比率的过大变化，但不是严格信赖域或单调改进证明。

## 10 训练总损失中的风险辅助项

### 10.1 为什么未启用风险约束仍有风险损失

当前主训练设置 \(\texttt{risk\_constraint=False}\)，风险乘子始终为0，因此式（80）没有风险优势项。但是网络仍训练风险标量头、风险分位数头及回放辅助项，它们与actor共享编码器和GRU，可以通过共享参数影响策略表示。故不能说“风险辅助项完全不影响训练”，也不能说“存在风险辅助项就实施了CVaR约束”。

当前风险辅助标签使用旧的回合末裁剪风险：

\[
V^{\rm log}=\max_j(1-r_j)
\frac{[\min(C_j,H\delta)-A_j-D_j]_+}{D_j+\epsilon_D}.
\tag{85}
\]

未服务任务的记录完成时刻先置为 \(H\delta\)。式（85）不是式（61）的真实完成口径，也不给拒绝赋值1。这里必须使用独立符号，不能与正文报告的 \(\mathrm{CVaR}_{0.8}^{\rm all}\) 混同。

### 10.2 风险标量回归

对本批回合风险 \(V_e^{\rm log}\)，经验VaR取 \(\eta\)。每回合构造

\[
Y_e^R=\eta+\frac{[V_e^{\rm log}-\eta]_+}{1-\alpha},\qquad
R_{e,n}^R=Y_e^R\quad\text{对本回合全部事件}.
\tag{86}
\]

该辅助目标是不折扣的回合终端RU成本，使用完整Monte Carlo回归而非风险GAE。标量损失为

\[
L_{V_R}=\widehat{\mathbb E}_{e,n}
\left[\left(\frac{V_\psi^R(h_{e,n})-Y_e^R}{s_R}\right)^2\right],\quad s_R=10.
\tag{87}
\]

\(\eta\) 在一次PPO更新内固定，但在不同采样批次间变化。不能将这个辅助标签描述为恒定、精确的真实风险值函数。

### 10.3 分位数Huber辅助损失

网络输出 \(N_q^{\rm quant}=16\) 个排序后的风险分位数预测 \(Z_k(h)\)，分位点 \(\tau_k=(k-0.5)/16\)。令

\[
\delta_{e,n,k}=\frac{V_e^{\rm log}-Z_k(h_{e,n})}{s_R},\qquad
\mathcal H_1(\delta)=\begin{cases}\tfrac12\delta^2,&|\delta|\le1,\\|\delta|-\tfrac12,&|\delta|>1.\end{cases}
\tag{88}
\]

分位数损失为

\[
L_Q=\widehat{\mathbb E}_{e,n,k}
\left[\left|\tau_k-\mathbf1\{\delta_{e,n,k}<0\}\right|\mathcal H_1(\delta_{e,n,k})\right].
\tag{89}
\]

实现将同一终端风险复制到全部目标分位槽，因此双分位索引的平均等价于式（89）。另保留至多256条历史回合，优先构造包含体部与尾部的辅助回放批次，以同一形式计算 \(L_{\rm replay}\)。当前回放未做部署分布重要性校正，回放损失仅是辅助表示训练，不能将其分位数直接认定为部署分布的无偏风险估计。

### 10.4 完整总损失及训练曲线

当前反向传播损失为

\[
L_{\rm total}=L_{\rm actor}+0.5L_{V_c}+0.15L_{V_R}
+0.15L_Q+0.75L_{\rm replay}-\beta_u\widehat{\mathbb E}_n\mathcal H_n.
\tag{90}
\]

其中风险约束乘子为0，但各风险辅助系数不为0。所附训练图的三个面板分别对应 \(L_{\rm total}\)、\(L_{\rm actor}\) 与 \(L_{V_c}\) 的每次更新内优化步骤均值，故总损失不等于后两项相加。

第 \(u=1,\ldots,U\) 次更新前的调度为

\[
f_u=\max\left\{1-\frac{u-1}{U},0\right\},\qquad
\eta_u^{\rm lr}=3\times10^{-4}\max\{f_u,0.02\},\qquad
\beta_u=0.01f_u.
\tag{91}
\]

学习率保留2%下限，不能写成严格线性衰减至零。采用Adam，整体梯度范数裁剪至0.5。每批256个完整回合、4个PPO epoch，每个minibatch为16个完整回合，避免打乱GRU内部时间顺序。

物理环境步数按“回合数乘 \(H\)”计，而不是按神经网络调用数计。当前

\[
U=\left\lceil\frac{4\times10^6}{256\times32}\right\rceil=489,
\qquad N_{\rm env}=489\times256\times32=4\,005\,888.
\tag{92}
\]

有 \(d\) 个决策槽时，实际策略决策事件数为 \(dN_{\rm env}\)。因此“相同物理步训练预算”不等于“相同策略样本条数”。

## 11 训练、部署与检查点选择流程

### 11.1 训练过程

1. 从训练块采样独立回合，初始化资源摘要、GRU隐藏状态、中心队列、本地和远端队列、在途请求及预算。
2. 每决策事件用式（38）–（40）构造候选，用式（45）–（51）构造排序槽和观测。
3. 用式（66）更新GRU，按式（69）、（70）采样调度和探测动作，保存观测、掩码、动作、旧联合对数概率及价值预测。
4. 发起符合约束的探测，再执行调度；同一事件新探测的响应不供该事件调度使用。
5. 在每物理步末推进资源与观测；回合末计算未服务惩罚和辅助风险标签。
6. 按式（78）–（80）计算成本GAE，按式（86）–（89）构造风险辅助目标。
7. 以完整回合为minibatch，最小化式（90），完成4轮PPO更新。
8. 定期仅在指定验证窗口评价并选择检查点，测试块不参与梯度或检查点选择。

### 11.2 当前检查点的确切选择规则

当前验证使用带学习探测头的策略，以不折扣训练成本 \(\overline J_0\) 选择模型，并保留拒绝率门槛。设 \(g_r=[\overline P_{\rm rej}-0.2]_+\)，\(g_v=[\widehat{\rm CVaR}_\alpha(V^{\rm log})-\zeta_{\rm log}]_+\)，则主训练未启用风险约束时实际评分为

\[
\operatorname{Score}=\begin{cases}
\overline J_0,&g_r=0,\\
10^6+10^3g_r+10^3g_v,&g_r>0.
\end{cases}
\tag{93}
\]

风险量仅在拒绝门槛未满足的惩罚分支中保留；这不是硬风险约束。最小评分检查点不一定是最后一次更新、最低训练损失处或最高测试准时率处。部署时替换探测规则后未重新选择检查点。

### 11.3 在线部署过程

对每个事件依次执行：获取已到达观测并维护摘要；确定FCFS队首任务；计算候选与排序槽；递推GRU并取合法调度logit最大值；在每物理步第一槽按式（33）选探测目标；发起探测并执行调度；更新时间和预算。无任务时仍可在合法时槽探测，但不执行真实派发。

主方法在线策略只需要资源摘要、观测年龄、在途信息、计划队列和可观测本地状态，不使用远端隐藏真值。模拟器的真值仅用于状态演化、成本反馈及事后评价。

## 12 可以证明的性质与不能声称的保证

### 12.1 预算和在途约束

由 \(K_0=K\)，每次只在 \(K_n>0\) 时发起、发起一次减1，归纳得 \(K_n\ge0\) 且总请求数不超过 \(K\)。探测只在第一槽发生，故每物理步至多一次；选择目标前排除在途节点，故同一节点同时至多一个未返回请求。

这些性质由控制流程硬执行，不依赖PPO是否学好。

### 12.2 动作合法性

式（69）的掩码使未进入候选集的远端节点不可能被调度头选择，排序双射保证合法槽映射唯一。该性质只表示“符合当前计算的候选规则”，不表示真实状态下必然硬可行或准时完成。

### 12.3 可计算性

设资源维数 \(p=9\)、样本数 \(N_b\)、隐藏维数 \(h\)、观测维数 \(D_o=O(Mp)\)。不含训练反向传播时，单事件概率筛选成本为 \(O(MN_bp)\)，匹配为 \(O(Mp)\)，排序为 \(O(M\log M)\)，观测编码与循环更新为 \(O(128D_o+128h+h^2)\)，共享指针评分为 \(O(M(h+p)64)\)。因此

\[
\mathcal C_{\rm online}=O\bigl(MN_bp+M\log M+128D_o+128h+h^2+64M(h+p)\bigr).
\tag{94}
\]

覆盖探测最大值选择为 \(O(M)\)。固定网络宽度、\(p\) 和 \(N_b\) 时，主体随节点数近线性增长，另有排序项；该复杂度不等于已测得的实时性保证。

### 12.4 保证的边界

当前公式不提供：精确后验、真实联合机会约束满足、CVaR约束满足、覆盖探测最优、替换探测必然改进、PPO全局收敛或任意规模零样本泛化的证明。论文可以给出机制解释与实验支持，不能将其提升为未实现或未证明的性质。

## 13 与四张图和正文表格的对应关系

| 图片 | 对应数学量 | 可回答的问题 | 不能单凭该图回答的问题 |
|---|---|---|---|
| 图1：信息缺口 | 式（59）的 \(P_{\rm on}\)，不同信息和控制条件 | 探测价值、揭示状态参照差距 | 严格最优上界、全部增益归因于探测 |
| 图2：学习头与解耦 | 式（72）、（73）的 \(P_{\rm on},P_{\rm vio}\) | 相对匹配基线的效果、替换学习头是否有益 | 探测次数不匹配时的纯目标选择效应 |
| 图3：训练损失 | 式（83）、（90）的 \(L_{\rm actor},L_{V_c},L_{\rm total}\) | 优化统计的阶段变化 | 策略最优、性能收敛、风险约束有效 |
| 图4：四方法三指标 | 式（59）、（60）及同一GRU替换探测规则 | 拒绝—违约—准时的关系和增益分解 | 覆盖规则普遍优于随机、单因素规模规律 |

统计以工作负载窗口为配对单位，先平均同窗口的三个模型种子，再比较两方法。设 \(Y_{w,s}^A\) 为窗口 \(w\)、模型种子 \(s\) 的指标，则

\[
\overline Y_w^A=\frac1S\sum_{s=1}^{S}Y_{w,s}^A,\qquad
\Delta_w=\overline Y_w^A-\overline Y_w^B,\qquad
\widehat\Delta=\frac1W\sum_{w=1}^{W}\Delta_w.
\tag{95}
\]

规则基线没有模型种子维。对窗口索引重采样2000次生成 \(\widehat\Delta^{*(b)}\)。普通95%区间取其2.5%与97.5%分位数；8项登记比较的Bonferroni区间使用 \(0.025/8\) 与 \(1-0.025/8\) 分位数。

这些区间只反映固定模型集合下的窗口抽样不确定性，不包含模型种子重新训练的不确定性。准时率差乘100得到百分点，不是相对百分比变化。

## 14 推导与当前实现的对应及需保留的限制

| 数学内容 | 主要实现位置 | 论文需准确说明的口径 |
|---|---|---|
| 任务、资源、冻结接口 | `model.py`；研究一 `scenario.py`、`core.py` | 静态基础资源已知，动态负载隐藏；九维全为效益型 |
| 非线性服务模型 | `environment.py:true_time_batch`；`scenario.py:true_time` | 派发时状态近似，非硬件实测定律 |
| 显式资源摘要 | `environment.py:_update_hidden,_kalman_update` | 近似预测与对角高斯校正，非精确联合后验 |
| 概率准入 | `environment.py:_belief_feasibility,_candidate_nodes` | 两组样本边际频率的最小值，非联合概率下界 |
| 截止期 | 同上及 `step,_true_outcomes` | 筛选/训练派发计数用完整时限；最终评价从到达计时 |
| 排序 | `environment.py:_match_loss,decision` | 非对称损失加可信度惩罚，没有额外TOPSIS混合项 |
| 计划/真实队列 | `environment.py:step,_local_finish` | 远端计划队列近似，本地队列可观测 |
| 循环与指针头 | `ppo.py:ActorCritic` | GRU无完整后验解码，不显式输入上一动作 |
| PPO训练 | `ppo.py:PPOTrainer.update,train` | 联合头训练，成本GAE，风险约束关闭但辅助损失保留 |
| 解耦部署 | `run_decoupled_confirmation.py:GruRuleProbe` | 最大观测年龄覆盖，替换后无再次训练 |
| 真值评价 | `environment.py:_true_outcomes,metrics`；`risk.py` | 从到达计时，4倍回合上限，拒绝赋值另有约定 |

若后续要把“端到端联合机会约束”作为严格方法性质，应同时统一剩余时限、资源与队列联合概率模型及训练违约口径，并重新训练和评价。当前文档仅解释已有实现，不将这些后续更改伪装为四张图已经采用的算法。

## 15 可放入论文的求解方法概述

本文将部分可观测环境中的预算化探测与任务调度建模为有限时域POMDP。针对远端节点动态状态不可直接获得的问题，采用资源均值、方差、观测年龄与在途请求构成显式信息摘要，并利用带噪基础观测和异步探测响应进行预测与校正。在此基础上，通过资源可行性与按时完成概率的样本频率筛选构造候选节点集合，再依据需求锚定的非对称损失及可信度惩罚组织节点排序槽。循环调度网络利用当前摘要和历史记忆，对候选节点、本地执行、拒绝及推迟动作进行选择。

训练阶段采用带动作掩码的循环PPO联合学习调度与探测动作，以成本GAE构造策略优势，并通过价值与风险辅助回归学习共享表示。部署阶段保持训练好的GRU调度网络，将学习探测头替换为受预算和在途约束的最大观测年龄覆盖规则，形成信息获取与调度决策解耦的控制器。该构造的效果通过相同工作负载窗口上的配对实验检验，而不预设替换后的性能改进保证。本文同时报告全到达任务准时完成率、未拒绝任务违约率、拒绝率和尾部风险，以区分完成收益、准入保守程度及风险变化。

当前概率筛选依赖近似资源摘要与计划队列，并使用两个边际样本频率的最小值作为筛选分数，因此属于概率启发式准入，不能解释为真实联合机会约束的保证。当前实验也未启用CVaR约束优化；CVaR作为尾部风险评价量报告。上述限制应与方法和实验一并呈现。
