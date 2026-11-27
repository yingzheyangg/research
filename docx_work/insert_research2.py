from pathlib import Path
from copy import deepcopy
from shutil import copy2
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.section import WD_SECTION

SRC=Path('/Users/sienna/Desktop/中期报告_修订版.docx')
OUT=Path('/Users/sienna/Desktop/中期报告_修订版_补充研究二.docx')
WORK=Path('/Users/sienna/research/docx_work')
EQ=WORK/'equations'
FIG=Path('/Users/sienna/research/research_2_active_probe/results/figures/chapter4_polished/figures')
copy2(SRC,OUT)
doc=Document(OUT)
cell=doc.tables[1].cell(6,1)

# Remove the empty paragraphs after the existing research-two placeholder and replace the label.
paras=cell.paragraphs
placeholder=paras[146]
placeholder.text='1.3.2 研究内容二：基于统一度量的局部感知算力调度方法'
# remove trailing blank paragraphs only
for p in list(cell.paragraphs)[147:]:
    if not p.text.strip() and not p._p.xpath('.//w:drawing'):
        p._element.getparent().remove(p._element)

# Reference formatting from an existing body paragraph.
ref=cell.paragraphs[145]

def set_fonts(run, name='Times New Roman', size=10.5, bold=None, italic=None):
    run.font.name=name
    run._element.get_or_add_rPr().rFonts.set(qn('w:ascii'),name)
    run._element.get_or_add_rPr().rFonts.set(qn('w:hAnsi'),name)
    run.font.size=Pt(size)
    if bold is not None: run.bold=bold
    if italic is not None: run.italic=italic

def format_para(p, indent=True, align=None, before=None, after=None, line=1.2):
    p.paragraph_format.left_indent=Inches(0.3 if indent else 0)
    p.paragraph_format.first_line_indent=Inches(0.3 if indent else 0)
    p.paragraph_format.space_before=Pt(7 if before is None else before)
    p.paragraph_format.space_after=Pt(0 if after is None else after)
    p.paragraph_format.line_spacing=line
    if align is not None: p.alignment=align
    return p

def add_p(text='', indent=True, align=None, bold=False, size=10.5, before=None, after=None):
    p=cell.add_paragraph()
    format_para(p,indent,align,before,after)
    r=p.add_run(text)
    set_fonts(r,size=size,bold=bold)
    return p

def add_heading(text):
    return add_p(text,indent=True,bold=False,size=10.5)

def add_equation(key, num):
    p=cell.add_paragraph(); format_para(p,False,WD_ALIGN_PARAGRAPH.CENTER,before=4,after=0,line=1.0)
    p.add_run().add_picture(str(EQ/f'eq_{key}.png'),width=Inches(5.65))
    # equation number in a small centered line to preserve alignment in LO and Word
    pn=cell.add_paragraph(); format_para(pn,False,WD_ALIGN_PARAGRAPH.RIGHT,before=0,after=0,line=1.0)
    r=pn.add_run(f'（2.{num}）'); set_fonts(r,size=9.5)
    return p

def add_fig(path, label, caption):
    p=cell.add_paragraph(); format_para(p,False,WD_ALIGN_PARAGRAPH.CENTER,before=6,after=0,line=1.0)
    p.add_run().add_picture(str(path),width=Inches(5.70))
    pc=cell.add_paragraph(); format_para(pc,False,WD_ALIGN_PARAGRAPH.CENTER,before=1,after=1,line=1.0)
    r=pc.add_run(label); set_fonts(r,size=10.5)
    add_p(caption,indent=True,size=10.5)

def set_cell_shading(cell, fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=tcPr.find(qn('w:shd'))
    if shd is None: shd=OxmlElement('w:shd'); tcPr.append(shd)
    shd.set(qn('w:fill'),fill)

def set_cell_margins(cell, top=90, start=100, bottom=90, end=100):
    tc=cell._tc; tcPr=tc.get_or_add_tcPr(); tcMar=tcPr.first_child_found_in('w:tcMar')
    if tcMar is None: tcMar=OxmlElement('w:tcMar'); tcPr.append(tcMar)
    for m,v in [('top',top),('start',start),('bottom',bottom),('end',end)]:
        node=tcMar.find(qn('w:'+m))
        if node is None: node=OxmlElement('w:'+m); tcMar.append(node)
        node.set(qn('w:w'),str(v)); node.set(qn('w:type'),'dxa')

def set_table_borders(table, color='B7B7B7', sz='4'):
    tblPr=table._tbl.tblPr
    borders=tblPr.first_child_found_in('w:tblBorders')
    if borders is None: borders=OxmlElement('w:tblBorders'); tblPr.append(borders)
    for edge in ('top','left','bottom','right','insideH','insideV'):
        tag='w:'+edge; el=borders.find(qn(tag))
        if el is None: el=OxmlElement(tag); borders.append(el)
        el.set(qn('w:val'),'single'); el.set(qn('w:sz'),sz); el.set(qn('w:space'),'0'); el.set(qn('w:color'),color)

def add_table(headers, rows, widths=None):
    t=cell.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    set_table_borders(t)
    hdr=t.rows[0].cells
    for j,h in enumerate(headers):
        if widths: hdr[j].width=Inches(widths[j])
        set_cell_shading(hdr[j],'D9E2F3'); set_cell_margins(hdr[j]); hdr[j].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
        pp=hdr[j].paragraphs[0]; pp.alignment=WD_ALIGN_PARAGRAPH.CENTER; pp.paragraph_format.space_before=Pt(0); pp.paragraph_format.space_after=Pt(0); pp.paragraph_format.line_spacing=1.0
        rr=pp.add_run(h); set_fonts(rr,size=9.2,bold=True)
    for i,row in enumerate(rows):
        cells=t.add_row().cells
        for j,val in enumerate(row):
            if widths: cells[j].width=Inches(widths[j])
            set_cell_margins(cells[j]); cells[j].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i%2==1: set_cell_shading(cells[j],'F7F9FC')
            pp=cells[j].paragraphs[0]; pp.alignment=WD_ALIGN_PARAGRAPH.CENTER; pp.paragraph_format.space_before=Pt(0); pp.paragraph_format.space_after=Pt(0); pp.paragraph_format.line_spacing=1.0
            rr=pp.add_run(str(val)); set_fonts(rr,size=9.0)
    add_p('',indent=False,before=0,after=0)
    return t

# Main content
add_heading('1.3.2.1 场景与问题定义')
add_p('研究一建立了计算、通信和存储资源的统一度量空间，为局部感知算力节点的比较和需求匹配提供了资源侧基础。研究二进一步考虑资源状态动态变化、观测不完整、主动探测预算有限以及节点执行队列存在等因素，研究任务到达后的在线调度问题。与研究一的静态度量不同，本研究不再假设调度主体能够获得所有节点的实时真实状态，而是依据历史观测、缓存年龄、资源不确定性和探测响应形成决策。')
add_p('设远端算力节点集合为𝓜={1,2,…,M}，本地执行服务器记为节点0。离散物理时步记为t=0,1,…,H−1，每个物理时步长度为δ；当一个物理时步包含d个决策槽时，决策事件编号记为n=td+s，其中s=0,1,…,d−1。系统在同一物理时步内完成d次决策后，资源负载和观测掩码才向前推进。')
add_equation('2_1',1)
add_p('其中，𝓢为包含动态资源、真实队列、观测缓存、在途探测请求和任务队列的扩展状态空间，𝓐为联合调度与探测动作空间，𝓣和𝓩分别为状态转移核与观测核，c为即时成本，γ为折扣因子。将队列、探测请求和缓存年龄纳入状态，是保证扩展过程具有马尔可夫性的必要条件。')
add_heading('1.3.2.2 任务、节点与端到端执行时间建模')
add_p('任务j由到达时刻Aⱼ、端到端时限Dⱼ、CPU/GPU/NPU工作量、内存访问量、输入输出数据量、内存和磁盘硬约束以及任务类型等信息组成。任务在事件n的物理时刻为τₙ=δ⌊n/d⌋，其已等待时长和剩余时限分别为τₙ−Aⱼ与Dⱼ−(τₙ−Aⱼ)。节点i的原始资源向量沿用研究一的九维指标顺序，包含CPU、GPU、NPU计算能力，可用带宽、有效网络吞吐量、I/O吞吐量、可用内存、内存带宽和可用磁盘容量。采用研究一确定的训练边界进行归一化，得到zᵢₖₜ∈[0,1]。')
add_equation('2_2',2)
add_p('其中，ℓᵢₜ表示节点i的隐藏负载，Rᵢₜ表示基础观测是否可见，μᵢₙ和νᵢₙ分别表示资源信念均值和方差，Pₙ为尚未返回的探测请求集合，Kₙ为剩余探测预算。')
add_equation('2_3',3)
add_p('式中，Tᶰᵉᵗ为输入和输出数据传输时间，Tᶜᵒᵐᵖ为计算与内存访问的组合时间，Tⁱᵒ为存储访问时间。计算阶段采用部分重叠模型，传输阶段采用节点可用带宽与有效网络吞吐量中的较小值。若节点不满足任务内存、磁盘或器件兼容性要求，则令Sᵢⱼ=+∞。')
add_equation('2_4',4)
add_p('Bᵗʳᵘᵉᵢ,ₙ为节点i的真实队列结束时刻，B̂ᵢ,ₙ为调度主体根据历史观测维护的计划队列结束时刻。真实队列由环境执行，策略只能使用B̂ᵢ,ₙ及其派生的等待时间。对于本地执行服务器，主机能够准确观测本地队列，但本地服务时间仍按照实验环境中的慢速系数1.75进行计算。')
add_heading('1.3.2.3 局部观测、信念更新与主动探测')
add_p('节点动态资源状态由带均值回复的负载过程驱动。基础观测只在Rᵢₜ=1时返回，并叠加标准差为0.10的观测噪声；不可见状态保留为缺失，不将其错误地置为零资源。探测观测的噪声标准差为0.025，成功概率为0.86，响应延迟为1、2或3个物理时步，其概率分别为0.55、0.30和0.15。')
add_equation('2_5',5)
add_p('式中，bₙ(s)表示给定历史观测和动作后的完整后验信念。由于真实状态维度较高且转移过程复杂，实际实现不直接计算完整后验，而是对九维归一化资源维护对角高斯摘要。物理时步推进时，信念均值按静态基础资源和历史均值进行预测，观测到达后按高斯预测—校正形式更新均值与方差；可信度由观测年龄和平均方差构成，用于候选排序和网络输入。该摘要是可计算的近似信念，而不是隐藏状态的直接读取。')
add_equation('2_6',6)
add_p('每次探测均消耗一个预算，探测成功或失败均不退还预算。探测只允许在每个物理时步的第一个决策槽发起，且同一节点存在未返回请求时不能再次探测。当前解耦控制器采用最大观测年龄覆盖规则，在满足预算和在途约束的节点中选择最近一次有效观测年龄最大的节点。')
add_heading('1.3.2.4 概率准入与非对称需求匹配')
add_p('对任务j和节点i，首先依据研究一的硬资源约束和任务器件兼容性要求进行候选筛选。对每个节点从资源信念中生成Nᵦ个样本，分别计算硬资源通过比例和按时完成比例。当前实验取Nᵦ=32，机会准入参数ε=0.1。')
add_equation('2_7',7)
add_p('其中，p̂ʰ为内存、磁盘和主要器件能力约束的样本通过比例，p̂ᵀ为基于计划等待和样本服务时间得到的按时完成比例。式（2.7）是当前实现中的概率启发式筛选：它取两个边际比例的较小值，而不是直接估计资源与完成时间联合事件的概率。因此，该式不能解释为真实联合机会约束的严格下界。若需要严格的模型内保证，应使用同一组联合样本直接计算交集事件，或对各边际概率分配风险预算并使用下置信界。')
add_p('通过概率筛选后，利用研究一的固定归一化边界和博弈组合权重构造任务需求锚点θⱼₖ。对候选节点i，定义资源欠供量和过供量分别为[θⱼₖ−μᵢₖ]₊和[μᵢₖ−θⱼₖ]₊。考虑到欠供通常比过供更容易造成任务不可行，采用欠供重罚、过供轻罚的非对称损失，并额外惩罚低可信度节点。')
add_equation('2_8',8)
add_p('其中，ωⱼₖ为任务在指标k上的归一化权重，λ⁻ⱼₖ>λ⁺ⱼₖ≥0，κᵢ为节点信息可信度，εθ=10⁻³为数值稳定项。将候选节点按L̃ᵢⱼ从小到大排列，形成排序槽；GRU调度头对排序槽、本地执行、拒绝和推迟动作进行选择。排序槽只改变动作表示，不强制策略选择第一候选节点。')
add_heading('1.3.2.5 联合调度策略与PPO求解')
add_p('将节点资源均值、方差、可信度、观测年龄、在途请求、计划等待、任务需求锚点和排序槽特征拼接为观测向量oₙ。首先通过全连接层得到eₙ，再由GRU维护跨决策事件的历史记忆hₙ。调度头对每个候选槽使用共享评分网络，探测头对“不探测”和各节点探测动作分别输出logit；两类动作均使用动态动作掩码，非法动作的概率固定为0。')
add_equation('2_11',11)
add_p('训练阶段将调度动作和探测动作表示为条件于同一隐藏状态的因子化策略πθ(aₙ,qₙ|hₙ)=πθˢᶜʰ(aₙ|hₙ)πθᑫ(qₙ|hₙ)，并以式（2.9）定义的折扣训练成本为目标。即时成本包含中心队列等待成本、探测成本、派发违约成本、拒绝成本、推迟成本和回合末未服务惩罚。当前训练中风险乘子关闭，CVaR相关网络仍作为风险辅助回归项参与共享表示学习，因此不能将当前主实验表述为已经满足CVaR约束的风险优化算法。')
add_equation('2_9',9)
add_equation('2_12',12)
add_p('PPO更新中，Aₙ为基于成本GAE得到的优势，ρₙ为新旧策略的联合概率比，εPPO=0.2。成本最小化通过actor优势取负实现；成本价值头回归折扣成本回报，风险标量头和分位数头回归回合级辅助风险标签。每批次使用完整回合序列，进行4个PPO epoch更新，并采用梯度范数裁剪。训练结束后，采用验证窗口选择检查点。')
add_heading('1.3.2.6 解耦控制器与可验证性质')
add_p('研究前期诊断发现，学习探测头在当前环境中未稳定优于随机探测，且在部分设置中受到探测次数差异的影响。因此，本文将调度与探测进行解耦：保留训练完成的GRU调度头，将探测动作替换为最大观测年龄覆盖规则，形成本文解耦控制器。该替换是在训练完成后进行，不再对替换后的控制器重新训练。')
add_p('由探测预算递减、每个物理时步最多发起一次探测以及在途节点屏蔽，可直接得到三个实现层面的性质：任意回合的探测次数不超过预算K；每个物理时步最多发起一次请求；同一节点不会同时存在两个未返回请求。动作掩码还保证策略不会选择当前候选集之外的远端节点。上述性质是控制流程的硬约束，但不等价于真实资源状态下必然可行、准时完成或全局最优。')
add_p('需要特别说明的是，当前实现的概率准入使用完整任务时限Dⱼ进行样本筛选，而最终评价从任务到达时刻计算端到端完成时间；当任务在中心队列中发生等待时，二者存在口径差异。因此，本节将概率准入描述为可计算的概率启发式，而不宣称其提供严格的端到端机会约束保证。')
add_heading('1.3.2.7 实验设置')
add_p('为验证基于统一度量的局部感知调度方法，本文在Alibaba公开作业轨迹上构造四种恒定每节点负载场景。节点资源由研究一的异构节点生成器提供，任务时长、CPU、内存和并行度由轨迹窗口映射得到；训练、验证和测试数据按轨迹顺序划分，测试窗口只用于一次性评价。每种设置训练3个模型种子（101、198、295），评价时先在同一窗口内对模型种子取均值，再对窗口进行配对比较。')
add_table(['设置','节点数M','到达方式','决策槽/步','任务/回合','探测预算K','测试窗口'],[
['R5-2','5','每2步1个','1','16','12','96'],
['R5-3','5','每3步1个','1','10','12','300'],
['R10','10','每2步2个','2','32','24','198'],
['R20','20','每2步4个','4','64','48','99']],widths=[0.72,0.72,1.18,0.9,0.9,0.9,0.9])
add_p('评价指标包括全到达任务准时完成率、接纳任务违约率、拒绝率和任务尾部风险。准时完成率以全部到达任务为分母，拒绝和未服务任务计为不准时；接纳任务违约率以未被拒绝任务为分母，并使用真实完成时间评价。由于放宽准入可能同时减少拒绝并增加违约，不能只依据准时完成率判断方法优劣。')
add_heading('1.3.2.8 实验结果与分析')
add_p('（1）信息缺口与主动探测价值')
add_fig(FIG/'fig4_1_信息缺口与探测价值.png','图4 信息缺口与主动探测价值','图4比较了无探测启发式、匹配基线、解耦控制器和揭示状态参照的全到达任务准时完成率。随机探测相对于无探测启发式，在R5-2、R5-3、R10和R20中分别提高3.84、3.50、5.05和3.68个百分点；揭示状态参照相对于匹配基线仍高出12.37、10.97、13.32和10.67个百分点。结果表明，主动获取节点状态能够改善局部感知条件下的调度效果，但揭示状态与匹配基线之间仍存在明显信息缺口。需要指出，揭示状态使用固定启发式调度规则，仅作为信息参照，不是严格最优性能上界。')
add_p('（2）联合调度器的主要结果')
add_fig(FIG/'fig4_2_联合调度器主结果.png','图5 联合调度器主结果','图5同时展示准时完成率和接纳任务违约率。相对于匹配基线，解耦控制器的准时完成率在四种设置中分别提高6.60、5.48、5.79和3.04个百分点；接纳任务违约率分别降低8.38、7.07、6.13和3.02个百分点。说明该方法的改善并非单纯通过放宽准入获得，而是同时体现在任务完成和接纳任务的真实违约表现上。')
add_p('为检验解耦是否带来额外收益，将解耦控制器与同一GRU调度器的学习探测头进行配对比较。解耦控制器的准时完成率差在R5-2、R5-3、R10和R20中分别为+0.67、+2.21、+0.66和+1.57个百分点；其中R5-3和R20的普通95%区间不跨0，R5-2和R10尚不能确认差异。R20的P1在多重比较校正后不再通过，因此不能将其表述为所有规模下均得到确认的优势。')
add_table(['设置','匹配基线准时率/%','解耦控制器准时率/%','匹配基线违约率/%','解耦控制器违约率/%','解耦−基线/pp'],[
['R5-2','70.70','77.30','15.44','7.06','+6.60'],
['R5-3','72.33','77.81','10.52','3.45','+5.48'],
['R10','79.32','85.11','13.81','7.67','+5.79'],
['R20','86.21','89.24','11.17','8.15','+3.04']],widths=[0.72,1.05,1.05,1.05,1.05,0.9])
add_p('（3）训练过程与优化稳定性')
add_fig(FIG/'fig4_9_训练损失变化.png','图6 训练损失变化','图6给出了四种设置下3个模型种子的总训练损失、策略损失和成本价值损失。总损失在训练初期完成快速调整，随后进入相对稳定阶段；策略损失逐渐接近零，成本价值损失在初期明显下降并在后期缓慢变化。该结果说明优化过程形成了较稳定的训练轨迹，但损失曲线本身不能证明测试性能收敛、风险约束有效或最终策略达到全局最优。不同设置的训练目标尺度可能不同，因此不能仅依据损失绝对值比较R5、R10和R20的策略性能。')
add_p('（4）增益来源与风险权衡')
add_fig(Path('/Users/sienna/research/research_2_active_probe/results/figures/chapter4_validation/figures/fig4_13_四方法场景对比.png'),'图7 四种方法的场景性能对比','图7进一步比较无探测贪心、匹配启发式、GRU加随机探测和本文解耦控制器的准时完成率、接纳任务违约率及拒绝率。解耦控制器相对于GRU加随机探测的准时率差在R5-2、R5-3、R10和R20中分别为+0.33、+1.58、+1.35和+0.37个百分点，其中只有R5-3和R10的普通95%区间不跨0。由此可见，当前方法相对于匹配基线的主要增益来自联合调度策略，而覆盖探测规则的额外收益具有场景依赖性，不能概括为在所有设置中均优于随机探测。')
add_p('综合来看，实验支持以下阶段性结论：第一，局部感知导致明显的信息缺口，主动探测可以改善部分调度表现；第二，解耦控制器相对于匹配基线在准时完成率和真实违约率上同时取得改善；第三，学习探测头本身没有稳定显示出相对于随机探测的独立优势，解耦后的覆盖规则在部分设置中提供了额外收益；第四，节点规模、到达间隔、决策槽数和探测预算在实验中同步变化，因此不能将结果解释为单一节点规模因素的因果趋势。')
add_p('本研究仍存在三点限制。其一，概率准入依赖资源信念和计划队列，并采用两个边际样本比例的最小值，尚不能提供真实联合机会约束保证；其二，当前主训练未启用CVaR拉格朗日约束，尾部风险主要作为评价指标和辅助训练信号；其三，节点状态来自合成异构资源生成器，任务主要来自公开轨迹映射，外部有效性仍需在真实CPU、GPU和NPU测试床上进一步验证。')

# Apply consistent font settings to the placeholder heading and all newly added paragraphs.
for p in cell.paragraphs[146:]:
    for r in p.runs:
        if r.font.size is None: set_fonts(r,size=10.5)
# Ensure title heading exactly uses the report's existing indentation and spacing.
format_para(placeholder,True,None,before=7,after=0,line=1.2)
for r in placeholder.runs: set_fonts(r,size=10.5)

# Preserve existing section setup, save.
doc.save(OUT)
print(OUT)
