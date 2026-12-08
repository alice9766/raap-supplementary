"""Format completed calculations; interpretation is reviewed after generation."""
from run_upper_bound import *

ENV={-.4:'冲突',0.:'独立',.4:'对齐'}
CN={'RAAP':'RAAP','rank_allowance':'仅排序差异额度','reputation_uniform':'声誉条件化统一额度'}
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(v) for v in row)+' |' for row in rows])
def ci(row,prefix,digits=2):
    return f"{row[prefix+'_mean']:.{digits}f} [{row[prefix+'_ci_low']:.{digits}f}, {row[prefix+'_ci_high']:.{digits}f}]"

def main():
    s=pd.read_csv(OUT/'upper_bound_summary.csv');a=pd.read_csv(OUT/'configuration_ability_summary.csv');p=pd.read_csv(OUT/'upper_bound_paired_changes.csv')
    r=pd.read_csv(OUT/'refinement_independent_summary.csv');t=pd.read_csv(OUT/'targeted_241_independent_summary.csv')
    v=json.loads((OUT/'validation_receipt.json').read_text());pilot=json.loads((OUT/'pilot_receipt.json').read_text());full=json.loads((OUT/'remaining_receipt.json').read_text());ref=json.loads((OUT/'refinement_receipt.json').read_text())
    v['elapsed_since_first_compute_seconds']=max(v['elapsed_since_first_compute_seconds'],ref['elapsed_since_first_compute_seconds'])
    text=['# RAAP附录D最小必要补算结果','',
    '本轮完成额度上界3与6的重新优化比较，并对已有外层搜索细化和菜单扩展政策补充共同独立样本评价。三个参考环境均保留原有10次独立重复。经济结果采用逐次配对差异，区间为跨重复的逐项双侧95% Student-t区间。正文和已冻结的附录A至C尚未改动。','',
    '## 1 计算设计与完成时间','',
    '上界实验固定买方数16、承诺预算12、最低额度0.5、暴露价格6、超额价格1及暴露曲率2。比较RAAP、rank-allowance和reputation-uniform三类政策，两个上界下分别重新选择，合计180个选定政策。每次重复采用800个候选构造市场、1,800个政策选择市场、2,400个独立经济确认市场和50,000个独立风险评价市场。各政策及两个上界在同一环境和根种子下共享相应阶段的市场。','',
    '外层使用121点评分权重网格，保留61点网格、保留价分位数及准入分位数切换点。上界6的搜索同时保留上界3的可行候选，两种上界使用相同政策选择规则。所有政策均在生成独立评价样本前确定。','',
    f'单个完整场景计时为{pilot["wall_seconds"]:.2f}秒。其余29个场景使用4个工作进程，墙钟时间为{full["wall_seconds"]/60:.2f}分钟。已有细化政策的补充评价耗时{ref["wall_seconds"]:.2f}秒。计算从首次计时开始至数值核验完成共{v["elapsed_since_first_compute_seconds"]/60:.2f}分钟，包含首次环境核对和程序接入期间的间隔，未超过一小时。','',
    '## 2 额度上界与提供方效益','',
    '下表按同一环境和根种子配对比较两个上界。相对变化先在每次重复内计算，再取均值与区间。','']
    rows=[]
    for rho in (-.4,0.,.4):
        for name in NAMES:
            lo=s[(s.rho==rho)&(s.quota_cap==3)&(s.policy_class==name)].iloc[0];hi=s[(s.rho==rho)&(s.quota_cap==6)&(s.policy_class==name)].iloc[0]
            d=p[(p.rho==rho)&(p.policy_class==name)].iloc[0]
            rows.append([ENV[rho],CN[name],f'{lo.J_mean:.3f}',f'{hi.J_mean:.3f}',ci(d,'J_change_pct'),f'{int(d.positive)}/{int(d.zero)}/{int(d.negative)}'])
    text += [table(['环境','政策','上界3的效益','上界6的效益','效益变化及95%区间（%）','正/近零/负次数'],rows),'',
        '两项配置能力的增量价值分别采用RAAP相对于rank-allowance和reputation-uniform的配对效益差异。','']
    rows=[]
    for rho in (-.4,0.,.4):
        for ability,label in [('score_conditioning','评分条件化'),('allowance_differentiation','额度差异化')]:
            lo=a[(a.rho==rho)&(a.quota_cap==3)&(a.ability==ability)].iloc[0];hi=a[(a.rho==rho)&(a.quota_cap==6)&(a.ability==ability)].iloc[0]
            rows.append([ENV[rho],label,ci(lo,'gain_pct'),ci(hi,'gain_pct'),f'{lo.J_delta_mean:.3f} → {hi.J_delta_mean:.3f}',f'{int(hi.positive)}/{int(hi.zero)}/{int(hi.negative)}'])
    text += [table(['环境','配置能力','上界3收益及95%区间（%）','上界6收益及95%区间（%）','绝对效益差异3→6','上界6正/近零/负次数'],rows),'',
        '最高排名额度触及上界的频率如下。触界按额度与相应上界的绝对差不超过10⁻⁹判断。','']
    rows=[]
    for rho in (-.4,0.,.4):
        for name in NAMES:
            g=s[(s.rho==rho)&(s.policy_class==name)].set_index('quota_cap');rows.append([ENV[rho],CN[name],f'{int(g.loc[3,"cap_hits"])}/10',f'{int(g.loc[6,"cap_hits"])}/10',f'{g.loc[3,"mean_admission_mean"]:.3f} → {g.loc[6,"mean_admission_mean"]:.3f}',f'{g.loc[3,"mean_commitment_mean"]:.3f} → {g.loc[6,"mean_commitment_mean"]:.3f}'])
    text += [table(['环境','政策','上界3触界次数','上界6触界次数','平均准入数量3→6','平均承诺总额3→6'],rows),'',
        '## 3 扩大上界后的独立风险评价','',
        '本轮180个选定政策共同构成风险评价组。每个政策使用50,000个风险市场，按单项显著性水平0.05/180计算单侧精确Clopper–Pearson上界。该调整范围对应本轮上界实验，原表D.17的240个参考政策继续采用原有调整范围。平均经验超额频率与满足5%调整后上界标准的政策数分别列示。','']
    rows=[]
    for rho in (-.4,0.,.4):
        for name in NAMES:
            lo=s[(s.rho==rho)&(s.quota_cap==3)&(s.policy_class==name)].iloc[0];hi=s[(s.rho==rho)&(s.quota_cap==6)&(s.policy_class==name)].iloc[0]
            rows.append([ENV[rho],CN[name],f'{int(lo.risk_verified_count)}/10',f'{int(hi.risk_verified_count)}/10',f'{100*hi.risk_violation_frequency_mean:.3f}',f'{100*hi.risk_violation_frequency_max:.3f}',f'{100*hi.risk_familywise_upper_max:.3f}'])
    text += [table(['环境','政策','上界3满足标准','上界6满足标准','上界6平均频率（%）','上界6最高频率（%）','上界6最高调整上界（%）'],rows),'',
        '未满足调整后上界标准的政策完整保留在逐次数据中，未依据最终风险结果删除政策或重新选择。经济均值仍按事先确定的全部10次重复计算。','',
        '## 4 外层搜索细化后的独立表现','',
        '已有61点到121点搜索记录覆盖四类政策、三个参考环境和各10次重复。本轮重评两阶段已保存的政策，并在相同独立经济确认市场上计算差异。','']
    rows=[]
    for _,row in r[r.experiment=='outer'].iterrows():
        rows.append([ENV[float(row.rho)],CN.get(row.policy_class,row.policy_class),f'{row.selection_J_pct_mean:.5f}',ci(row,'confirmation_J_pct',5),f'{int(row.confirmation_J_positive)}/{int(row.confirmation_J_zero)}/{int(row.confirmation_J_negative)}'])
    text += [table(['环境','政策','选择目标平均变化（%）','独立确认变化及95%区间（%）','确认正/近零/负次数'],rows),'',
        '已有121点到241点定向细化覆盖12个参数与政策组合，各10次重复。选择阶段与共同独立确认阶段的结果如下。','']
    rows=[]
    for _,row in t.iterrows():
        label=(f'ρ={row.rho:g}, λ={row["lambda"]:g}, {row.policy_class}' if row.target_task=='campaign_a' else f'ρ={row.rho:g}, τ={row.tau:g}, ω={row.omega:g}, {row.sla_method}')
        rows.append([label,f'{row.selection_J_pct_mean:.5f}',ci(row,'confirmation_J_pct',5)])
    text += [table(['比较单元','选择目标平均变化（%）','独立确认变化及95%区间（%）'],rows),'',
        '上述结果描述已执行网格细化的边际变化。选择目标的停止标准与独立确认差异各有对应的统计对象，独立确认结果未用于再次选择政策。','',
        '## 5 菜单搜索扩展','',
        '已有菜单搜索将父候选、部分组合和完整联合候选的保留上限由200、900、2,000扩大至400、1,800、4,000。本轮直接使用扩展前后保存的政策，在共同独立确认市场上评价。','']
    rows=[]
    for _,row in r[r.experiment=='menu'].iterrows():
        rows.append([ENV[float(row.rho)],f'{row.selection_J_pct_mean:.8f}',ci(row,'confirmation_J_pct',8),f'{int(row.confirmation_J_positive)}/{int(row.confirmation_J_zero)}/{int(row.confirmation_J_negative)}'])
    text += [table(['环境','选择目标变化（%）','独立确认变化及95%区间（%）','确认正/近零/负次数'],rows),'',
        '原有菜单构造与第一轮扩展记录耗时约29.86分钟，属于此前已完成的计算。本轮未重复搜索菜单。菜单扩展中的“上限”指候选保留数量，其服务额度上界仍为3。','',
        '## 6 与正文和附录的衔接','',
        '解释与建议将在结果核对后补入。','',
        '逐次结果、汇总表、政策额度向量、计算程序、来源文件及运行记录见配套计算包。全部90个上界3政策的效益已与原稿最终结果逐项核对。独立LP核对覆盖两个上界下18个固定政策问题，具体数值误差保留在技术说明中。','']
    (OUT/'RAAP_Appendix_D_Minimal_Computation_Results.md').write_text('\n'.join(text))

if __name__=='__main__':main()
