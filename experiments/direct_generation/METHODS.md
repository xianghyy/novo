# 证据、方法与复现

## 这轮选哪些论文来检验

检索截至 2026-12-31。优先核对会议论文、期刊记录和 arXiv 全文，检索覆盖 PubMed、Crossref 和 arXiv。这里是针对生成机制的定向阅读，未做系统综述。部分期刊及 bioRxiv 页面受访问限制，未能获取的正文没有用于定量比较。所有论文中的增益只用于提出假设，未作为我们数据上的对照成绩。

| 证据 | 对本项目有用的部分 | 如何验证，或为什么暂不移植 |
|---|---|---|
| [CrossNovo，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4a29e8bc94b4c5d21d58a4fffdff800b-Abstract-Conference.html) | NAR 经交叉注意力提供双向隐表示 | 保留现有草稿通道。它自身没有读到两个 AR 的生成历史 |
| [BiATNovo](https://pmc.ncbi.nlm.nih.gov/articles/PMC10901305/) 和 [双向解码的顺序边缘化](https://arxiv.org/abs/2305.12580) | 前者探索双向肽段解码，后者给出了对潜在选边顺序求和的方法 | 在一个共享解码器上试验顺序损失，保留两条因果流 |
| [GyroNovo，预印本 v2](https://arxiv.org/html/2609.30542v2) | 表 3 为逐项累积消融，单改插补损失权重增量很小，难易视图与质量旋转注意力的后续增量明显更大 | 做真实峰配对删除和小规模断裂遮峰训练。我们的版本只有减峰，未复现其插补网络、训练流程或论文成绩 |
| [MemNovo](https://arxiv.org/html/2606.11868v2) | 在解码后段重新读取谱图特征 | 值得测试在两端同时缺峰时查询远处的可见断裂。论文重点报告 precision，不能与全输入召回相减 |
| [NovoCRF，预印本 v3](https://arxiv.org/html/2611.05260v3) 和 [PhysNovo，ICML 2026](https://proceedings.mlr.press/v306/zeyu26a.html) | 用质量空间组织结构约束，分别采用全局归一化路径与受约束扩散 | 本轮固定质量约束。NovoCRF 还使用整批校准、保留时间和相关谱支持，这些信息超出了单谱生成设定 |
| [SemiNovo，预印本](https://arxiv.org/html/2611.21079v1) 和 [REPLICA，预印本](https://arxiv.org/html/2612.34350v1) | 关注未鉴定谱、模拟峰强和缺失分布。REPLICA 表 6、7 区分相同训练曝光量与肽段覆盖率 | 后续扩充训练数据时固定更新量和骨架数量，另做未标注数据增量实验 |
| [关于序列歧义的实证研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC13838630/) | 缺少离子系列与序列歧义相关 | 单独统计剩余区间完全没有匹配切点的情况，避免把参考标签等同于唯一可辨识的顺序 |

## 三个可被推翻的假设

**一、NAR 的对端历史条件能减少错误。** 借鉴 [CTC 前缀打分](https://aclanthology.org/P17-1048/)。给定已生成 N 端 u 与反向 C 端 v，对 CTC 所有能折叠为 u、至少一个未知符号、反向 v 的路径求和。求前端下一个符号 a 的条件分布时，用前向首次发射概率与反向首次发射概率相乘，对不交叠的帧求和。当 a 与对端相邻符号相同，扣掉中间全部为相同符号、因此会被 CTC 合并的概率。单端版本忽略另一端条件。两者仅对下一步 logits 加上截断在 [−6, 0] 的相对 log 概率乘以固定权重，再按端归一化。

在帧数 1 到 7、两种非空符号及空符号的所有短路径上检查 1,372 个条件，最大绝对误差约 6.7×10⁻¹⁶。开发集测试只在正确前缀上回放，第一次选错即判失败。原始 MKB 严格命中 519/864，双端条件权重 0.1、0.25、0.5、1 时为 516、518、516、513。相同权重的单端条件为 516、518、516、514。HCFM v2phys 旁路协调器为 398，双端条件为 397、397、390、383。没有稳定收益，未据此在测试集挑权重。该结论只涉及显式 CTC 概率干预，无法判断去掉整个 NAR 分支后从头训练的效果。详见 [开发集计数](dev_counts.txt)。

**二、把首次决定延后一个残基会更好。** 当前按合法首选的对数概率决定端，从该端提出两个残基。分别试走一步，选择当前对数概率加同端下一合法残基最大对数概率最高的分支，只提交当前残基。已经闭合的分支后续成本为零。对照为保留两个最高路径概率的 beam，闭合分支占一个位置。两者的下一次扩展都可重新选端。两种方法均只保留两个状态，使用同一套质量规则，闭合后没有额外神经网络打分。首选在满 40 步仍未闭合时，仅从仍保留的闭合状态返回，否则留空。这里的 beam 实现见 [rollout.py](rollout.py)，不等同于仓库其他带回退的搜索器。

**三、训练时对所有正确选边顺序求和能改善自由生成。** 令 i、j 为已生成的 C、N 端长度，L 为参考长度，p 为对应因果流给正确下一残基的概率。令门控 g 为两端最大非特殊符号对数概率除以 0.25 再按端 softmax。对固定长度 L 的发射事件使用递推

```
F(i,j) = g_C p_C F(i+1,j) + g_N p_N F(i,j+1)
F(i,j) = 1 when i+j=L
```

同一个状态的两个前缀不随到达顺序而变，因此只需 O(L²) 个状态。在 log 空间求值，对门控和残基两项同时反传。对长度 1 至 7 的 254 条生成顺序穷举，值和梯度最大偏差低于 10⁻¹⁵。该目标是固定长度前缀事件，未对完整可变长序列归一化。门控没有用推理时的背包掩码，也没有提前停止动作。训练总损失为一半常规双向 CE 加一半按总长度归一的负 log F。单端 CE 只在各自完整序列末尾监督 EOS，内部相遇没有额外 EOS。

[小试](pilot.py) 采用同一迁移权重，固定谱图编码器和 NAR。仅更新共享解码器最后两层、最终归一化与两端输出头，共 18,958,918 个参数。每组使用同序 3,072 条 MassIVE-KB 训练谱，96 步，每批 32，学习率峰值 4×10⁻⁵，单种子。四组均计算两种损失，区别在梯度权重和输入。遮峰组对约一半训练谱随机选两个切点，移除相符的 b/y 峰再做强度 L2 归一化，实际改变 1,428 张谱，共移除 4,137 峰。只在旧开发集看严格首错回放，避免在新测试样本上试超参数。该实验不涉及长训、编码器更新或原论文的完整训练。

## 复现入口

工作目录为已有的 hcfm_fm_study，环境为 instanovo。该分支沿用 [前序代码](../joint_generation/README.md) 的预处理、背包索引、训练权重及 dev、mini、confirm 文件。须先有对应数据与检查点。选择一张可用 GPU，控制进程显存上限为 18%。以下命令针对新的结果目录，脚本有防覆盖检查。已有结果可直接运行汇总脚本。若需重新生成数据，请用独立的结果目录，保留冻结的 panel.pt 和各次实验的工件。

```bash
export E=../novo-direct-generation/experiments/direct_generation
export PYTHONPATH=../novo-direct-generation/experiments/joint_generation
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
python -B "$E/bridge.py"
python -B "$E/order.py"
CUDA_VISIBLE_DEVICES='' python -B "$E/panel.py"
python -B "$E/frames.py"
CUDA_VISIBLE_DEVICES='' python -B "$E/dev.py"
python -B "$E/direct.py" --bs 80 hc2.coord mk1.best transfer.best transfer.n transfer.c
python -B "$E/check.py"
python -B "$E/direct.py" --bs 44 transfer.beam2 transfer.look2
CUDA_VISIBLE_DEVICES='' python -B "$E/score.py"
CUDA_VISIBLE_DEVICES='' python -B "$E/risk.py"
CUDA_VISIBLE_DEVICES='' python -B "$E/gaps.py"
CUDA_VISIBLE_DEVICES='' python -B "$E/ions.py"
python -B "$E/remove.py"
python -B "$E/pilot.py"
python -B "$E/budget.py"
python -B "$E/direct.py" --bs 44 transfer.n2 transfer.c2
CUDA_VISIBLE_DEVICES='' python -B "$E/score.py" --all --out extended
CUDA_VISIBLE_DEVICES='' python -B "$E/sensitivity.py"
python -B "$E/direct.py" --bs 44 transfer.c2term transfer.dualterm
CUDA_VISIBLE_DEVICES='' python -B "$E/terminal.py"
```

运行时输入谱、单谱预测、模型和训练缓存保存在研究目录下的 results/direct_generation_02。版本库仅保存脚本和汇总结果。复跑小试时若目录内已有对应的开发集缓存会复用，修改实现后应另设结果目录。预测按原始行号存储，计算量计数按稳定的前体质量排序存储，统计代码已将后者逆置回原始顺序。共享 GPU 上的运行时间只用于记录，不能当作规范的吞吐量基准。
