# 论文（暂按 ARR 长文格式写，投稿目标未定）

有两版：`main.tex` 是英文稿，`main_zh.tex` 是中文工作稿，一节一节对应。结果和决定的来龙去脉在 `docs/第二阶段项目计划.md`。

## 编译和检查

**英文稿 11-01 编译通过。中文稿还没编译过：** 开发机没有 LaTeX，第一次编译报的错发给我。

```bash
cd paper && latexmk -pdf main.tex          # 英文稿
cd paper && latexmk -xelatex main_zh.tex   # 中文稿。Overleaf：把 paper/ 整个传上去，编译器选 XeLaTeX，主文件选 main_zh.tex
python3 paper/check_paper.py               # 英文稿，不用 LaTeX：标签、引用、环境、匿名、样式文件、Limitations 的位置、各节词数
python3 paper/check_paper.py --zh          # 中文稿，同样的检查；再列出只有一版有的标签、引用、证据编号
python3 paper/check_paper.py --final       # 投稿前：还有 \todo、\tbd 就不过
```

**两版的关系：** 不自动同步。中文稿用来改内容，两版共用样式、`macros.tex`、`refs.bib` 和 `figures/`，总图是英文的。中文稿定下来后再按它改英文稿。

**在中文稿里写命令：** XeLaTeX 把中文当字母，`\ours模型` 会被读成一个不存在的命令，要写 `\ours{}模型`。`--zh` 会查这一条。

重新生成图：`python3 docs/figures/svg_render.py docs/atomic_claims_架构图_v5.svg paper/figures/architecture_v5.pdf`

- 图按版心宽（16 cm）放，最小的字（13 px）印出来约 4.5 pt，常用的 15 px 约 5.2 pt。300 dpi 的预览能看清，但偏小。编译后看一眼，不满意再出 v6 放大字。

## 文件

| 文件 | 内容 |
|---|---|
| `main.tex`、`macros.tex` | 主文件；系统名、记号和 `\todo`、`\tbd` 都在 `macros.tex`，改名只改这里 |
| `sections/` | 摘要、六节正文、结论、Limitations、附录；`ethics.tex` 是选写的，默认注释掉 |
| `tables/` | 表格外壳；数字将来由结果文件生成，不手填 |
| `main_zh.tex`、`sections_zh/`、`tables_zh/` | 中文工作稿，文件名和标签都和英文稿一样 |
| `figures/architecture_v5.pdf` | 方法总图（v5）的矢量版 |
| `refs.bib` | 47 条，元数据从 ACL Anthology、arXiv、doi.org 取的（10-31 检索和 11-01 取回），投稿前再核一遍 |
| `acl.sty`、`acl_natbib.bst` | 官方样式，不能改。来自 `acl-org/acl-style-files` 提交 `24272820`；`check_paper.py` 核 sha256 |

正文里只有方法、数据、命题和证明写成了句子，结果都是 `\todo{E..}`，对应下面的证据表。

## ARR 的要求（2026-11-01 查官网）

现在只是按这个格式写，投哪里还没定。

- 长文正文最多 8 页。结论之后的 Limitations、Ethical considerations 和参考文献不计页。超页或缺 Limitations 直接拒稿。
- **Limitations 不能有新方法、新分析、新结果。** 里面的数字要先在正文出现。
- 附录放在参考文献后面，也是双栏，不计页。审稿人可以不读；关键内容只放附录，可能被当成绕过页数限制而拒稿。
- 匿名：不写作者和单位；代码和数据链接也要匿名（如 Anonymous GitHub），不能用能追踪下载的网盘。
- 2026 年 10 月起所有作者要有完整的 OpenReview 资料。

## 页数预算（粗估）

| 节 | 页 | 词数 | 放什么 |
|---|---|---|---|
| 1 Introduction | 0.9 | 700 | 动机、例子（表）、三点贡献、发现 |
| 2 Related Work | 0.7 | 550 | 近邻对比表，五段各一个方向 |
| 3 Problem Formulation | 0.6 | 450 | 设定、效用模型、命题 1、推论；证明放附录 |
| 4 Method | 1.7 | 1,000 | 总图占 1/3 页；拆分、三关、写目标、训练 |
| 5 Experimental Setup | 1.0 | 650 | 数据、系统表、三个 RQ 的量、人工、统计 |
| 6 Results | 3.0 | 1,600 | RQ1、RQ2、RQ3、为什么要训练、和 TA 比 |
| 7 Conclusion | 0.1 | 120 | |

## 还没定的分支

| 编号 | 问题 | 什么时候定 | 影响 |
|---|---|---|---|
| B1 | `ta-repro-b192` 过不过线 | **11-02 定：没过线**（TRUST 50.2 对 55.0；QAMPARI 作答 25.1% 对 23.4%，这条过） | 第 6.5 节按三层写：方法（evidence 对 align）、同等条件下的复现（b192）、TA 公开模型作参照。第一次复现放附录 C。b192 进主表还要补第 16 步，放到 v2 设计之后 |
| B2 | 主结论落在哪一行：SFT、DPO 还是 v2 | v2 做完 | 现在 DPO 让 evidence 的 TRUST 下降（E11），主结论只能落在 SFT。11-02 定：v2 先改 SFT 的记录，DPO 之后只教模型别过早停。这决定第 4.4 节的篇幅和主表的行 |
| B3 | 对比的行 | **11-02 定**：跑 `prompt-base`、`prompt-qwen`、事后加工（删 + 标、只删）、Sufficient Context；LoGU 先小跑，只比 RQ2；FRONT、Self-RAG、PostCite、PostAttr、Ground-GRPO 只引用；Divide-Then-Align、GRACE、LoVeC、Conformal-RAG 写相关工作；v2 之后做反事实集 C。A、B、C 各自的做法和判法动手前再讨论 | 第 6.3、6.4 节、系统表、RQ3 的人工子集 |
| B4 | 系统名和题目 | 写正文时 | `\ours` 现在叫 Evidence，题目是工作标题 |
| B5 | 投稿目标 | 用户定 | 现在按 ARR 长文格式写。换到非 ARR 的会议要换样式、页数限制，Limitations 也不一定要 |

## 证据表

状态：**可写** 数和判法都定了；**等** 后面写着等什么。数字是现在的值，填表前按来源重算。温度 0.5、3 个生成 seed，除非另说。

| 编号 | 内容 | 现在的数 | 来源 | 状态 |
|---|---|---|---|---|
| E1 | 主表 TRUST（平均） | align 49.9 / 49.7，evidence 50.6 / 51.5，TA 公开 55.0，base 34.4 | `outputs_stage3/output_dpo/ta_repro_trust_20261029/outputs_trust/report.json`，`outputs_table/main_table.md` | 可写 |
| E2 | evidence − align | 原样 +1.2 [+0.4, +2.2]；去掉固定写法 +2.1 [+1.3, +3.0] ↑↑；ELI5 +3.5 / +5.0、ExpertQA +3.6 / +4.5 ↑↑；ASQA 平；QAMPARI −1.7 | 进展 10-25 表 4.2 | 可写 |
| E3 | 消融 | plain − align +2.0 ↑↑；evidence − plain（去掉后）+0.2；固定写法的代价约 0.9 | 表 4.2 | 可写 |
| E4 | 人工盲评（任务七） | 偏好 +18.4 [+4.7, +30.8]；无据 +12.5 [+2.6, +21.7]；κ 0.43–0.64；流水线对人工 κ 0.58 | 表 4.4 | 可写 |
| E5 | 标记（任务八） | 不完全支持：带标记 54.2%，不带 18.9%，差 +35.3 [+23.5, +46.4]；TRUE 支持 35.1 / 69.0；shuffled 没有差别；带标记的 46% 其实完全有依据 | 表 4.5 | 可写 |
| E6 | 第 16 步 | 含无据内容 align 36.3、evidence 29.1；没带标记的无据 evidence 20.0；QAMPARI 反向 +11.7；问点内覆盖 42.6 / 40.9，TA 54.3 | 表 4.3 | 可写 |
| E7 | 可答性和人工（任务五） | 合计 +9.0 [+5.4, +12.5]，ExpertQA +16.5；提醒：人工的口径偏宽 | 表 4.6 | 可写 |
| E8 | 审计 TA 训练数据 | 和人工一致 72.2% 对 81.2%；我们答、Align 拒的 1,996 条，约 91% 人工判能答 | 表 4.7 | 可写 |
| E9 | 流水线对人工（任务二） | 事实关 90.4%；回答关准确率 99.1%、找回率 80.1%；①④ 准确率 82.8%、找回率 73.5%；只因换问法不稳的 ④ 89%，① 90% | 表 4.8 | 可写，放第 5 节，Limitations 才能提 |
| E10 | 缺答句（任务八） | 54 条，29.6% 对 20.4%，+9.3 [−3.7, +22.2]；只能写"方向一致，样本小，区间含 0" | 表 4.5 | 可写 |
| E11 | DPO | H1、H2 没过；evidence 的 D1 没过（−2.5 / −2.1）；QAMPARI 都不能答的题作答 +10 个点；带标记 / 不带的无据比 2.71 | 计划 §32 DPO 第 15、16 步 | 可写，放哪看 B2 |
| E12 | AUROC（两口径都判的题） | 平均 evidence 0.855 / 0.847，align 0.821 / 0.815，差 +0.034 / +0.032 ↑↑（ASQA 没有）；DPO − SFT 两组平均 ↑↑；对 TA 公开平均没有可靠差别；QAMPARI SFT −0.028 / −0.034 ↓↓，DPO −0.019 / −0.020（区间刚含 0）；ExpertQA DPO +0.020 / +0.021 ↑↑；QAMPARI 作答（能答 / 不能答）evidence 96.1 / 47.3，dpo-evidence 98.6 / 56.8，TA 53.1 / 6.4，b192 54.2 / 9.9 | `outputs_stage3/ta_repro_b192_20261102/outputs_auroc/report.md`，干净版 `report_clean.md` 箭头不变；计划 11-02 | 可写 |
| E13 | TA 的复现 | 第一次 49.2，QAMPARI 作答 30.4%；b192（批 192、第 90 步）50.2，25.1%；TA 公开 55.0，23.4%。b192 对 TA 的差：F1_GR −2.7，F1_AC −8.0，F1_GC −3.6。b192 − 复现 SFT +0.2。evidence 对 TA 的平均差距 84–92% 来自 QAMPARI | `outputs_stage3/ta_repro_b192_20261102/outputs_trust/report.json`；计划 11-02 | 可写；evidence − b192 的区间等 `ta_repro_b192_diag`（`true_cache`），诊断只到第 60 步，也等这个包 |
| E14 | 评测题重合 | 149 道；去掉后每行平均 TRUST 变动 ≤ 0.2，结论不变 | 计划"评测题重合：结果" | 可写 |
| E15 | 温度 0.1，和 TA 论文的数比 | evidence 52.0，TA 公开 55.7；TA 论文 69.23 / 54.95 / 44.87 / 54.85。论文的数只和这几行比 | `report.json` | 可写，放附录 |
| E16 | 提示基线、事后加工、Sufficient Context、LoGU、反事实集 | 无 | 计划 11-02 | 方案定了（B3），都没跑 |
| E17 | 复制度（ASC） | 无 | `docs/文献检索_2026-10-31.md` 第 4 节 | 11-02 定做，不用卡 |
| E18 | 判定的标记偏见（EMBER） | 无 | 同上 | 11-02 定做，要一张卡 |
| E19 | 目标和偏好对的构成 | 训练集回答 / 部分 / 拒答 9,976 / 535 / 4,206；作答记录 42.1% 带标记；偏好对 4,875 / 4,702 / 4,752 / 4,567；读 80 对，64 对确实更差 | 计划"各行用的数据" | 可写 |

## 现在不能写的

- "全面超过 Trust-Align"（evidence 平均低 3.9，QAMPARI 低 13.7）。
- "标记准确""置信度校准"。只能说有信息量，以及带标记和不带的句子的有依据比例落在边界域和正域，并写明读者偏好的范围。
- "模型分得清缺的是哪个问点"（区间含 0）。
- "覆盖度是现有工作没有的指标""首个陈述级判定"。新意只能写成组合。
- "在 ASQA、QAMPARI 上也有提升"。
- 拿 TA 论文的数和温度 0.5 的行比。
- "QAMPARI 上区分能力和公开模型一样好"。只能写接近：SFT 可靠地低 0.03，DPO 后低 0.02、区间刚含 0。
- TA 公开模型复现不出来的原因是哪一个（数据、环境、SFT）。只能写"用公开材料两次都没复现出来"和证据。

## 投稿前

- [ ] `check_paper.py --final` 通过，真实编译后不超 8 页，字体全部嵌入
- [ ] 表格的数都由结果文件生成
- [ ] 表 2 每一格对原文核过（现在有 `?`）；检索记录第 6 节补完，第 1 节重跑
- [ ] `refs.bib` 再核一遍，只有 arXiv 的条目查有没有正式发表
- [ ] 代码和数据放匿名仓库，正文的链接匿名
- [ ] 所有作者的 OpenReview 资料填好
- [ ] 按目标会议和当时的 ARR 页面再核一次上面的要求
