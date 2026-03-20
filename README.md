# Advanced LDA (Latent Dirichlet Allocation)

本项目实现了一套符合学术界 SOTA（State-of-the-Art）标准的进阶 LDA 话题挖掘处理流水线。基于完全 C++ 底层的 `tomotopy` 引擎，采用 Gibbs Sampling（吉布斯采样）代替传统变分推断，并利用无监督的 $C_V$ (Coherence Score) 进行全网格的最优 $K$ 值搜索。

## 🌟 核心特性
*   **深度自然语言预处理 (Deep NLP)**：集成 `spaCy` 引擎，通过词性过滤 (仅保留 NOUN, PROPN, ADJ) 和词形还原 (Lemmatization) 彻底清洗文本；并使用 Gensim PMI 模型计算 Bigram / Trigram 短语共现匹配。
*   **极致的词典修剪 (Extreme Pruning)**：加入海量学术定制停用词，设置严格的词频上下界截断，强效抵御“万金油”词汇对聚类纯净度的污染。
*   **工业级 Gibbs Sampling**：彻底弃用容易陷入局部最优的 `scikit-learn` 和存在版本兼容性问题的传统 `LdaMallet`，直接采用现代 C++ 引擎 `tomotopy`，训练速度和生成连贯度质量极其优异。
*   **网格寻优与超参数自适应**：遍历各类话题数 $K$ 值，全程使用符合人类认知的 $C_V$ 得分为导向。代码内建了自动更新并优化文档-话题先验超参数 ($\alpha, \beta$) 的功能。
*   **断点续传与缓存机制**：集成了严密的步步存档 `.pkl` 机制与 `tqdm` 进度条追踪。面对系统中断也能从断点处毫秒级接续，杜绝低效的重复算力开销。
*   **一键输出学术级表格**：程序会自动提取最优模型的话题分布特征词 (Anchor Words) 并导出为标准的 Excel 表格，高度贴合各维度的论文发表需求。

## 🚀 安装指南

### 1. 安装基础依赖项
```bash
pip install -r requirements.txt
```

### 2. 下载 spaCy 英文基础模型
整个项目的深度预处理极其依赖该语言包组件：
```bash
python -m spacy download en_core_web_sm
```

## 📚 一步化使用操作
请确保您的目录下存在包含待处理文本的 Excel 文件（代码中默认为 `Econometric_methodology.xlsx`，并在代码行内将读取列对准至您对应的例如 `abstract` 文本列）。随后仅需在终端按下回车：

```bash
python advanced_lda.py
```

运行结束后，会为您在当前目录下打包产出三类文件：
1. **`cv_scores_plot.png`**：展现不同 K 值对应评价指标涨幅的走势图。
2. **`Optimal_Topics_K{最佳K}.xlsx`**：内含每个独立划分话题与对应最能代表它的前 15 个锚点词汇。
3. **`models/tomotopy_k{num}.bin`**：实体保存的网格探索过程中的所有模型，以供未来随时二次调取。
