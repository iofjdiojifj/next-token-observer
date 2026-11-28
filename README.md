# Next-Token Observer（下一个 Token 观察器）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Z6eN4wXD3-peIwqE4ELSMJm0Dsz02LJj)

基于 **PyTorch + Hugging Face `transformers`**（实战模型：`Qwen/Qwen2.5-1.5B-Instruct`）从零手写的**下一个 Token 预测与采样分布观察器**。

本项目是大模型入门 **第 1 周（直觉 + 工具 + 观察器）** 的实战产出，不依赖高层黑盒封装，直接拆解从「文本分词 → 前向传播 Logits → 中间层 Logit Lens 透视 → Temperature / Top-k / Top-p 采样过滤 → 多步自回归生成」的完整链路。

---

## 学习清单与完成度

- [x] **理论直觉**：3Blue1Brown《深度学习》（1~3 集 + Transformer / Attention）& 李宏毅生成式 AI / 解剖大型语言模型
- [x] **模型加载与生成**：使用 `PyTorch` + `transformers` 加载 `Qwen/Qwen2.5-1.5B-Instruct`，跑通单步前向与 `model.generate`
- [x] **分词与 Token ID 观察 (`show_tokens`)**：查看 BPE 子词切分结果与对应 `token_id`
- [x] **Top-k 候选及概率展示 (`show_top_probs`)**：对比未归一化 `logits` 与 `softmax` 概率分布
- [x] **手写采样分布观察器 (`observe_next_token`)**：动态调节 `temperature` / `top-k` / `top-p`（Nucleus 核采样），直观对比分布平缓度与有效候选池变化
- [x] **进阶探索：手搓 Logit Lens (`get_token_rank`)**：读取第 10 层、第 20 层与最终层 `hidden_states`，追踪目标词（如 `'巴黎'`）在网络深处的排名跃迁（`8769 → 767 → 2`）
- [x] **核心验收**：彻底讲清「调高 `temperature` 为什么输出更随机」

---

## 目录结构

```text
next-token-observer/
├── notebooks/
│   └── 下一个token观察器.ipynb           # 完整交互式实验 Notebook（含分步实验与 Logit Lens）
├── src/
│   └── next_token_observer.py          # 封装好的独立命令行 / 可导入 Python 模块
├── notes/
│   └── 第1周学习笔记_下一个token观察器.md  # 通俗复盘笔记（含类比推导、踩坑记录与验收口述答案）
├── requirements.txt                    # 依赖列表
└── README.md
```

---

## 快速开始

### 方式 1：直接在 Google Colab 运行（推荐）
点击顶部 **Open In Colab** 徽章，或将 `notebooks/下一个token观察器.ipynb` 上传至 Colab，切换运行时为 **T4 GPU** 后依次运行即可。

### 方式 2：本地命令行运行

1. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```

2. 运行默认观察器与对比实验：
   ```bash
   python src/next_token_observer.py --text "法国的首都是"
   ```

3. 自定义采样参数并运行多步生成对比：
   ```bash
   python src/next_token_observer.py \
       --text "法国的首都是" \
       --temperature 0.8 \
       --top-k 50 \
       --top-p 0.9 \
       --run-generate \
       --prompt "写一句关于巴黎的短诗："
   ```

---

## 核心实验亮点

### 1. BPE 子词分词直觉
对 `"法国的首都是"` 分词结果为：
- `[0] 104328 -> '法国'`
- `[1] 9370   -> '的'`
- `[2] 59975  -> '首'`
- `[3] 100132 -> '都是'`

高频共现片段 `'都是'` 在词表中被合并为单个 Token，直观体现模型眼中的 Token 与人类自然分词的差异。

### 2. Logit Lens：偷看模型“思考到一半”在想什么
将中间层 `hidden_states` 提前通过 `model.model.norm` 与 `model.lm_head` 投影到词表空间，追踪输入 `"法国的首都是"` 时 `'巴黎'`（`id=106004`）在 151,936 个词中的排名变化：

| 观察层 | Top-1 预测 | `'巴黎'` 排名 | 阶段特征 |
| :---: | :---: | :---: | :--- |
| 第 10 层 | `'绐'` | 第 **8,769** 名 | 浅层特征提取，尚未聚焦答案 |
| 第 20 层 | `'____'` | 第 **767** 名 | 识别出“填空题”句式，同时目标知识快速上升 |
| 最终层（第 28 层） | `'____'` | 第 **2** 名 | 语义与知识汇聚完成（套对话模板后稳居第 1） |

### 3. 一句话总结：为什么调高 `temperature` 输出更随机？

采样前计算公式为 $p_i = \text{softmax}(z_i / T)$：
1. **数值层面**：调大 $T$ 会将所有候选词之间的 `logit` 分差等比例压缩；
2. **分布层面**：经过指数放大与归一化后，头部高分词概率被削低、长尾低分词概率被抬高，整体分布更平缓（熵增大）；
3. **采样层面**：开启随机采样（`do_sample=True`）时，后排冷门词被抽中的概率显著上升，生成结果因此更具多样性与随机性。

详细的图文推导、生活化转盘类比与实战踩坑复盘请查阅 [`notes/第1周学习笔记_下一个token观察器.md`](notes/第1周学习笔记_下一个token观察器.md)。
