# 第 1 周学习笔记：从零写出「下一个 Token 观察器」

> **实战模型**：`Qwen/Qwen2.5-1.5B-Instruct`（词表大小 `151,936`，隐藏层维度 `1,536`）  
> **核心目标**：建立大模型“逐字接龙”的直觉 + 跑通 PyTorch / `transformers` 推理与 `generate` + 手写 `temperature` / `top-k` / `top-p` 采样过滤 + 彻底讲清「调高 temperature 为什么输出更随机」。

---

## 一、一句话建立直觉：大模型到底在干嘛？

很多人初学时会把大模型想象成“一个背了全互联网的搜索引擎”。其实不对——**大语言模型（LLM）本质上是一台超级「文字接龙机」**。

每当你给它一段话，它只做这一件事：**给词表里全部 151,936 个候选词各打一个分，再按规则从中挑出“下一个最可能接的词”，拼在后面，再预测下一个……如此循环。**

```mermaid
flowchart LR
    A["原始文本<br/>'法国的首都是'"] --> B["分词器 Tokenizer<br/>转成 token_id 列表"]
    B --> C["模型前向计算<br/>输出 151,936 个原始分数 logits"]
    C --> D["采样过滤三件套<br/>Temperature -> Top-k -> Top-p"]
    D --> E["Softmax<br/>把分数变成总和为 100% 的概率"]
    E --> F["挑出下一个 Token<br/>贪心 or 随机抽样"]
    F -->|"拼回末尾循环 (generate)"| B
```

---

## 二、实战拆解 1：分词（Tokenizer）与 Token ID

### 1. 通俗理解：把句子拆成“乐高积木编号”
电脑不认识汉字和英文，只认识数字。**Tokenizer（分词器）**就像一本编号字典，负责把句子拆成一块块“积木（Token）”，并查出每块积木的编号（`token_id`）。

### 2. 你的实测结果
在 Colab 里输入 `"法国的首都是"`，拆出来一共 4 个 token（形状 `[1, 4]`）：

| 位置 `idx` | `token_id` | 对应文字 `repr(token_str)` |
| :---: | :---: | :---: |
| 0 | `104328` | `'法国'` |
| 1 | `9370` | `'的'` |
| 2 | `59975` | `'首'` |
| 3 | `100132` | `'都是'` |

> 💡 **为什么不是拆成 `'首都'` + `'是'`，而是 `'首'` + `'都是'`？**  
> 现代大模型大多采用 **BPE（子词分词）**，它是按训练语料里“谁俩经常粘在一起”统计出来的。中文里“都是”作为一个整体出现的频率极高，所以词表直接把 `'都是'` 做成了一整块积木。这也提醒我们：**模型看到的“词”不一定等于人类语法里的词！**

### 3. 实用小技巧
- **`tokenizer.decode([token_id])`**：把单个数字翻译回文字（注意要放进列表 `[token_id]` 里）。
- **`repr(token_str)`**：照妖镜函数！能把看不见的空格和换行符原形毕露，比如你实测里出现的 `'？\n'` 和 `'\n'`，直接 `print` 只能看到换行，套上 `repr()` 才看得清清楚楚。

---

## 三、实战拆解 2：Logits vs 概率（Softmax 的魔法）

### 1. 通俗类比：评委打分 vs 获胜概率
- **Logits（原始打分）**：就像 151,936 位选手上台后，评委给每个人打的原始分数——可以是 `17.75`，也可以是 `-4.31`，没有上下限，加起来也不等于 100%。
- **Softmax（转成概率）**：把所有评委打分先做指数放大 $e^x$，再除以总和，强行归一化成 **0% ~ 100% 且全部相加等于 100%** 的概率分布。

### 2. 你的实测数据（输入 `"法国的首都是"`）

| 排名 | `token_id` | 候选词 | 原始分数 `raw_logit` | Softmax 概率 |
| :---: | :---: | :---: | :---: | :---: |
| 1 | `2130` | `'____'` | `17.75` | **25.02%** |
| 2 | `106004` | `'巴黎'` | `17.375` | **17.20%** |
| 3 | `101314` | `'哪里'` | `17.375` | **17.20%** |
| 4 | `104673` | `'哪个'` | `16.375` | **6.33%** |
| 5 | `94432` | `'？\n'` | `16.25` | **5.58%** |
| 6 | `99459` | `'哪'` | `16.00` | **4.35%** |

### 3. 从你自己的数字里看懂两个超棒的规律
1. **感受指数放大的威力**：看第 2 名 `'巴黎'`（`17.375`）和第 4 名 `'哪个'`（`16.375`），原始打分只差了 **1.0 分**，但经过 `softmax` 的指数运算后，概率却差了整整 **$e^1 \approx 2.72$ 倍**（`17.20% ÷ 6.33% ≈ 2.72`）！
2. **为什么 `'____'` 排在 `'巴黎'` 前面？**  
   因为你加载的是 `Qwen2.5-1.5B-Instruct`（指令对话版），又没有套聊天模板，模型看到光秃秃一句 `"法国的首都是"`，下意识觉得这是一道小学地理填空题 `"法国的首都是____"`！
3. **工程细节：为什么先 `.float()` 再 `softmax`？**  
   模型权重是 `bfloat16`（省显存，但小数精度较粗），做 `exp` 指数运算前转成 `float32`（`.float()`）能避免数值截断误差。

---

## 四、实战拆解 3：采样三剑客——`temperature` / `top-k` / `top-p`

为了彻底搞懂这三个参数，把它们想象成一场 **“公司年会大转盘抽奖”**：  
151,936 个候选词就是转盘上的 15 万个扇区，概率越高的词扇区面积越大，转到谁就输出谁。

### 1. `temperature`（温度）= 调节转盘“贫富差距”的旋钮

公式非常简单，**必须在 `softmax` 之前执行**：

$$z'_i = \frac{z_i}{T}, \qquad p_i = \text{softmax}\left(\frac{z_i}{T}\right)$$

直接拿你实测里的 `'巴黎'`（`17.375`）和 `'哪个'`（`16.375`，相差 `1.0` 分）算一笔账：

| 温度 `T` | 除以 `T` 后的分差 | 经过 $e^{\Delta}$ 后的概率倍数 | 转盘长什么样？ | 生成风格 |
| :---: | :---: | :---: | :--- | :--- |
| **`T = 0.2`（低温）** | `1.0 / 0.2 = 5.0` | $e^5 \approx \mathbf{148}$ **倍** | 第 1 名几乎占满整个转盘，贫富差距极端悬殊 | 非常稳重、确定、几乎每次说一样的话 |
| **`T = 1.0`（默认）** | `1.0 / 1.0 = 1.0` | $e^1 \approx \mathbf{2.72}$ **倍** | 保持模型原本的信心比例 | 正常、自然 |
| **`T = 2.0`（高温）** | `1.0 / 2.0 = 0.5` | $e^{0.5} \approx \mathbf{1.65}$ **倍** | 头部被削平、冷门长尾词面积变大，大家更平均 | 脑洞大开、更随机；太高容易胡言乱语 |

> 🔥 **一句话记住**：`T` 越小 → 差距被**拉大** → 强者恒强（越确定）；`T` 越大 → 差距被**压平** → 众生平等（越随机）。

### 2. `top_k` = 固定只留前 k 名进决赛

- **通俗例子**：不管大家水平差距多大，**硬性规定只留前 50 名上转盘，第 51 名以后全部一刀切淘汰**。
- **代码核心技巧**：找出第 `k` 名的门槛分数 `kth_value`，把所有低于门槛的位置用 `masked_fill` 改成 **`float("-inf")`（负无穷）**。因为 $e^{-\infty} = 0$，后面一做 `softmax`，被淘汰的词概率严格归零，剩下的词自动重新按比例瓜分 100%。
- **小缺点**：不够灵活。
  - 如果问 `"1 + 1 = "`，第 1 名 `'2'` 自己就 99.9%，硬留 50 名会混进 49 个离谱词；
  - 如果问 `"今天晚饭吃"`，合理答案有上百种，硬切 10 名又太死板。

### 3. `top_p`（Nucleus 核采样）= 动态划圈，凑够 p 的总概率就收手

- **通俗例子**：不规定死“留几个人”，而是把大家按概率从高到低排好队，**一个个装进候选篮子，只要篮子里的总概率刚凑够 `p`（比如 `90%`），立刻关门，后面的人全部淘汰！**
  - 遇到确定问题（`"1 + 1 = "`）：第 1 名 `'2'` 概率 99%，装进 1 个就超 90%，篮子里只留 1 个词！
  - 遇到开放问题（`"写一句诗："`）：前几个词概率都不高，篮子会自动多装二三十个词凑够 90%。
- **手写时的 2 个关键难点（你已经自己写出来了！）**：
  1. **为什么 `remove_mask` 要整体右移一位，再把第 0 位设成 `False`？**  
     - **反例**：假设第 1 名概率是 `0.95`，你设 `top_p = 0.90`。此时 `cum_probs` 第 0 位就是 `0.95 > 0.90`，如果不右移，第 1 名也会被判 `True` 删掉，结果**所有词全变 `-inf`**，`softmax` 直接算出一堆 `NaN` 崩掉！
     - **解法**：把 `remove_mask` 右移一格（`remove_mask[1:] = remove_mask[:-1].clone()`）并把 `remove_mask[0] = False`，就能**确保“第一个把总概率拉过阈值线的人”被留下来**，后面的人才被裁掉。
  2. **为什么最后要用 `full_like` + `scatter_`？**  
     - 因为做 `top_p` 时我们调用了 `torch.sort` 把词表顺序打乱（按分数重排）了；用 `scatter_` 按 `sorted_indices` 填回原本的词表编号位置后，不管代码进没进 `if top_p < 1.0`，出来的 `scaled_logits` 都保持同一套词表索引，后面代码完全统一！

---

## 五、实战拆解 4：从单步预测到多步生成（`model.generate`）

| 对比维度 | 单步前向 `model(**inputs)` | 自动生成 `model.generate(**inputs, ...)` |
| :--- | :--- | :--- |
| **干什么用** | 看“模型下一步的脑内候选和概率”（适合做观察器） | 自动循环接龙，一次吐出完整句子 |
| **返回内容** | 所有位置的 `logits`（分数张量） | `原输入 + 新生成` 拼在一起的 `token_id` 序列 |

### 4 个必记要点
1. **`do_sample` 是总开关**：
   - `do_sample=False`：贪心解码（每一步死认第 1 名），**调温度 / top-k / top-p 全都不生效**。
   - `do_sample=True`：开启随机抽样，此时 `temperature`、`top_k`、`top_p` 才生效。
2. **`apply_chat_template`**：对 `Instruct` 模型，用 `messages = [{"role": "user", "content": prompt}]` 套上官方对话模板，加上 `add_generation_prompt=True`（注意拼写！见第八节踩坑复盘），告诉模型“轮到助手回答了”。
3. **为什么要切片 `output_ids[0, input_len:]`？**  
   因为 `generate` 返回的是 `[你的提问 token..., 模型回答 token...]`，切掉前 `input_len` 个，才能只解码模型新写的回答。
4. **`skip_special_tokens=True`**：解码时自动隐藏 `<|im_end|>` 这类模型内部控制符。

### 你的实测对比现象（`"写一句关于巴黎的短诗："`）
- **`temperature = 0.2`**：3 次结果高度稳健、用词高度重合（每次都在写“塞纳河畔、埃菲尔铁塔、卢浮宫、艺术/星光”）。
- **`temperature = 1.0`**：开始出现更丰富的意象（“在雾中徘徊、红衣少女、咖啡馆中诗人和梦想共鸣”）。
- **`temperature = 1.5`**：明显放飞——不仅风格大变，甚至生造出地名“蒙马唐”（把“蒙马特”拼歪了），连开头的异常角色词都从 `user/system` 变成了稀奇古怪的 `Superintendent`/`router`！

---

## 六、超纲加分项：你手搓的「Logit Lens（透视模型大脑）」

你自己在前半段还探索了一个在可解释性研究里非常有名的方法——**Logit Lens**：  
Transformer 有很多层（Qwen2.5-1.5B 共 28 层），正常只在最后一层过 `norm + lm_head` 读出预测词；你把**第 10 层、第 20 层的中间状态 `hidden_states`** 提前送进 `model.model.norm` 和 `model.lm_head`，偷看了模型“思考到一半时在想什么”！

### 你的实测破案记录（问 `"法国的首都是"`，追踪 `'巴黎'` id=`106004`）

| 观察位置 | 模型此刻最想输出的 Top 词 | `'巴黎'` 的全词表排名（共 151,936 词） | 发生了什么？ |
| :---: | :--- | :---: | :--- |
| **第 10 层** | `'绐'`, `'scape'`, `'symbol'` | 第 **8,769** 名 | 还在浅层语法/特征提取，尚未形成明确答案 |
| **第 20 层** | `'____'`, `' ____'`, `'_____'` | 第 **767** 名 | 先识别出“句式像填空题”，同时 `'巴黎'` 已经大幅攀升 |
| **最终层（第 28 层）** | `'____'`, **`'巴黎'`**, `'哪里'` | 第 **2** 名 | 语义与知识彻底汇聚，答案浮出水面！ |

### 你的对照实验（证明模型不是瞎背“大城市”）
- 问 `"日本的首都是"` → `'巴黎'` 排名跌到 **第 91 名**；
- 问 `"法国的首都是"` → `'东京'`（id=`107513`）排在 **第 190 名**。  
这说明模型内部并不是简单把所有“知名首都”一视同仁，而是真正根据前面的主语（“法国” vs “日本”）精准激活了对应的知识！

---

## 七、新手写代码思维复盘（今天问到的高频痛点）

### 1. 什么时候写函数（`def`）？
- **口诀**：**永远先写死参数跑通，再封装成 `def`！**
- 一开始别急着写 `def`，在 Cell 里写死 `temperature = 1.0` 跑通、确认打印对了；当你发现“我想换 5 组参数反复跑，不想把 20 行代码复制 5 遍”时，再在最上面加 `def 函数名(会变的参数):`，把代码全选按 `Tab` 缩进进去即可。

### 2. 什么时候写循环（`for`）？
- **对整个词表（15 万个数）做数学计算**：**不要写 `for`**，全部用 PyTorch 张量运算一行搞定（又快又简洁）。
- **逐行打印前 10 名候选 / 连续生成 5 次看随机性**：**要写 `for`**。
- **放循环外 vs 放循环内的铁律**：
  - 不变的准备工作（`prompt`、`inputs`、`input_len`）→ 放循环**外面**（只做 1 次）；
  - 每次要重新随机抽样的（`model.generate`、切片、`decode`、`print`）→ 放循环**里面**。

### 3. 通用变量命名规律（`snake_case`）
- **复数** = 一整组 / 全词表：`input_ids`、`logits`、`probs`、`top_ids`、`top_probs`
- **单数** = `for` 循环里的当前这一项：`token_id`、`prob`、`token_str`
- **后缀表明类型**：布尔判断用 `_mask`（`top_k_mask`, `remove_mask`），长度用 `_len`（`input_len`），数量用 `_count`（`valid_count`），顺序编号用 `_idx`（`run_idx`）。

---

## 八、超值踩坑复盘：你 Colab 里藏着的 3 个真实小 Bug！

今天你把最难的 PyTorch 过滤算法全都自己写对了，但在细节上藏着 2 个特别经典的“不报错却悄悄改结果”的 Bug，记下来以后能少踩无数坑！

### 🐞 Bug 1（任务 3 / Cell 12）：为什么 10 行概率全都打印了 `1.326098...`？
- **你写的原代码**：
  ```python
  for token_id, probs in zip(top_ids.tolist(), top_probs.tolist()):
      token_str = tokenizer.decode([token_id])
      bar = " " * int(prob * 30)
      print(token_id, repr(token_str), prob * 100, bar)
  ```
- **真相破案**：
  1. `for` 循环头里你写的是 **`probs`**（带 `s`），下面用的却是 **`prob`**（没 `s`）！
  2. 为什么 Python 没报 `NameError`？因为 **Colab 所有 Cell 共享同一份内存变量**！你上一个 Cell（任务 2）跑完后，循环变量 `prob` 残留在内存里，它的最后一个值正好是第 10 名 `'\n'` 的概率 `0.01326`（`1.326%`）——于是任务 3 的 10 行全都打印了上一个 Cell 遗留的旧数字！
  3. 另外 `bar = " " * ...` 打的是空格，肉眼看不见；换成 `"█" * int(prob * 30)` 就能看到漂亮的柱状图了。
- **修正**：把 `for` 头里的 `probs` 改成 `prob`，把 `" "` 改成 `"█"`。

### 🐞 Bug 2（任务 4 / Cell 13）：为什么生成的诗开头总冒出 `user` / `system` / `Superintendent` / `router`？
- **你写的原代码**：
  ```python
  formatted_prompt = tokenizer.apply_chat_template(
      messages,
      tokenize=False,
      add_generation_promt=True  # <-- 少了字母 p！
  )
  ```
- **真相破案**：
  - 正确参数名是 `add_generation_prompt=True`（多了一个 `p`）。
  - 因为这个函数会静默忽略不认识的额外参数，所以它压根没在末尾补上 `<|im_start|>assistant\n`！
  - 模型看到用户说完话（`<|im_end|>\n`），但不知道接下来轮到谁发言，只好**自己瞎猜一个角色名**：低温 `T=0.2` 时猜常见角色 `user` / `system`；高温 `T=1.5` 时直接放飞猜出 `Superintendent`、`router`、`sys`——反而歪打正着帮你验证了高温度有多容易“发散”！
- **修正**：改成 `add_generation_prompt=True`，立刻就能干干净净只输出诗句。

### 💡 小贴士（Colab 运行时与硬编码）
1. 你后面重跑 Cell 1 时输出了 `cpu`（最早是 `cuda:0`），说明 Colab 空闲超时自动断开了 GPU。觉得 `generate` 慢时，点右上角 **代码执行程序 → 更改运行时类型 → T4 GPU** 即可。
2. 前面追踪 `'巴黎'` 时写的 `pairs_id = 106004`（小拼写 `paris_id`），以后推荐直接用 `paris_id = tokenizer.encode("巴黎", add_special_tokens=False)[0]` 动态查，不用背数字。

---

## 九、第 1 周验收题：标准口述版答案

> **验收问题：调高 `temperature`，为什么模型输出会更随机？**

### 30 秒口述版（复习时直接背这段因果链）
> 在模型算出每个候选词的原始打分 `logits` 后，采样前会先除以温度 `T` 再做 `softmax`（即 $\text{softmax}(z_i / T)$）。  
> 1. **数值层面**：调高 `T`，会把所有候选词之间的**打分差距等比例压缩变小**；  
> 2. **分布层面**：经过 `softmax` 的指数运算和归一化后，原本排名靠前的高分词概率被削低，排名靠后的长尾词概率被抬高，整个**概率分布变得更平缓**（不确定性/熵变大）；  
> 3. **采样层面**：下一步按这个更平缓的概率分布做随机抽样（`do_sample=True`）时，冷门词被抽中的机会大幅增加，因此每次生成的结果变化更大、输出看起来更随机（`T` 过高时甚至会出现不通顺或胡言乱语）。

### 一句话生活比喻版
> 调高 `temperature` 就像把“实力悬殊的抽奖转盘”拉平——第一名不再垄断面积，后排冷门词也分到了更多面积，指针自然更容易转到五花八门的词上。

---

## 十、附：修复完小 Bug 的干净版观察器参考（复习对照用）

```python
def observe_next_token(text, temperature=1.0, top_k=50, top_p=1.0, show_n=10):
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :].float()

    # 1. Temperature 缩放
    scaled_logits = logits / temperature

    # 2. Top-k 截断
    if top_k is not None and top_k > 0:
        kth_value = torch.topk(scaled_logits, top_k).values[-1]
        top_k_mask = scaled_logits < kth_value
        scaled_logits = scaled_logits.masked_fill(top_k_mask, float("-inf"))

    # 3. Top-p (Nucleus) 截断
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        filtered_logits = torch.full_like(scaled_logits, float("-inf"))
        scaled_logits = filtered_logits.scatter_(0, sorted_indices, sorted_logits)

    # 4. 最终概率与展示
    final_probs = torch.softmax(scaled_logits, dim=-1)
    valid_count = (final_probs > 0).sum().item()
    display_k = min(show_n, valid_count)
    top_probs, top_ids = torch.topk(final_probs, k=display_k)

    print(f"输入: {text!r} | T={temperature}, top_k={top_k}, top_p={top_p} | 有效候选: {valid_count}")
    for token_id, prob in zip(top_ids.tolist(), top_probs.tolist()):
        token_str = tokenizer.decode([token_id])
        bar = "█" * int(prob * 30)
        print(f"  {token_id:<8d} {repr(token_str):<10s} {prob*100:6.2f}%  {bar}")
```
