# 基于图结构与空间路由的细粒度面部动作单元表情生成方法

作者：TODO  
单位：TODO  
联系方式：TODO

## 摘要

近年来，基于扩散模型的人脸图像生成方法在图像质量和文本一致性方面取得了显著进展。然而，在面部表情生成任务中，如何实现局部、连续且可解释的细粒度控制仍然具有挑战。现有文本到图像模型通常依赖自然语言描述表情，难以精确表达不同面部肌肉运动的强度变化；而基于动作单元（Action Units, AUs）的控制方式虽然具有更强的解释性，但仍面临 AU 间关系建模不足、表情影响区域过于全局、组合表情控制不稳定等问题。FineFace 将 AU 强度作为条件信号引入 Stable Diffusion，并通过 AU Encoder 与 AU-Adapter 实现细粒度表情控制，为 AU 条件表情生成提供了有效框架。然而，其 AU 表示最终被压缩为单个全局 token，难以显式建模多个 AU 之间的结构关系，也难以对不同 AU 的局部作用区域进行选择性调制。

针对上述问题，本文提出一种基于图结构与空间路由的细粒度 AU 表情生成方法。首先，本文将原始单 token AU 表示扩展为图结构多 token 表示，将 12 个 AU 视为图节点，通过面部解剖先验和共激活关系建模 AU 间依赖，并保留原始 AU 强度残差以增强连续强度表达。其次，本文设计了解剖先验引导的空间路由 AU-Adapter，在 U-Net cross-attention 层中结合 query-dependent gate 与 AU 解剖区域先验，使 AU 条件不再以全局广播方式注入，而是在更符合面部肌肉分布的区域产生影响。实验沿用 FineFace 风格的评测协议，在 Individual AU 和 Combination AU 两种设置下评估 AU 控制准确性与身份/外观一致性。结果表明，空间路由模块能够提升 CLIP-I 一致性，而图结构多 token AU 编码器在组合 AU 控制上取得更低的 AU MSE，说明结构化 AU 表达更适合复杂表情组合生成。

关键词：面部表情生成；动作单元；扩散模型；图结构编码；空间注意力；细粒度控制

## 1 引言

人脸表情是人类情感表达和社会交互中最重要的视觉信号之一。随着大规模文本到图像扩散模型的发展，用户已经能够通过自然语言提示词生成高质量的人脸图像。然而，对于面部表情这一高度局部、连续且细粒度的视觉属性，仅依赖文本描述仍存在明显不足。一方面，诸如“微笑”“惊讶”“悲伤”等情绪词通常对应多个面部肌肉运动的组合，语义粒度较粗，难以表达局部肌肉动作的强度变化；另一方面，文本到图像模型对表情描述的响应常常不稳定，容易生成夸张或模板化表情，并可能破坏人物身份和外观一致性。

面部动作编码系统（Facial Action Coding System, FACS）将表情分解为若干动作单元（Action Units, AUs），每个 AU 对应特定面部肌肉运动，例如 AU12 表示嘴角上扬，AU4 表示眉毛下压，AU25 表示嘴唇分开。相比自然语言情绪标签，AU 具有更强的可解释性、局部性和连续强度表达能力，因此非常适合用于细粒度表情生成。近年来，围绕 AU 强度编辑和表情生成的研究逐渐增多。AUEditNet 关注给定人脸图像中的 AU 强度操控，并通过双分支结构实现身份和属性的隐式解耦；C2A2 将 canonical emotion、compound emotion、AU 和 arousal-valence 统一到可解释情绪表示中，用于连续表情生成；个性化人脸生成工作则进一步关注身份与表情的同时控制。这些研究共同说明，面部表情生成已经从粗粒度情绪类别控制走向更细粒度、更可解释、更可组合的控制范式。

FineFace 是与本文最直接相关的工作。该方法将 AU 作为 Stable Diffusion 的条件输入，通过 AU Encoder 生成 AU embedding，并在 U-Net cross-attention 中引入额外 AU-Adapter 分支，从而实现局部表情生成控制。FineFace 的重要贡献在于，它将 AU 从传统人脸分析任务引入文本到图像生成框架，使用户可以通过连续 AU 强度控制面部表情。然而，在其公开实现中，12 维 AU 强度最终被编码为单个全局 AU token。这样的设计虽然简洁有效，但也带来两个限制。第一，多个 AU 之间存在明显的解剖关联和共激活关系，例如眼周 AU、眉部 AU 和口周 AU 往往以组合方式共同形成复杂表情；单 token 表示难以显式区分和建模不同 AU 的结构关系。第二，不同 AU 的作用区域具有明显局部性，例如眉部 AU 主要影响上脸区域，嘴部 AU 主要影响下脸区域；直接将 AU attention 输出全局加到 hidden states 上，可能使局部表情控制扩散到不相关区域，进而影响身份和外观一致性。

为了解决上述问题，本文在 FineFace 框架基础上提出 Graph-Structured Spatial AU-Adapter。该方法包含两个核心设计。第一，本文提出图结构多 token AU 编码器，将 12 个 AU 显式建模为图节点，利用先验邻接关系进行消息传递，并输出 12 个结构化 AU tokens。相比单一全局 token，多 token 表示可以让 cross-attention 在不同空间位置选择性关注不同 AU，从而更适合表达复杂组合表情。第二，本文提出解剖先验引导的空间路由 AU-Adapter，在 AU attention 注入前生成空间 gate，该 gate 由当前 U-Net attention query 和 AU 解剖先验共同决定，使 AU 条件仅在合理面部区域内更强地作用。由此，本文方法同时回答“由哪些 AU 控制”和“在什么区域控制”两个问题。

本文的主要贡献如下：

1. 提出一种图结构多 token AU 编码器，将原始 12 维 AU 强度建模为具有结构关系的 AU token 集，并通过 raw AU residual 保留连续强度信息。
2. 提出一种解剖先验引导的空间路由 AU-Adapter，将 query-dependent gate 与 AU anatomy prior 结合，使 AU 条件注入从全局广播转向空间选择性调制。
3. 在统一 FineFace 风格评测协议下，对 FineFace baseline、空间路由模型和图结构空间路由模型进行比较，实验表明空间路由更有利于身份/外观一致性，图结构 AU tokens 更有利于组合 AU 控制。

## 2 相关工作

### 2.1 文本到人脸图像生成

扩散模型已经成为文本到图像生成领域的主流框架。Stable Diffusion 等模型通过在潜空间中进行去噪生成，在图像质量、文本一致性和推理效率之间取得了良好平衡。对于人脸生成任务，文本提示词可以控制年龄、性别、发型、服饰、场景和部分表情属性。然而，通用文本到图像模型对面部表情的控制通常依赖自然语言描述，缺少对局部肌肉动作和强度变化的显式建模。

近年来，个性化人脸生成和多属性人脸生成进一步关注身份保持和细粒度属性控制。例如，基于文本引导的多属性嵌入方法尝试将年龄、表情、姿态等属性与视觉语言表示对齐，从而提升人脸个性化生成的可控性。此类方法说明，面部属性生成需要比普通文本 prompt 更细致的条件表达。然而，多属性文本描述仍然难以精确对应 FACS 中的局部肌肉运动。本文关注的不是泛化人脸属性编辑，而是以 AU 强度为核心条件的细粒度表情控制。

### 2.2 面部表情与 AU 控制生成

传统表情生成方法通常以离散情绪类别作为条件，例如 happy、sad、angry 等。离散情绪标签易于理解，但其表达能力有限。同一情绪类别可能对应多种面部动作组合，不同强度的表情也难以通过类别标签细分。AU 提供了一种更细粒度的表示方式，它直接对应面部肌肉运动，可用于描述局部表情结构和强度。

AUEditNet 研究 AU intensity manipulation，目标是在给定人脸图像上调整 AU 强度，并保持身份和其他无关属性稳定。该工作表明，AU 强度是比情绪类别更适合细粒度编辑的控制信号。C2A2 则从统一情绪表示角度出发，将 canonical emotion、compound emotion、AU 和 arousal-valence 等多种情绪表示联系起来，并利用连续数值条件生成细腻表情。这些工作都说明，未来表情生成需要从离散类别控制走向连续、可解释、多维的表达空间。

FineFace 是首个与本文任务高度一致的 AU 条件文本到图像表情生成框架。其方法通过 AU Encoder 将 12 维 AU 条件映射到 Stable Diffusion 的 cross-attention 空间，并使用 AU-Adapter 在 U-Net 中注入 AU 信息。本文沿用 FineFace 的问题设定和数据构建方式，但进一步改进 AU 条件的结构表达和空间注入机制。

### 2.3 身份与表情解耦

在人脸生成任务中，表情控制往往与身份保持存在冲突。强表情可能改变脸型、嘴部形状、眼周结构甚至局部纹理，从而导致生成图像在身份或外观上发生漂移。近期关于 identity-expression control 的研究尝试同时控制人物身份和表情，例如通过身份编码器、表情编码器和扩散模型条件融合实现个性化人脸生成。这类工作关注的是身份参考图和表情参考之间的解耦，通常不以 AU 数值作为主要控制接口。

本文与这些工作的目标有所不同。本文不引入额外身份参考图，而是在文本到图像 AU 控制场景中，通过更合理的 AU 空间路由减少不必要区域的扰动。换言之，本文并不直接解决身份重建问题，而是尝试让表情条件更加局部、结构化，从而间接提升外观一致性。

### 2.4 可解释情绪表示

可解释情绪表示是表情生成中的重要方向。自然语言情绪描述虽然易于使用，但其内部含义模糊，难以被模型稳定映射到局部面部动作。AU 表示则具有明确解剖意义，可以为模型提供更直接的控制信号。C2A2 等工作进一步说明，情绪可以在多个表示空间之间转换，包括 canonical emotion、compound emotion、AU 和 arousal-valence。本文采用 AU 作为核心控制空间，重点研究如何在扩散模型中更有效地注入 AU 条件。

## 3 方法

### 3.1 问题定义

给定文本提示词 \(p\) 和 12 维 AU 强度向量 \(y \in \mathbb{R}^{12}\)，目标是生成图像 \(x = G(p, y)\)，使图像同时满足以下要求：第一，图像内容与文本提示词一致；第二，人物面部表情符合目标 AU 强度；第三，在加入 AU 条件后，人物身份、外观和整体构图尽可能保持稳定。

本文使用的 AU 集合与 FineFace 保持一致：

\[
\mathcal{A} = \{AU1, AU2, AU4, AU5, AU6, AU9, AU12, AU15, AU17, AU20, AU25, AU26\}.
\]

其中，Individual 设置每次仅激活一个 AU，并设置多个强度等级；Combination 设置同时激活多个 AU，用于评估复杂表情组合控制能力。

### 3.2 FineFace Baseline

FineFace 在 Stable Diffusion 的 U-Net cross-attention 层中增加 AU-Adapter 分支。给定 AU 向量 \(y\)，AU Encoder 将其编码为 AU embedding \(e_{au}\)，随后在 attention processor 中生成额外的 key 和 value：

\[
K_{au} = W_k^{au} e_{au}, \quad V_{au} = W_v^{au} e_{au}.
\]

AU attention 输出被加到原始 hidden states 上：

\[
h' = h + \lambda \cdot \text{Attn}(Q, K_{au}, V_{au}),
\]

其中 \(Q\) 来自当前 U-Net hidden states，\(\lambda\) 为 AU scale。该设计有效地将 AU 条件引入扩散模型，但在公开实现中 \(e_{au}\) 最终为单个 token。因此，所有 AU 信息被压缩到同一个全局表示中，不同 AU 间的结构关系和不同 AU 的空间作用区域并未被显式建模。

### 3.3 图结构多 token AU 编码器

为增强 AU 条件的结构表达能力，本文将 12 个 AU 视为图节点，每个 AU 对应一个节点 token。对于第 \(i\) 个 AU，节点初始表示由两部分组成：

\[
h_i^{0} = E_i + W_y y_i,
\]

其中 \(E_i\) 是 AU id embedding，\(y_i\) 为该 AU 的强度值，\(W_y\) 为强度投影层。该设计保留了 raw AU residual，使连续强度信息能够直接进入节点表示。

随后，本文构建 AU 先验图 \(G=(V,E)\)。图中节点为 12 个 AU，边表示 AU 之间的解剖邻近关系或常见共激活关系。例如，眉部 AU 之间、眼周 AU 之间、口周 AU 之间具有更强关联。对于节点特征矩阵 \(H^l\)，一层图传播可写为：

\[
H^{l+1} = \sigma(\hat{A}H^lW_g^l),
\]

其中 \(\hat{A}\) 为归一化后的 AU 邻接矩阵，\(W_g^l\) 为可学习参数，\(\sigma\) 为非线性激活函数。经过图传播后，AU Encoder 输出：

\[
E_{graph} = [h_1, h_2, \ldots, h_{12}] \in \mathbb{R}^{12 \times d}.
\]

与 FineFace 的单 token AU 表示相比，图结构多 token 表示具有两个优势。第一，不同 AU 保留独立 token，使 cross-attention 能够选择性关注某个或某组 AU；第二，图传播显式引入 AU 关系，使组合 AU 表情更容易被建模。

### 3.4 解剖先验引导的空间路由 AU-Adapter

不同 AU 对应不同面部区域。例如 AU1、AU2、AU4 主要影响眉部和上脸区域，AU6 主要影响眼周和面颊区域，AU12、AU15、AU17、AU20、AU25、AU26 更多影响口周和下脸区域。因此，AU 条件不应以同样强度作用于整张图像，而应根据其解剖意义进行空间选择性注入。

本文在 AU attention 输出之前引入空间 gate：

\[
G = \sigma(\text{QueryGate}(Q) + \text{AnatomyPrior}(y)),
\]

其中 \(\text{QueryGate}(Q)\) 从当前 attention query 中预测动态空间响应，\(\text{AnatomyPrior}(y)\) 根据激活 AU 的解剖区域生成先验 mask。最终 AU-Adapter 更新为：

\[
h' = h + \lambda \cdot G \odot \text{Attn}(Q, K_{au}, V_{au}).
\]

该设计使 AU attention 的注入强度同时受到当前生成状态和 AU 解剖先验约束。直观上，模型可以在口周区域更强地注入 AU12 或 AU25 信息，在眉眼区域更强地注入 AU1 或 AU4 信息，从而减少不相关区域的扰动。

图 1 展示了本文方法的整体结构。

![图 1：基于图结构与空间路由的 AU-Adapter 总体框架](paper_figures/graph_spatial_au_adapter_model_diagram_v3.png)

### 3.5 训练与推理

本文沿用 FineFace 的训练范式，在 Stable Diffusion U-Net 中训练 AU-Adapter、LoRA 参数和 AU Encoder。文本条件仍由原始文本编码器提供，AU 条件由本文提出的图结构 AU Encoder 提供。训练目标为扩散模型常用的噪声预测损失：

\[
\mathcal{L}_{diff} = \mathbb{E}_{x_t, t, \epsilon, p, y}\left[\|\epsilon - \epsilon_\theta(x_t, t, c_p, c_y)\|_2^2\right],
\]

其中 \(c_p\) 表示文本条件，\(c_y\) 表示 AU 条件。推理阶段，用户输入文本提示词和 AU 强度字典，模型先生成 neutral 图，再在相同 prompt 下生成 AU-conditioned 图，用于计算身份/外观一致性指标。

## 4 实验设置

### 4.1 数据集

本文沿用 FineFace 的数据构建思路，使用 DISFA 与 AffectNet 数据进行训练。DISFA 提供面部 AU 强度标注，适合学习连续 AU 控制；AffectNet 提供更大规模的人脸表情图像，有助于提升生成模型在人脸外观和表情多样性上的泛化能力。训练数据路径、预处理方式和标注格式与 FineFace 公开实现保持一致。

TODO：在最终稿中补充更准确的数据规模、样本数、训练/验证划分和预处理细节。

### 4.2 对比方法

本文计划在主表中比较以下方法：

1. SD：原始 Stable Diffusion baseline。该方法不引入 AU-Adapter，而是将 AU 条件转写为文本描述后拼接到 prompt 中。该结果后续补充。
2. DB：DreamBooth-style baseline。该方法沿用 FineFace 中的 DB 对比思路，通过微调扩散模型增强条件响应。该结果后续补充。
3. FineFace baseline：原始 FineFace 风格模型，使用单 token AU Encoder 与 AU-Adapter。
4. Stage1：在 FineFace baseline 上加入 anatomy-prior spatial routing AU-Adapter，但仍使用单 token AU 表示。
5. Stage2：完整模型，使用 graph-structured 12 AU tokens、raw AU residual 与 spatial routing AU-Adapter。

需要强调的是，SD 和 DB 的最终结果不直接引用 FineFace 原论文数值，而将在本文统一评测协议下重新运行，以保证比较公平。

### 4.3 评测协议

本文采用 FineFace 风格评测协议，并使用固定的 15 条 handcrafted prompts。每条 prompt 均描述正脸、居中、studio headshot 的人脸图像，以减少遮挡、黑白风格、极端构图等因素对 AU 检测器和 CLIP-I 的干扰。

Individual 设置包含 12 个 AU，每个 AU 使用 5 个强度等级，共生成：

\[
15 \times 12 \times 5 = 900
\]

张 AU-conditioned 图像。

Combination 设置从训练数据标签中采样 50 组组合 AU 条件，共生成：

\[
15 \times 50 = 750
\]

张 AU-conditioned 图像。

因此，每个模型共评估 1650 张条件图。本文已有三组模型的 AU 评估成功率均为 1650/1650。

### 4.4 评测指标

主表仅使用以下四个指标：

1. Individual AU MSE：单 AU 设置下生成图像预测 AU 强度与目标 AU 强度的均方误差，越低越好。
2. Individual CLIP-I：单 AU 设置下 AU-conditioned 图与 neutral 图之间的 CLIP image-image 相似度，越高越好。
3. Combination AU MSE：组合 AU 设置下生成图像预测 AU 强度与目标 AU 强度的均方误差，越低越好。
4. Combination CLIP-I：组合 AU 设置下 AU-conditioned 图与 neutral 图之间的 CLIP image-image 相似度，越高越好。

本文脚本中的 AU MSE 定义为：

\[
\text{AU MSE} = \frac{1}{12}\sum_{i=1}^{12}(\hat{y}_i - y_i)^2,
\]

其中 \(y_i\) 为目标 AU 强度，\(\hat{y}_i\) 为 AU 识别器预测强度。CLIP-I 则为 neutral 图和 AU-conditioned 图的 CLIP 图像特征余弦相似度。

## 5 实验结果与分析

### 5.1 主结果

表 1 给出了在统一评测协议下的主结果。SD 和 DB 的结果目前暂缺，后续将在同一测试脚本下补充。已有结果表明，FineFace baseline 在 Individual AU MSE 上表现最好，说明单 token AU 表示对于孤立 AU 控制仍然有效。Stage1 获得最高的 Individual CLIP-I，说明空间路由机制有助于保持 neutral 图和 AU-conditioned 图之间的外观一致性。Stage2 在 Combination AU MSE 上明显优于 FineFace baseline 和 Stage1，说明图结构多 token AU 编码器更适合复杂 AU 组合控制。

表 1：统一评测协议下的主结果。AU MSE 越低越好，CLIP-I 越高越好。

| 方法 | Individual AU MSE ↓ | Individual CLIP-I ↑ | Combination AU MSE ↓ | Combination CLIP-I ↑ |
|---|---:|---:|---:|---:|
| SD | TODO | TODO | TODO | TODO |
| DB | TODO | TODO | TODO | TODO |
| FineFace baseline | 0.8011 | 0.9046 | 0.8118 | 0.9021 |
| Stage1: + Spatial Routing | 0.8831 | **0.9239** | 0.8509 | 0.8777 |
| Stage2: + Graph AU Tokens + Spatial Routing | 0.8969 | 0.8621 | **0.7024** | 0.8185 |

### 5.2 Individual AU 控制分析

在 Individual 设置下，FineFace baseline 的 AU MSE 为 0.8011，优于 Stage1 和 Stage2。这一结果说明，在单个 AU 激活时，FineFace 的单 token AU 表示已经能够有效表达目标强度。由于单 AU 条件较简单，将所有 AU 信息压缩为一个全局 token 并不一定会造成明显损失，反而可能带来更稳定的强度拟合。

Stage1 的 Individual AU MSE 略高于 baseline，但 CLIP-I 从 0.9046 提升至 0.9239。这表明空间路由模块并非主要提升单 AU 强度拟合，而是减少了 AU 条件对无关区域的扰动，使生成图像在外观和身份上更接近 neutral 图。对于需要保持人物一致性的应用场景，Stage1 的收益具有实际意义。

Stage2 在 Individual 设置下的 AU MSE 和 CLIP-I 均不占优。这说明图结构多 token AU 编码器在简单单 AU 控制中可能引入更复杂的条件交互，使模型在单一 AU 强度拟合上不如 baseline 直接。该现象也提示，复杂结构并不一定对所有评测设置都有收益，其优势更可能体现在组合 AU 场景中。

### 5.3 Combination AU 控制分析

在 Combination 设置下，Stage2 的 AU MSE 为 0.7024，明显低于 FineFace baseline 的 0.8118 和 Stage1 的 0.8509。这是本文最核心的实验结果。组合 AU 控制比单 AU 控制更困难，因为多个 AU 之间存在相互促进、相互抑制或区域重叠关系。例如，嘴部 AU 与眼周 AU 共同出现时，模型需要同时控制上脸和下脸区域；眉部 AU 与嘴部 AU 组合时，模型需要避免局部表情互相污染。

FineFace baseline 使用单个全局 AU token，难以区分不同 AU 在组合表情中的独立贡献。Stage2 将 12 个 AU 显式拆分为多个节点 token，并通过图结构传播建模 AU 间关系，使 AU attention 能够在不同空间位置选择不同 AU 信息。因此，Stage2 在组合 AU 上取得更低 AU MSE 是符合方法设计预期的。

同时，Stage2 的 Combination CLIP-I 为 0.8185，低于 baseline 的 0.9021。这说明更强的组合 AU 控制能力带来了一定身份/外观一致性代价。本文不将这一现象解释为完全负面结果，而是认为它揭示了表情可控性与身份保持之间的 trade-off。在生成强组合表情时，面部几何和局部纹理变化更大，CLIP-I 下降是可以理解的。后续工作可以进一步研究如何在图结构 AU 控制和身份保持之间取得更好平衡。

### 5.4 模块消融分析

从 FineFace baseline 到 Stage1，再到 Stage2，可以观察到两个模块的作用边界较为清晰。

第一，spatial routing 主要改善外观一致性。Stage1 在 Individual CLIP-I 上达到 0.9239，是三组已有模型中最高的。这说明通过 query-dependent gate 和 anatomy prior 限制 AU 注入区域，可以减少对身份相关区域或背景区域的无关扰动。

第二，graph AU tokens 主要改善组合 AU 控制。Stage2 在 Combination AU MSE 上达到 0.7024，是三组已有模型中最低的。这说明将 AU 表示从单 token 扩展为结构化多 token 后，模型在处理复杂 AU 组合时具有更强表达能力。

第三，两个模块并非简单叠加后在所有指标上同时提升。Stage2 的 CLIP-I 下降说明，增强可控性可能扩大面部局部变化，从而降低与 neutral 图的整体相似度。因此，本文结论不是“完整模型全面优于 baseline”，而是“不同结构模块对应不同能力提升”：空间路由提升一致性，图结构 AU 编码提升组合控制。

### 5.5 可视化对比

TODO：在此处插入可视化对比图。建议图 2 展示同一 prompt 下 SD、DB、FineFace baseline、Stage1、Stage2 的横向结果。每一行对应一种 AU 条件，每一列对应一种方法。优先选择组合 AU 条件，例如 AU12+AU25、AU1+AU12、AU4+AU15+AU17 等。

图 2：不同方法在组合 AU 条件下的生成结果对比。TODO。

TODO：在此处补充对图 2 的分析。建议重点说明 SD 是否无法精确响应 AU 文本，DB 是否出现过拟合或表情夸张，FineFace baseline 是否能生成基本表情，Stage1 是否更稳定，Stage2 是否更符合组合 AU 条件。

### 5.6 强度连续性可视化

TODO：在此处插入 AU 强度连续变化图。建议选择 AU12 或 AU25，展示 intensity 从 0 到 5 的连续变化。该图可沿用 FineFace 论文中的展示思路，用于证明模型不仅能生成某种表情，还能响应连续强度变化。

图 3：单 AU 强度连续控制结果。TODO。

## 6 讨论

本文实验结果体现出一个重要现象：细粒度 AU 表情生成并不是单一指标优化问题，而是 AU 控制准确性、组合表达能力和身份/外观一致性之间的平衡问题。FineFace baseline 在 Individual AU MSE 上表现最好，说明其单 token AU 表示对简单条件足够有效；Stage1 在 CLIP-I 上表现更好，说明空间约束对于减少不必要扰动有帮助；Stage2 在 Combination AU MSE 上表现最好，说明结构化 AU 表达对于复杂组合表情更有价值。

这一结果也提示，在实际应用中，不同模型版本可以对应不同使用场景。如果用户需要对单个 AU 进行稳定控制，FineFace baseline 仍然是强基线；如果用户更关注身份保持和轻微表情编辑，Stage1 更合适；如果用户需要生成复杂组合表情，Stage2 更具优势。本文方法的价值在于，它揭示并验证了 AU 条件建模中的两个关键因素：结构关系和空间作用区域。

本文仍存在一些不足。首先，SD 和 DB 的统一重跑结果尚未补充，当前主表外部基线仍为空位。其次，本文使用 CLIP-I 衡量 neutral 图与 AU-conditioned 图之间的一致性，该指标能够反映整体视觉相似度，但并不等价于严格身份识别指标。第三，本文的 anatomy prior 仍然较为粗粒度，主要基于上脸、眼周、鼻部、口周和下脸区域划分，未来可以引入更精细的人脸解析或 landmark-based mask。最后，图结构 AU 邻接关系目前依赖先验构建，后续可以探索从数据中学习动态 AU 图结构。

## 7 结论

本文提出了一种基于图结构与空间路由的细粒度面部动作单元表情生成方法。针对 FineFace 中单 token AU 表示缺少结构关系建模和空间选择性注入的问题，本文设计了 graph-structured multi-token AU encoder 和 anatomy-prior spatial routing AU-Adapter。前者将 12 个 AU 建模为结构化节点 token，并通过 raw AU residual 保留连续强度信息；后者结合 query-dependent gate 与 AU 解剖先验，使 AU attention 在更合理的面部区域内发挥作用。

在统一 FineFace 风格评测协议下，实验表明 Stage1 在 Individual CLIP-I 上取得最佳结果，说明空间路由有助于提升身份/外观一致性；Stage2 在 Combination AU MSE 上取得最佳结果，说明图结构 AU tokens 更适合复杂组合 AU 控制。本文没有将结果表述为对 FineFace 的全面超越，而是强调不同模块对不同能力的提升作用。未来工作将进一步补充 SD 和 DB 外部基线结果，完善可视化对比，并探索更精细的空间先验和动态 AU 图结构。

## 参考文献

[1] Tuomas Varanka, Huai-Qian Khor, Yante Li, Mengting Wei, Hanwei Kung, Nicu Sebe, Guoying Zhao. Towards Localized Fine-Grained Control for Facial Expression Generation. arXiv:2407.20175, 2024.  
本地文件：`D:\code\codex-workspace\Varanka 等 - 2024 - Towards Localized Fine-Grained Control for Facial Expression Generation.pdf`

[2] Shiwei Jin, Zhen Wang, Lei Wang, Peng Liu, Ning Bi, Truong Nguyen. AUEditNet: Dual-Branch Facial Action Unit Intensity Manipulation with Implicit Disentanglement. CVPR, 2024.

[3] Reni Paskaleva, Mykyta Holubakha, Andela Ilic, Saman Motamed, Luc Van Gool, Danda Paudel. A Unified and Interpretable Emotion Representation and Expression Generation. CVPR, 2024.

[4] Renshuai Liu, Bowen Ma, Wei Zhang, Zhipeng Hu, Changjie Fan, Tangjie Lv, Yu Ding, Xuan Cheng. Towards a Simultaneous and Granular Identity-Expression Control in Personalized Face Generation. CVPR, 2024.

[5] Jing Dong, Ping Xu, Qiang Zhang, Hui Fang, Gerald Schaefer, Rui Liu, Pengfei Yi, Xiaoyong Fang. Fine-grained face personalisation using a text-guided multi-attribute embedded diffusion model. Expert Systems with Applications, 2026.

[6] TODO：补充 Stable Diffusion 原始论文引用。

[7] TODO：补充 DreamBooth 原始论文引用。

[8] TODO：补充 DISFA 和 AffectNet 数据集引用。

## 附录 A：当前实验配置记录

本文当前已有结果均使用以下配置：

| 项目 | 设置 |
|---|---|
| Base model | Manojb/stable-diffusion-2-1-base |
| Checkpoint | 20000 steps |
| Prompt file | prompts_handcrafted_clean_v2.txt |
| Number of prompts | 15 |
| Inference steps | 50 |
| Guidance scale | 7.5 |
| AU scale | 1.0 |
| Individual samples | 900 |
| Combination samples | 750 |
| Total conditional samples per model | 1650 |
| AU metric success count | 1650 |
| AU metric failure count | 0 |

## 附录 B：后续待补清单

1. 补充 SD baseline 统一测试结果。
2. 补充 DB baseline 统一测试结果。
3. 插入生成结果横向可视化图。
4. 插入单 AU 强度连续控制图。
5. 补充数据集规模、训练细节和硬件配置。
6. 将参考文献统一改成目标期刊或会议格式。
