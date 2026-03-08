# Ultralytics 双模态改进模块说明

本文档汇总 **ultralytics** 目录下与双模态融合相关的所有改进模块，**按模块分节介绍**，便于选型与 YAML 配置。每个模块均给出**类名**、**文件**、**原理**、**论文/年份**（若可查）与**适用场景**。

---

## 总览

本目录内双模态相关改进按用途分为四类：

| 类别 | 说明 |
|------|------|
| **1. 可见光-红外专用** | 面向 RGB-IR / 可见光-红外检测的融合模块，双流输入输出或双流→单路。 |
| **2. 多源/多模态通用** | 适用于多源遥感、多模态图像等的交叉融合与注意力模块。 |
| **3. 框架级与门控融合** | 通用 RGB+X 数据路由、主-副模态门控等工程化组件。 |
| **4. 其他可参与双输入的模块** | 原论文未必针对双模态，但接口支持双输入，可与双路特征配合使用。 |

```mermaid
flowchart LR
  subgraph visir [可见光-红外专用]
    FreDFT[FreDFT]
    CTF[CTF]
    UniRGB[UniRGB_IR]
    DEYOLO[DEYOLO]
    UAMFDet[UAMFDet]
  end
  subgraph multi [多源/多模态通用]
    CFFormer[CFFormer/FCM]
    CAM[CAM]
    NiN[NiNfusion]
    MROD[MROD-YOLO]
    MSIA[MSIA/MCA]
    UMIS[UMIS-YOLO]
    MSAA[FusionConvMSAA]
    EDFFN[EDFFN]
  end
  subgraph frame [框架级]
    MCF[MCFGatedFusion]
    MM[MultiModalRouter]
  end
  subgraph other [其他]
    GCBAM[GCBAM]
    YOLORD[DConv/YOLO-RD]
  end
  visir --> backbone
  multi --> backbone
  frame --> backbone[Backbone/Neck]
  other --> backbone
```

---

## 1. 可见光-红外（Visible-Infrared / RGB-IR）专用

### 1.1 FreDFT

- **类名**：`LFEM`、`NLFEM`、`FDFTM`
- **文件**：`nn/modules/fusion/fredft.py`
- **原理**：FreDFT 为可见光-红外检测的频域融合 Transformer，包含三个特征融合子模块。**LFEM**（局部特征增强模块）：对 RGB/IR 双流分别做 CBS、空洞卷积、可变形卷积、深度卷积等多分支处理，Concat 后 channel shuffle，再 1×1 压缩并残差相加，输出仍为双流。**NLFEM**（跨模态全局建模 / CGMM）：双流各自 1×1 卷积后，用 Key/Value 做跨模态交互（RGB 用 IR 的 value、IR 用 RGB 的 value），结合 avg/max 池化与 LayerNorm、门控，输出双流并残差相加。**FDFTM**（频域特征聚合）：内部包含 **FDCA**（频域 Q/K 做 FFT 相乘、irfft 后与另一路 V 相乘）和 **FDFFN**（多尺度 DWConv + FFT chunk/cat/irfft），对双流先注意力再 FFN，最后 Concat 双流经 1×1 卷积与 ReLU 得到单路融合特征。
- **年份/来源**：移植自 FreDFT-main；FreDFT 为可见光-红外 Frequency Domain Fusion Transformer，约 2024/2025。
- **输入/输出与 YAML**：LFEM 输入 `[rgb_fea, ir_fea]`，输出 `[new_rgb, new_ir]`，YAML 示例 `[[4,14], 1, LFEM, [256]]`（两路通道数需一致）。NLFEM 输入/输出同上，单路索引如 `[20, 1, NLFEM, [256]]`。FDFTM 输入 `[rgb_fea, ir_fea]`，输出单路，示例 `[21, 1, FDFTM, [256]]`。**C2f_LFEM**（见 `nn/extraction/c2f_variants.py`）：集成 LFEM 的 C2f 变体，可在 backbone 中替代 C2f 使用，实现双流局部特征增强。
- **适用场景**：可见光-红外目标检测（如 FLIR、LLVIP 等数据集）；双流 backbone 中 P3/P4/P5 多尺度特征融合；需要局部增强 + 全局跨模态建模 + 频域聚合的端到端 RGB-IR 检测/分割。

---

### 1.2 CTF（Cross-Transformer Fusion）

- **类名**：`CrossTransformerFusion`、`MultiHeadCrossAttention`
- **文件**：`nn/modules/fusion/ctf.py`
- **原理**：图-图跨模态 Transformer。可见光与红外各自有独立的 Q/K/V 投影；计算时 **Q_vis×K_inf^T**、**Q_inf×K_vis^T** 做交叉注意力，即每路用本路 Q 去关注另一路 K/V，实现双向跨模态交互。输出双路特征再通过 Concat 或后续层融合。
- **年份/来源**：代码内无年份；设计为可见光-红外双流。
- **输入/输出**：双路 `[B,C,H,W]` 输入，可输出双路或 Concat 后的单路，依封装而定。
- **适用场景**：可见光-红外双流检测中需要全局交叉注意力的融合层；图-图跨模态 Transformer 编码；对计算量有一定容忍度的 RGB-IR 特征交互。

---

### 1.3 UniRGB_IR

- **类名**：`SpatialPriorModuleLite`、`ConvMixFusion`、`ScalarGate`、`ChannelGate`、`ncc`
- **文件**：`nn/modules/fusion/UniRGB_IR.py`
- **原理**：**SpatialPriorModuleLite**：IR 侧轻量 CNN 金字塔，stem 加多级下采样得到 8×/16×/32× 特征，与 YOLO 的 P3/P4/P5 尺度对齐。**ConvMixFusion**：对同尺度的 RGB/IR 特征做分组多尺度卷积，再通过共享门控网络调节两路权重并融合。**ScalarGate** / **ChannelGate**：用标量或通道级门控控制 IR 注入强度，便于平衡双模态贡献。**ncc**：归一化互相关，用于融合质量诊断（建议仅训练/验证时使用，不进入推理路径）。
- **年份/来源**：代码内无年份；面向 RGB-IR 简化融合。
- **输入/输出**：SpatialPriorModuleLite 输入 IR 图，输出多尺度特征元组；ConvMixFusion/ScalarGate/ChannelGate 为同尺度双路输入、单路或加权输出；ncc 为两路张量输入、标量输出。
- **适用场景**：RGB-IR 检测且希望 IR 侧与 YOLO P3/P4/P5 尺度对齐的轻量方案；同尺度双路特征的门控融合与 IR 注入强度可调；无需注意力、纯卷积的部署友好融合。

---

### 1.4 DEYOLO

- **类名**：`DEA`、`DECA`、`DEPA`、`BiFocus`、`C2f_BiFocus`
- **文件**：`nn/modules/fusion/deyolo.py`
- **原理**：**DEA**（双增强注意力）：先 **DECA** 做通道维跨模态交叉赋权（RGB 用 IR 学到的通道权重、IR 用 RGB 的），再 **DEPA** 做空间维交叉赋权，两阶段增强后相加并经 Sigmoid 得到融合结果。**BiFocus**：双向解耦 Focus，将多模态输入在空间上拆分后分别处理再融合，适配 YOLO 的 C2f 结构（C2f_BiFocus）。
- **年份/来源**：**arXiv 2412.04931，2024** — DEYOLO: Dual-Feature-Enhancement YOLO for Multi-Modal Road Defect Detection。
- **输入/输出**：DEA 为双路 `[rgb, ir]` 输入、单路输出；BiFocus 为多模态图像输入、单路特征输出。
- **适用场景**：多模态道路缺陷检测（路面、桥梁、隧道等 RGB+红外）；需要通道维与空间维两阶段交叉赋权的融合；YOLO 双流/多模态 backbone 的 Focus 层替代。

---

### 1.5 UAMFDet（水声-光学融合）

- **类名**：`MDSFF`、`MDF`、`MIFM`、`UAMFDetFusion`
- **文件**：`nn/modules/fusion/uamfdet.py`
- **原理**：**MDSFF**（多模态可变形自对齐特征融合）：将辅流特征对齐到主流语义，支持多 head 可变形注意力与通道对齐。**MDF**：双路通道/空间交互模块。**MIFM**（实例级融合）：基于 grid_sample 实现实例级融合，无 roi_align/torchvision 依赖。**UAMFDetFusion**：串联封装 MDSFF → MDF → MIFM，便于 YAML 集成。
- **年份/来源**：UAMFDet: Acoustic-Optical Fusion for Underwater Multi-Modal Object Detection（水下声学-光学融合）。
- **输入/输出**：双路 `[main, aux]` 输入（空间尺寸需一致，通道可异，可选 auto_channel_align）；UAMFDetFusion 输出单路。
- **适用场景**：水下声学-光学多模态目标检测；需可变形对齐 + 通道/空间交互 + 实例级融合的插拔式融合链；YOLOMM/RTDETRMM 在 P3/P4/P5 的融合节点。
- **说明**：当前未在 `fusion/__init__.py` 导出且未在 `parse_model` 中注册；若需在 YAML 中使用，请在 `__init__.py` 与 `tasks.py` 中自行完成导入与分支注册。

---

## 2. 多源/多模态通用（遥感、多源图像等）

### 2.1 CFFormer / FCM 系列

- **类名**：`FeatureFusion`、`FeatureInteraction`、`ChannelEmbed`、`CrossAttention`、`FCM`、`FCMFeatureFusion`、`ConvFFN_GLU`
- **文件**：`nn/modules/fusion/FCM_FFN.py`
- **原理**：**ChannelEmbed**：将融合序列转为 2D 特征图的通道嵌入，与 FCM/CrossAttention 配合使用，是 CFFormer 中连接序列特征与卷积特征的桥梁。**CrossAttention**：双向交叉注意力，Q1×K2、Q2×K1，支持 sr_ratio 空间缩减以降低计算量。**FeatureInteraction**：直通分支保留原特征，交互分支经交叉注意力增强后与直通融合。**FCM**（特征交叉模块）：多源特征经上述交互与 FFN 式前馈融合。**FCMFeatureFusion**：将 FCM 与 FFM 串联的封装。**ConvFFN_GLU**：卷积版前馈网络带 GLU 门控，可作独立块或与 FCM 配合。
- **年份/来源**：**IEEE TGRS 2025** — CFFormer: Cross-Fusion Transformer for Multisource Remote Sensing Semantic Segmentation。
- **输入/输出**：多为双路或多路特征输入，输出为融合后的单路或双路（依具体类而定）。
- **适用场景**：多源遥感图像语义分割（光学 + SAR、DSM 等）；需要双向交叉注意力与空间缩减的多模态 Transformer；多源遥感特征交叉与 FFN 串联融合。

---

### 2.2 CAM（Cross-Modal Attention Mechanism）

- **类名**：`CAM`
- **文件**：`nn/modules/fusion/CAM.py`
- **原理**：跨模态注意力。两路输入先投影到公共通道维度，在通道维度上做 C×C 注意力（即一路作为 query、另一路作为 key/value），输出再投影回与左分支一致的通道，便于与主分支对齐。支持 list/tuple 双输入接口。
- **年份/来源**：**AAAI 2025** — SalM2: An Extremely Lightweight Saliency Mamba Model for Real-Time Cognitive Awareness of Driver Attention。
- **输入/输出**：双路 `[x1, x2]`，空间尺寸需一致；输出单路，通道与左分支一致。
- **适用场景**：驾驶注意力/显著性中的跨模态融合（如图像+文本或双路图像）；需要轻量、通道维 C×C 注意力的双路对齐；实时场景下轻量跨模态交互。

---

### 2.3 NiNfusion

- **类名**：`NiNfusion`
- **文件**：`nn/modules/fusion/icafusion.py`
- **原理**：Network-in-Network 风格轻量融合。先将两路特征在通道维 Concat，再用 1×1 卷积投影到目标通道数，最后 SiLU 激活。无额外注意力或复杂结构，适合作为轻量多模态融合基础组件。同文件内另有 **TransformerFusionBlock**、**CrossTransformerBlock**、**LearnableCoefficient**、**LearnableWeights**、**AdaptivePool2d** 等可选融合块，未在包内导出，需时可直接从该文件引用。
- **年份/来源**：ICAFusion 思想；代码内无具体年份。
- **输入/输出**：list 双路输入，单路输出。
- **适用场景**：任意双路特征的轻量快速融合；对参数量与计算敏感的多模态 backbone/neck；作为 Concat+1×1 的基础融合组件与复杂模块配合使用。

---

### 2.4 MROD-YOLO

- **类名**：`GCB`、`MJRNet`
- **文件**：`nn/modules/fusion/mrod.py`
- **原理**：**GCB**（全局上下文块）：用 1×1 卷积生成空间注意力权重，对特征做加权池化得到全局上下文，再经瓶颈变换（LayerNorm + 两层 1×1）后加回原特征。**MJRNet**（多模态联合表示网络）：双输入融合模块，将两路特征联合编码为统一表示，用于遥感小目标检测。
- **年份/来源**：**IEEE TGRS 2025** — MROD-YOLO: Multimodal Joint Representation for Small Object Detection in Remote Sensing。
- **输入/输出**：GCB 单路进单路出；MJRNet 双路进、单路出。
- **适用场景**：遥感影像中的小目标检测；多模态遥感联合表示（如多光谱、多时相）；需要全局上下文增强与双路联合编码的遥感检测/分类。

---

### 2.5 UMIS-YOLO

- **类名**：`DyT`、`FDFEF`、`RFF`
- **文件**：`nn/modules/fusion/dyt.py`、`fdfef.py`、`rff.py`
- **原理**：**DyT**（Dynamic Tanh）：无传统归一化的动态变换，公式为 tanh(α·x)⊙W+β，α/W/β 可学习，用于稳定频域或残差分支输出。**FDFEF**（频域特征增强融合）：对两路分别做 FFT→可学习复数权重调制→IFFT+残差，再在频域对幅度/相位做可学习融合。**RFF**（残差特征融合）：将低级特征（如 P1）与高级特征通道对齐、空间对齐后，双分支（Concat+增强 与 Add+门控）融合，保留细节与语义。
- **年份/来源**：**IEEE TGRS Vol.63 2025** — UMIS-YOLO: Underwater Multimodal Images Instance Segmentation；DyT 参考 CVPR 2025 “Transformers without normalization”。
- **输入/输出**：DyT 单路进单路出；FDFEF 双路进单路出；RFF 双路（低/高级特征）进单路出。
- **适用场景**：水下多模态实例分割（可见光+声呐/多光谱等）；频域增强与幅度/相位融合；低级+高级特征残差融合以保留细节与语义的分割/检测。

---

### 2.6 FusionConvMSAA

- **类名**：`FusionConvMSAA`
- **文件**：`nn/modules/fusion/msaa.py`
- **原理**：双路特征先 Concat，经 1×1 降维后并行通过 3×3、5×5、7×7 多尺度卷积，再施加通道注意力与空间注意力，压缩跨模态冗余，最后 1×1 升回目标通道，单路输出。
- **年份/来源**：**CVPR 2025** — Efficient Visual State Space Model for Image Deblurring (arxiv 2405.10530)。
- **输入/输出**：双路输入，单路输出；支持延迟构建（dim 为 None 时按首次输入通道构建）。
- **适用场景**：图像去模糊等双路融合任务；需要多尺度卷积与通道/空间注意力压缩跨模态冗余的场景；通用双路特征聚合为单路判别表征。

---

### 2.7 EDFFN

- **类名**：`EDFFN`
- **文件**：`nn/modules/fusion/edffn.py`
- **原理**：在融合后的单路特征上做频域选择性增强：先 1×1 升维与 DWConv，再在频域用可学习权重调制（FFT → 加权 → IFFT），抑制跨模态冗余并突出判别性纹理/结构，最后 1×1 压回。支持延迟构建（dim 为 None 时按首次输入通道构建）。
- **年份/来源**：**CVPR 2025** — Efficient Visual State Space Model for Image Deblurring (arxiv 2405.14343)。
- **输入/输出**：**单路** `[B,C,H,W]` 输入，单路输出；在 parse_model 中按单输入处理。通常接在双路 Concat 或其它融合层之后，对已融合的单路特征做频域增强。
- **适用场景**：图像去模糊、双路融合后的频域选择性增强；与 FusionConvMSAA 等同系列，用于抑制冗余、突出纹理与结构。

---

### 2.8 MSIA / MCA（MROD-YOLO Neck）

- **类名**：`MSIA`、`MCA`
- **文件**：`nn/Neck/msia.py`
- **原理**：**MCA**（多尺度通道注意力）：局部分支（1×1 卷积）+ 全局分支（GAP + 1×1）分别建模通道上下文，相加后 Sigmoid 得到通道权重，单路进单路出。**MSIA**（多尺度迭代聚合）：双输入（如 backbone 高层与上采样后的低层），先对两路分别做 MCA 后相加得初始融合，再以融合特征经 MCA 对两路加权后相加，得到最终融合特征；用于 backbone–neck 连接处的迭代注意力融合，防止小目标特征被稀释。
- **年份/来源**：**IEEE TGRS 2025** — MROD-YOLO: Multimodal Joint Representation for Small Object Detection in Remote Sensing Imagery via Multiscale Iterative Aggregation。
- **输入/输出**：MCA 单路进单路出；MSIA 双路 `[feat_high, feat_low]` 进、单路出。YAML 示例：`[[8, 15], 1, MSIA, [512]]`。
- **适用场景**：遥感小目标检测中 backbone 与 neck 的多尺度迭代聚合；双路特征（如 P4 与 P5 上采样）的迭代注意力融合；与 MJRNet、GCB 等组成 MROD-YOLO 完整流程。

---

## 3. 框架级与通用门控融合

### 3.1 MCF 门控融合

- **类名**：`MCFGatedFusion`
- **文件**：`nn/mm/mcf.py`
- **原理**：主-副模态门控融合。以输入列表第一个为主模态、第二个为副模态；副模态先经过零初始化（或可选非零）的卷积门控，再与主模态按 **add** 或 **concat** 融合。concat 时再经 1×1 压回主模态通道。训练初期门控接近零，副模态几乎不注入，便于稳定训练。
- **年份/来源**：工程设计，无单独论文。
- **输入/输出**：list 两路 `[x_main, x_aux]`，输出单路；YAML 中可替代普通 Add/Concat，指定两路索引与 `mode`。
- **适用场景**：通用 RGB+X 主-副模态融合（如 RGB+深度、RGB+红外）；希望训练初期副模态几乎不注入、由门控逐步学习的稳定训练；替代普通 Add/Concat 的即插即用融合节点。

---

### 3.2 多模态路由

- **类名**：`MultiModalRouter`、`MultiModalConfigParser`、`HookManager` 等
- **文件**：`nn/mm/`（如 `router.py`、`parser.py`、`hook.py`）
- **原理**：通用 RGB+X 数据路由框架。支持 **RGB**、**X**（深度/热红外等）、**Dual**（6 通道拼接）等输入源；通过 YAML 配置指定各层输入来源，实现零拷贝张量路由，与 YOLO/RT-DETR 的 backbone 与 head 集成。HookManager 用于特征抽取、对比学习等扩展。
- **年份/来源**：项目多模态框架 v0.1212，非单篇论文。
- **使用**：在模型配置中提供 `multimodal` 相关字段（如 `input_layers`、`has_multimodal_layers`），详见 `nn/mm/parser.py` 或项目 YAML 规范。
- **其他组件**：`nn/mm/` 还提供 **FeatureTap**、**BatchContext**（特征抽取与批上下文）、**MultiModalSourceMatcher**（输入源匹配）、**DepthGen** / **DEMGen** / **EdgeGen**（深度/DEM/边缘生成器）等，详见 `nn/mm/__init__.py`。
- **适用场景**：任意 RGB+X 多模态检测/分割（YOLO、RT-DETR）；多输入源（RGB、深度、热红外、Dual 6ch 等）的配置驱动数据流；需要特征抽取、对比学习钩子等扩展的多模态训练与推理。

---

## 4. 其他可参与双输入的融合块

以下模块原论文未必针对双模态，但接口支持双输入或可与双路特征配合使用。

### 4.1 SEFN

- **类名**：`SEFN`
- **文件**：`nn/modules/fusion/sefn.py`
- **原理**：SEM-Net 中的空间增强 SSM 模块，用于高效像素建模；可接受双输入用于多模态或双分支结构。
- **年份/来源**：WACV 2025，SEM-Net: Efficient Pixel Modelling for image inpainting with Spatially Enhanced SSM。
- **接口**：可双输入。
- **适用场景**：图像修复、inpainting 等像素级建模；双分支/多模态下的空间增强 SSM；需要高效像素建模且可接双输入的结构。

---

### 4.2 MSC

- **类名**：`MSC`
- **文件**：`nn/modules/fusion/msc.py`
- **原理**：多尺度稀疏交叉注意力，用于遥感场景分类；可与双路特征配合实现跨模态多尺度交互。
- **年份/来源**：2025，Multiscale Sparse Cross-Attention Network for Remote Sensing Scene Classification。
- **接口**：可双输入。
- **适用场景**：遥感场景分类；多尺度稀疏交叉注意力与双路特征配合的跨模态交互；遥感多源图像联合表示。

---

### 4.3 SpatialDependencyPerception

- **类名**：`SpatialDependencyPerception`
- **文件**：`nn/modules/fusion/sdfm.py`
- **原理**：空间依赖感知模块（HS-FPN 之一），双路 patch 级 Q/K 相关建模，将高相关空间依赖从一侧引导到另一侧，用于小目标检测中的空间信息建模。高频感知由同论文的 HighFrequencyPerception（4.8）负责。
- **年份/来源**：AAAI 2025，HS-FPN: High Frequency and Spatial Perception FPN for Tiny Object Detection。
- **接口**：可双输入。
- **适用场景**：小目标检测中的空间依赖感知；FPN 中的多尺度特征增强；需 patch 级空间信息建模的检测/分割 neck（高频感知见 4.8 HighFrequencyPerception）。

---

### 4.4 PST（Pyramid Sparse Transformer）

- **类名**：`PST`
- **文件**：`nn/modules/fusion/pst.py`
- **原理**：金字塔稀疏 Transformer，接受主特征与上采样/高层特征 `(x, upper_feat)`，upper_feat 通常为 1/2 分辨率。
- **年份/来源**：金字塔稀疏 Transformer 相关 work；代码内见 2025 高光谱分类等。
- **接口**：双输入 `(x, upper_feat)`。
- **适用场景**：高光谱图像分类等需金字塔稀疏注意力的任务；主特征与 1/2 分辨率高层特征的双分辨率融合；Transformer 式双路特征交互。

---

### 4.5 FeatureComplementaryMapping 与 TokenSelectiveAttention

- **类名**：`FeatureComplementaryMapping`、`TokenSelectiveAttention`
- **文件**：`nn/modules/fusion/fcm_comp.py`、`tsa.py`
- **原理**：特征互补映射与 token 选择性注意力，多用于 CFFormer、高光谱等；可与双路特征配合作为辅助模块。
- **年份/来源**：CFFormer/高光谱 2025 等。
- **接口**：可与双路特征配合。
- **适用场景**：CFFormer、高光谱等多源/多模态框架中的特征互补与 token 选择；与 FCM、CrossAttention 等配合作为辅助注意力或映射模块。

---

### 4.6 SequenceShuffleAttention

- **类名**：`SequenceShuffleAttention`
- **文件**：`nn/modules/fusion/ssa.py`
- **原理**：在单路融合特征上做分组通道洗牌（channel shuffle）与门控：先按组重排通道，再经 AdaptiveAvgPool2d + 分组 1×1 Conv + Sigmoid 得到门控权重并作用回特征，挖掘不同展开序列间的互补性、抑制冗余。
- **年份/来源**：**CVPR 2025** — MaIR: A Locality- and Continuity-Preserving Mamba for Image Restoration (arxiv 2412.20066)。
- **接口**：单路输入，单路输出；可接在双路融合之后使用。
- **适用场景**：图像恢复、去模糊等任务中融合后特征的通道洗牌与门控；与 EDFFN、FusionConvMSAA 等组成去模糊/恢复链路。

---

### 4.7 IIA（Inter-axis Information Aggregation）

- **类名**：`IIA`
- **文件**：`nn/modules/fusion/iia.py`
- **原理**：在单路特征上沿 H/W 方向做信息整合与加权：通道维池化得到 2 通道空间描述，再用 (1,k) 与 (k,1) 卷积分别得到沿 W、沿 H 的注意力，与输入相乘后相加，强化方向性结构一致性、减弱跨模态错配。
- **年份/来源**：2025 — A Lightweight Semantic Segmentation Network Based on Self-Attention Mechanism and State Space Model for Efficient Urban Scene Segmentation (IEEE 10969832)。
- **接口**：单路 `[B,C,H,W]` 输入，单路输出；可接在双路融合之后。
- **适用场景**：城市场景语义分割、融合后特征的方向性增强；轻量方向注意力、结构一致性建模。

---

### 4.8 HighFrequencyPerception

- **类名**：`HighFrequencyPerception`
- **文件**：`nn/modules/fusion/hfp.py`
- **原理**：对融合后特征做频域高频感知与空间/通道门控：在 FFT 域对高频成分加权、抑制低频，再经空间 Conv 与分组通道 Conv 做门控，突出细粒度目标与边缘、抑制跨模态低频冗余。与 SpatialDependencyPerception 同属 HS-FPN。
- **年份/来源**：**AAAI 2025** — HS-FPN: High Frequency and Spatial Perception FPN for Tiny Object Detection (arxiv 2412.10116)。
- **接口**：单路输入，单路输出；可接在双路融合之后。
- **适用场景**：小目标检测中的高频与边缘增强；FPN 多尺度特征的高频感知；与 SpatialDependencyPerception 配合使用。

---

### 4.9 RFEM（Receptive Field Expansion Mechanism）

- **类名**：`RFEM`
- **文件**：`nn/extraction/other_base.py`
- **原理**：单路感受野扩展：多尺度深度可分离卷积（不同膨胀率）得到多尺度特征，逐点卷积降维后经空间注意力为各尺度生成权重，加权融合后输出。用于动态调整感受野、增强对小目标与多尺度背景的建模。
- **年份/来源**：**IEEE TGRS 2025** — MROD-YOLO（与 GCB、MJRNet、MSIA 同属一套）。
- **接口**：单路输入，单路输出；常在双流 backbone 的 SPPF 前分别对 RGB 路与 X 路各接一个 RFEM。
- **适用场景**：遥感小目标检测中双流 backbone 的感受野扩展；MROD-YOLO 流程中与 MSIA、MJRNet 等配合使用。

---

### 4.10 GCBAM

- **类名**：`GCBAM`
- **文件**：`nn/modules/fusion/gcbam.py`
- **原理**：在融合后单路特征上做分组 CBAM（每组内通道注意力 + 空间注意力），增强跨模态一致区域、抑制噪声与冲突；支持延迟构建（channel 为 None 时按首次输入构建）。
- **年份/来源**：Multiscale Sparse Cross-Attention Network for Remote Sensing Scene Classification. IEEE, 2025 (10820553)。
- **接口**：单路 `[B,C,H,W]` 进，单路出；可接在双路融合之后。
- **适用场景**：多模态融合后的通道/空间增强；遥感场景分类、双模态检测中融合特征的分组注意力增强。
- **说明**：若在 YAML 中使用（如 `yolo11n-mm-mid-gcbam.yaml`），需确保在 `nn.modules` 与 `tasks.py` 中已注册 GCBAM。

---

### 4.11 DConv / RepNCSPELAND（YOLO-RD）

- **类名**：`DConv`、`RepNCSPELAND`
- **文件**：`nn/modules/fusion/RD.py`
- **原理**：**DConv**（字典注入块）：编码-检索-归一化-解码四阶段（CG→GIE→PONO→D）与残差混合，在字典空间做特征增强。**RepNCSPELAND**：RepNCSPELAN4 后接 DConv，用于结构感知特征增强。单路进单路出。
- **年份/来源**：YOLO-RD 核心模块。
- **接口**：单路输入；可与双流 backbone 中单路特征配合使用。
- **适用场景**：多模态/双流 backbone 中单路字典式特征增强；YOLO-RD 风格检索-字典增强。

---

## 5. 使用与配置

- **多模态 backbone**：在 YAML 中需正确设置每层的 `f`。例如 LFEM 需要两个输入层索引：`[[4,14], 1, LFEM, [256]]`；NLFEM、FDFTM 的上一若为 LFEM 输出（list），则 `f` 为单索引，如 `[20, 1, NLFEM, [256]]`。
- **多模态路由**：若使用 `nn/mm` 的 MultiModalRouter，需在模型配置中提供 `multimodal` 相关字段（如 `input_layers`、`has_multimodal_layers` 等），具体见项目内 YAML 规范或 `nn/mm/parser.py`。
- **MCFGatedFusion**：可直接在 YAML 中替代 Add/Concat，指定两路输入索引与 `mode`（add 或 concat）。
- **Index**：当某层输出为 tuple/list（如 FCM 双路输出、LFEM 双流）时，可用 `Index` 模块（`nn/modules/conv.py`）选择某一分支，例如 `[layer_idx, 1, Index, [0]]` 取第 0 路，便于后续层仅引用其中一路。
- **Neck 融合变体**：`nn/Neck/neck_variants.py` 中另有 **Fusion**（weight/adaptive/concat/bifpn/SDI）、**BiFusion**、**FreqFusion** 等 neck 层融合模块，可与 MSIA/MCA 等配合使用。
- **未导出/未注册模块**：`nn/modules/fusion/` 下部分模块（如 uamfdet 的 UAMFDetFusion、gcbam 的 GCBAM）当前未在 `fusion/__init__.py` 导出或未在 `parse_model` 中注册；若需在 YAML 中使用，请在相应 `__init__.py` 与 `tasks.py` 中完成导入与分支注册。

---

## 6. 参考文献

- **DEYOLO**：DEYOLO: Dual-Feature-Enhancement YOLO for Multi-Modal Road Defect Detection. arXiv:2412.04931, 2024.
- **CFFormer**：CFFormer: A Cross-Fusion Transformer Framework for the Semantic Segmentation of Multisource Remote Sensing Images. IEEE TGRS, 2025.
- **CAM / SalM2**：SalM2: An Extremely Lightweight Saliency Mamba Model for Real-Time Cognitive Awareness of Driver Attention. AAAI, 2025.
- **MROD-YOLO**：MROD-YOLO: Multimodal Joint Representation for Small Object Detection in Remote Sensing Imagery via Multiscale Iterative Aggregation. IEEE TGRS, 2025.
- **UMIS-YOLO**：UMIS-YOLO: Underwater Multimodal Images Instance Segmentation With YOLO. IEEE TGRS, Vol.63, 2025.
- **FusionConvMSAA**：Efficient Visual State Space Model for Image Deblurring. CVPR, 2025. arXiv:2405.10530.
- **EDFFN**：同上系列，Efficient Visual State Space Model for Image Deblurring. CVPR, 2025. arXiv:2405.14343.
- **SequenceShuffleAttention (MaIR)**：MaIR: A Locality- and Continuity-Preserving Mamba for Image Restoration. CVPR, 2025. arXiv:2412.20066.
- **IIA**：A Lightweight Semantic Segmentation Network Based on Self-Attention Mechanism and State Space Model for Efficient Urban Scene Segmentation. IEEE, 2025. (10969832)
- **FreDFT**：Frequency Domain Fusion Transformer for Visible-Infrared Object Detection（可见光-红外频域融合，约 2024/2025，具体期刊/会议以原文为准）。
- **UAMFDet**：UAMFDet: Acoustic-Optical Fusion for Underwater Multi-Modal Object Detection（水下声学-光学融合）。
- **GCBAM**：Multiscale Sparse Cross-Attention Network for Remote Sensing Scene Classification. IEEE, 2025. (10820553)
- **YOLO-RD**：YOLO-RD 字典注入模块（DConv、RepNCSPELAND），检索-字典式特征增强。
