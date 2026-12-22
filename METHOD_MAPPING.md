# 论文对应与歧义处理

依据用户提供的 18 页 PDF，方法在 p.5–8，训练/数据在 p.8–9；文件指纹见 `SOURCE.json`。

| 模块/公式 | 实现 |
|---|---|
| Swin 相对位置偏置、W-MSA/SW-MSA，式(1)–(3) | `mdgan/swin.py` |
| Figure 2 的并行 Pre-Activation ResNet | `PreActivationLocal`, `HybridBottleneck` |
| 风格依赖 AdaLIN，式(4)–(6) | `AdaLIN` |
| 谱归一化风格编码器、域专属头，式(7) | `StyleEncoder`, `DomainHead` |
| 随机风格映射 | `MappingNetwork` |
| SADB 多尺度灰度 FFT/频带加权与残差，式(8)–(9)、Figure 3 | `SpectralBranch`, `Discriminator` |
| 对抗、风格重建、多样性、循环、频谱对齐 | `mdgan/losses.py` |
| 逆域频率采样，式(17)–(18) | `mdgan/data.py` |

## 完整执行的优化过程

每次迭代先采 normal 源图和按逆频率抽取的目标域参考图。D 使用 latent/reference 两种假图、真实目标域图及梯度惩罚更新；随后冻结 D 的参数，同时保持从 D 到假图的梯度，更新 G/E/M 的两种生成目标。参考风格用 E，随机风格用 M；循环重建的原域标签也明确传入 E。EMA 供采样使用。

目标域通过 domain-conditioned critic 选择对应分数，这是 StarGAN v2 的域条件方式。判别器也导出论文提到的分类 logits，但论文没有给分类损失，因此默认 `lambda_classification=0`；可选择辅助交叉熵，但那应另记为实验设置。

## 论文不能唯一确定的部分

1. **多样性符号**：式(10)写 `+λds Lds`，式(13)又把 Lds 定义为正的图像距离。若最小化这个正项会压缩多样性。默认 `diversity_sign=-1`，最大化距离，与 StarGAN v2 的优化方向一致；设成 `+1` 可逐字测试论文正号。没有静默把排版歧义当作确定公式。
2. **梯度惩罚**：式(11)虽然标为 WGAN-GP，却实际写的是插值样本上的 `η/2·||∇D||²`，没有 `(||∇D||−1)²`。代码采用打印的零中心平方范数；另按式(16)计算真实样本的 R1。η 与两者联合权重未给出，配置暂取 1。不能把这个配置称为标准 WGAN-GP 的 norm-to-one 版本。
3. **频谱对齐排版**：式(15)存在多余符号，未明确 x 是源图还是目标域图。默认将假图的可学习频谱特征与独立抽取的同目标域真实参考图特征做 mean squared error，真实特征 stop-gradient，G 更新期间 D 冻结。该选择需要真实消融验证。
4. **实数 FFT 表征**：论文公式写复数 FFT，图给灰度/多尺度 FFT，却没有定义复数卷积。本包使用归一化 FFT 的平滑 log-magnitude；灰度系数 0.299/0.587/0.114；尺度 1/2/4；径向频带阈值 0.15/0.35 cycles/pixel；softmax 三频带权重。为减少零幅值梯度问题，在平方幅值中加 1e-12。这些均为明确补齐。
5. **网络容量**：G 的 64 基础通道、上限 512、4 次下采样、4 个混合瓶颈、Swin 窗口 8/头数 8、风格维度 64、z 维度 16、映射宽度 512、SADB 通道 64、MLP ratio 4，论文均未列全，不能当作作者配置。解码用最近邻上采样+卷积和 AdaLIN 残差块；输出 tanh。
6. **并行局部分支**：按 Figure 2 使用 BN-ReLU-Conv 的预激活局部 ResNet，与 Swin 输出求和后做通道 LN、AdaLIN。正文未完全指定两分支融合位置及重复次数。
7. **AdaLIN**：ρ 是从风格映射的每样本标量 sigmoid；IN 使用空间统计，LN 使用 C/H/W 全局统计；分母采用论文的 `sqrt(var)+eps`，不是把 eps 放在方差内。γ(s) 与 β(s) 均可学习，γ 偏置初始化为 1。
8. **采样含义**：明确执行 `p(domain) ∝ 1/N_domain` 后在域内均匀取图。若给每张图 `1/N_domain` 的 WeightedRandomSampler，会得到域均匀采样，并不等于论文打印的 p(domain)。源域默认 normal，`all` 是可选的标准多域互译对照。
9. **未说明的训练细节**：Adam betas=(0,0.99)、EMA 0.999、每迭代两种风格目标平均以及单侧多样性梯度为显式实现选择。没有像素掩码、固定像素复制、框条件或新增框自动标注步骤。

## 参考

- 用户 PDF 是本次方法的主要依据。
- [StarGAN v2 官方仓库](https://github.com/clovaai/stargan-v2)，仅核对网络组成和优化符号；本目录不打包它的源代码或权重，不兼容其检查点。
- [Swin Transformer 原论文](https://arxiv.org/abs/2103.14030)。移位窗口掩码与 padding key mask 都在本包自行实现。
- [torch-fidelity](https://github.com/toshas/torch-fidelity)，用于可选的标准指标。

当前交付验证程序闭环，不宣称复现作者 FID、LPIPS、IS 或 YOLO mAP 增益。
