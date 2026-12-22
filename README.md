# 多域对抗绝缘子缺陷图像生成

根据提供的论文独立实现“源图 + 目标域风格 → 合成图”。包含四个网络：G 生成器、E 风格编码器、M 噪声到风格的映射网络、D 空间/频谱双域判别器。Swin 窗口注意力、移位窗口掩码、AdaLIN 和 SADB 均提供实际可训练实现。

本项目依据公式与图重建，并非作者原代码或原 StarGAN v2 的直接权重兼容版本。论文存在损失排版与符号歧义，选择及开关见 `METHOD_MAPPING.md`。没有原数据、训练完毕权重或论文精度。

## 1. 环境与检查

推荐 Python 3.10/3.11，先安装匹配驱动的 PyTorch，再在本目录运行：

```bash
python -m pip install -r requirements.txt
python smoke_test.py --device cuda
```

CPU 检查使用 `--device cpu`。不依赖 timm，自带相对位置偏置和防止周期边界串联的 shifted-window mask。

`verification.json` 记录 AdaLIN 端点、窗口边界、频谱梯度、逆频率采样、四网络联合训练、消融构建及保存加载检查。`verification_cli.json` 记录临时人工图像上的训练、恢复、latent/reference 生成命令；这些不是图像质量或检测实验。

## 2. 真实数据目录

论文为 normal、broken、contamination 三域，输入统一缩放为 256×256，真实数据训练/测试按 8:2 划分。先划分，再训练生成器，保留测试真实图像不参与拟合。

```text
real_dataset/
  train/
    normal/*.jpg
    broken/*.jpg
    contamination/*.jpg
  test/
    normal/*.jpg
    broken/*.jpg
    contamination/*.jpg
```

每个域文件夹必须至少有一张真实图。默认训练源图来自 normal；目标域按论文 p(y)∝1/N_y 先抽域，再在域内均匀抽图。需要标准 StarGAN 的全域互译实验，可在 YAML 将 `source_domain` 改为 `all`，并在实验记录中注明变化。

## 3. 训练与恢复

```bash
python train.py --config configs/paper.yaml --data D:/real_dataset/train --out runs/mdgan --device cuda
python train.py --data D:/real_dataset/train --resume runs/mdgan/last.pt --out runs/mdgan --device cuda
```

默认采用论文给出的 50000 次更新、batch 8、Adam、G/E/D 学习率 1e-4、M 学习率 1e-6、weight decay 1e-4，风格/多样性/循环权重 1，频谱对齐权重 0.3。每次更新都包含 latent 和 reference 两种生成方式。为保证 FFT 与二阶梯度惩罚稳定，训练使用 FP32。

网络层数/通道、Swin 窗口大小和 Adam betas 未在论文明确给出，这些是 YAML 中的可调重建值。默认配置未在本机进行长时间训练；显存不足可调小 batch。`configs/smoke.yaml` 是独立的小模型检查配置。

`last.pt` 保存四个网络、EMA、四个优化器、配置和随机状态；恢复沿用检查点配置，`--steps` 可覆盖更新总数。数据加载游标未保存，恢复不保证逐样本重播。训练日志为 `train.jsonl`。

## 4. 生成缺陷图

随机风格，每张源图生成 3 个变体：

```bash
python sample.py --checkpoint runs/mdgan/last.pt --source D:/normal_images --domain broken --count 3 --out generated_broken --device cuda
```

从目标域参考图提取风格：

```bash
python sample.py --checkpoint runs/mdgan/last.pt --source D:/normal/001.jpg --domain contamination --reference D:/reference_contamination.jpg --out generated_reference
```

导出 `images/` 和 `metadata.jsonl`，记录源图、目标类别及 `bounding_boxes_required`。参考风格固定时 `--count` 必须为 1。

**不能直接继承源图的缺陷框**：正常源图没有新增缺陷的真实框，结构保持也不等于新缺陷的位置受到框条件控制。合成图应重新标注或经独立检测器辅助标注后人工复核，再加入检测训练集。

## 5. 质量评估、检测验证与消融

```bash
python -m pip install -r requirements-metrics.txt
python evaluate_generation.py --real D:/real_dataset/test/broken --generated generated_broken/images --out metrics_broken.json
```

评估脚本调用 torch-fidelity 的 FID/KID/IS；首次可能下载标准权重。可用 `--lpips-pairs pairs.jsonl` 提供同一源图、同一目标域下不同风格的成对图像，计算条件 LPIPS。每行 `{"image_a":"a.png","image_b":"b.png"}`，路径相对清单。可选指标依赖未在本机安装，未执行真实质量评估。

用人工核验框后的合成图做下游检测时，可运行 `detector.py` 中未修改的 YOLOv8s。对照仅真实训练集与真实+合成训练集，必须使用相同且独立的真实测试集：

```bash
python -m pip install -r requirements-detector.txt
python detector.py train --data D:/real_only/data.yaml --weights D:/weights/yolov8s.pt --name real_only
python detector.py train --data D:/real_plus_synthetic/data.yaml --weights D:/weights/yolov8s.pt --name augmented
python detector.py val --data D:/real_only/data.yaml --weights runs/augmented/weights/best.pt --split test
```

检测器训练预算在论文中未完整给出，脚本的 640/200 epochs/batch16 是显式工程默认，需固定后再比较。主生成算法不依赖此可选检测器。

消融时在配置副本关闭 `use_swin`、`use_adalin`、`use_spectral`。最后一个开关也使频谱对齐项自然为 0。重新训练各变体，不以训练后临时关模块代替消融。
