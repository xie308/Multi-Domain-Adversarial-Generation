# 多域对抗绝缘子缺陷图像生成

根据提供的论文独立实现“源图 + 目标域风格 → 合成图”。包含四个网络：G 生成器、E 风格编码器、M 噪声到风格的映射网络、D 空间/频谱双域判别器。Swin 窗口注意力、移位窗口掩码、AdaLIN 和 SADB 均提供实际可训练实现。

本项目依据公式与图重建，并非作者原代码或原 StarGAN v2 的直接权重兼容版本。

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


## 5. 质量评估、检测验证与消融

```bash
python -m pip install -r requirements-metrics.txt
python evaluate_generation.py --real D:/real_dataset/test/broken --generated generated_broken/images --out metrics_broken.json
```

评估脚本调用 torch-fidelity 的 FID/KID/IS；首次可能下载标准权重。可用 `--lpips-pairs pairs.jsonl` 提供同一源图、同一目标域下不同风格的成对图像，计算条件 LPIPS。每行 `{"image_a":"a.png","image_b":"b.png"}`，路径相对清单。可选指标依赖未在本机安装，未执行真实质量评估。

