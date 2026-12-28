# 08 · 数据与模型复现记录

## 可供 11 引用的实测结果

从 [CIFAR-100 官方页](https://www.cs.toronto.edu/~kriz/cifar.html) 取得 binary 版，核对发布方 MD5 `03b5dce01913d631647c71ecec9e9cb8`。本地压缩包 SHA-256 为 `58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec`。合并官方训练 50,000 张和测试 10,000 张，按细标签分层重划。100 类每类 600 张，每类训练 480、验证 60、测试 60，总数依次为 48,000、6,000、6,000。测试集留作最终评估，结果不可与沿用官方划分的数值直接比较。

本地生成的 cf.json SHA-256 为 `113f8611f5818fca8ff8ae90e6ac74192458679ca999795a6e8a0fd2a43d1aea`，n_val 为 6000。03 请在自己的环境复核后再冻结。

## 仍需确认的数据

[ImageNet](https://www.image-net.org/) 仅为母集入口。缺课程认可的 ImageNet-mini 版本、使用权限和固定清单。暂按根目录下 1000 个类别文件夹、每类恰好 100 张 JPEG/PNG 做严格预检。若获准版本不均衡，请先与 03 核对规则再调整。均衡时预计 80,000 / 10,000 / 10,000，尚无实测数和摘要。拒绝百类版本，不自行从母集抽样。

## 预训练骨干

- MAE 采用 [timm 模型卡](https://huggingface.co/timm/vit_base_patch16_224.mae) 所列 ViT-B/16，CC BY-NC 4.0。ImageNet-1k 自监督预训练，目标是从可见图块重建被遮挡区域的像素，见 [MAE 原文](https://arxiv.org/abs/2111.06377)。[model.safetensors](https://huggingface.co/timm/vit_base_patch16_224.mae/blob/main/model.safetensors) 文件版本 9085cfd，发布 SHA-256 为 `78f46071f3e02ef39b9686a54c69b2f36c9d7f2c57f3ea5ca9ffc2d62ce4c3ba`。仅加载编码器，整图无掩码。
- SimCLR 以同图双增强为正对、批内其他图像为负例进行对比学习。[SLIP 发布表](https://github.com/facebookresearch/SLIP#vit-base) 与 [架构代码](https://github.com/facebookresearch/SLIP/blob/main/models.py) 对应 SIMCLR_VITB16，YFCC15M，25 轮。[候选文件](https://dl.fbaipublicfiles.com/slip/simclr_base_25ep.pt) 是作者直链。未核实对应的 HF 模型卡或 timm 预训练标识、文件许可、摘要与键名映射，加载器暂拒绝该来源。待确认后需补充受信摘要、投影头剥离规则和严格加载测试。不可替换成 MoCo v3、SLIP 或 ResNet。两套预训练数据和配方不同，不能把观测差异全部归因于目标函数。

## 03 接入

在隔离环境安装匹配的 torch、torchvision、timm==1.0.15、safetensors、Pillow 和 numpy。文件只存 private/。在仓库根目录执行以下命令，第二条仅在取得认可子集后运行。

```bash
python assets.py cf private/cf.tar.gz
python assets.py im private/im
python -m unittest discover -s tests/08 -v
node check.mjs
```

索引为紧凑 JSON，键排序、ASCII 转义、无尾换行。classes 下标即标签，cf 沿用官方 fine_label_names，im 按目录名排序。每行保存相对 ID、整数标签、记录或文件 SHA-256。cf 的 ID 由原分区和五位零基行号组成，im 用斜杠路径。拒绝重复 ID，未做视觉近重复检测。各类按 SHA-256(UTF-8("42/" + ID)) 排序，前十分之一验证、接下来十分之一测试、余下训练，各集合再按 ID 排序。每次构造重扫内容并比对摘要，建议复用数据集实例。

```python
import json
from pathlib import Path
from assets import build_dataset, load_backbone

cfg = json.loads(Path("lock.json").read_text(encoding="utf8"))
cfg.update(roots={"cf": "private/cf.tar.gz", "im": "private/im"},
           paths={"mae": "private/mae.safetensors"})
val = build_dataset("cf", "val", "eval", cfg)
encoder = load_backbone("mae", cfg)
```

split 取 train、val、test。每项含 sample_id、label、image。train 和 eval 均将 RGB 整图双三次缩放到 224×224，转至 [0,1] 后按 ImageNet 均值 (0.485,0.456,0.406) 和标准差 (0.229,0.224,0.225) 归一化。aug1、aug2 用 42、ID 和视图名确定随机流，在缩放后随机裁取边长 168 至 224 的正方形，恢复到 224，水平翻转概率 0.5。此增强方案待 03 冻结。按 ID 配对，验证集始终一致。

source 取 mae 或 random，返回 eval 状态、无分类头的 timm ViT，输出 [B,768]。检查 196 个图块加 CLS、两次前向一致性和有限值。冻结、LoRA 注入及训练模式由 03 控制。测试环境变量 CHECK08=1 启用真实 cf 和随机模型，CHECK_MAE=1 启用本地 MAE。不要上传文件、索引或缓存。

## 本地复核结果

MAE 通过 HF 镜像取得，343,208,550 字节，本地 SHA-256 与上述发布值逐位一致。CPU 环境 torch 2.12.1、torchvision 0.27.1、timm 1.0.15、safetensors 0.8.0。150 个状态项严格加载成功，真实 MAE 和随机模型均通过整图 CLS 重复前向检查。该检查使用固定合成输入，不代表训练或分类结果。
