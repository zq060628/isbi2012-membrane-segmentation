# ISBI 2012 电镜图像细胞膜分割

**[在线演示 · 打开分割工作台](https://121.36.211.213:8443/)**　选择内置切片，点击“运行分割”即可查看预测结果。

上海大学《计算机视觉》课程项目 C 题。用 MindSpore 实现 U-Net，从果蝇幼虫腹神经索的电镜切片中分割膜边界。输入为一张 512 × 512 图像，输出为同尺寸二值掩膜，白色代表膜。

[项目实施报告](03_报告与图证/01_电镜膜分割项目实施报告.docx)　·　[图证原件](01_提交材料/计算机视觉_C题_ISBI2012电镜膜分割/ISBI2012电镜膜分割/figure/)　·　[项目代码](02_项目代码/)　·　[推理服务](02_项目代码/demo_server.py)　·　[网络结构](02_项目代码/vision_model.py)　·　[逐片评分](02_项目代码/runs/isbi2012/demo/dataset-performance/)

![分割工作台中的电镜原图与预测膜边界叠加效果](01_提交材料/计算机视觉_C题_ISBI2012电镜膜分割/ISBI2012电镜膜分割/figure/02_分割工作台_原图与预测叠加.png)

## 启动工作台

在本说明所在的文件夹打开 PowerShell。前端已构建，模型权重和切片已随包提供。运行时无须登录云平台。

```powershell
Set-Location -LiteralPath .\02_项目代码
```

在原项目电脑上使用已配置的 Python 3.11 环境。

```powershell
$python = '..\.cache\cv-training-venv\Scripts\python.exe'
```

从 GitHub 克隆仓库或下载并解压后，用 64 位 Python 3.11 创建环境。首次安装依赖时需联网。

```powershell
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-demo.txt
```

使用选好的解释器启动服务，等终端显示 `Application startup complete`，打开 [分割工作台](http://127.0.0.1:8000/)。按 Ctrl+C 停止服务。下方 Python 命令都在同一目录执行。

```powershell
& $python -B -m uvicorn demo_server:app --host 127.0.0.1 --port 8000 --limit-concurrency 16
```

## 复现报告中的切片 01

1. 首屏展示已保存的昇腾预测。选中 ISBI 2012 官方测试卷的切片 01，使用 BCE-Dice U-Net，点击“运行分割”获取本机 CPU 结果。
2. 左侧选“标注”，右侧选“误差”。浅灰色代表正确检出的膜，蓝色代表漏检，橙色代表误检。双击放大，拖动查看局部，也可用“滑动对比”逐段核对。
3. 切换到“双侧边界排序 U-Net”，工作台会重新计算当前图像。对照报告图 3，漏检从 17,835 个像素降至 12,385 个，误检从 3,568 个增至 5,955 个。当前切片的 Dice 从 82.81% 提高到 86.14%。
4. 下载按钮保存当前模型的二值 PNG。调节叠加强度只影响预览。上传支持单帧 PNG 或 JPEG，限 512 × 512 像素、至多 2 MiB。上传图像和 Gerhard Stack 2 没有配对标注，无法显示误差图。

“模型评估”页按数据集展示逐片平均指标。工作台的膜面积占比是当前图像中模型判为膜的像素比例，不能用作准确率。

## 复核模型

在 MindStudio 中为项目选择已安装依赖的 Python 3.11 解释器，运行 [verify_model.py](02_项目代码/verify_model.py)。也可在 PowerShell 运行下面两条命令。

```powershell
& $python -B verify_model.py
& $python -B evaluate_demo_datasets.py isbi2012 gerhard
```

第一条命令比较同一权重在 CPU 与昇腾上的切片 01 预测，要求输出尺寸为 512 × 512，掩膜间 Dice 至少为 0.999。本机实测相差 2 个像素，Dice 为 0.999982。这个数值衡量设备间的一致性。

第二条命令调用工作台的两个推理模型，逐张读取原图与标注，重算 50 张切片的结果。每张图分别计算 Dice、精确率与召回率，再对同一组内的各张图取算术平均。脚本更新 [CSV 明细和网页评分](02_项目代码/runs/isbi2012/demo/dataset-performance/)，刷新页面即可查看。ISBI 另列的 BCE 对照沿用昇腾成绩。

| 数据与范围 | CPU 模型 | Dice | 精确率 | 召回率 |
| --- | --- | ---: | ---: | ---: |
| [ISBI 2012 · 30 张](02_项目代码/runs/isbi2012/demo/dataset-performance/isbi2012.csv) | BCE-Dice U-Net | 80.90% | 90.97% | 72.91% |
| ISBI 2012 · 30 张 | 双侧边界排序 U-Net | 84.79% | 90.46% | 79.92% |
| [Gerhard Stack 1 · 20 张](02_项目代码/runs/isbi2012/demo/dataset-performance/gerhard.csv) | BCE-Dice U-Net | 78.13% | 77.12% | 79.80% |
| Gerhard Stack 1 · 20 张 | 双侧边界排序 U-Net | 78.91% | 75.32% | 83.55% |

排序版在两组图像上都减少了漏检。在 Gerhard 上，有 15 张的 Dice 提高，只有 1 张的精确率提高。开发中曾分析 ISBI 测试卷的误差，排序版在该卷上的成绩只能用于复测。两种模型的解码与特征处理也有差异，不能将全部增益归因于排序步骤。

## 训练与对照

[train.py](02_项目代码/train.py) 从 [ISBI 原始数据](02_项目代码/data/isbi2012/) 读取四个 TIFF。原始标注中黑色为膜，导入网页时转换为白色。训练卷第 1–24 张切为 96 个 256 × 256 图块，第 25 张隔开训练与验证数据，第 26–30 张用于选择权重。测试卷 30 张均按原尺寸评分。

两组实验在华为云 ModelArts 昇腾实例上使用 MindSpore 2.7.1、Adam 优化器、0.001 学习率、批量 4、随机种子 42，分别训练 30 轮。各组的配置、逐轮损失与验证 Dice、最佳权重、逐片评分均保存在 [modelarts](02_项目代码/runs/isbi2012/modelarts/)。

| 昇腾训练对照 | 最佳轮次 | 验证 Dice | 测试 Dice | 精确率 | 召回率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BCE](02_项目代码/runs/isbi2012/modelarts/bce/evaluation/metrics.csv) | 26 | 80.86% | 78.00% | 92.07% | 67.77% |
| [BCE + Dice](02_项目代码/runs/isbi2012/modelarts/bce_dice/evaluation/metrics.csv) | 26 | 81.33% | 80.90% | 90.97% | 72.92% |

在配置好 MindSpore 和昇腾环境的实例中进入代码目录，使用尚不存在的输出目录分别训练两组模型。

```sh
python train.py --data-dir data/isbi2012 --device Ascend fit --loss bce --output-dir runs/train-bce
python train.py --data-dir data/isbi2012 --device Ascend fit --loss bce_dice --output-dir runs/train-bce-dice
```

[双侧边界排序](02_项目代码/runs/isbi2012/boundary_ranking/edge_gate.py) 的推理使用随包提供的解码器、分类头、XGBoost 权重和验证参数。可以直接推理和复核指标。重新训练排序器所用的探索阶段中间特征未打包。

## 数据与许可

- [ISBI 2012](https://imagej.net/events/isbi-2012-segmentation-challenge) 使用 [ImageJ 数据归档](https://downloads.imagej.net/ISBI-2012-challenge.zip)。网页含测试卷 30 张和训练卷第 25 张，后者不计入测试均值。
- Gerhard、Funke、Martel、Cardona 和 Fetter 发布的 [ssTEM 数据集](https://doi.org/10.6084/m9.figshare.856713) 采用 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 许可。两卷各 20 张，原图和已有标注均取中心 512 × 512 区域，裁剪结果沿用该许可。重新导入时将[对应版本](https://github.com/unidesigner/groundtruth-drosophila-vnc/tree/4a5f051466d24d8dc1e855ab55658bb1b1dcd6bf)的源 ZIP 放到代码目录下的 `data/isbi-independent/gerhard-4a5f051.zip`，执行 `python import_demo_datasets.py isbi2012 gerhard`。

## 前端与部署

前端源码在 [web](02_项目代码/web/) 与 [index.html](02_项目代码/index.html)。修改源码后在代码目录使用 Node.js 24、pnpm 11 执行 `pnpm install --frozen-lockfile` 和 `pnpm build` 更新 `dist`。

`GET /api/health` 返回设备和可用模型，`GET /api/datasets` 返回切片目录与评分。向 `POST /api/segment` 发送图像二进制内容，默认使用 `modelarts`，追加查询参数 `?model=experimental` 切换到排序版。响应包含模型标识、掩膜和叠加图的 Base64 PNG、模型耗时与膜面积占比。

部署到 Debian 12 x86-64 时，在代码目录执行 `tar -czf cv-isbi-runtime.tar.gz -T deploy/runtime-files.txt`。将运行包解压到服务器，在解压目录运行 `sudo bash deploy/install-ecs.sh PUBLIC_IPV4`，把参数替换为实例公网 IPv4。脚本配置系统服务、Nginx 和短期 IP 证书，需开放 TCP 80 和 443。部署密钥不随项目分发。
