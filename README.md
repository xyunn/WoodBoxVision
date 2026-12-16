# WoodBox Vision V60

从同一帧彩色照片和点云中定位木箱顶面，查看四边拟合结果、6D 位姿和抓取参考点 A、B。支持 435Le 和 Femto Bolt 的配对数据。

[使用手册 PDF](docs/WoodBoxVision_V60_使用手册.pdf)　[输入格式和接口](docs/接口与维护.md)　[验收记录](docs/验收记录.md)　[第三方组件](docs/第三方组件.md)

![合成演示中两个候选箱面的 RGB 图和点云，01 号通过，02 号因尺寸偏小被拒绝](docs/demo.png)

## 下载和使用

登录有权限的 GitHub 账号，点击 **Code → Download ZIP**。解压后，打开 `docs/先看这里.html` 可以离线查看截图。使用已部署的工作台，见手册第 2 页。

自己安装时，把解压后含有 `setup.sh` 的文件夹改名为 `WoodBoxVision`，放入 Ubuntu 主目录下的 `woodbox` 文件夹。保留隐藏目录 `.sam3_deps/`。首次安装需要联网。

- **合成演示**使用模拟点云和预置掩膜，可以在没有 NVIDIA 显卡的 Ubuntu 电脑上查看。
- **识别新照片**需另装 NVIDIA 驱动、推理依赖和 SAM3 模型。模型约 3.45 GB，按下方步骤下载。仓库不包含现场的 417 帧、原机索引或历史批次。

## 运行合成演示

环境为 Ubuntu 22.04 x86_64 和 Python 3.10。先用终端进入程序目录。

```bash
cd "$HOME/woodbox/WoodBoxVision"
sudo apt update
sudo apt install python3.10 python3.10-venv unzip libgl1 libglib2.0-0
sha256sum -c SHA256SUMS
bash setup.sh view
.venv/bin/python tools/demo.py
bash start.sh
```

保留终端窗口，在主机浏览器打开 [工作台](http://127.0.0.1:8737/)。从 **数据批次** 选“合成演示（预置掩膜）”。#01 有一对参考点，间距约 389.79 mm。#02 未通过尺寸检查。演示不运行 SAM3，分数为占位值。已有第 1 批数据或其缓存时，演示只做自检。

基础安装会从 Python 软件源下载指定版本，并按 `requirements-view.lock` 校验。如果当前目录有配套的 `wheelhouse/`，安装脚本改用其中的文件。此目录只包含查看和演示所需的依赖。

## 识别自己的照片

先阅读 [SAM 许可](models/SAM-LICENSE.txt) 和 [第三方组件说明](docs/第三方组件.md)。结束正在运行的任务，在主机终端按 Ctrl+C 停止工作台。在上述目录中执行以下命令。

```bash
nvidia-smi
.venv/bin/python tools/fetch_sam3.py
.venv/bin/python tools/check.py --weights-only
bash setup.sh gpu
bash start.sh
```

下载脚本从 [ModelScope 的 facebook/sam3](https://www.modelscope.cn/models/facebook/sam3) 获取[固定版本](models/sam3.provenance.json)，校验 SHA-256 后保存为 `models/sam3.pt`。中断可重跑。已有同版本权重可直接放到这个位置。原交付包用户也可在根目录运行 `unzip -n ../WoodBoxVision_V60_SAM3.zip` 后再校验。

1. 先用一组原始文件试跑，例如 `sample_RGB.jpg` 和 `sample_PLY.ply`。在 **批量导入** 中选择这两个文件，指定相机。两种相机分批导入。
2. 确认点云坐标单位为米，且按原图逐像素排列。点击 **检查配对**，确认“已配对 1 组，跳过 0 个文件”后再点击 **开始识别**。
3. 处理完成后选中箱号，查看位置与抓取参考点。被拒绝的箱子可点 **查看拒绝步骤**。逐帧复核和导出见手册第 4–5 页。

日常启动只需在程序目录中执行 `bash start.sh`。服务仅监听本机。仓库不包含机器人运动控制程序。坐标以相机为准，接入设备前需单独完成手眼标定和现场验证。

## 远程使用

在 Ubuntu 启动服务后，客户端打开第二个终端。把 USER 和 HOST 换成获授权的账号和地址，或改用自己的 SSH 别名。可使用 Tailscale 分配的地址。

```bash
ssh -N -L 127.0.0.1:8737:127.0.0.1:8737 USER@HOST
```

若客户端保存了源码，也可执行 `bash connect.sh USER@HOST`。本地端口占用时用 `bash connect.sh USER@HOST 8877 8737`，然后打开 http://127.0.0.1:8877/ 。关闭隧道不会停止服务器。不要把开发服务器直接暴露到公网。

## 开发者入口

| 路径 | 职责 |
|---|---|
| `tools/serve.py`、`woodbox_ui/server.py` | 本机启动、批次管理、文件校验、API |
| `woodbox_ui/static/` | 浏览器界面、逐步分析、交互点云 |
| `woodbox_ui/worker.py` | 文本提示、掩膜、推理与结果保存 |
| `woodbox/visible_pipeline.py` | V60 调度及独立边缘测量 |
| `woodbox/rgb_first.py`、`section_rim.py`、`flex_rim.py` | 截面与四边联合拟合 |
| `experiments/size_geometry_37/` | V60 依赖的点云读取、几何、投影、输出及 SAM3 适配器，必须保留 |
| `scripts/` | 原始 V60 整库复算、校验和它们引用的模块。需要原始 417 帧归档。常规安装无需执行 |
| `tools/check.py`、`tools/demo.py` | 环境检查、合成数据几何自检 |
| `docs/` | 使用手册、接口与维护、第三方组件、验收记录 |

自检和测试命令如下。测试环境还需要从软件源安装 pytest。部分测试会在无现场归档时跳过。

```bash
.venv/bin/python tools/check.py
.venv/bin/python tools/check.py --gpu
bash setup.sh test
bash test.sh
```
