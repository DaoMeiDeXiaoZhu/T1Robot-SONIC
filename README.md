# T1-SONIC

从 Bones-SEED 的 SOMA Uniform 动作生成机器人运动参考，配对 SMPL 数据，再用 NVIDIA GEAR SONIC v1.1 微调 T1。默认模型是 29 个主动关节的 T1，手指固定。采用单机多卡 PPO，提供时域抗抖、关节跟踪奖励和可选失败采样。

## 动作跟踪演示

[![左侧为 SOMA 重定向参考，右侧为 T1 使用 9857 检查点在 Isaac Lab 中的跟踪结果](docs/T1-SONIC.jpg)](https://raw.githubusercontent.com/DaoMeiDeXiaoZhu/T1-SONIC/main/T1-SONIC.mp4)

[观看或下载完整视频](https://raw.githubusercontent.com/DaoMeiDeXiaoZhu/T1-SONIC/main/T1-SONIC.mp4) · MP4 · 2 分 30 秒 · 1440 × 810

视频并排展示 20 段动作。左侧是 SOMA 重定向参考，右侧是 T1 在 Isaac Lab 中使用 9857 检查点的跟踪结果。可对照观察落脚位置、躯干姿态和双臂摆动。

**复现边界**　随项目提供的 9857 是微调起点。下文复现数据处理及从这个起点继续训练的流程。新的数据筛查、GPU 数量、硬件和随机性都可能改变结果。没有原来每一轮的优化器和训练状态。通用 URDF 接口支持重定向，训练和精修使用 T1 骨架，其他结构见[自定义机器人](docs/robots.md)。

## 1. 安装

推荐 Ubuntu 22.04 或更新的 Linux x86_64，Python 3.11 及其 venv，Git、Git LFS、g++、NVIDIA 驱动。训练需要可运行 Isaac Sim 5.1 和 CUDA 12.8 版 PyTorch 的 NVIDIA GPU。建议将工程放在可写、无空格的路径。先阅读 [NOTICE.md](NOTICE.md) 中的模型和数据使用说明。

在项目根目录执行以下命令。首次克隆时使用 Git LFS 获取 9857 权重。

```bash
git lfs install
git clone https://github.com/DaoMeiDeXiaoZhu/T1-SONIC.git
cd T1-SONIC
git lfs pull
```

如果已经拿到完整文件夹且校验通过，可直接安装。

```bash
python3.11 scripts/verify_release.py
./install.sh
```

脚本使用 [requirements.txt](requirements.txt) 创建 `.venv/train`，用 [requirements-retarget.txt](requirements-retarget.txt) 创建 `.venv/retarget`。两套依赖隔离，避免 Isaac Lab 的 NumPy 1.x 与重定向环境的 NumPy 2.x 冲突。Git 依赖版本在 [launch.json](configs/t1/launch.json) 中固定。官方源码、LFS 资源和环境装在本机，不打进仓库。安装需要联网以及足够的磁盘空间。

- 只做 CPU 重定向可执行 `./install.sh cpu`，只做 GPU 重定向用 `./install.sh retarget`。仅训练可用 `./install.sh train`。
- 完成安装后无需手工激活虚拟环境。已有环境可以通过 `T1_TRAIN_PY`、`T1_RETARGET_PY` 指定 Python 可执行文件绝对路径。
- 第一次使用 Isaac Sim 请按 [Isaac Sim 安装说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) 处理许可提示。仅在本人接受后按官方说明设置运行环境。请勿在系统 Python 中混装两套依赖。

## 2. 获取数据

全身 SMPL 跟踪需要两个来源。前者提供人体 BVH 和动作时间轴，后者提供训练时的人体目标。只做重定向可以只下载前者。

|来源|下载内容|解压后的相对路径|
|---|---|---|
|[bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed)|`soma_uniform.tar.gz`|`datasets/soma_uniform/bvh/六位日期/动作名.bvh`|
|[nvidia/GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f/bones_seed_smpl)|`bones_seed_smpl.tar.part_aa` 至 `_ag` 共七份|`datasets/smpl_filtered/动作名.pkl`|

在相应页面按要求申请访问、接受条款。如果需要鉴权，先运行 `.venv/retarget/bin/hf auth login`。全库体积大，先检查空间。可把整个 `datasets` 目录放在容量充足的盘上并链接回来。脚本不删除压缩包。

```bash
./download.sh                 # 下载、按序拼接并流式解压两个来源
# ./download.sh --only soma   # 只取 BVH
# ./download.sh --only smpl   # 只取 SMPL
```

已有压缩包时，将 BVH 压缩包放在 `datasets/archives/`，七个 SMPL 分卷放在 `datasets/archives/bones_seed_smpl/`，执行 `./download.sh --local`。已解压的文件按上表放好即可跳过下载。仅加载来源可信的 pkl、npy 和 pt。

## 3. 先验证一段，再跑全库

```bash
./retarget.sh --gpus cpu --limit 1 --output datasets/smoke
./quality.sh datasets/smoke
./retarget.sh --gpus 0,1
./quality.sh
./sonic check
```

`--gpus` 传物理卡号，每张卡一个重定向进程。默认用 0 卡做 JAX 求解，C++ 精修核会自动编译。如果有 nvcc，可另加 `--cuda-kernels` 使用 CUDA 精修。首次 JIT 编译可能需要几分钟。CPU 可跑小样本，全库建议使用 GPU。一个进程出错会保留已完成动作，错误记录在 `tasks/part*.errors.json`。使用相同参数重跑即可续处理。不要把试跑和全库写到同一个目录。

|产物|作用|
|---|---|
|`datasets/retargeted/motionlib/`|每段 30 Hz 关节与根位姿，含待复核动作|
|`datasets/retargeted/quality/`、`quality.csv`|逐段精修前后误差、足部位移、接触及关节跳变|
|`datasets/retargeted/paired/{train,val,test,historical}/`|通过筛查并与 50 Hz SMPL 配对的文件|
|`datasets/retargeted/pairs.tsv`、`paired/train/metadata.pkl`|配对索引和训练器读取的元数据|

一条试跑动作可能落入留出分区或缺少 SMPL，不能据此判断全库能否训练。只有 train 有有效配对后才能启动。源动作筛查、超限、配对失败和镜像隔离见[质量说明](docs/quality.md)。

## 4. 一键训练

默认从 9857 开始，单机每卡一个训练进程，按每卡环境数并行。默认单卡 0、每卡 1024 个环境、6 小时，从首次更新起计时。显存不足时先减少每卡环境数，建议用 4 的倍数。

```bash
./train.sh --gpus 0,1 --envs 2048 --hours 6 --dry-run
./train.sh --gpus 0,1 --envs 2048 --hours 6 --name t1_run01
```

上述双卡共 4096 个环境。四卡示例为 `./train.sh --gpus 0,1,2,3 --envs 2048 --hours 6`。不带 `--dry-run` 就会实际启动。确认卡空闲后再执行，长作业建议在 tmux 运行。训练不会自动覆盖旧目录或替换部署。

```bash
./progress.sh
tail -f runs/t1_run01/run.log
touch runs/STOP              # 下一次更新后保存并暂停
mv runs/STOP runs/STOP.old   # 确认已暂停并准备恢复时执行
./train.sh --from t1_run01/last --gpus 0,1 --envs 2048 --hours 2 --name t1_run02
```

训练中点和终点分别保存 `half.pt` 和 `last.pt`。输出盘不足 22 GiB 时暂停。9857 包含原精度策略网络及价值网络，加载时创建新优化器。用新实验的 `名称/half` 或 `名称/last` 可继续该轮优化器状态。继续训练优先使用与保存时一致的并行设置。

## 5. 评估与可选的失败强化

```bash
./sonic eval --name val01 --from t1_run01/half --gpu 0 --split val --execute
./sonic eval --name scan01 --from t1_run01/half --gpu 0 --split train --batch 256 --execute
cp runs/scan01/failed_train.json datasets/failed_train.json
./train.sh --from t1_run01/half --mode focus --gpus 0,1 --envs 2048 --hours 2 --name focus01
```

评估不加 `--execute` 仅预览。标称评估关闭质量、质心、材质、关节初始扰动与观测噪声。panel 从验证集确定性抽取最多 96 段，val 用于选优，test 留作最终复验。汇总见 `runs/<名称>/summary.json`。失败强化只接受当前训练集的非空真子集，按首次失败帧采样，目标约 55% 的重置来自失败动作。更换数据或模型后应重跑扫描。

## 文件校验与测试

- 运行 `python3.11 scripts/verify_release.py` 检查 29 个关节的映射、网格、配置和权重。若权重只有几百字节，运行 `git lfs pull` 后重新校验。
- 安装训练环境和官方引擎后，运行 `.venv/train/bin/python tests/test_commands.py` 检查多卡命令及 Hydra 配置。评估测试需要配对数据。
- 仓库包含 T1 模型、9857 检查点和[演示视频](T1-SONIC.mp4)。训练数据、官方引擎、运行环境和实验输出需在本地准备。使用及分发说明见 [NOTICE.md](NOTICE.md)。
