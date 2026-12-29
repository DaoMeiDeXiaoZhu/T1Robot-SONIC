# 来源和分发说明

- 训练入口调用 [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic) 的 GEAR SONIC。引擎和运行环境不随源码分发。
- 关键点转换使用 [NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions/tree/13de0cccd06f53ce5c9cf9ec7d1932c7da73610f)。`retarget/solver.py` 由该路线改编，保留上游版权信息，针对 T1 改动了骨架映射、比例、有效边求解及批处理方式。相关 Apache 2.0 文本见 [retarget/LICENSE-ProtoMotions](retarget/LICENSE-ProtoMotions)。运动学求解依赖 [PyRoki](https://github.com/chungmin99/pyroki/tree/388e43e1fc0d0ee382968d3dd72970fd62a0450c) 和 [jaxls](https://github.com/brentyi/jaxls/tree/50a58be88c5ef74532f09e3f55268b4f02c490e3)。
- 项目不含 Bones-SEED 动作数据、SMPL 配对文件或下载凭据。请分别阅读 [Bones-SEED 条款](https://bones.studio/info/seed-license)、[GEAR-SONIC 模型说明及许可](https://huggingface.co/nvidia/GEAR-SONIC) 与 [Isaac Sim](https://developer.nvidia.com/isaac/sim) 的相关条款后再获取使用。
- 随目录保存的 T1 模型、网格和微调权重来自本项目。此文件不授予第三方资产或训练数据的再分发许可。公开发布前由权利人确认代码、模型、网格和检查点的可发布范围，再选定项目许可。项目没有替用户发布到任何外部服务。
