# 添加自己的机器人

默认 `configs/robots/t1.json` 对应 `assets/t1/urdf/retarget.urdf`。该 URDF 包含左右脚尖辅助标记。训练用 `urdf/sonic.urdf` 与 `mjcf/sonic.xml`。其中的 G1 名称是兼容官方接口的别名。几何和关节仍取自 T1。

## 通用重定向

1. 把 URDF 和网格放入 `assets/mybot/`。保证模型为树形人形骨架，有躯干、双臂、左右腿，主动关节为有上下限的旋转关节。每个关节给出显式单位轴和速度限制，根节点为浮动基座对应的实体连杆。脚掌缺少独立的前掌标记时，可仿照 T1 增加固定关节和脚尖标记连杆。
2. 复制 `configs/robots/custom_example.json` 为 `configs/robots/mybot.json`。示例使用 T1 文件展示字段，修改 id、urdf、torso、links 和 regularize。id 仅使用小写字母、数字、短横线或下划线，以字母开头。保留 profile 为 generic。
3. links 左侧是 15 个人体语义，右侧填各自的 URDF 连杆名，不能重复。torso 填躯干连杆名。regularize 填应靠近静止位的关节名。检查左右、前后、脚尖方向和手腕局部坐标。scale_xy 同时缩放根部和腿部三轴及上身水平位移，scale_upper_z 控制上身相对高度。数值需要根据实际比例调整。可选的 joint_order 是全部主动关节的有序名称列表，rest 是这些关节到静止角度（弧度）的完整字典。
4. 运行下列命令。首次先检查少量动作。不同模型、不同参数使用不同输出目录。

```bash
./retarget.sh --robot configs/robots/mybot.json --input datasets/soma_uniform/bvh --gpus 0 --limit 5 --output datasets/mybot_smoke
./quality.sh datasets/mybot_smoke
./retarget.sh --robot configs/robots/mybot.json --gpus 0,1
```

默认写入 `datasets/custom/mybot/motionlib/`，输出保留 joint_names 与模型自由度顺序。dof 的单位为弧度，root_rot 使用 xyzw，root_trans_offset 使用米。SMPL 真值来自另行下载的配对文件，机器人记录中的 smpl_joints 仅为兼容占位。

**适用范围**　通用模式复用 PyRoki 全身求解、限位、时间轴和基础检查。专用腕部、足底和接触求解器依赖 T1 连杆位置、碰撞几何与关节顺序，不对不同结构生搬硬套。通用输出不会写进 T1 的训练集。训练异构机器人还需要适配训练模型、控制参数、动作与观测维度、奖励和对应初始权重。直接换 URDF 无法让 T1 的 9857 策略控制任意机器人。
