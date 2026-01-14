# 相机标定与ArUco标记检测工具

一个完整的计算机视觉工具包，用于相机标定和ArUco标记检测。包含三个主要工具：相机标定、棋盘格尺寸测试和ArUco标记检测。

## 🎯 项目概述

本项目提供了一套完整的计算机视觉工具，帮助您：

1. **相机标定** - 使用棋盘格图片计算相机内参和畸变系数
2. **棋盘格尺寸测试** - 自动检测棋盘格的最佳尺寸
3. **ArUco标记检测** - 检测ArUco标记并估计其3D姿态

## 📁 项目结构

```
camera/
├── pictures/                    # 图片目录
│   ├── calib/                  # 标定图片目录（已包含210张棋盘格图片）
│   │   ├── calib1.jpg
│   │   ├── calib2.jpg
│   │   └── ... (210张图片)
│   └── target.jpg              # 示例ArUco标记图片
├── aruco_detector.py           # ArUco标记检测主程序
├── camera_calibration.py       # 相机标定工具
├── test_pattern_size.py        # 棋盘格尺寸测试工具
├── camera_params.yaml          # 相机标定参数文件
├── pyproject.toml              # 项目依赖配置
├── uv.lock                     # 依赖锁定文件
├── .gitignore                  # Git忽略文件
└── README.md                   # 本文件
```

## 🚀 快速开始

### 环境要求

- **Python**: >= 3.8
- **包管理器**: uv（推荐）或 pip

### 安装步骤

#### 1. 安装 uv（推荐）

**Linux/macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

#### 2. 安装项目依赖

在项目根目录下执行：
```bash
uv sync
```

这将会：
- 创建虚拟环境
- 安装所有依赖包（OpenCV, NumPy, PyYAML）
- 准备运行环境

## 🔧 工具使用指南

### 1. 相机标定工具 (`camera_calibration.py`)

**用途**: 使用棋盘格图片计算相机内参和畸变系数。

#### 使用方法

```bash
# 基本用法（使用默认参数）
uv run camera_calibration.py

# 自定义参数
uv run camera_calibration.py \
  --pattern 11x8 \          # 棋盘格内角点数（宽x高）
  --square-size 40 \        # 方格尺寸（毫米）
  --calib-dir pictures/calib \  # 标定图片目录
  --output my_camera.yaml   # 输出文件
```

#### 参数说明

| 参数 | 简写 | 默认值 | 说明 |
|------|------|--------|------|
| `--pattern` | `-p` | `11x8` | 棋盘格内角点数，格式"宽x高" |
| `--square-size` | `-s` | `40.0` | 方格实际尺寸（毫米） |
| `--calib-dir` | `-d` | `pictures/calib` | 标定图片目录 |
| `--output` | `-o` | `camera_params.yaml` | 输出YAML文件路径 |

#### 工作流程

1. **扫描图片目录** - 自动查找所有标定图片
2. **检测棋盘格** - 在每张图片中检测棋盘格角点
3. **迭代标定** - 进行相机标定并计算重投影误差
4. **优化样本** - 交互式移除误差过大的图片
5. **保存结果** - 生成标准的OpenCV格式YAML文件

#### 输出文件格式

生成的 `camera_params.yaml` 文件包含：
- 相机内参矩阵（3×3）
- 畸变系数（5个参数）
- 图像尺寸（宽×高）

### 2. 棋盘格尺寸测试工具 (`test_pattern_size.py`)

**用途**: 自动测试并推荐最佳的棋盘格尺寸。

#### 使用方法

```bash
# 自动测试常见棋盘格尺寸
uv run test_pattern_size.py
```

#### 功能特点

- 自动测试12种常见棋盘格尺寸
- 计算每种尺寸的检测成功率
- 推荐最佳尺寸供标定使用
- 快速验证标定图片质量

#### 支持的尺寸

```
9x6, 10x7, 11x8, 12x9,
7x5, 8x6, 9x7, 10x8,
6x4, 7x6, 8x7, 9x8
```

### 3. ArUco标记检测工具 (`aruco_detector.py`)

**用途**: 检测ArUco标记并估计其3D姿态。

#### 使用方法

```bash
# 基本用法
uv run aruco_detector.py

# 自定义参数
uv run aruco_detector.py \
  --camera-params camera_params.yaml \  # 相机参数文件
  --marker-size 250 \                   # 标记实际尺寸（毫米）
  --pictures-dir pictures \             # 图片目录
  --dictionary DICT_7X7_250             # ArUco字典类型
```

#### 参数说明

| 参数 | 简写 | 默认值 | 说明 |
|------|------|--------|------|
| `--camera-params` | `-c` | `camera_params.yaml` | 相机参数YAML文件 |
| `--marker-size` | `-s` | `250.0` | ArUco标记实际尺寸（毫米） |
| `--pictures-dir` | `-d` | `pictures` | 图片目录路径 |
| `--dictionary` | `-dict` | `DICT_7X7_250` | ArUco字典类型 |

#### 支持的ArUco字典

```
DICT_4X4_50, DICT_4X4_100, DICT_4X4_250, DICT_4X4_1000
DICT_5X5_50, DICT_5X5_100, DICT_5X5_250, DICT_5X5_1000
DICT_6X6_50, DICT_6X6_100, DICT_6X6_250, DICT_6X6_1000
DICT_7X7_50, DICT_7X7_100, DICT_7X7_250, DICT_7X7_1000
```

#### 图片要求

- 图片文件名必须包含"target"字样
- 支持的格式：`.jpg`, `.jpeg`, `.png`（大小写不敏感）
- 示例文件名：`target.jpg`, `target1.png`, `my_target_image.jpg`

#### 输出信息

程序会显示：
- 检测到的标记数量和ID
- 每个标记的3D位置（毫米）
- 旋转角度（roll, pitch, yaw）
- 可视化结果（标记边界框和坐标轴）

## 📊 完整工作流程

### 步骤1：准备标定图片
1. 确保 `pictures/calib/` 目录中有棋盘格图片
2. 项目已包含210张示例图片，可直接使用

### 步骤2：测试棋盘格尺寸
```bash
uv run test_pattern_size.py
```
记录推荐的棋盘格尺寸。

### 步骤3：进行相机标定
```bash
uv run camera_calibration.py --pattern <推荐尺寸>
```
按照提示交互式优化标定结果。

### 步骤4：准备ArUco标记图片
1. 在 `pictures/` 目录下放置包含ArUco标记的图片
2. 确保文件名包含"target"字样

### 步骤5：运行ArUco检测
```bash
uv run aruco_detector.py
```
查看检测结果和3D姿态信息。

## 🔍 技术细节

### 相机标定算法
- 使用OpenCV的 `cv2.calibrateCamera` 函数
- 支持迭代优化，可移除重投影误差过大的样本
- 输出标准的OpenCV YAML格式

### ArUco检测算法
- 兼容OpenCV 4.7+的新API和旧API
- 使用 `solvePnP` 进行姿态估计
- 支持多种ArUco字典类型
- 自动处理不同OpenCV版本的API差异

### 坐标系统
- **世界坐标系**: 右手坐标系，Z轴向上
- **相机坐标系**: 右手坐标系，Z轴指向相机前方
- **图像坐标系**: 左上角为原点，向右为X轴，向下为Y轴

## 🐛 故障排除

### 常见问题

#### 问题1：找不到图片文件
**解决方法：**
- 检查图片目录路径是否正确
- 确保图片文件名符合要求（标定图片在calib目录，ArUco图片包含"target"）
- 检查图片格式是否支持（jpg, jpeg, png）

#### 问题2：棋盘格检测失败
**可能原因：**
- 棋盘格尺寸设置错误
- 图片质量不佳（模糊、过曝、欠曝）
- 棋盘格未完全在视野内

**解决方法：**
- 使用 `test_pattern_size.py` 测试最佳尺寸
- 确保棋盘格清晰可见
- 调整光照条件

#### 问题3：ArUco标记未检测到
**可能原因：**
- 使用了错误的ArUco字典
- 标记太小或模糊
- 光照条件不佳

**解决方法：**
- 确认使用的ArUco字典与标记生成时一致
- 确保标记完整可见
- 调整图片亮度和对比度

#### 问题4：姿态估计不准确
**可能原因：**
- 相机标定参数不准确
- 标记尺寸设置错误
- 相机与标记距离过远

**解决方法：**
- 重新进行相机标定
- 准确测量标记的实际尺寸
- 确保标记在合适的距离范围内

### 调试技巧

1. **查看详细输出**: 所有工具都提供详细的处理日志
2. **检查中间结果**: 标定工具会显示每张图片的检测状态
3. **验证参数**: 使用 `--help` 查看所有可用参数
4. **测试单个功能**: 先确保每个工具单独工作正常

## 📝 注意事项

1. **标定图片质量**: 标定图片应覆盖整个视野，棋盘格应在不同位置和角度
2. **标记尺寸**: ArUco标记的实际尺寸必须准确测量
3. **光照条件**: 避免强烈的反光和阴影
4. **OpenCV版本**: 工具自动兼容不同版本的OpenCV API
5. **文件路径**: 使用相对路径时，确保在项目根目录下运行

## 🤝 贡献指南

欢迎提交Issue和Pull Request来改进这个项目。

### 开发环境设置

```bash
# 克隆项目
git clone <repository-url>
cd camera

# 安装开发依赖
uv sync --dev

# 运行测试
uv run pytest
```

### 代码规范

- 使用Python 3.8+语法
- 遵循PEP 8代码风格
- 添加适当的文档字符串
- 包含类型提示

## 📄 许可证

本项目基于原C++代码转换而来，仅供学习和研究使用。

## 🙏 致谢

- OpenCV社区提供的优秀计算机视觉库
- ArUco标记系统的开发者
- 所有贡献者和用户

---

**提示**: 首次使用建议按照"完整工作流程"逐步操作，熟悉每个工具的功能和参数 。