# ArUco 标记检测工具

基于 OpenCV 的 ArUco 二维码检测和姿态估计工具，支持从图片文件中检测 ArUco 标记并估计其 3D 姿态。

## 功能特性

- 自动扫描 `pictures/` 目录下包含 "target" 的图片文件
- ArUco 标记检测（使用 DICT_7X7_250 字典）
- 3D 姿态估计（基于相机标定参数）
- 可视化显示检测结果和坐标轴
- 跨平台支持（Windows 10/11, Ubuntu）

## 环境要求

- Python >= 3.8
- uv（Python 包管理器）

## 安装步骤

### 1. 安装 uv

**Windows:**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Linux/macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 安装项目依赖

在项目根目录下执行：

```bash
uv sync
```

或者直接运行：

```bash
uv run aruco_detector.py
```

（uv 会自动安装依赖）

## 使用方法

### 1. 准备图片

在项目根目录下创建 `pictures/` 文件夹，并将包含 ArUco 标记的图片放入其中。图片文件名需要包含 "target" 字样，例如：
- `target.jpg`
- `target1.png`
- `my_target_image.jpg`
- `target_marker.png`

支持的图片格式：`.jpg`, `.jpeg`, `.png`（大小写不敏感）

### 2. 运行程序

使用 uv 运行：

```bash
uv run aruco_detector.py
```

或者激活环境后运行：

```bash
uv venv
source .venv/bin/activate  # Linux/macOS
# 或
.venv\Scripts\activate  # Windows

python aruco_detector.py
```

### 3. 查看结果

程序会：
1. 自动扫描 `pictures/` 目录
2. 逐张处理包含 "target" 的图片
3. 显示检测结果窗口，包含：
   - 检测到的标记边界框
   - 标记 ID
   - 3D 坐标轴（红色=X轴，绿色=Y轴，蓝色=Z轴）
4. 在终端输出检测到的标记数量和姿态信息

**操作说明：**
- 按任意键继续下一张图片
- 按 'q' 键退出程序

## 相机标定参数

程序使用预定义的相机标定参数：

- **相机内参矩阵 (camera_matrix):**
  ```
  [727.8882, 0,       602.4773]
  [0,        727.9312, 429.8262]
  [0,        0,        1       ]
  ```

- **畸变系数 (dist_coeffs):**
  ```
  [0.0984, -0.1284, 0, 0, 0]
  ```

- **标记尺寸:** 250 毫米

如果需要使用不同的标定参数，请修改 `aruco_detector.py` 中的相应值。

## 项目结构

```
camera/
├── pictures/              # 图片目录（需要创建）
│   └── target*.jpg/png   # 待检测的图片
├── aruco_detector.py     # 主程序
├── pyproject.toml        # uv 项目配置
└── README.md             # 本文件
```

## 故障排除

### 问题：找不到图片文件

**解决方法：**
- 确保 `pictures/` 目录存在于项目根目录
- 确保图片文件名包含 "target" 字样
- 检查图片格式是否为支持的格式（jpg, jpeg, png）

### 问题：未检测到标记

**可能原因：**
- 图片中没有 ArUco 标记
- 标记不在使用的字典范围内（DICT_7X7_250）
- 标记太小或模糊
- 光照条件不佳

**解决方法：**
- 确保使用 DICT_7X7_250 生成的标记
- 调整图片亮度/对比度
- 确保标记完整可见

### 问题：uv 命令不存在

**解决方法：**
- 按照安装步骤重新安装 uv
- 检查 PATH 环境变量是否包含 uv 的安装路径
- Windows 用户可能需要重新打开终端窗口

## 技术细节

- **ArUco 字典:** DICT_7X7_250（7×7 网格，250 个标记）
- **姿态估计算法:** `cv2.aruco.estimatePoseSingleMarkers`
- **坐标系统:** 右手坐标系，Z 轴指向标记外（从相机视角看）

## 许可证

本项目基于原 C++ 代码转换而来，仅供学习和研究使用。

