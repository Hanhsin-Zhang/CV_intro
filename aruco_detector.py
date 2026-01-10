#!/usr/bin/env python3
"""
ArUco Marker Detection and Pose Estimation Tool
Reads images from ./pictures/ directory containing 'target' in filename
and performs ArUco marker detection and pose estimation.
"""

import cv2
import numpy as np
import yaml
from pathlib import Path
import glob
import sys


def find_target_images(pictures_dir):
    """
    查找pictures目录下文件名包含'target'的图片文件
    
    Args:
        pictures_dir: 图片目录路径
        
    Returns:
        图片文件路径列表
    """
    pictures_path = Path(pictures_dir)
    
    if not pictures_path.exists():
        print(f"错误: 目录 '{pictures_dir}' 不存在")
        return []
    
    # 支持的图片格式
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    
    target_images = []
    for ext in image_extensions:
        # 查找包含'target'的文件
        pattern = str(pictures_path / f'*target*{ext}')
        target_images.extend(glob.glob(pattern))
        # 也查找target开头的文件
        pattern = str(pictures_path / f'target*{ext}')
        for img in glob.glob(pattern):
            if img not in target_images:
                target_images.append(img)
    
    return sorted(target_images)


def detect_aruco_markers(image, dictionary, parameters):
    """
    检测图像中的ArUco标记（兼容新旧OpenCV版本）
    
    Args:
        image: 输入图像
        dictionary: ArUco字典
        parameters: 检测器参数
        
    Returns:
        marker_corners: 标记角点列表
        marker_ids: 标记ID列表
        rejected_candidates: 被拒绝的候选标记
    """
    # 检查OpenCV版本，兼容新旧API
    opencv_version = cv2.__version__.split('.')
    major_version = int(opencv_version[0])
    minor_version = int(opencv_version[1])
    
    # OpenCV 4.7+ 使用新的API
    if major_version > 4 or (major_version == 4 and minor_version >= 7):
        # 新API: 使用 ArucoDetector
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        marker_corners, marker_ids, rejected_candidates = detector.detectMarkers(image)
    else:
        # 旧API: 直接调用函数
        marker_corners, marker_ids, rejected_candidates = cv2.aruco.detectMarkers(
            image, dictionary, parameters=parameters
        )
    
    return marker_corners, marker_ids, rejected_candidates


def estimate_pose(marker_corners, marker_size, camera_matrix, dist_coeffs):
    """
    估计ArUco标记的姿态（兼容新旧OpenCV版本）
    
    Args:
        marker_corners: 标记角点
        marker_size: 标记实际尺寸（毫米）
        camera_matrix: 相机内参矩阵
        dist_coeffs: 畸变系数
        
    Returns:
        rvecs: 旋转向量列表
        tvecs: 平移向量列表
    """
    # 检查OpenCV版本
    opencv_version = cv2.__version__.split('.')
    major_version = int(opencv_version[0])
    minor_version = int(opencv_version[1])
    
    # 将marker_size从毫米转换为米（solvePnP使用米）
    marker_size_m = marker_size / 1000.0
    
    # 定义标记的3D世界坐标（相对于标记中心）
    # 角点顺序：左上、右上、右下、左下
    half_size = marker_size_m / 2.0
    obj_points_template = np.array([
        [-half_size, half_size, 0],   # 左上
        [half_size, half_size, 0],    # 右上
        [half_size, -half_size, 0],   # 右下
        [-half_size, -half_size, 0]   # 左下
    ], dtype=np.float32)
    
    rvecs = []
    tvecs = []
    
    # OpenCV 4.7+ 需要使用 solvePnP
    if major_version > 4 or (major_version == 4 and minor_version >= 7):
        # 新API: 使用 solvePnP 为每个标记估计姿态
        for corners in marker_corners:
            # corners 的形状是 (1, 4, 2)，需要转换为 (4, 2)
            corners_2d = corners[0].astype(np.float32)
            
            # 使用 solvePnP 估计姿态
            success, rvec, tvec = cv2.solvePnP(
                obj_points_template,
                corners_2d,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if success:
                rvecs.append(rvec)
                tvecs.append(tvec)
            else:
                # 如果失败，添加零向量作为占位符
                rvecs.append(np.zeros((3, 1), dtype=np.float64))
                tvecs.append(np.zeros((3, 1), dtype=np.float64))
        
        # 转换为numpy数组以便后续处理
        if rvecs:
            rvecs = np.array(rvecs)
            tvecs = np.array(tvecs)
        else:
            rvecs = np.array([])
            tvecs = np.array([])
    else:
        # 旧API: 使用 estimatePoseSingleMarkers
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            marker_corners, marker_size, camera_matrix, dist_coeffs
        )
    
    return rvecs, tvecs


def rotation_vector_to_euler(rvec):
    """
    将旋转向量转换为欧拉角（roll, pitch, yaw）
    
    Args:
        rvec: 旋转向量 (3x1)
        
    Returns:
        roll, pitch, yaw 角度（度）
    """
    # 将旋转向量转换为旋转矩阵
    R, _ = cv2.Rodrigues(rvec)
    
    # 从旋转矩阵提取欧拉角
    # 使用ZYX顺序（yaw, pitch, roll）
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    
    singular = sy < 1e-6
    
    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0
    
    # 转换为角度
    roll_deg = np.degrees(roll)
    pitch_deg = np.degrees(pitch)
    yaw_deg = np.degrees(yaw)
    
    return roll_deg, pitch_deg, yaw_deg


def visualize_results(image, marker_corners, marker_ids, rvecs, tvecs, 
                     camera_matrix, dist_coeffs, marker_size):
    """
    在图像上可视化检测结果（兼容新旧OpenCV版本）
    
    Args:
        image: 输入图像
        marker_corners: 标记角点
        marker_ids: 标记ID
        rvecs: 旋转向量
        tvecs: 平移向量
        camera_matrix: 相机内参矩阵
        dist_coeffs: 畸变系数
        marker_size: 标记尺寸（毫米）
    """
    # 绘制检测到的标记
    # drawDetectedMarkers 在所有OpenCV版本中都是模块级函数
    cv2.aruco.drawDetectedMarkers(image, marker_corners, marker_ids)
    
    # 绘制每个标记的坐标轴
    # 将marker_size从毫米转换为米（drawFrameAxes使用米）
    axis_length = (marker_size / 1000.0) * 0.5
    
    if rvecs is not None and tvecs is not None and len(rvecs) > 0:
        for i in range(len(rvecs)):
            # 确保 rvec 和 tvec 是正确的格式
            rvec = rvecs[i]
            tvec = tvecs[i]
            
            # 如果是一维数组，需要reshape
            if len(rvec.shape) == 1:
                rvec = rvec.reshape(3, 1)
            if len(tvec.shape) == 1:
                tvec = tvec.reshape(3, 1)
            
            # 绘制坐标轴
            cv2.drawFrameAxes(image, camera_matrix, dist_coeffs, 
                            rvec, tvec, axis_length)
            
            # 获取标记ID
            marker_id = marker_ids[i][0] if marker_ids is not None and i < len(marker_ids) else i
            
            # 获取标记中心位置（用于文本显示）
            corners = marker_corners[i][0]
            center_x = int(np.mean(corners[:, 0]))
            center_y = int(np.mean(corners[:, 1]))
            
            # 计算文本显示位置（在标记下方）
            text_y = center_y + 50
            
            # 格式化位置信息（转换为毫米）
            pos_x_mm = tvec[0][0] * 1000  # 米转毫米
            pos_y_mm = tvec[1][0] * 1000
            pos_z_mm = tvec[2][0] * 1000
            
            # 转换为欧拉角
            roll, pitch, yaw = rotation_vector_to_euler(rvec)
            
            # 在图像上显示PnP结果
            # 第一行：标记ID和位置
            text1 = f"ID:{marker_id} Pos:({pos_x_mm:.1f},{pos_y_mm:.1f},{pos_z_mm:.1f})mm"
            cv2.putText(image, text1, (center_x - 150, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 第二行：姿态信息
            text2 = f"RPY:({roll:.1f},{pitch:.1f},{yaw:.1f})deg"
            cv2.putText(image, text2, (center_x - 150, text_y + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    
    return image


def load_camera_params(yaml_path='camera_params.yaml'):
    """
    从YAML文件加载相机参数
    
    Args:
        yaml_path: YAML文件路径
        
    Returns:
        camera_matrix: 相机内参矩阵
        dist_coeffs: 畸变系数
        image_width: 图像宽度
        image_height: 图像高度
    """
    try:
        with open(yaml_path, 'r') as f:
            content = f.read()
        
        # 移除YAML头部指令（如果存在）
        if content.startswith('%YAML:'):
            lines = content.split('\n')
            # 跳过以%开头的行
            content = '\n'.join([line for line in lines if not line.strip().startswith('%')])
        
        data = yaml.safe_load(content)
        
        # 解析相机内参矩阵
        cam_data = data['camera_matrix']['data']
        camera_matrix = np.array(cam_data, dtype=np.float64).reshape(3, 3)
        
        # 解析畸变系数
        dist_data = data['distortion_coefficients']['data']
        dist_coeffs = np.array(dist_data, dtype=np.float64)
        
        # 获取图像尺寸
        image_width = data.get('image_width', 1920)
        image_height = data.get('image_height', 1080)
        
        print(f"成功从 '{yaml_path}' 加载相机参数")
        print(f"图像尺寸: {image_width}x{image_height}")
        
        return camera_matrix, dist_coeffs, image_width, image_height
        
    except FileNotFoundError:
        print(f"警告: 未找到相机参数文件 '{yaml_path}'，使用默认参数")
        # 默认参数（与原C++代码相同）
        camera_matrix = np.array([
            [3064.16, 0, 590.507],
            [0, 3360.29, 944.774],
            [0, 0, 1]
        ], dtype=np.float64)
        
        dist_coeffs = np.array([1.0028, -0.2904, 0.1990, -0.0646, 0], dtype=np.float64)
        return camera_matrix, dist_coeffs, 1920, 1080
        
    except (KeyError, yaml.YAMLError) as e:0
        print(f"错误: 无法解析相机参数文件 '{yaml_path}': {e}").
        print("使用默认参数")
        camera_matrix = np.array([
            [3064.16, 0, 590.507],
            [0, 3360.29, 944.774],
            [0, 0, 1]
        ], dtype=np.float64)
        
        dist_coeffs = np.array([1.0028, -0.2904, 0.1990, -0.0646, 0], dtype=np.float64)
        return camera_matrix, dist_coeffs, 1920, 1080


def main():
    """主函数"""
    import argparse
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description='ArUco标记检测和姿态估计工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python aruco_detector.py
  python aruco_detector.py --camera-params my_camera.yaml
  python aruco_detector.py --marker-size 150 --pictures-dir my_pictures
        """
    )
    parser.add_argument(
        '--camera-params', '-c',
        type=str,
        default='camera_params.yaml',
        help='相机参数YAML文件路径（默认: camera_params.yaml）'
    )
    parser.add_argument(
        '--marker-size', '-s',
        type=float,
        default=250.0,
        help='ArUco标记实际尺寸，单位：毫米（默认: 250）'
    )
    parser.add_argument(
        '--pictures-dir', '-d',
        type=str,
        default='pictures',
        help='图片目录路径（默认: pictures）'
    )
    parser.add_argument(
        '--dictionary', '-dict',
        type=str,
        default='DICT_7X7_250',
        choices=['DICT_4X4_50', 'DICT_4X4_100', 'DICT_4X4_250', 'DICT_4X4_1000',
                'DICT_5X5_50', 'DICT_5X5_100', 'DICT_5X5_250', 'DICT_5X5_1000',
                'DICT_6X6_50', 'DICT_6X6_100', 'DICT_6X6_250', 'DICT_6X6_1000',
                'DICT_7X7_50', 'DICT_7X7_100', 'DICT_7X7_250', 'DICT_7X7_1000'],
        help='ArUco字典类型（默认: DICT_7X7_250）'
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("ArUco标记检测和姿态估计工具")
    print("="*60)
    print(f"相机参数文件: {args.camera_params}")
    print(f"标记尺寸: {args.marker_size}mm")
    print(f"图片目录: {args.pictures_dir}")
    print(f"ArUco字典: {args.dictionary}")
    print("="*60)
    
    # 从YAML文件加载相机参数
    camera_matrix, dist_coeffs, image_width, image_height = load_camera_params(args.camera_params)
    
    marker_size = args.marker_size  # 标记实际尺寸（毫米）
    
    # 检查OpenCV版本并设置ArUco字典和检测器参数
    opencv_version = cv2.__version__.split('.')
    major_version = int(opencv_version[0])
    minor_version = int(opencv_version[1])
    
    print(f"检测到 OpenCV 版本: {cv2.__version__}")
    
    # 根据命令行参数选择ArUco字典
    dict_mapping = {
        'DICT_4X4_50': cv2.aruco.DICT_4X4_50,
        'DICT_4X4_100': cv2.aruco.DICT_4X4_100,
        'DICT_4X4_250': cv2.aruco.DICT_4X4_250,
        'DICT_4X4_1000': cv2.aruco.DICT_4X4_1000,
        'DICT_5X5_50': cv2.aruco.DICT_5X5_50,
        'DICT_5X5_100': cv2.aruco.DICT_5X5_100,
        'DICT_5X5_250': cv2.aruco.DICT_5X5_250,
        'DICT_5X5_1000': cv2.aruco.DICT_5X5_1000,
        'DICT_6X6_50': cv2.aruco.DICT_6X6_50,
        'DICT_6X6_100': cv2.aruco.DICT_6X6_100,
        'DICT_6X6_250': cv2.aruco.DICT_6X6_250,
        'DICT_6X6_1000': cv2.aruco.DICT_6X6_1000,
        'DICT_7X7_50': cv2.aruco.DICT_7X7_50,
        'DICT_7X7_100': cv2.aruco.DICT_7X7_100,
        'DICT_7X7_250': cv2.aruco.DICT_7X7_250,
        'DICT_7X7_1000': cv2.aruco.DICT_7X7_1000,
    }
    
    dict_type = dict_mapping.get(args.dictionary, cv2.aruco.DICT_7X7_250)
    
    if major_version > 4 or (major_version == 4 and minor_version >= 7):
        # 新API
        dictionary = cv2.aruco.getPredefinedDictionary(dict_type)
        parameters = cv2.aruco.DetectorParameters()
    else:
        # 旧API
        dictionary = cv2.aruco.getPredefinedDictionary(dict_type)
        parameters = cv2.aruco.DetectorParameters()
    
    # 查找图片目录
    pictures_dir = Path(args.pictures_dir)
    
    # 查找包含'target'的图片文件
    target_images = find_target_images(pictures_dir)
    
    if not target_images:
        print(f"未找到包含'target'的图片文件在目录 '{pictures_dir}' 中")
        print(f"请确保在 '{pictures_dir}' 目录下放置文件名包含'target'的图片")
        return
    
    print(f"找到 {len(target_images)} 张图片:")
    for img_path in target_images:
        print(f"  - {img_path}")
    print()
    
    # 处理每张图片
    for img_path in target_images:
        print(f"处理: {img_path}")
        
        # 读取图片
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  错误: 无法读取图片 '{img_path}'")
            continue
        
        # 创建输出图像的副本
        output_image = image.copy()
        
        # 转换为灰度图进行检测
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 检测ArUco标记
        marker_corners, marker_ids, rejected_candidates = detect_aruco_markers(
            gray, dictionary, parameters
        )
        
        if marker_ids is None or len(marker_ids) == 0:
            print(f"  未检测到ArUco标记")
            cv2.imshow("Detection Result", output_image)
            print(f"  按任意键继续下一张图片...")
            cv2.waitKey(0)
            continue
        
        print(f"  检测到 {len(marker_ids)} 个标记: {marker_ids.flatten().tolist()}")
        
        # 估计姿态
        rvecs, tvecs = estimate_pose(
            marker_corners, marker_size, camera_matrix, dist_coeffs
        )
        
        # 可视化结果
        output_image = visualize_results(
            output_image, marker_corners, marker_ids, rvecs, tvecs,
            camera_matrix, dist_coeffs, marker_size
        )
        
        # 显示结果
        window_name = f"ArUco Detection: {Path(img_path).name}"
        cv2.imshow(window_name, output_image)
        
        # 打印姿态信息
        for i, (rvec, tvec) in enumerate(zip(rvecs, tvecs)):
            print(f"  标记 {marker_ids[i][0]}:")
            print(f"    旋转向量: {rvec.flatten()}")
            print(f"    平移向量: {tvec.flatten()}")
        
        print(f"  按任意键继续下一张图片，按'q'键退出...")
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
        cv2.destroyAllWindows()
    
    print("\n处理完成!")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n用户中断程序")
        cv2.destroyAllWindows()
        sys.exit(0)
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)