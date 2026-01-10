#!/usr/bin/env python3
"""
相机内参标定工具
从标定板图片中检测棋盘格，进行相机标定，并迭代移除重投影误差过大的样本
"""

import cv2
import numpy as np
import yaml
import argparse
from pathlib import Path
from typing import List, Tuple
import glob


def parse_pattern(pattern_str: str) -> Tuple[int, int]:
    """
    解析棋盘格尺寸字符串
    
    Args:
        pattern_str: 格式为 "宽x高" 的字符串，例如 "11x8"
        
    Returns:
        (width, height) 元组
    """
    try:
        parts = pattern_str.lower().split('x')
        if len(parts) != 2:
            raise ValueError
        width, height = int(parts[0]), int(parts[1])
        return width, height
    except (ValueError, IndexError):
        raise ValueError(f"无效的棋盘格尺寸格式: {pattern_str}。请使用格式 '宽x高'，例如 '11x8'")


def find_calibration_images(calib_dir: Path) -> List[Path]:
    """
    查找标定图片目录下的所有图片文件
    
    Args:
        calib_dir: 标定图片目录路径
        
    Returns:
        图片文件路径列表
    """
    if not calib_dir.exists():
        raise FileNotFoundError(f"标定图片目录不存在: {calib_dir}")
    
    # 支持的图片格式
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    
    images = []
    for ext in image_extensions:
        pattern = str(calib_dir / ext)
        images.extend(glob.glob(pattern))
    
    return sorted([Path(img) for img in images])


def detect_chessboard(image: np.ndarray, pattern_size: Tuple[int, int]) -> Tuple[bool, np.ndarray]:
    """
    检测图像中的棋盘格角点
    
    Args:
        image: 输入图像（灰度图）
        pattern_size: 棋盘格内角点数 (width, height)
        
    Returns:
        (success, corners) 成功标志和角点坐标
    """
    # 检测棋盘格角点
    ret, corners = cv2.findChessboardCorners(
        image, 
        pattern_size,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + 
              cv2.CALIB_CB_NORMALIZE_IMAGE + 
              cv2.CALIB_CB_FAST_CHECK
    )
    
    if ret:
        # 亚像素级精确化
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(
            image, corners, (11, 11), (-1, -1), criteria
        )
    
    return ret, corners


def prepare_object_points(pattern_size: Tuple[int, int], square_size: float) -> np.ndarray:
    """
    准备棋盘格的3D世界坐标点
    
    Args:
        pattern_size: 棋盘格内角点数 (width, height)
        square_size: 方格尺寸（米）
        
    Returns:
        3D坐标点数组，形状为 (width * height, 3)
    """
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size  # 转换为实际尺寸（米）
    return objp


def calibrate_camera(objpoints: List[np.ndarray], 
                    imgpoints: List[np.ndarray], 
                    image_shape: Tuple[int, int]) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    进行相机标定
    
    Args:
        objpoints: 3D世界坐标点列表
        imgpoints: 2D图像坐标点列表
        image_shape: 图像尺寸 (height, width)
        
    Returns:
        (ret, camera_matrix, dist_coeffs, rvecs, tvecs)
    """
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, 
        imgpoints, 
        image_shape, 
        None, 
        None,
        flags=cv2.CALIB_FIX_K3  # 固定k3，通常不需要使用k3
    )
    return ret, camera_matrix, dist_coeffs, rvecs, tvecs


def compute_reprojection_errors(objpoints: List[np.ndarray],
                               imgpoints: List[np.ndarray],
                               camera_matrix: np.ndarray,
                               dist_coeffs: np.ndarray,
                               rvecs: List[np.ndarray],
                               tvecs: List[np.ndarray]) -> List[float]:
    """
    计算每张图片的重投影误差
    
    Args:
        objpoints: 3D世界坐标点列表
        imgpoints: 2D图像坐标点列表
        camera_matrix: 相机内参矩阵
        dist_coeffs: 畸变系数
        rvecs: 旋转向量列表
        tvecs: 平移向量列表
        
    Returns:
        每张图片的平均重投影误差列表
    """
    errors = []
    
    for i in range(len(objpoints)):
        # 重投影
        imgpoints2, _ = cv2.projectPoints(
            objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
        )
        
        # 计算误差
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        errors.append(error)
    
    return errors


def print_statistics(errors: List[float], image_paths: List[Path]):
    """
    打印误差统计信息
    
    Args:
        errors: 重投影误差列表
        image_paths: 对应的图片路径列表
    """
    errors_array = np.array(errors)
    
    print("\n" + "="*60)
    print("重投影误差统计")
    print("="*60)
    print(f"有效样本数量: {len(errors)}")
    print(f"误差最大值:   {np.max(errors_array):.4f} 像素")
    print(f"误差平均值:   {np.mean(errors_array):.4f} 像素")
    print(f"误差中位数:   {np.median(errors_array):.4f} 像素")
    print(f"误差标准差:   {np.std(errors_array):.4f} 像素")
    print("="*60)
    
    # 显示误差最大的5张图片
    if len(errors) > 5:
        indices = np.argsort(errors_array)[-5:][::-1]
        print("\n误差最大的5张图片:")
        for idx in indices:
            print(f"  {image_paths[idx].name}: {errors[idx]:.4f} 像素")


def save_calibration_yaml(camera_matrix: np.ndarray,
                         dist_coeffs: np.ndarray,
                         image_shape: Tuple[int, int],
                         output_path: Path):
    """
    保存标定结果到YAML文件（OpenCV标准格式）
    
    Args:
        camera_matrix: 相机内参矩阵
        dist_coeffs: 畸变系数
        image_shape: 图像尺寸 (height, width)
        output_path: 输出文件路径
    """
    # 准备数据
    data = {
        'image_width': int(image_shape[1]),
        'image_height': int(image_shape[0]),
        'camera_matrix': {
            'rows': int(camera_matrix.shape[0]),
            'cols': int(camera_matrix.shape[1]),
            'dt': 'd',
            'data': camera_matrix.flatten().tolist()
        },
        'distortion_coefficients': {
            'rows': int(dist_coeffs.shape[0]),
            'cols': int(dist_coeffs.shape[1]),
            'dt': 'd',
            'data': dist_coeffs.flatten().tolist()
        }
    }
    
    # 写入YAML文件（OpenCV格式）
    with open(output_path, 'w') as f:
        f.write('%YAML:1.0\n')
        f.write('---\n')
        yaml.dump(data, f, default_flow_style=False, allow_unicode=False)
    
    print(f"\n标定结果已保存到: {output_path}")


def print_camera_matrix(camera_matrix: np.ndarray, dist_coeffs: np.ndarray):
    """
    打印相机内参矩阵和畸变系数
    
    Args:
        camera_matrix: 相机内参矩阵
        dist_coeffs: 畸变系数
    """
    print("\n" + "="*60)
    print("相机内参矩阵:")
    print("="*60)
    print(camera_matrix)
    print("\n畸变系数:")
    print(dist_coeffs.flatten())
    print("="*60)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='相机内参标定工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python camera_calibration.py --pattern 11x8
  python camera_calibration.py -p 10x7 -s 40 -d pictures/calib
        """
    )
    parser.add_argument(
        '--pattern', '-p',
        type=str,
        default='11x8',
        help='棋盘格内角点数，格式为"宽x高"（默认: 11x8）'
    )
    parser.add_argument(
        '--square-size', '-s',
        type=float,
        default=40.0,
        help='棋盘格方格尺寸，单位：毫米（默认: 40）'
    )
    parser.add_argument(
        '--calib-dir', '-d',
        type=str,
        default='pictures/calib',
        help='标定图片目录（默认: pictures/calib）'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='camera_params.yaml',
        help='输出YAML文件路径（默认: camera_params.yaml）'
    )
    
    args = parser.parse_args()
    
    # 解析参数
    try:
        pattern_size = parse_pattern(args.pattern)
    except ValueError as e:
        print(f"错误: {e}")
        return
    
    square_size_m = args.square_size / 1000.0  # 转换为米
    calib_dir = Path(args.calib_dir)
    output_path = Path(args.output)
    
    print("="*60)
    print("相机内参标定工具")
    print("="*60)
    print(f"棋盘格尺寸: {pattern_size[0]}x{pattern_size[1]} (内角点数)")
    print(f"方格尺寸: {args.square_size}mm ({square_size_m:.4f}m)")
    print(f"标定图片目录: {calib_dir}")
    print(f"输出文件: {output_path}")
    print("="*60)
    
    # 查找标定图片
    try:
        image_paths = find_calibration_images(calib_dir)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return
    
    if not image_paths:
        print(f"错误: 在目录 '{calib_dir}' 中未找到图片文件")
        return
    
    print(f"\n找到 {len(image_paths)} 张标定图片")
    
    # 准备3D世界坐标点模板
    objp = prepare_object_points(pattern_size, square_size_m)
    
    # 检测棋盘格并收集数据
    objpoints = []  # 3D世界坐标点
    imgpoints = []  # 2D图像坐标点
    valid_image_paths = []  # 成功检测的图片路径
    image_shape = None
    
    print("\n开始检测棋盘格角点...")
    for i, img_path in enumerate(image_paths):
        print(f"处理 [{i+1}/{len(image_paths)}]: {img_path.name}", end=' ... ')
        
        # 读取图片
        image = cv2.imread(str(img_path))
        if image is None:
            print("失败 (无法读取)")
            continue
        
        # 记录图像尺寸
        if image_shape is None:
            image_shape = image.shape[:2]  # (height, width)
        elif image.shape[:2] != image_shape:
            print(f"警告: 图像尺寸不一致，跳过")
            continue
        
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 检测棋盘格
        ret, corners = detect_chessboard(gray, pattern_size)
        
        if ret:
            objpoints.append(objp)
            imgpoints.append(corners)
            valid_image_paths.append(img_path)
            print("成功")
        else:
            print("失败 (未检测到棋盘格)")
    
    if len(objpoints) < 3:
        print(f"\n错误: 至少需要3张成功检测到棋盘格的图片，当前只有 {len(objpoints)} 张")
        return
    
    print(f"\n成功检测到 {len(objpoints)} 张有效的标定图片")
    
    # 迭代标定和优化
    iteration = 1
    current_objpoints = objpoints.copy()
    current_imgpoints = imgpoints.copy()
    current_image_paths = valid_image_paths.copy()
    
    while True:
        print(f"\n{'='*60}")
        print(f"迭代 {iteration} - 开始标定...")
        print(f"{'='*60}")
        
        # 进行标定
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = calibrate_camera(
            current_objpoints,
            current_imgpoints,
            image_shape
        )
        
        if not ret:
            print("错误: 标定失败")
            break
        
        # 计算重投影误差
        errors = compute_reprojection_errors(
            current_objpoints,
            current_imgpoints,
            camera_matrix,
            dist_coeffs,
            rvecs,
            tvecs
        )
        
        # 打印统计信息
        print_camera_matrix(camera_matrix, dist_coeffs)
        print_statistics(errors, current_image_paths)
        
        # 询问是否需要移除误差过大的样本
        print(f"\n当前迭代使用 {len(current_objpoints)} 张图片")
        try:
            threshold_str = input("\n请输入容许的重投影误差阈值（像素，直接回车跳过移除步骤）: ").strip()
            if not threshold_str:
                print("跳过移除步骤，保存当前标定结果")
                break
            
            threshold = float(threshold_str)
            if threshold <= 0:
                print("错误: 阈值必须大于0")
                continue
        except (ValueError, KeyboardInterrupt):
            print("\n跳过移除步骤，保存当前标定结果")
            break
        except EOFError:
            # 非交互模式，直接保存
            print("\n非交互模式，保存当前标定结果")
            break
        
        # 找出需要移除的样本
        errors_array = np.array(errors)
        keep_indices = np.where(errors_array <= threshold)[0]
        remove_indices = np.where(errors_array > threshold)[0]
        
        if len(remove_indices) == 0:
            print(f"\n没有需要移除的样本（所有样本误差都 <= {threshold:.4f} 像素）")
            break
        
        print(f"\n将移除 {len(remove_indices)} 张图片（误差 > {threshold:.4f} 像素）:")
        for idx in remove_indices:
            print(f"  - {current_image_paths[idx].name} (误差: {errors[idx]:.4f} 像素)")
        
        if len(keep_indices) < 3:
            print(f"\n警告: 移除后将只剩下 {len(keep_indices)} 张图片，至少需要3张")
            print("取消移除操作，保存当前标定结果")
            break
        
        # 确认移除
        confirm = input(f"\n确认移除这 {len(remove_indices)} 张图片并重新标定？(y/n): ").strip().lower()
        if confirm != 'y':
            print("取消移除操作，保存当前标定结果")
            break
        
        # 更新数据
        current_objpoints = [current_objpoints[i] for i in keep_indices]
        current_imgpoints = [current_imgpoints[i] for i in keep_indices]
        current_image_paths = [current_image_paths[i] for i in keep_indices]
        
        print(f"\n移除完成，剩余 {len(current_objpoints)} 张图片")
        iteration += 1
    
    # 保存标定结果
    save_calibration_yaml(
        camera_matrix,
        dist_coeffs,
        image_shape,
        output_path
    )
    
    print("\n标定完成！")
    print(f"最终使用 {len(current_objpoints)} 张图片进行标定")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n用户中断程序")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()

