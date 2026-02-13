#!/usr/bin/env python3
"""
快速测试脚本：尝试不同的棋盘格尺寸，找出正确的尺寸
"""
import cv2
import numpy as np
from pathlib import Path
import glob

def test_pattern_sizes(image_paths, max_test=10):
    """测试常见的棋盘格尺寸"""
    common_sizes = [
        (9, 6), (10, 7), (11, 8), (12, 9),
        (7, 5), (8, 6), (9, 7), (10, 8),
        (6, 4), (7, 6), (8, 7), (9, 8),
    ]
    
    results = {}
    
    for width, height in common_sizes:
        success_count = 0
        tested = 0
        
        for img_path in image_paths[:max_test]:
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # 尝试多种flags
            ret, _ = cv2.findChessboardCorners(
                gray,
                (width, height),
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH + 
                      cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            print(f"测试尺寸 {width}x{height} 在图片 {img_path.name} 上的结果: {'成功' if ret else '失败'}")
            if ret:
                success_count += 1
            tested += 1
        
        if tested > 0:
            results[(width, height)] = success_count / tested * 100
    
    # 打印结果
    print("\n棋盘格尺寸检测结果（成功率%）:")
    print("="*50)
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    for (w, h), rate in sorted_results:
        print(f"  {w}x{h}: {rate:.1f}%")
    
    if sorted_results:
        best = sorted_results[0]
        print(f"\n建议使用: {best[0][0]}x{best[0][1]} (成功率: {best[1]:.1f}%)")

if __name__ == "__main__":
    calib_dir = Path("pictures/calib")
    images = sorted([Path(p) for p in glob.glob(str(calib_dir / "*.jpg"))])
    
    if not images:
        print("未找到标定图片")
    else:
        print(f"找到 {len(images)} 张图片，测试前10张...")
        test_pattern_sizes(images, max_test=10)