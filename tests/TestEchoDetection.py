"""
声骸检测测试脚本

用于测试 YOLO 声骸检测的效果，支持：
1. 单张图片测试
2. 批量图片测试
3. 不同阈值对比测试
4. 检测结果可视化

使用方法：
    # 测试单张图片
    python tests/TestEchoDetection.py --image tests/images/echo.png
    
    # 测试目录下所有图片
    python tests/TestEchoDetection.py --dir tests/images/echo_samples
    
    # 使用不同阈值测试
    python tests/TestEchoDetection.py --image tests/images/echo.png --threshold 0.3 0.5 0.65
    
    # 保存检测结果图片
    python tests/TestEchoDetection.py --image tests/images/echo.png --save-result

将测试图片放入 tests/images/echo_samples/ 目录进行批量测试
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# 添加项目根目录到 path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class EchoDetectionTester:
    """声骸检测测试器"""
    
    def __init__(self, use_openvino=True):
        self.yolo_model = None
        self.results = []
        self.use_openvino = use_openvino
        
    def init(self):
        """初始化 YOLO 模型（轻量化，不启动完整框架）"""
        print("正在初始化 YOLO 模型...")
        
        # 直接加载 YOLO 模型，不启动完整的 OK 框架
        weights_path = os.path.join(project_root, "assets", "echo_model", "echo.onnx")
        
        if not os.path.exists(weights_path):
            print(f"错误: 模型文件不存在 {weights_path}")
            sys.exit(1)
        
        if self.use_openvino:
            try:
                from src.OpenVinoYolo8Detect import OpenVinoYolo8Detect
                self.yolo_model = OpenVinoYolo8Detect(weights=weights_path)
                print(f"YOLO 模型加载完成: OpenVinoYolo8Detect")
            except Exception as e:
                print(f"OpenVINO 加载失败，尝试 ONNX Runtime: {e}")
                from src.OnnxYolo8Detect import OnnxYolo8Detect
                self.yolo_model = OnnxYolo8Detect(weights=weights_path)
                print(f"YOLO 模型加载完成: OnnxYolo8Detect")
        else:
            from src.OnnxYolo8Detect import OnnxYolo8Detect
            self.yolo_model = OnnxYolo8Detect(weights=weights_path)
            print(f"YOLO 模型加载完成: OnnxYolo8Detect")
        
    def detect_image(self, image_path: str, threshold: float = 0.3) -> dict:
        """
        检测单张图片中的声骸
        
        Args:
            image_path: 图片路径
            threshold: 检测阈值
            
        Returns:
            检测结果字典
        """
        if not os.path.exists(image_path):
            print(f"错误: 图片不存在 {image_path}")
            return None
            
        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            print(f"错误: 无法读取图片 {image_path}")
            return None
            
        h, w = image.shape[:2]
        
        # 执行检测
        start_time = time.time()
        boxes = self.yolo_model.detect(image, threshold=threshold, label=0)
        detect_time = time.time() - start_time
        
        result = {
            'image_path': image_path,
            'image_size': (w, h),
            'threshold': threshold,
            'detect_time_ms': round(detect_time * 1000, 2),
            'echo_count': len(boxes),
            'boxes': []
        }
        
        for box in boxes:
            box_info = {
                'x': box.x,
                'y': box.y,
                'width': box.width,
                'height': box.height,
                'confidence': round(box.confidence, 4),
                'center': box.center(),
                'center_offset_x': round((box.center()[0] - w / 2) / w, 4),  # 相对于中心的偏移
                'center_offset_y': round((box.center()[1] - h / 2) / h, 4),
            }
            result['boxes'].append(box_info)
            
        return result
    
    def visualize_result(self, image_path: str, result: dict, save_path: str = None) -> np.ndarray:
        """
        可视化检测结果
        
        Args:
            image_path: 原图路径
            result: 检测结果
            save_path: 保存路径（可选）
            
        Returns:
            标注后的图片
        """
        image = cv2.imread(image_path)
        if image is None:
            return None
            
        h, w = image.shape[:2]
        
        # 绘制屏幕中心十字线
        cv2.line(image, (w // 2, 0), (w // 2, h), (128, 128, 128), 1)
        cv2.line(image, (0, h // 2), (w, h // 2), (128, 128, 128), 1)
        
        # 绘制检测框
        for box in result['boxes']:
            x, y = int(box['x']), int(box['y'])
            bw, bh = int(box['width']), int(box['height'])
            conf = box['confidence']
            
            # 根据置信度选择颜色 (绿色=高置信度, 黄色=中等, 红色=低)
            if conf >= 0.7:
                color = (0, 255, 0)  # 绿色
            elif conf >= 0.5:
                color = (0, 255, 255)  # 黄色
            else:
                color = (0, 0, 255)  # 红色
                
            # 绘制边框
            cv2.rectangle(image, (x, y), (x + bw, y + bh), color, 2)
            
            # 绘制标签
            label = f"echo {conf:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(image, (x, y - label_size[1] - 10), (x + label_size[0], y), color, -1)
            cv2.putText(image, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            # 绘制中心点
            cx, cy = int(box['center'][0]), int(box['center'][1])
            cv2.circle(image, (cx, cy), 5, color, -1)
            
        # 添加信息文本
        info_text = f"Threshold: {result['threshold']} | Found: {result['echo_count']} | Time: {result['detect_time_ms']}ms"
        cv2.putText(image, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(image, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
        
        if save_path:
            cv2.imwrite(save_path, image)
            print(f"结果已保存: {save_path}")
            
        return image
    
    def test_single_image(self, image_path: str, thresholds: list = None, save_result: bool = False, show: bool = False):
        """
        测试单张图片
        
        Args:
            image_path: 图片路径
            thresholds: 要测试的阈值列表
            save_result: 是否保存结果图片
            show: 是否显示结果
        """
        if thresholds is None:
            thresholds = [0.25, 0.3, 0.5, 0.65]
            
        print(f"\n{'='*60}")
        print(f"测试图片: {image_path}")
        print(f"{'='*60}")
        
        for threshold in thresholds:
            result = self.detect_image(image_path, threshold)
            if result is None:
                continue
                
            self.results.append(result)
            self.print_result(result)
            
            if save_result or show:
                base_name = Path(image_path).stem
                save_path = None
                if save_result:
                    save_dir = Path("tests/results")
                    save_dir.mkdir(exist_ok=True)
                    save_path = str(save_dir / f"{base_name}_t{threshold}.png")
                    
                vis_image = self.visualize_result(image_path, result, save_path)
                
                if show and vis_image is not None:
                    cv2.imshow(f"Echo Detection (threshold={threshold})", vis_image)
                    cv2.waitKey(0)
                    
        if show:
            cv2.destroyAllWindows()
    
    def test_directory(self, dir_path: str, threshold: float = 0.3, save_result: bool = False):
        """
        测试目录下所有图片
        
        Args:
            dir_path: 目录路径
            threshold: 检测阈值
            save_result: 是否保存结果图片
        """
        if not os.path.isdir(dir_path):
            print(f"错误: 目录不存在 {dir_path}")
            return
            
        image_extensions = {'.png', '.jpg', '.jpeg', '.bmp'}
        image_files = [f for f in Path(dir_path).iterdir() 
                       if f.suffix.lower() in image_extensions]
        
        if not image_files:
            print(f"目录中没有找到图片: {dir_path}")
            return
            
        print(f"\n{'='*60}")
        print(f"批量测试目录: {dir_path}")
        print(f"图片数量: {len(image_files)}")
        print(f"检测阈值: {threshold}")
        print(f"{'='*60}")
        
        success_count = 0
        fail_count = 0
        total_time = 0
        
        for image_file in sorted(image_files):
            result = self.detect_image(str(image_file), threshold)
            if result is None:
                continue
                
            self.results.append(result)
            total_time += result['detect_time_ms']
            
            if result['echo_count'] > 0:
                success_count += 1
                status = "✓"
            else:
                fail_count += 1
                status = "✗"
                
            print(f"{status} {image_file.name}: 检测到 {result['echo_count']} 个声骸, 耗时 {result['detect_time_ms']}ms")
            
            if save_result:
                save_dir = Path("tests/results")
                save_dir.mkdir(exist_ok=True)
                save_path = str(save_dir / f"{image_file.stem}_result.png")
                self.visualize_result(str(image_file), result, save_path)
        
        # 打印统计
        total = success_count + fail_count
        print(f"\n{'='*60}")
        print(f"测试统计:")
        print(f"  总数: {total}")
        print(f"  成功: {success_count} ({success_count/total*100:.1f}%)")
        print(f"  失败: {fail_count} ({fail_count/total*100:.1f}%)")
        print(f"  平均耗时: {total_time/total:.2f}ms")
        print(f"{'='*60}")
    
    def print_result(self, result: dict):
        """打印单个检测结果"""
        print(f"\n阈值: {result['threshold']}")
        print(f"  检测耗时: {result['detect_time_ms']}ms")
        print(f"  检测到声骸数量: {result['echo_count']}")
        
        for i, box in enumerate(result['boxes']):
            print(f"  声骸 {i+1}:")
            print(f"    位置: ({box['x']}, {box['y']}) 大小: {box['width']}x{box['height']}")
            print(f"    置信度: {box['confidence']}")
            print(f"    中心偏移: x={box['center_offset_x']:.2%}, y={box['center_offset_y']:.2%}")
    
    def print_summary(self):
        """打印所有测试的汇总"""
        if not self.results:
            print("没有测试结果")
            return
            
        print(f"\n{'='*60}")
        print("测试汇总")
        print(f"{'='*60}")
        
        # 按阈值分组统计
        threshold_stats = {}
        for result in self.results:
            t = result['threshold']
            if t not in threshold_stats:
                threshold_stats[t] = {'total': 0, 'detected': 0, 'total_time': 0}
            threshold_stats[t]['total'] += 1
            threshold_stats[t]['detected'] += 1 if result['echo_count'] > 0 else 0
            threshold_stats[t]['total_time'] += result['detect_time_ms']
        
        print("\n按阈值统计:")
        for t, stats in sorted(threshold_stats.items()):
            rate = stats['detected'] / stats['total'] * 100
            avg_time = stats['total_time'] / stats['total']
            print(f"  阈值 {t}: 检测率 {rate:.1f}% ({stats['detected']}/{stats['total']}), 平均耗时 {avg_time:.2f}ms")


def main():
    parser = argparse.ArgumentParser(description='声骸检测测试脚本')
    parser.add_argument('--image', '-i', type=str, help='测试单张图片')
    parser.add_argument('--dir', '-d', type=str, help='测试目录下所有图片')
    parser.add_argument('--threshold', '-t', type=float, nargs='+', default=[0.3],
                        help='检测阈值，可指定多个 (默认: 0.3)')
    parser.add_argument('--save-result', '-s', action='store_true', help='保存检测结果图片')
    parser.add_argument('--show', action='store_true', help='显示检测结果')
    
    args = parser.parse_args()
    
    if not args.image and not args.dir:
        # 默认测试现有的 echo 图片
        args.image = 'tests/images/echo.png'
        args.threshold = [0.25, 0.3, 0.5, 0.65]
        print("未指定图片，使用默认测试图片")
    
    tester = EchoDetectionTester()
    tester.init()
    
    if args.image:
        tester.test_single_image(args.image, args.threshold, args.save_result, args.show)
    
    if args.dir:
        for t in args.threshold:
            tester.test_directory(args.dir, t, args.save_result)
    
    tester.print_summary()


if __name__ == '__main__':
    main()
