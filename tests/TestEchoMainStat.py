"""
声骸主属性OCR识别测试脚本

用于测试声骸拾取后左侧中部显示的主属性识别效果
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import unittest
from config import config
from ok.test.TaskTestCase import TaskTestCase
from src.task.FarmEchoTask import FarmEchoTask

config['debug'] = True


class TestEchoMainStat(TaskTestCase):
    task_class = FarmEchoTask
    config = config

    def test_echo_skill_1(self):
        """测试 echo_skill_1.png 的主属性识别"""
        self.set_image('tests/images/echo_skills/echo_skill_1.png')
        
        # 模拟 incr_drop 中的识别逻辑
        box = self.task.box_of_screen(0, 0.35, 0.25, 0.65)
        main_stat_keywords = [
            "攻击", "生命", "防御", "暴击率", "暴击伤害", 
            "共鸣效率", "冷凝", "热熔", "导电", "气动", 
            "衍射", "湮灭", "治疗"
        ]
        
        texts = self.task.ocr(box=box)
        print(f"\n=== echo_skill_1.png ===")
        print(f"OCR结果 (按y排序):")
        sorted_texts = sorted(texts, key=lambda t: t.y)
        for t in sorted_texts:
            print(f"  y={t.y}, name={t.name}")
        
        # 只取y值最小的那一行
        main_stat = None
        for text in sorted_texts:
            for keyword in main_stat_keywords:
                if keyword in text.name:
                    main_stat = keyword
                    break
            if main_stat:
                break
        
        print(f"识别到的主属性: {main_stat}")
        self.assertIsNotNone(main_stat, "应该识别到主属性")

    def test_echo_skill_2(self):
        """测试 echo_skill_2.png 的主属性识别"""
        self.set_image('tests/images/echo_skills/echo_skill_2.png')
        
        box = self.task.box_of_screen(0, 0.35, 0.25, 0.65)
        main_stat_keywords = [
            "攻击", "生命", "防御", "暴击率", "暴击伤害", 
            "共鸣效率", "冷凝", "热熔", "导电", "气动", 
            "衍射", "湮灭", "治疗"
        ]
        
        texts = self.task.ocr(box=box)
        print(f"\n=== echo_skill_2.png ===")
        print(f"OCR结果 (按y排序):")
        sorted_texts = sorted(texts, key=lambda t: t.y)
        for t in sorted_texts:
            print(f"  y={t.y}, name={t.name}")
        
        main_stat = None
        for text in sorted_texts:
            for keyword in main_stat_keywords:
                if keyword in text.name:
                    main_stat = keyword
                    break
            if main_stat:
                break
        
        print(f"识别到的主属性: {main_stat}")
        self.assertIsNotNone(main_stat, "应该识别到主属性")


if __name__ == '__main__':
    unittest.main()
