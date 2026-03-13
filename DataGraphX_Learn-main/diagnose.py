#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单诊断脚本
"""

import requests
import json

def check_lm_studio_status():
    """检查LM Studio状态"""
    print("=== 检查LM Studio状态 ===")
    
    try:
        # 检查基础连接
        response = requests.get("http://localhost:1234/v1/models", timeout=5)
        if response.status_code == 200:
            models_data = response.json()
            print("✓ LM Studio正在运行")
            print("可用模型:")
            for model in models_data.get('data', []):
                print(f"  - {model.get('id', 'Unknown')}")
        else:
            print(f"✗ LM Studio返回状态码: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("✗ 无法连接到LM Studio，请确认:")
        print("  1. LM Studio是否已启动")
        print("  2. 是否在LM Studio中加载了模型")
        print("  3. API服务器是否已开启 (端口1234)")
    except Exception as e:
        print(f"✗ 检查过程中出现错误: {e}")

def test_specific_model():
    """测试特定模型"""
    print("\n=== 测试特定模型 ===")
    
    test_data = {
        "model": "deepseek-r1-distill-qwen-14b",
        "messages": [{"role": "user", "content": "Hello!"}],
        "temperature": 0.7,
        "max_tokens": 50
    }
    
    try:
        response = requests.post(
            "http://localhost:1234/v1/chat/completions",
            json=test_data,
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✓ 模型调用成功")
            print(f"回复: {result['choices'][0]['message']['content']}")
        else:
            print(f"✗ 模型调用失败，状态码: {response.status_code}")
            print(f"错误详情: {response.text}")
            
    except Exception as e:
        print(f"✗ 测试过程中出现错误: {e}")

if __name__ == "__main__":
    check_lm_studio_status()
    test_specific_model()