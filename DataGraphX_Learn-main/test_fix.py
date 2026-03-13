#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试API连接修复效果
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from api_utils import test_api_connection, test_embeddings

def test_lm_studio_connection():
    """测试LM Studio连接"""
    print("=== 测试LM Studio连接 ===")
    
    # 测试API连接
    success, message = test_api_connection(
        api_type="lmstudio",
        api_key="dummy_key",  # LM Studio通常不需要API密钥
        model_name="deepseek-r1-distill-qwen-14b"
    )
    
    print(f"API连接测试结果: {'成功' if success else '失败'}")
    print(f"消息: {message}")
    print()

def test_available_models():
    """测试不同的可用模型"""
    available_models = [
        "deepseek-r1-distill-qwen-14b",
        "deepseek-math-7b-instruct",
        "win10/deepseek-coder-v2-lite-instruct",
        "lmstudio-community/deepseek-coder-v2-lite-instruct"
    ]
    
    print("=== 测试可用模型 ===")
    for model in available_models:
        print(f"测试模型: {model}")
        success, message = test_api_connection(
            api_type="lmstudio",
            api_key="dummy_key",
            model_name=model
        )
        print(f"  结果: {'✓ 成功' if success else '✗ 失败'}")
        if not success:
            print(f"  错误: {message}")
        print()

def test_embedding_models():
    """测试嵌入模型"""
    print("=== 测试嵌入模型 ===")
    
    embedding_models = [
        "text-embedding-bge-large-zh-v1.5",
        "text-embedding-bge-small-zh-v1.5", 
        "text-embedding-bge-small-en-v1.5",
        "text-embedding-nomic-embed-text-v1.5"
    ]
    
    for model in embedding_models:
        print(f"测试嵌入模型: {model}")
        success, message = test_embeddings(
            embed_type="本地",
            base_url="http://localhost:1234/v1",
            model=model
        )
        print(f"  结果: {'✓ 成功' if success else '✗ 失败'}")
        if not success:
            print(f"  错误: {message}")
        print()

if __name__ == "__main__":
    print("开始测试LM Studio集成修复...")
    print()
    
    test_lm_studio_connection()
    test_available_models()
    test_embedding_models()
    
    print("测试完成！")