#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
演示新的AI选择功能
"""

import streamlit as st
from config import API_CONFIG, EMBEDDING_CONFIG

def demo_ai_selection():
    """演示AI选择功能"""
    st.title("🤖 新的AI选择功能演示")
    
    st.markdown("""
    ## 🎯 功能说明
    
    现在您可以选择两种类型的AI模型：
    
    ### 1. 在线AI
    - **DeepSeek**: 使用DeepSeek在线API服务
    - **OpenAI**: 使用OpenAI API服务
    - 需要提供：API密钥、API URL、模型名称
    
    ### 2. 本地AI  
    - **LM Studio**: 使用本地部署的大模型
    - 需要提供：模型名称、本地服务器地址
    - 通常不需要API密钥
    """)
    
    # 演示在线AI设置
    st.subheader("🌐 在线AI设置示例")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**DeepSeek配置**")
        st.text_input("API密钥", type="password", placeholder="sk-xxxxxxxxxx")
        st.text_input("API URL", value="https://api.deepseek.com/v1")
        st.text_input("模型名称", value="deepseek-chat")
        st.button("测试DeepSeek连接")
    
    with col2:
        st.markdown("**OpenAI配置**")
        st.text_input("API密钥 ", type="password", placeholder="sk-xxxxxxxxxx")
        st.text_input("API URL ", value="https://api.openai.com/v1")
        st.text_input("模型名称 ", value="gpt-4o-mini")
        st.button("测试OpenAI连接")
    
    # 演示本地AI设置
    st.subheader("💻 本地AI设置示例")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("**LM Studio配置**")
        st.text_input("本地模型名称", 
                     placeholder="deepseek-r1-distill-qwen-14b")
        st.text_input("服务器地址", 
                     value="http://localhost:1234/v1")
        st.button("测试本地连接")
    
    with col4:
        st.markdown("**常用本地模型**")
        st.markdown("""
        - `deepseek-r1-distill-qwen-14b`
        - `deepseek-math-7b-instruct`  
        - `win10/deepseek-coder-v2-lite-instruct`
        - `lmstudio-community/deepseek-coder-v2-lite-instruct`
        """)
    
    # 嵌入模型设置保持不变
    st.subheader("🔤 嵌入模型设置（保持不变）")
    
    embed_col1, embed_col2 = st.columns(2)
    
    with embed_col1:
        st.markdown("**本地嵌入模型**")
        st.text_input("嵌入API URL", value="http://localhost:1234/v1")
        st.text_input("嵌入模型名称", value="text-embedding-bge-large-zh-v1.5")
        st.button("测试本地嵌入")
    
    with embed_col2:
        st.markdown("**OpenAI嵌入模型**")
        st.text_input("OpenAI API密钥", type="password")
        st.button("测试OpenAI嵌入")
    
    # 使用说明
    st.subheader("📋 使用说明")
    
    st.markdown("""
    ### 配置步骤：
    1. 选择AI类型（在线AI或本地AI）
    2. 填写相应的配置信息
    3. 点击"测试API连接"验证配置
    4. 点击"确认设置"完成配置
    5. 连接到Neo4j数据库
    6. 开始使用知识图谱问答系统
    
    ### 注意事项：
    - 本地AI需要先启动LM Studio并加载模型
    - 确保本地服务器地址和端口正确
    - 在线AI需要有效的API密钥
    - 建议先测试连接再确认设置
    """)

if __name__ == "__main__":
    demo_ai_selection()