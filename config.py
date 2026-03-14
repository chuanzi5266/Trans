# config.py

import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# API 配置 - 支持主流国产 AI 模型
API_CONFIG = {
    'deepseek': {
        'base_url': "https://api.deepseek.com/v1",
        'default_model': "deepseek-chat",
        'api_key': "sk-5e09157f866840eaba1f626ce6fd9eed"  # DeepSeek API 密钥
    },
    'aliyun': {  # 阿里通义千问
        'base_url': "https://dashscope.aliyuncs.com/compatible-mode/v1",
        'default_model': "qwen-turbo",  # 通义千问 Turbo
        'api_key': "sk-90f94b6165c84803a5059630b6d82926"  # 阿里百炼 API 密钥
    },
    'baidu': {  # 百度文心一言
        'base_url': "https://qianfan.baidubce.com/v2",
        'default_model': "ernie-bot-4",
        'api_key': ""  # 需要配置百度千帆 API Key
    },
    'iflytek': {  # 科大讯飞星火
        'base_url': "https://spark-api-open.xf-yun.com/v1",
        'default_model': "generalv3.5",
        'api_key': ""  # 需要配置讯飞 API Key
    },
    'zhipu': {  # 智谱 AI (GLM)
        'base_url': "https://open.bigmodel.cn/api/paas/v4",
        'default_model': "glm-4",
        'api_key': ""  # 需要配置智谱 API Key
    },
    'kimi': {  # 月之暗面 Kimi
        'base_url': "https://api.moonshot.cn/v1",
        'default_model': "moonshot-v1-8k",
        'api_key': ""  # 需要配置 Kimi API Key
    },
    'lmstudio': {
        'base_url': "http://localhost:1234/v1",  # LM Studio 本地地址
        'default_model': "deepseek-r1-distill-qwen-14b"  # LM Studio 中存在的模型
    },
    'openai': {
        'base_url': "https://api.openai.com/v1",
        'default_model': "gpt-4o-mini"
    }
}

# Neo4j配置
NEO4J_CONFIG = {
    'url': "neo4j://localhost:7687",
    'username': "neo4j",
    'password': "12345678"
}

# 嵌入模型配置 - 支持主流国产嵌入模型
EMBEDDING_CONFIG = {
    'local': {
        'base_url': "http://localhost:1234/v1",
        'model': "CompendiumLabs/bge-large-zh-v1.5-gguf"
    },
    'aliyun': {  # 阿里百炼
        'base_url': "https://dashscope.aliyuncs.com/compatible-mode/v1",
        'model': "text-embedding-v4",  # 使用最新的 v4 版本
        'api_key': "sk-90f94b6165c84803a5059630b6d82926"  # 阿里百炼 API 密钥
    },
    'baidu': {  # 百度千帆
        'base_url': "https://qianfan.baidubce.com/v2",
        'model': "embedding-v1",
        'api_key': ""  # 需要配置百度千帆 API Key
    },
    'zhipu': {  # 智谱 AI
        'base_url': "https://open.bigmodel.cn/api/paas/v4",
        'model': "embedding-2",
        'api_key': ""  # 需要配置智谱 API Key
    },
    'iflytek': {  # 讯飞星火
        'base_url': "https://spark-api-open.xf-yun.com/v1",
        'model': "embedding-model",
        'api_key': ""  # 需要配置讯飞 API Key
    }
}

# 图谱配置
GRAPH_CONFIG = {
    'allowed_nodes': [
        "研究内容", "研究方法", "创新点", 
        "参考部分", "预期成果", "未来展望"
    ],
    'allowed_relationships': [
        "支持", "补充", "引用", "反映", "基于", 
        "达成", "依赖于", "借鉴", "指导", "产生"
    ]
}

# 文档处理配置
DOC_CONFIG = {
    'chunk_size': 1000,
    'chunk_overlap': 40
}

# 应用配置
APP_CONFIG = {
    'title': "DateGraphX：实时图谱RAG应用",
    'description': """
    此应用程序允许您上传PDF文件，将其内容提取到Neo4j图形数据库中，并使用自然语言执行查询。
    它利用LangChain和DeepSeek的模型生成Cypher查询，实时与Neo4j数据库交互。
    """,
    'logo_path': 'logo.png'
}
