# api_utils.py

from typing import List, Tuple
import requests
from openai import OpenAI
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.embeddings.base import Embeddings
from config import API_CONFIG, EMBEDDING_CONFIG

class LocalEmbeddings(Embeddings):
    def __init__(self, base_url: str, model: str, api_key: str = None):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        url = f"{self.base_url}/embeddings"
        embeddings = []
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        for text in texts:
            response = requests.post(url, json={"input": text, "model": self.model}, headers=headers)
            response.raise_for_status()
            data = response.json()
            if "data" in data and isinstance(data["data"], list) and len(data["data"]) > 0:
                embedding_data = data["data"][0]
                embedding = embedding_data.get("embedding") or embedding_data.get("vector")
                if embedding:
                    embeddings.append(embedding)
                else:
                    raise ValueError(f"API 响应中没有找到嵌入向量：{data}")
            else:
                raise ValueError(f"API 响应格式不正确：{data}")
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        url = f"{self.base_url}/embeddings"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        response = requests.post(url, json={"input": text, "model": self.model}, headers=headers)
        response.raise_for_status()
        data = response.json()
        if "data" in data and isinstance(data["data"], list) and len(data["data"]) > 0:
            embedding_data = data["data"][0]
            embedding = embedding_data.get("embedding") or embedding_data.get("vector")
            if embedding:
                return embedding
            else:
                raise ValueError(f"API 响应中没有找到嵌入向量：{data}")
        else:
            raise ValueError(f"API 响应格式不正确：{data}")

def clean_api_response(response: str, api_type: str) -> str:
    """清理API响应"""
    if api_type == "DeepSeek":
        return response.replace("<｜end▁of▁sentence｜>", "").strip()
    return response.strip()

def test_api_connection(api_type: str, api_key: str, model_name: str) -> Tuple[bool, str]:
    """测试API连接"""
    try:
        base_url = API_CONFIG[api_type.lower()]['base_url']
        client = OpenAI(api_key=api_key, base_url=base_url)
        
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "Hi!"}],
            max_tokens=10
        )
        raw_response = response.choices[0].message.content
        cleaned_response = clean_api_response(raw_response, api_type)
        return True, cleaned_response
    except Exception as e:
        error_msg = str(e)
        # 特别处理模型不存在的情况
        if "not found" in error_msg.lower() and "Your models:" in error_msg:
            try:
                models_section = error_msg.split("Your models:")[1].strip()
                available_models = [m.strip() for m in models_section.split("\n") if m.strip() and not m.startswith("{")]
                model_list = "\n".join([f"  • {model}" for model in available_models[:10]])
                return False, f"错误: 模型 '{model_name}' 不存在\n\n可用的模型:\n{model_list}\n\n请在配置中选择上述可用模型之一"
            except:
                pass
        return False, error_msg

def test_embeddings(embed_type: str, api_key: str = None, base_url: str = None, model: str = None) -> Tuple[bool, str]:
    """测试嵌入模型 - 支持主流国产模型"""
    try:
        if embed_type in ["本地", "阿里百炼", "百度千帆", "智谱 AI", "讯飞星火"]:
            # 确保提供了必要的参数
            if embed_type == "本地":
                actual_base_url = base_url or EMBEDDING_CONFIG.get('local', {}).get('base_url')
                actual_model = model or EMBEDDING_CONFIG.get('local', {}).get('model')
                actual_api_key = "dummy_key"  # 本地不需要 API Key
            else:
                # 根据类型获取配置
                config_map = {
                    "阿里百炼": 'aliyun',
                    "百度千帆": 'baidu',
                    "智谱 AI": 'zhipu',
                    "讯飞星火": 'iflytek'
                }
                config_key = config_map.get(embed_type, embed_type)
                actual_base_url = base_url or EMBEDDING_CONFIG.get(config_key, {}).get('base_url')
                actual_model = model or EMBEDDING_CONFIG.get(config_key, {}).get('model')
                actual_api_key = api_key or EMBEDDING_CONFIG.get(config_key, {}).get('api_key', '')
            
            if not actual_base_url:
                return False, "错误: 未提供本地嵌入模型的基础URL"
            if not actual_model:
                return False, "错误: 未提供本地嵌入模型的模型名称"
            
            # 测试连接性
            try:
                import urllib.parse
                parsed_url = urllib.parse.urlparse(actual_base_url)
                if not parsed_url.scheme or not parsed_url.netloc:
                    return False, f"错误: 无效的基础URL格式 '{actual_base_url}'"
            except Exception:
                return False, f"错误: 无法解析基础URL '{actual_base_url}'"
            
            embeddings = LocalEmbeddings(
                base_url=actual_base_url,
                model=actual_model,
                api_key=actual_api_key
            )
            
        else:
            if not api_key:
                return False, "错误: 使用非本地嵌入模型时必须提供API密钥"
            embeddings = OpenAIEmbeddings(api_key=api_key)
        
        import time
        start_time = time.time()
        test_embedding = embeddings.embed_query("test")
        end_time = time.time()
        
        # 验证嵌入向量
        if not isinstance(test_embedding, list):
            return False, "错误: 嵌入函数没有返回列表"
        if len(test_embedding) == 0:
            return False, "错误: 嵌入向量为空"
        if not all(isinstance(val, (int, float)) for val in test_embedding):
            return False, "错误: 嵌入向量包含非数值元素"
        
        response_time = round(end_time - start_time, 2)
        return True, f"成功生成嵌入向量，维度: {len(test_embedding)}, 响应时间: {response_time}秒"
    except ValueError as ve:
        # 特别处理认证错误
        if "authentication" in str(ve).lower() or "api key" in str(ve).lower():
            return False, "错误: API密钥无效或未提供"
        return False, f"值错误: {str(ve)}"
    except requests.exceptions.RequestException as re:
        return False, f"网络请求错误: {str(re)}"
    except ImportError as ie:
        return False, f"缺少依赖包: {str(ie)}"
    except Exception as e:
        # 根据错误信息提供更多上下文
        error_msg = str(e)
        if "model" in error_msg.lower() or "not found" in error_msg.lower():
            # 提取可用模型列表
            if "Your models:" in error_msg:
                try:
                    models_section = error_msg.split("Your models:")[1].strip()
                    available_models = [m.strip() for m in models_section.split("\n") if m.strip() and not m.startswith("{")]
                    model_list = "\n".join([f"  • {model}" for model in available_models[:10]])  # 只显示前10个
                    return False, f"错误: 指定的模型不存在\n\n可用的模型:\n{model_list}\n\n请在配置中选择上述可用模型之一"
                except:
                    pass
            return False, f"错误: 模型不存在或不可用 - {error_msg}"
        elif "connection" in error_msg.lower():
            return False, f"连接错误: {error_msg}"
        elif "timeout" in error_msg.lower():
            return False, f"超时错误: {error_msg}"
        else:
            return False, f"测试嵌入模型时发生未知错误: {error_msg}"

def get_api_client(api_type: str, api_key: str, model_name: str) -> OpenAI:
    """获取API客户端"""
    base_url = API_CONFIG[api_type.lower()]['base_url']
    return OpenAI(api_key=api_key, base_url=base_url)