"""
DataGraphX - A Knowledge Graph-based RAG Application

This project implements a Retrieval-Augmented Generation system using knowledge graphs,
combining LangChain, Neo4j, and large language models for document analysis.

Author: Yu Wang
License: CC BY-NC-SA 4.0
"""
import os
import tempfile
import jieba
import jieba.analyse
from typing import List
from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitterfrom langchain.schema import Document
# from langchain.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import Neo4jVector
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_neo4j import Neo4jGraph
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_community.chains.graph_qa.cypher import GraphCypherQAChain
import streamlit as st
import requests
from neo4j import GraphDatabase
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor
import pickle
from langchain_community.callbacks.manager import get_openai_callback
import re
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, Any
from knowledge_graph_utils import prepare_graph_data,build_dynamic_cypher_query
from py2neo import Graph
import networkx as nx
import hashlib
import json
from data_persistence_utils import (
    save_processed_data,
    load_processed_data,
    graph_to_dict,
    dict_to_graph,
    get_cache_dir
)
from knowledge_graph_utils import load_graph_from_json, find_relevant_subgraph, create_knowledge_graph
from data_persistence_utils import generate_file_hash
from streamlit_plotly_events import plotly_events

from config import (
    API_CONFIG,
    NEO4J_CONFIG,
    EMBEDDING_CONFIG,
    GRAPH_CONFIG,
    DOC_CONFIG,
    APP_CONFIG
)
from api_utils import (
    LocalEmbeddings,
    test_api_connection,
    test_embeddings,
    get_api_client,
    clean_api_response
)
from langchain.embeddings.base import Embeddings
class StreamlitHandler(logging.Handler):
    def __init__(self, st_container):
        super().__init__()
        self.st_container = st_container

    def emit(self, record):
        log_entry = self.format(record)
        self.st_container.text(log_entry)

async def process_and_save_pdf_data(transformer, docs, file_name, logger):
    logger.info(f"开始处理 {len(docs)} 个文档")
    all_graph_documents = []
    total_docs = len(docs)
    for i, doc in enumerate(docs):
        graph_doc = await asyncio.to_thread(transformer.convert_to_graph_documents, [doc])
        all_graph_documents.extend(graph_doc)
        logger.info(f"处理进度: {(i+1)}/{total_docs}")
    
    # 将图数据转换为可序列化的格式
    serializable_data = []
    for doc in all_graph_documents:
        doc_data = {
            "nodes": [{"id": node.id, "type": node.type, "properties": node.properties} for node in doc.nodes],
            "relationships": [{"source": rel.source, "target": rel.target, "type": rel.type, "properties": rel.properties} for rel in doc.relationships]
        }
        serializable_data.append(doc_data)
    
    # 保存数据到 JSON 文件
    cache_file_name = f"{file_name}_graph_data.json"
    save_processed_data({"graph_documents": serializable_data}, cache_file_name)
    logger.info(f"图数据已保存到 {cache_file_name}")
    
    return all_graph_documents

async def convert_and_add_to_graph(transformer, docs, graph, progress_bar, logger, file_name, file_hash):
    logger.info(f"开始处理 {len(docs)} 个文档")
    all_graph_documents = []
    total_docs = len(docs)
    for i, doc in enumerate(docs):
        graph_doc = await asyncio.to_thread(transformer.convert_to_graph_documents, [doc])
        all_graph_documents.extend(graph_doc)
        progress = (i + 1) / total_docs
        progress_bar.progress(0.7 + progress * 0.15)  # 70% 到 85% 的进度
        logger.info(f"处理进度: {(i+1)}/{total_docs}")
    
    # 将图数据转换为可序列化的格式
    serializable_data = {
        "nodes": [],
        "relationships": []
    }
    for doc in all_graph_documents:
        for node in doc.nodes:
            serializable_data["nodes"].append({
                "id": str(node.id),  # 确保id是字符串
                "type": node.type,
                "properties": {k: str(v) for k, v in node.properties.items()}  # 将所有属性值转换为字符串
            })
        for rel in doc.relationships:
            serializable_data["relationships"].append({
                "source": str(rel.source),  # 确保source是字符串
                "target": str(rel.target),  # 确保target是字符串
                "type": rel.type,
                "properties": {k: str(v) for k, v in rel.properties.items()}  # 将所有属性值转换为字符串
            })
    
    # 保存数据到 JSON 文件
    cache_file_name = f"{file_hash}_graph_data.json"
    save_processed_data(serializable_data, cache_file_name)
    logger.info(f"图数据已保存到 {cache_file_name}")
    
    logger.info(f"开始添加 {len(all_graph_documents)} 个图形文档到数据库")
    await asyncio.to_thread(graph.add_graph_documents, all_graph_documents, include_source=True)
    logger.info("图形文档添加完成")

def get_relevant_schema_from_neo4j(graph: Neo4jGraph, question: str, max_nodes: int = 5) -> Dict[str, Any]:
    query = """
    CALL db.index.fulltext.queryNodes("entity_index", $question) YIELD node, score
    WHERE score > 0.5
    WITH node, score
    ORDER BY score DESC
    LIMIT $max_nodes
    MATCH (node)-[r]-(related)
    RETURN 
        labels(node) AS node_labels, 
        properties(node) AS node_properties,
        type(r) AS relationship_type,
        labels(related) AS related_labels
    """
    results = graph.query(query, {"question": question, "max_nodes": max_nodes})
    
    schema = {}
    for result in results:
        node_label = result["node_labels"][0]
        if node_label not in schema:
            schema[node_label] = {"properties": [], "relationships": []}
        
        # 添加属性
        for prop in result["node_properties"].keys():
            if prop not in schema[node_label]["properties"]:
                schema[node_label]["properties"].append(prop)
        
        # 添加关系
        related_label = result["related_labels"][0]
        relationship = {
            "type": result["relationship_type"],
            "target": related_label
        }
        if relationship not in schema[node_label]["relationships"]:
            schema[node_label]["relationships"].append(relationship)
    
    return schema

def build_dynamic_cypher_query(relevant_info: Dict[str, Any], question: str) -> str:
    nodes = relevant_info["nodes"]
    relations = relevant_info["relations"]
    
    # 基础查询：找到包含问题关键词的节点
    base_query = f"""
    MATCH (n)
    WHERE n.text CONTAINS '{question}'
    """
    
    # 扩展查询：探索相关节点和关系
    expand_query = """
    MATCH (n)-[r]-(related)
    """
    
    # 过滤条件
    filter_conditions = []
    if nodes:
        node_filter = " OR ".join([f"'{node}' IN labels(n) OR '{node}' IN labels(related)" for node in nodes])
        filter_conditions.append(f"({node_filter})")
    if relations:
        relation_filter = " OR ".join([f"type(r) = '{rel}'" for rel in relations])
        filter_conditions.append(f"({relation_filter})")
    
    filter_query = " AND ".join(filter_conditions)
    if filter_query:
        filter_query = f"WHERE {filter_query}"
    
    # 返回结果
    return_query = """
    RETURN DISTINCT n, r, related
    LIMIT 50
    """
    
    full_query = base_query + expand_query + filter_query + return_query
    return full_query

def prepare_llm_input(question: str, schema: Dict[str, Any], cypher_query: str, query_result: List[Dict[str, Any]]) -> str:
    schema_summary = "\n".join([f"- {label}: {props}" for label, props in schema.items()])
    result_summary = "\n".join([str(item) for item in query_result[:5]])  # 限制结果数量
    
    return f"""
    分析以下信息并回答问题：
    
    问题：{question}
    
    相关模式摘要：
    {schema_summary}
    
    执行的Cypher查询：
    {cypher_query}
    
    查询结果摘要：
    {result_summary}
    
    请提供以下格式的回答：
    1. 解释：[解释查询和结果]
    2. 回答：[基于查询结果的回答]
    """


def get_relevant_nodes_and_relations(graph: Neo4jGraph, question: str, allowed_nodes: List[str], allowed_relationships: List[str]) -> Dict[str, Any]:
    relevant_nodes = []
    for node in allowed_nodes:
        if node.lower() in question.lower():
            relevant_nodes.append(node)
    
    relevant_relations = []
    for relation in allowed_relationships:
        if relation.lower() in question.lower():
            relevant_relations.append(relation)
    
    return {
        "nodes": relevant_nodes,
        "relations": relevant_relations
    }

def build_dynamic_cypher_query(relevant_info: Dict[str, Any], question: str) -> str:
    nodes = relevant_info["nodes"]
    relations = relevant_info["relations"]
    
    if not nodes and not relations:
        return f"""
        MATCH (n)
        WHERE apoc.text.fuzzyMatch(n.text, '{question}') > 0.5
        RETURN n
        ORDER BY apoc.text.fuzzyMatch(n.text, '{question}') DESC
        LIMIT 5
        """
    if len(nodes) == 1 and not relations:  # 直接查询特定类型的节点
        return f"MATCH (n:{nodes[0]}) RETURN n LIMIT 10"
    
    node_match = " OR ".join([f"n:{node}" for node in nodes])
    query = f"MATCH (n) WHERE ({node_match})"
    
    if relations:
        relation_match = " OR ".join([f"type(r) = '{rel}'" for rel in relations])
        query += f" OPTIONAL MATCH (n)-[r]->(m) WHERE {relation_match}"
        return_clause = "RETURN n, r, m"
    else:
        query += " OPTIONAL MATCH (n)-[r]->(m)"
        return_clause = "RETURN n, r, m"
    
    query += f" {return_clause} LIMIT 10"
    return query
async def process_question(prompt: str, graph: Neo4jGraph, graph_config: dict, embeddings: Embeddings, llm: ChatOpenAI):
    """改进的问题处理函数"""
    logger = logging.getLogger('graphy')
    
    try:
        # 1. 提取关键词
        keywords = jieba.lcut(prompt)
        key_terms = [word for word in keywords if len(word) >= 2]  # 只保留长度>=2的词
        
        results = []
        
        # 2. 基于关键词的精确匹配
        for term in key_terms:
            term_query = """
            MATCH (n)
            WHERE n.text IS NOT NULL 
            AND toLower(n.text) CONTAINS toLower($term)
            RETURN n.text as content, 1.0 as score
            LIMIT 3
            """
            
            term_results = await asyncio.to_thread(
                graph.query,
                term_query,
                {"term": term}
            )
            results.extend(term_results)
        
        # 3. 基于整体语义的向量搜索
        vector_query = """
        CALL db.index.vector.queryNodes(
            'vector_index',
            5,
            $embedding
        ) 
        YIELD node, score
        WHERE node.text IS NOT NULL
        AND score > 0.3
        RETURN node.text as content, score
        ORDER BY score DESC
        """
        
        try:
            question_embedding = await asyncio.to_thread(embeddings.embed_query, prompt)
            vector_results = await asyncio.to_thread(
                graph.query,
                vector_query,
                {"embedding": question_embedding}
            )
            results.extend(vector_results)
        except Exception as e:
            logger.error(f"向量搜索出错: {str(e)}")
        
        # 4. 如果问题包含关系词,添加关系搜索
        relation_keywords = ["关系", "联系", "作用", "影响", "如何"]
        if any(word in prompt for word in relation_keywords):
            # 找出主要实体之间的关系
            terms_str = "|".join(key_terms)
            relation_query = f"""
            MATCH (n)-[r]-(m)
            WHERE n.text IS NOT NULL 
            AND m.text IS NOT NULL
            AND (
                ANY(term IN split($terms, '|') WHERE 
                    toLower(n.text) CONTAINS toLower(term)
                    OR toLower(m.text) CONTAINS toLower(term)
                )
            )
            RETURN n.text as source, type(r) as relation, m.text as target
            LIMIT 5
            """
            
            try:
                relation_results = await asyncio.to_thread(
                    graph.query,
                    relation_query,
                    {"terms": terms_str}
                )
                results.extend(relation_results)
            except Exception as e:
                logger.error(f"关系搜索出错: {str(e)}")
        
        # 5. 整理结果
        context = []
        seen_contents = set()
        
        # 处理文本结果
        for r in results:
            if 'content' in r and r['content']:
                content = r['content'].strip()
                if content and content not in seen_contents:
                    score_text = f"(相关度: {r['score']:.2f})" if 'score' in r else ""
                    context.append(f"- {content} {score_text}")
                    seen_contents.add(content)
        
        # 处理关系结果
        for r in results:
            if all(k in r for k in ['source', 'relation', 'target']):
                source = r['source'].strip()
                target = r['target'].strip()
                relation_text = f"- {source} --[{r['relation']}]--> {target}"
                if relation_text not in seen_contents:
                    context.append(relation_text)
                    seen_contents.add(relation_text)
        
        # 6. 生成回答
        if not context:
            return "未找到相关信息。", results, []
        
        llm_prompt = f"""
        基于以下检索到的信息回答问题：

        问题：{prompt}
        关键词：{', '.join(key_terms)}

        检索到的信息：
        {chr(10).join(context)}

        请按以下格式回答：
        1. 总结：总结检索到的信息要点
        2. 分析：分析信息的完整性和相关性
        3. 回答：基于检索到的信息回答问题
        """
        
        response = await llm.ainvoke(llm_prompt)
        return response.content, results, context
        
    except Exception as e:
        logger.error(f"处理问题时出错: {str(e)}")
        return str(e), None, None
def validate_config():
    assert NEO4J_CONFIG['url'], "Neo4j URL not configured"
    assert API_CONFIG['deepseek']['base_url'], "DeepSeek API base URL not configured"
    assert API_CONFIG['openai']['base_url'], "OpenAI API base URL not configured"
    print("Configuration loaded successfully")

async def main():
    st.set_page_config(
        layout="wide",
        page_title="DataGraphX",
        page_icon=":graph:"
    )
    st.sidebar.image('logo.png', use_container_width=True)
    with st.sidebar.expander("项目介绍"):
        st.markdown("""
    此应用程序允许您上传PDF文件，将其内容提取到Neo4j图形数据库中，并使用自然语言执行查询。
    它利用LangChain和DeepSeek的模型生成Cypher查询，实时与Neo4j数据库交互。
    """)
    st.title("DataGraphX：Langchain 学习版")
    
    # 设置日志（新增）
    logger = logging.getLogger('graphy')
    logger.setLevel(logging.INFO)
    log_container = st.empty()
    handler = StreamlitHandler(log_container)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    # 初始化配置状态
    if 'API_CONFIGURED' not in st.session_state:
        st.session_state['API_CONFIGURED'] = False
        
    if 'show_config' not in st.session_state:
        st.session_state['show_config'] = False
        
    if 'config_errors' not in st.session_state:
        st.session_state['config_errors'] = []
        
    # 在侧边栏顶部添加齿轮图标按钮
    config_col1, config_col2 = st.sidebar.columns([4, 1])
    with config_col1:
        st.subheader("配置")
    with config_col2:
        if st.button("⚙️", key="config_btn", help="打开/关闭配置面板"):
            st.session_state['show_config'] = not st.session_state['show_config']
            st.rerun()
        
    # 如果已配置且未显示配置面板，显示快捷信息
    if st.session_state['API_CONFIGURED'] and not st.session_state['show_config']:
        st.sidebar.subheader("📊 连接状态")
        
        # 显示 API 和嵌入模型状态
        st.sidebar.success("✅ Chat & Embedding 正常")
        st.sidebar.info(f"💬 Chat: {st.session_state.get('current_model', '未知')}")
        st.sidebar.info(f"🔢 Embedding: 阿里百炼 (text-embedding-v4)")
        
        # 显示 Neo4j 状态
        if st.session_state.get('neo4j_connected'):
            st.sidebar.success(f"✅ Neo4j 已连接")
            st.sidebar.info(f"🗄️ 数据库：{NEO4J_CONFIG['url'].replace('neo4j://', '')}")
        else:
            st.sidebar.warning("⚠️ Neo4j 未连接")
        
        # 修改配置按钮
        if st.sidebar.button("⚙️ 修改配置", key="modify_config", use_container_width=True):
            st.session_state['show_config'] = True
            st.rerun()
    else:
        # 自动测试连接（隐藏配置界面）
        with st.sidebar.expander("🔧 配置与连接测试", expanded=not st.session_state['API_CONFIGURED']):
            st.markdown("**正在自动测试连接..**.")
                
            # 1. 测试 API 连接
            api_status = "⏳ 测试中..."
            api_color = "blue"
            try:
                test_result, test_msg = test_api_connection('aliyun', 
                    API_CONFIG['aliyun']['api_key'], 
                    API_CONFIG['aliyun']['default_model'])
                if test_result:
                    api_status = "✅ API 正常"
                    api_color = "green"
                else:
                    api_status = f"❌ API 异常：{test_msg}"
                    api_color = "red"
            except Exception as e:
                api_status = f"❌ API 错误：{str(e)}"
                api_color = "red"
                
            st.markdown(f":{api_color}[{api_status}]")
                
            # 2. 测试嵌入模型
            embed_status = "⏳ 测试中..."
            embed_color = "blue"
            try:
                embed_result, embed_msg = test_embeddings("阿里百炼",
                    base_url=EMBEDDING_CONFIG['aliyun']['base_url'],
                    model=EMBEDDING_CONFIG['aliyun']['model'])
                if embed_result:
                    embed_status = "✅ 嵌入模型正常"
                    embed_color = "green"
                else:
                    embed_status = f"❌ 嵌入模型异常：{embed_msg}"
                    embed_color = "red"
            except Exception as e:
                embed_status = f"❌ 嵌入模型错误：{str(e)}"
                embed_color = "red"
                
            st.markdown(f":{embed_color}[{embed_status}]")
                
            # 3. 测试 Neo4j 连接
            neo4j_status = "⏳ 测试中..."
            neo4j_color = "blue"
            try:
                test_graph = Neo4jGraph(
                    url=NEO4J_CONFIG['url'],
                    username=NEO4J_CONFIG['username'],
                    password=NEO4J_CONFIG['password']
                )
                test_graph.query("RETURN 1 as test")
                neo4j_status = "✅ Neo4j 正常"
                neo4j_color = "green"
            except Exception as e:
                neo4j_status = f"❌ Neo4j 错误：{str(e)}"
                neo4j_color = "red"
                
            st.markdown(f":{neo4j_color}[{neo4j_status}]")
                
            # 如果所有测试都通过，自动确认配置
            if all(['✅' in s for s in [api_status, embed_status, neo4j_status]]):
                st.success("所有连接测试通过！")
                if not st.session_state['API_CONFIGURED']:
                    # 自动设置配置
                    os.environ['OPENAI_API_KEY'] = API_CONFIG['aliyun']['api_key']
                    llm = ChatOpenAI(
                        model_name=API_CONFIG['aliyun']['default_model'],
                        base_url=API_CONFIG['aliyun']['base_url'],
                        api_key=API_CONFIG['aliyun']['api_key']
                    )
                    embeddings = LocalEmbeddings(
                        base_url=EMBEDDING_CONFIG['aliyun']['base_url'],
                        model=EMBEDDING_CONFIG['aliyun']['model'],
                        api_key=EMBEDDING_CONFIG['aliyun']['api_key']
                    )
                        
                    st.session_state['embeddings'] = embeddings
                    st.session_state['llm'] = llm
                    st.session_state['API_CONFIGURED'] = True
                    st.session_state['ai_type'] = '在线 AI'
                    st.session_state['current_model'] = f"阿里百炼 ({API_CONFIG['aliyun']['default_model']})"
                    st.session_state['graph'] = test_graph
                    st.session_state['py2neo_graph'] = None  # 暂时设为 None
                    st.session_state['neo4j_connected'] = True
                    st.session_state['neo4j_url'] = NEO4J_CONFIG['url']
                    st.session_state['neo4j_username'] = NEO4J_CONFIG['username']
                    st.session_state['neo4j_password'] = NEO4J_CONFIG['password']
                    st.rerun()
            else:
                st.warning("部分连接测试失败，请点击下方齿轮图标修改配置")
        
    # 只有当用户主动点击齿轮或需要修改配置时才显示配置面板
    if st.session_state['show_config']:
        st.sidebar.subheader("对话AI模型设置")
        
        # 选择 AI 类型：在线 AI vs 本地 AI
        ai_type = st.sidebar.radio("选择 AI 类型", ["在线 AI", "本地 AI"])
                
        if ai_type == "在线 AI":
            # 在线 AI 选项 - 支持主流国产模型
            online_api_option = st.sidebar.selectbox(
                "选择在线 AI 服务", 
                ["DeepSeek", "阿里通义千问", "百度文心一言", "讯飞星火", "智谱 GLM", "Kimi", "OpenAI"]
            )
                    
            # 根据选择的服务获取配置
            config_key_map = {
                "DeepSeek": "deepseek",
                "阿里通义千问": "aliyun",
                "百度文心一言": "baidu",
                "讯飞星火": "iflytek",
                "智谱 GLM": "zhipu",
                "Kimi": "kimi",
                "OpenAI": "openai"
            }
                    
            config_key = config_key_map[online_api_option]
            api_key = st.sidebar.text_input(f"输入您的 {online_api_option} API 密钥：", 
                type='password',
                value=API_CONFIG[config_key].get('api_key', ''))
            api_url = st.sidebar.text_input(f"{online_api_option} API URL:", 
                value=API_CONFIG[config_key]['base_url'])
            model_name = st.sidebar.text_input(f"输入 {online_api_option} 模型名称:", 
                value=API_CONFIG[config_key]['default_model'])
                    
            # 显示模型提示信息
            if online_api_option == "阿里通义千问":
                st.sidebar.info("推荐使用：qwen-turbo, qwen-plus, qwen-max")
            elif online_api_option == "百度文心一言":
                st.sidebar.info("推荐使用：ernie-bot-4, ernie-bot-turbo")
            elif online_api_option == "讯飞星火":
                st.sidebar.info("推荐使用：generalv3.5, generalv2")
            elif online_api_option == "智谱 GLM":
                st.sidebar.info("推荐使用：glm-4, glm-3-turbo")
            elif online_api_option == "Kimi":
                st.sidebar.info("推荐使用：moonshot-v1-8k, moonshot-v1-32k")
            
        else:
            # 本地AI选项
            local_model_name = st.sidebar.text_input("本地AI模型名称:", 
                placeholder="例如: deepseek-r1-distill-qwen-14b")
            local_server_url = st.sidebar.text_input("本地AI服务器地址:", 
                value="http://localhost:1234/v1",
                placeholder="例如: http://localhost:1234/v1")
            # 本地AI通常不需要API密钥
            api_key = "dummy_key"  # 占位符
            api_url = local_server_url
            model_name = local_model_name
        # API 测试按钮
        if st.sidebar.button("测试 API 连接"):
            with st.spinner("正在测试 API 连接..."):
                # 根据 AI 类型选择合适的测试方式
                if ai_type == "在线 AI":
                    # 使用配置映射获取正确的配置键
                    config_key_map = {
                        "DeepSeek": "deepseek",
                        "阿里通义千问": "aliyun",
                        "百度文心一言": "baidu",
                        "讯飞星火": "iflytek",
                        "智谱 GLM": "zhipu",
                        "Kimi": "kimi",
                        "OpenAI": "openai"
                    }
                    config_key = config_key_map[online_api_option]
                    api_to_test = config_key
                else:
                    api_to_test = "lmstudio"  # 本地 AI 使用 lmstudio 配置
                    
                success, message = test_api_connection(api_to_test, api_key, model_name)
                if success:
                    st.sidebar.success(f"{ai_type} 连接成功：{message}")
                else:
                    st.sidebar.error(f"{ai_type} 连接失败：{message}")
        
        # [保持不变] 嵌入模型设置部分
        st.sidebar.subheader("嵌入模型设置")
        embed_option = st.sidebar.selectbox(
            "选择嵌入模型", 
            ["阿里百炼", "百度千帆", "智谱 AI", "讯飞星火", "本地", "OpenAI"]
        )
        
        # 根据选择获取配置
        embed_config_map = {
            "阿里百炼": "aliyun",
            "百度千帆": "baidu",
            "智谱 AI": "zhipu",
            "讯飞星火": "iflytek",
            "本地": "local"
        }
        
        if embed_option in embed_config_map:
            config_key = embed_config_map[embed_option]
            embed_base_url = st.sidebar.text_input(f"{embed_option} API URL:", 
                value=EMBEDDING_CONFIG[config_key]['base_url'],
                label_visibility="collapsed" if embed_option == "阿里百炼" else "visible")
            embed_model = st.sidebar.text_input(f"{embed_option} 模型名称:", 
                value=EMBEDDING_CONFIG[config_key]['model'],
                label_visibility="collapsed" if embed_option == "阿里百炼" else "visible")
            
            # 显示提示信息
            if embed_option == "阿里百炼":
                st.sidebar.info("默认使用 text-embedding-v4")
            elif embed_option == "百度千帆":
                st.sidebar.info("推荐使用：embedding-v1")
            elif embed_option == "智谱 AI":
                st.sidebar.info("推荐使用：embedding-2")
        elif embed_option == "本地":
            embed_base_url = st.sidebar.text_input("本地嵌入 API URL:", 
                value=EMBEDDING_CONFIG['local']['base_url'])
            embed_model = st.sidebar.text_input("嵌入模型名称:", 
                value=EMBEDDING_CONFIG['local']['model'])
        # [保持不变] 嵌入模型测试按钮
        if st.sidebar.button("测试嵌入模型"):
            with st.spinner("正在测试嵌入模型..."):
                if embed_option in ["阿里百炼", "百度千帆", "智谱 AI", "讯飞星火"]:
                    success, message = test_embeddings(embed_option, base_url=embed_base_url, model=embed_model)
                elif embed_option == "本地":
                    success, message = test_embeddings("本地", base_url=embed_base_url, model=embed_model)
                else:
                    success, message = test_embeddings("OpenAI", api_key=api_key)
                
                if success:
                    st.sidebar.success(f"嵌入模型测试成功: {message}")
                else:
                    st.sidebar.error(f"嵌入模型测试失败: {message}")
        
        # 确认设置按钮
        if st.sidebar.button("确认设置"):
            try:
                # 验证必填字段
                if ai_type == "在线 AI":
                    if not api_key or not api_url or not model_name:
                        st.sidebar.error("请填写所有必填字段")
                        return
                    # 使用配置映射获取正确的配置键
                    config_key_map = {
                        "DeepSeek": "deepseek",
                        "阿里通义千问": "aliyun",
                        "百度文心一言": "baidu",
                        "讯飞星火": "iflytek",
                        "智谱 GLM": "zhipu",
                        "Kimi": "kimi",
                        "OpenAI": "openai"
                    }
                    api_config_key = config_key_map[online_api_option]
                else:
                    if not local_model_name or not local_server_url:
                        st.sidebar.error("请填写本地AI模型名称和服务器地址")
                        return
                    api_config_key = "lmstudio"
                    api_url = local_server_url
                    model_name = local_model_name
                
                os.environ['OPENAI_API_KEY'] = api_key
                llm = ChatOpenAI(
                    model_name=model_name,
                    base_url=api_url,
                    api_key=api_key
                )
                
                if embed_option in ["阿里百炼", "百度千帆", "智谱 AI", "讯飞星火"]:
                    # 获取对应服务的 API Key
                    api_key_for_embeddings = EMBEDDING_CONFIG.get(embed_config_map.get(embed_option, ''), {}).get('api_key', '')
                    embeddings = LocalEmbeddings(base_url=embed_base_url, model=embed_model, api_key=api_key_for_embeddings)
                elif embed_option == "本地":
                    embeddings = LocalEmbeddings(base_url=embed_base_url, model=embed_model)
                else:
                    embeddings = OpenAIEmbeddings()
                
                st.session_state['embeddings'] = embeddings
                st.session_state['llm'] = llm
                st.session_state['API_CONFIGURED'] = True
                st.session_state['ai_type'] = ai_type  # 保存 AI 类型信息
                                
                # 保存当前使用的模型信息
                if ai_type == "在线 AI":
                    st.session_state['current_model'] = f"{online_api_option} ({model_name})"
                else:
                    st.session_state['current_model'] = f"本地 AI ({model_name})"
                                
                # 关闭配置面板
                st.session_state['show_config'] = False
                st.sidebar.success(f"{ai_type} 和嵌入模型设置成功。")
                st.rerun()  # 重新运行以刷新界面
            except Exception as e:
                st.error(f"设置 {ai_type} 或嵌入模型时出错：{str(e)}")
                st.error("详细错误信息：")
                st.exception(e)
    else:
        embeddings = st.session_state['embeddings']
        llm = st.session_state['llm']
        # 从已初始化的 llm 对象中获取 api_url，确保在 else 分支中也能访问
        api_url = llm.base_url if hasattr(llm, 'base_url') else API_CONFIG.get('deepseek', {}).get('base_url', '')
    # Neo4j 连接设置
    if 'neo4j_connected' not in st.session_state:
        st.sidebar.subheader("连接到Neo4j数据库")
        neo4j_url = st.sidebar.text_input("Neo4j URL:", value=NEO4J_CONFIG['url'])
        neo4j_username = st.sidebar.text_input("Neo4j 用户名:", value="neo4j")
        neo4j_password = st.sidebar.text_input("Neo4j 密码:", type='password')
        connect_button = st.sidebar.button("连接")
        if connect_button and neo4j_password:
            try:
                # 保持原有的 Neo4jGraph 连接
                graph = Neo4jGraph(
                    url=neo4j_url, 
                    username=neo4j_username, 
                    password=neo4j_password
                )
                # 添加 py2neo 的 Graph 连接
                py2neo_graph = Graph(neo4j_url, auth=(neo4j_username, neo4j_password))
                
                st.session_state['graph'] = graph
                st.session_state['py2neo_graph'] = py2neo_graph
                st.session_state['neo4j_connected'] = True
                st.session_state['neo4j_url'] = neo4j_url
                st.session_state['neo4j_username'] = neo4j_username
                st.session_state['neo4j_password'] = neo4j_password
                st.sidebar.success("已成功连接到Neo4j数据库。")
            except Exception as e:
                st.error(f"连接到Neo4j失败：{str(e)}")
    else:
        graph = st.session_state['graph']
        py2neo_graph = st.session_state.get('py2neo_graph')  # 使用 get 避免 KeyError
        neo4j_url = st.session_state['neo4j_url']
        neo4j_username = st.session_state['neo4j_username']
        neo4j_password = st.session_state['neo4j_password']
        
        # 如果 py2neo_graph 为 None，重新创建
        if py2neo_graph is None:
            try:
                from py2neo import Graph  # 从 py2neo 导入，不是 neo4j
                py2neo_graph = Graph(neo4j_url, auth=(neo4j_username, neo4j_password))
                st.session_state['py2neo_graph'] = py2neo_graph
                logger.info("已重新创建 py2neo Graph 连接")
            except ImportError as ie:
                logger.warning(f"py2neo 未安装：{ie}")
                py2neo_graph = None
            except Exception as e:
                logger.warning(f"创建 py2neo Graph 失败：{e}")
                py2neo_graph = None

    # 确保在继续之前已建立Neo4j连接和配置API
    if 'API_CONFIGURED' in st.session_state and 'neo4j_connected' in st.session_state:
        uploaded_file = st.file_uploader("请选择一个PDF文件。", type="pdf")

        if uploaded_file is not None:
            # 获取上传文件的名称和内容
            file_name = uploaded_file.name
            file_content = uploaded_file.getvalue()

            # 计算文件内容的MD5哈希值
            file_hash = generate_file_hash(file_content)

            # 检查是否需要重新处理PDF
            cache_file_name = f"{file_hash}_graph_data.json"
            cache_file_path = os.path.join(get_cache_dir(), cache_file_name)
            
            # 检查Neo4j数据库中是否已存在此文件的处理结果
            check_query = f"MATCH (d:Document {{hash: '{file_hash}'}}) RETURN d"
            result = graph.query(check_query)
            
            if result:
                st.success(f"{file_name} 的处理结果已存在于数据库中。")
                need_processing = False
            else:
                need_processing = True

            if need_processing:
                st.info(f"开始处理 {file_name}...")
                progress_bar = st.progress(0)
                
                # 保存上传的文件到临时文件
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(file_content)
                    tmp_file_path = tmp_file.name

                # 清理缓存
                cache_file = 'graph_documents_cache.pkl'
                if os.path.exists(cache_file):
                    os.remove(cache_file)
                    logger.info(f"缓存文件 {cache_file} 已删除")
                
                # 清空数据库
                await asyncio.to_thread(graph.query, "MATCH (n) DETACH DELETE n;")
                logger.info("数据库已清空")

                progress_bar.progress(10)

                # 加载PDF
                loader = PyPDFLoader(tmp_file_path)
                pages = await asyncio.to_thread(loader.load)
                logger.info(f"PDF加载完成，页数: {len(pages)}")
                progress_bar.progress(30)

                # 分割文本
                from langchain_text_splitters import RecursiveCharacterTextSplitter
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=DOC_CONFIG['chunk_size'], 
                    chunk_overlap=DOC_CONFIG['chunk_overlap']
                )
                with ThreadPoolExecutor() as executor:
                    split_docs = list(executor.map(
                        lambda page: text_splitter.split_text(page.page_content if hasattr(page, 'page_content') else page[1]),
                        pages
                    ))
                docs = [Document(page_content=split_doc, metadata={'source': file_name}) for page_splits in split_docs for split_doc in page_splits]

                logger.info(f"文本分割完成，共 {len(docs)} 个文档片段")
                progress_bar.progress(50)

                # 处理文档
                with ThreadPoolExecutor() as executor:
                    lc_docs = list(executor.map(
                        lambda doc: Document(page_content=doc.page_content.replace("\n", ""), 
                                            metadata={'source': file_name}),
                        docs
                    ))
                logger.info(f"文档处理完成，处理后共 {len(lc_docs)} 个文档")
                progress_bar.progress(60)

                # 转换文档为图形
                # 检测是否为兼容 API（非 OpenAI 原生）
                current_api_url = llm.base_url if hasattr(llm, 'base_url') else ''
                is_compatible_api = (
                    st.session_state.get('ai_type') == '本地 AI' or
                    (current_api_url and not ('api.openai.com' in current_api_url))
                )
                
                logger.info(f"当前 API URL: {current_api_url}")
                logger.info(f"是否为兼容 API: {is_compatible_api}")
                
                # 使用基础配置创建 Transformer（不传递任何可能引起问题的参数）
                logger.info("正在创建 LLMGraphTransformer...")
                try:
                    transformer = LLMGraphTransformer(
                        llm=llm,
                        allowed_nodes=GRAPH_CONFIG['allowed_nodes'],
                        allowed_relationships=GRAPH_CONFIG['allowed_relationships']
                    )
                    logger.info("LLMGraphTransformer 创建成功")
                except Exception as e:
                    logger.error(f"创建 LLMGraphTransformer 失败：{e}")
                    st.error(f"创建图谱转换器失败：{str(e)}")
                    raise
                
                # 手动设置 response_format 为 None（如果支持的话）
                if hasattr(transformer, 'response_format'):
                    transformer.response_format = None
                    logger.info("已手动设置 response_format=None")
                await convert_and_add_to_graph(transformer, lc_docs, graph, progress_bar, logger, file_name, file_hash)  # 修改这里，添加 file_name 和 file_hash
                logger.info("图形转换完成")
                progress_bar.progress(85)

                # 先删除已存在的向量索引
                try:
                    await asyncio.to_thread(
                        graph.query,
                        "CALL db.index.vector.deleteIndex('vector_index')"
                    )
                except Exception as e:
                    logger.info(f"删除向量索引时出错（可能不存在）: {str(e)}")

                # 删除全文索引
                try:
                    await asyncio.to_thread(
                        graph.query,
                        "CALL db.index.fulltext.drop('entity_index')"
                    )
                except Exception as e:
                    logger.info(f"删除全文索引时出错（可能不存在）: {str(e)}")

                # 创建新的向量索引
                await asyncio.to_thread(
                    Neo4jVector.from_existing_graph,
                    embedding=embeddings,
                    url=neo4j_url,
                    username=neo4j_username,
                    password=neo4j_password,
                    database="neo4j",
                    node_label="研究内容",            # 指定了具体的节点标签
                    text_node_properties=["id", "text"], 
                    embedding_node_property="embedding", 
                    index_name="vector_index", 
                    keyword_index_name="entity_index", # 添加了关键词索引名称
                    search_type="hybrid"              # 使用混合搜索类型
                )
                logger.info("向量索引创建完成")
                progress_bar.progress(100)

                # 添加文档节点到Neo4j，标记处理完成
                doc_query = f"""
                CREATE (d:Document {{name: '{file_name}', hash: '{file_hash}', processed: true}})
                """
                await asyncio.to_thread(graph.query, doc_query)

                st.success(f"{file_name} 处理完成并已添加到数据库。")

            # 更新session state
            st.session_state['current_file'] = file_name
            st.session_state['current_file_hash'] = file_hash
            st.session_state['file_processed'] = True

        # 聊天界面
        if 'file_processed' in st.session_state and st.session_state['file_processed']:
            st.subheader("问答系统")
            
            # 初始化聊天历史
            if "messages" not in st.session_state:
                st.session_state.messages = []

            # 显示聊天历史
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            # 聊天输入
            if prompt := st.chat_input("输入您的问题"):
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    message_placeholder = st.empty()
                    
                    try:
                        # 使用新的处理函数
                        response, vector_results, query_results = await process_question(
                            prompt,
                            graph,
                            GRAPH_CONFIG,
                            st.session_state['embeddings'],
                            st.session_state['llm']
                        )
                        
                        # 显示回答
                        message_placeholder.markdown(response)
                        
                        # 显示知识图谱
                        st.subheader("相关知识图谱")
                        try:
                            file_hash = st.session_state.get('current_file_hash')
                            if file_hash:
                                full_graph = load_graph_from_json(file_hash)
                                if full_graph:
                                    # 先尝试找相关子图
                                    relevant_subgraph = find_relevant_subgraph(full_graph, prompt)
                                    
                                    # 如果相关子图太小或没找到，就使用完整图谱
                                    if not relevant_subgraph or relevant_subgraph.number_of_nodes() < 3:
                                        relevant_subgraph = full_graph
                                        st.info("显示完整知识图谱")
                                    else:
                                        st.info("显示相关知识子图")
                                        
                                    fig = create_knowledge_graph(relevant_subgraph)
                                    selected_points = plotly_events(fig, click_event=True)
                                    
                                    # 添加图谱统计信息
                                    st.info(f"知识图谱包含 {relevant_subgraph.number_of_nodes()} 个节点和 "
                                        f"{relevant_subgraph.number_of_edges()} 个关系")
                                    
                                    # 显示选中节点的详细信息
                                    if selected_points:
                                        selected_node = selected_points[0]['pointNumber']
                                        node_info = list(relevant_subgraph.nodes(data=True))[selected_node]
                                        st.write(f"选中的节点: {node_info[0]}")
                                        st.write(f"节点内容: {node_info[1].get('text', '')}")
                                else:
                                    st.warning("无法加载知识图谱数据")
                            
                        except Exception as e:
                            st.error(f"生成知识图谱时出错: {str(e)}")
                            logger.error(f"知识图谱生成错误: {str(e)}")
                            logger.exception("详细错误信息")
                            
                        st.session_state.messages.append({"role": "assistant", "content": response})
                        
                    except Exception as e:
                        error_message = f"处理问题时出错: {str(e)}"
                        message_placeholder.error(error_message)
                        logger.error(error_message)
                        logger.exception("详细错误信息")
                        st.session_state.messages.append({"role": "assistant", "content": error_message})
                
                

# 保持 main 函数的调用不变
if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
