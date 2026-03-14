# DataGraphX 支持的 AI 模型

本文档列出了 DataGraphX 支持的所有主流 AI 大模型和嵌入模型。

## 🎯 支持的 Chat 大模型（7+1 种）

### 国产主流 AI（6 种）

#### 1. DeepSeek（深度求索）✅ **已配置**
- **默认模型**: `deepseek-chat`
- **推荐模型**: deepseek-chat, deepseek-coder
- **API 端点**: `https://api.deepseek.com/v1`
- **状态**: 已配置 API Key，可直接使用

#### 2. 阿里通义千问 ✅ **已配置**
- **默认模型**: `qwen-turbo`
- **推荐模型**: qwen-turbo, qwen-plus, qwen-max
- **API 端点**: `https://dashscope.aliyuncs.com/compatible-mode/v1`
- **状态**: 已配置 API Key，可直接使用

#### 3. 百度文心一言
- **默认模型**: `ernie-bot-4`
- **推荐模型**: ernie-bot-4, ernie-bot-turbo, ernie-speed
- **API 端点**: `https://qianfan.baidubce.com/v2`
- **状态**: 需要在 config.py 中配置百度千帆 API Key

#### 4. 科大讯飞星火
- **默认模型**: `generalv3.5`
- **推荐模型**: generalv3.5, generalv2, spark3.5
- **API 端点**: `https://spark-api-open.xf-yun.com/v1`
- **状态**: 需要在 config.py 中配置讯飞 API Key

#### 5. 智谱 AI (GLM)
- **默认模型**: `glm-4`
- **推荐模型**: glm-4, glm-3-turbo, chatglm_turbo
- **API 端点**: `https://open.bigmodel.cn/api/paas/v4`
- **状态**: 需要在 config.py 中配置智谱 API Key

#### 6. Kimi（月之暗面）
- **默认模型**: `moonshot-v1-8k`
- **推荐模型**: moonshot-v1-8k, moonshot-v1-32k, moonshot-v1-128k
- **API 端点**: `https://api.moonshot.cn/v1`
- **状态**: 需要在 config.py 中配置 Kimi API Key

### 国际 AI（2 种）

#### 7. OpenAI
- **默认模型**: `gpt-4o-mini`
- **推荐模型**: gpt-4o-mini, gpt-4o, gpt-3.5-turbo
- **API 端点**: `https://api.openai.com/v1`
- **状态**: 需要配置 OpenAI API Key

#### 8. 本地 AI（LM Studio）
- **默认模型**: `deepseek-r1-distill-qwen-14b`
- **推荐模型**: 任意 LM Studio 支持的模型
- **API 端点**: `http://localhost:1234/v1`
- **状态**: 本地部署，无需 API Key

---

## 🎯 支持的 Embedding 嵌入模型（5+1 种）

### 国产主流嵌入模型（4 种）

#### 1. 阿里百炼 text-embedding-v4 ✅ **已配置（默认）**
- **默认模型**: `text-embedding-v4`
- **API 端点**: `https://dashscope.aliyuncs.com/compatible-mode/v1`
- **状态**: 已配置 API Key，可直接使用

#### 2. 百度千帆 embedding
- **默认模型**: `embedding-v1`
- **API 端点**: `https://qianfan.baidubce.com/v2`
- **状态**: 需要在 config.py 中配置百度千帆 API Key

#### 3. 智谱 AI embedding
- **默认模型**: `embedding-2`
- **API 端点**: `https://open.bigmodel.cn/api/paas/v4`
- **状态**: 需要在 config.py 中配置智谱 API Key

#### 4. 讯飞星火 embedding
- **默认模型**: `embedding-model`
- **API 端点**: `https://spark-api-open.xf-yun.com/v1`
- **状态**: 需要在 config.py 中配置讯飞 API Key

### 其他选项（2 种）

#### 5. 本地嵌入模型
- **默认模型**: `CompendiumLabs/bge-large-zh-v1.5-gguf`
- **推荐模型**: BGE-M3, bge-large-zh-v1.5, m3e-base
- **API 端点**: `http://localhost:1234/v1`
- **状态**: 本地部署，无需 API Key

#### 6. OpenAI Embedding
- **默认模型**: text-embedding-ada-002
- **API 端点**: OpenAI API
- **状态**: 需要配置 OpenAI API Key

---

## 🔧 快速开始

### 已配置的服务（开箱即用）

以下服务已在 `config.py` 中配置好 API Key，可以直接使用：

1. **DeepSeek Chat** - Chat 大模型
2. **阿里通义千问** - Chat 大模型
3. **阿里百炼 text-embedding-v4** - 嵌入模型（默认）

### 需要自行配置的服务

在 `config.py` 中找到对应的配置项，填入您的 API Key：

```python
API_CONFIG = {
    'baidu': {  # 百度文心一言
        'base_url': "https://qianfan.baidubce.com/v2",
        'default_model': "ernie-bot-4",
        'api_key': "YOUR_BAIDU_API_KEY"  # 填入您的 API Key
    },
    'iflytek': {  # 科大讯飞星火
        'base_url': "https://spark-api-open.xf-yun.com/v1",
        'default_model': "generalv3.5",
        'api_key': "YOUR_IFLYTEK_API_KEY"  # 填入您的 API Key
    },
    'zhipu': {  # 智谱 AI
        'base_url': "https://open.bigmodel.cn/api/paas/v4",
        'default_model': "glm-4",
        'api_key': "YOUR_ZHIPU_API_KEY"  # 填入您的 API Key
    },
    'kimi': {  # Kimi
        'base_url': "https://api.moonshot.cn/v1",
        'default_model': "moonshot-v1-8k",
        'api_key': "YOUR_KIMI_API_KEY"  # 填入您的 API Key
    }
}
```

### 获取 API Key

- **DeepSeek**: https://platform.deepseek.com/
- **阿里百炼**: https://bailian.console.aliyun.com/
- **百度千帆**: https://cloud.baidu.com/product/wenxinworkshop
- **讯飞星火**: https://xinghuo.xfyun.cn/
- **智谱 AI**: https://open.bigmodel.cn/
- **Kimi**: https://platform.moonshot.cn/

---

## 💡 使用建议

### Chat 大模型选择

- **中文任务**: 推荐使用 阿里通义千问、DeepSeek、智谱 GLM
- **代码相关**: 推荐使用 DeepSeek-Coder
- **长文本**: 推荐使用 Kimi（128k 上下文）、通义千问
- **复杂推理**: 推荐使用 GPT-4o、通义千问-Max、智谱 GLM-4

### Embedding 模型选择

- **中文语义**: 推荐使用 阿里 text-embedding-v4、BGE-Large-ZH
- **多语言**: 推荐使用 BGE-M3
- **通用场景**: 推荐使用 text-embedding-v4（默认）

---

## 📝 注意事项

1. **API 费用**: 使用在线服务会产生 API 调用费用，请合理使用
2. **网络要求**: 部分服务可能需要稳定的网络连接
3. **速率限制**: 各服务商都有调用频率限制，请注意查看官方文档
4. **模型更新**: 模型列表可能会更新，请以各平台官方信息为准

---

## 🆘 常见问题

### Q: 如何切换不同的 AI 服务？
A: 在应用侧边栏的"对话 AI 模型设置"中选择您需要的服务即可。

### Q: 为什么某些服务显示为空？
A: 需要在 `config.py` 中配置对应的 API Key 才能使用。

### Q: 本地模型如何使用？
A: 安装 LM Studio 或其他兼容 OpenAI API 格式的服务，启动后选择"本地 AI"选项。

### Q: 如何测试连接是否正常？
A: 配置完成后点击"测试 API 连接"按钮，系统会自动测试服务可用性。

---

**最后更新**: 2026-03-14
