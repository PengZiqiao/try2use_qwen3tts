# Qwen3-TTS 使用

本指南基于官方文档，记录了如何在本地环境中使用 Qwen3-TTS-12Hz-0.6B-CustomVoice 模型进行文本转语音的完整步骤。

## 项目说明

本项目是一个使用 Qwen3-TTS-12Hz-0.6B-CustomVoice 模型的实践笔记，包含了：
- 环境搭建和依赖安装
- 模型下载与配置
- 两种后端的使用方法（Transformers 和 vLLM）
- 文本转语音的完整流程
- 多语言和多说话人支持

## 环境要求

- Python 3.8+
- CUDA 兼容的 GPU（推荐，用于加速推理）
- 至少 4GB GPU 内存

## 安装依赖

```bash
pip install -U qwen-tts
```

## 使用步骤

### 1. 下载 Qwen3-TTS-12Hz-0.6B-CustomVoice 模型

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir Qwen3-TTS-12Hz-0.6B-CustomVoice
```

### 2. 方法一：使用 Transformers 后端进行文本转语音

Qwen3-TTS-12Hz-0.6B-CustomVoice 支持以下说话人，建议使用各说话人的母语以获得最佳效果：

| 说话人 | 语音描述 | 母语 |
| --- | --- | --- |
| Vivian | 明亮的年轻女性声音 | 中文 |
| Serena | 温柔的年轻女性声音 | 中文 |
| Uncle_Fu | 沉稳的男性声音，音色醇厚 | 中文 |
| Dylan | 青春的北京男性声音 | 中文（北京） |
| Eric | 活泼的成都男性声音 | 中文（四川） |
| Ryan | 富有节奏感的动态男性声音 | 英语 |
| Aiden | 阳光的美国男性声音 | 英语 |
| Ono_Anna | 俏皮的日本女性声音 | 日语 |
| Sohee | 温暖的韩国女性声音 | 韩语 |

```python
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

# 定义模型路径
model_path = 'Qwen3-TTS-12Hz-0.6B-CustomVoice'

# 初始化 TTS 模型（使用 Transformers 后端）
tts_model = Qwen3TTSModel.from_pretrained(
    model_path,
    dtype=torch.bfloat16,
    device_map="cuda:0"
)

print("TTS model loaded successfully.")

# 定义要合成的文本
text = "Qwen3-TTS 覆盖 10 种主要语言，并提供多种方言语音配置，以满足全球应用需求。"

# 从文本生成语音
wavs, sr = tts_model.generate_custom_voice(
    text=text,
    language="Chinese",
    speaker="Vivian",
    instruct="模仿新闻播报员说话",
)

# 保存生成的音频到文件
output_path = 'output.wav'
sf.write(output_path, wavs[0], sr)

print(f"Audio saved to {output_path}")
```

### 3. 方法二：使用 vLLM 后端进行文本转语音

首先需要克隆 vllm-omni 仓库并进入示例目录：

```bash
git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni/examples/offline_inference/qwen3_tts
```

#### 3.1 运行单个样本（CustomVoice 任务）

```bash
python end2end.py --query-type CustomVoice
```

#### 3.2 批量样本（一次运行多个提示词，CustomVoice 任务）

```bash
python end2end.py --query-type CustomVoice --use-batch-sample
```

## 模型特性

Qwen3-TTS-12Hz-0.6B-CustomVoice 具有以下特点：

- **多语言支持**：覆盖 10 种主要语言（中文、英文、日文、韩文、德文、法文、俄文、葡萄牙文、西班牙文和意大利文）
- **多方言语音**：提供多种方言语音配置，满足全球应用需求
- **指令控制**：支持通过自然语言指令控制语音的多维声学属性，如音色、情感和韵律
- **上下文理解**：强大的上下文理解能力，能够根据指令和文本语义自适应调整语气、语速和情感表达
- **流式生成**：支持低延迟流式生成，满足实时交互场景需求

## 参考资料

- [Qwen3-TTS-12Hz-0.6B-CustomVoice 模型官方页面](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)
- [Qwen3-TTS 模型库页面](https://www.modelscope.cn/models/Qwen/Qwen3-TTS-12Hz-1.7B-Base)
- [qwen-tts 官方文档](https://github.com/QwenLM/qwen-tts)
- [vLLM Omni 官方文档](https://github.com/vllm-project/vllm-omni)
