import os

class Config:
    # 项目根目录
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    
    # 输出目录
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
    
    # 临时文件目录
    TEMP_DIR = os.path.join(PROJECT_ROOT, "temp")
    
    # Whisper配置
    WHISPER_MODEL = "base"  # 可选: tiny, base, small, medium, large
    WHISPER_LANGUAGE = "zh"  # 中文，设为None则自动检测
    
    # pyannote.audio配置
    # 需要从HuggingFace获取访问令牌: https://huggingface.co/settings/tokens
    # 并访问 https://huggingface.co/pyannote/speaker-diarization-3.1 接受用户协议
    PYANNOTE_AUTH_TOKEN = os.environ.get("PYANNOTE_AUTH_TOKEN", "")
    
    # 说话人数量估计
    # 设为None则自动检测，设为整数则指定说话人数量
    NUM_SPEAKERS = None
    MIN_SPEAKERS = 2
    MAX_SPEAKERS = 10
    
    # spaCy配置
    SPACY_MODEL = "zh_core_web_sm"
    
    # 关键词提取配置
    KEYWORD_TOP_N = 20  # 提取前N个关键词
    KEYWORD_MIN_LENGTH = 2  # 关键词最小长度
    
    # 摘要生成配置
    SUMMARY_MAX_SENTENCES = 5  # 摘要最大句子数
    SUMMARY_MIN_LENGTH = 50  # 摘要最小长度
    
    # 音频处理配置
    AUDIO_SAMPLE_RATE = 16000  # Whisper要求的采样率
    AUDIO_CHANNELS = 1  # 单声道
    AUDIO_FORMAT = "wav"  # 临时音频格式
    
    # 输出配置
    DEFAULT_OUTPUT_FORMAT = "markdown"  # markdown 或 json
    INCLUDE_TIMESTAMPS = True
    INCLUDE_SPEAKERS = True
    INCLUDE_KEYWORDS = True
    INCLUDE_SUMMARY = True
    
    @classmethod
    def ensure_directories(cls):
        """确保必要的目录存在"""
        for dir_path in [cls.OUTPUT_DIR, cls.TEMP_DIR]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
