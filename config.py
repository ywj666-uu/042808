import os
from typing import Optional


class Config:
    # ==================== 基础配置 ====================
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
    TEMP_DIR = os.path.join(PROJECT_ROOT, "temp")
    
    # ==================== Whisper配置 ====================
    WHISPER_MODEL = "base"  # 可选: tiny, base, small, medium, large
    WHISPER_LANGUAGE = "zh"  # 中文，设为None则自动检测
    
    # ==================== pyannote.audio配置 ====================
    # 需要从HuggingFace获取访问令牌: https://huggingface.co/settings/tokens
    # 并访问 https://huggingface.co/pyannote/speaker-diarization-3.1 接受用户协议
    PYANNOTE_AUTH_TOKEN = os.environ.get("PYANNOTE_AUTH_TOKEN", "")
    
    # 说话人数量估计
    NUM_SPEAKERS: Optional[int] = None  # 设为None则自动检测
    MIN_SPEAKERS = 2
    MAX_SPEAKERS = 10
    
    # ==================== spaCy配置 ====================
    SPACY_MODEL = "zh_core_web_sm"
    
    # ==================== NLP配置 ====================
    KEYWORD_TOP_N = 20
    KEYWORD_MIN_LENGTH = 2
    SUMMARY_MAX_SENTENCES = 5
    SUMMARY_MIN_LENGTH = 50
    
    # ==================== 音频处理配置 ====================
    AUDIO_SAMPLE_RATE = 16000
    AUDIO_CHANNELS = 1
    AUDIO_FORMAT = "wav"
    
    # ==================== 流式处理配置 ====================
    # 音频分块时长（秒）
    CHUNK_DURATION = 30.0
    # 相邻块重叠时长（秒）- 避免边界信息丢失
    CHUNK_OVERLAP = 2.0
    # 最小块时长（秒）
    MIN_CHUNK_DURATION = 5.0
    
    # ==================== 说话人聚类配置 ====================
    # 聚类算法: kmeans, agglomerative, dbscan, spectral
    CLUSTERING_ALGORITHM = "agglomerative"
    # 自动确定聚类数量的方法: elbow, silhouette, gap_statistic
    CLUSTER_DETECTION_METHOD = "silhouette"
    # 是否启用上下文平滑
    ENABLE_CONTEXT_SMOOTHING = True
    # 上下文权重（0-1）
    CONTEXT_WEIGHT = 0.3
    # 时间距离因子
    TEMPORAL_DISTANCE_FACTOR = 0.1
    
    # ==================== 说话人分离等级配置 ====================
    # 可用等级（从高到低）:
    # - pyannote: 专业级（需要HuggingFace Token）
    # - whisper: Whisper中间层特征 + 聚类
    # - mfcc: MFCC特征 + 聚类
    # - simple: 简单模式（保底）
    # - disabled: 禁用
    PREFERRED_DIARIZATION_LEVEL = "whisper"
    
    # ==================== 输出配置 ====================
    DEFAULT_OUTPUT_FORMAT = "markdown"
    INCLUDE_TIMESTAMPS = True
    INCLUDE_SPEAKERS = True
    INCLUDE_KEYWORDS = True
    INCLUDE_SUMMARY = True
    
    # ==================== API服务配置 ====================
    API_HOST = "0.0.0.0"
    API_PORT = 8000
    API_WORKERS = 1
    # 允许的CORS域名（生产环境应限制）
    API_CORS_ORIGINS = ["*"]
    # 最大上传文件大小（字节）- 500MB
    MAX_UPLOAD_SIZE = 500 * 1024 * 1024
    # 任务保留时间（秒）- 24小时
    TASK_RETENTION_SECONDS = 24 * 60 * 60
    
    # ==================== 异步处理配置（v3.0） ====================
    # 信号量限流
    # 最大GPU任务数（防止内存溢出）
    MAX_GPU_TASKS = 2
    # 最大CPU任务数
    MAX_CPU_TASKS = 4
    # 任务超时时间（秒）
    TASK_TIMEOUT = 3600  # 1小时
    
    # ==================== VAD配置 ====================
    # VAD类型: energy（能量检测）或 silero（Silero VAD模型）
    VAD_TYPE = "energy"
    # 能量检测阈值（0-1）
    VAD_ENERGY_THRESHOLD = 0.01
    # 最小语音时长（秒）
    VAD_MIN_SPEECH_DURATION = 0.3
    # 最小静音时长（秒）
    VAD_MIN_SILENCE_DURATION = 0.5
    # Silero VAD阈值（0-1）
    SILERO_VAD_THRESHOLD = 0.5
    
    # ==================== 短时转录配置 ====================
    # 短时转录使用的Whisper模型
    SHORT_TRANSCRIBE_MODEL = "tiny"  # tiny/base，快速但精度较低
    # 是否启用部分转录
    ENABLE_PARTIAL_TRANSCRIPTION = True
    # 部分转录间隔（秒）
    PARTIAL_TRANSCRIPTION_INTERVAL = 2.0
    
    # ==================== WebSocket配置 ====================
    # WebSocket端口
    WEBSOCKET_PORT = 8001
    # 最大会话数
    MAX_WEBSOCKET_SESSIONS = 100
    # 会话超时时间（秒）
    WEBSOCKET_SESSION_TIMEOUT = 3600  # 1小时
    # 心跳间隔（秒）
    WEBSOCKET_HEARTBEAT_INTERVAL = 30
    
    # ==================== Celery配置（分布式） ====================
    # Broker URL（Redis或RabbitMQ）
    CELERY_BROKER_URL = "redis://localhost:6379/0"
    # 结果后端
    CELERY_RESULT_BACKEND = "redis://localhost:6379/1"
    
    # ==================== 降级策略配置 ====================
    # 当高级方法失败时是否自动降级
    ENABLE_AUTOMATIC_FALLBACK = True
    # 降级顺序
    FALLBACK_ORDER = ["pyannote", "whisper", "mfcc", "simple"]
    
    @classmethod
    def ensure_directories(cls):
        """确保必要的目录存在"""
        for dir_path in [cls.OUTPUT_DIR, cls.TEMP_DIR]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
