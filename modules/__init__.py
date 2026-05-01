# 原有模块
from .audio_processor import AudioProcessor
from .speech_recognizer import SpeechRecognizer
from .speaker_diarization import SpeakerDiarization
from .nlp_processor import NLPProcessor
from .output_generator import OutputGenerator

# 新增模块（v2.0重构）
from .streaming_audio_processor import (
    StreamingAudioProcessor,
    ChunkProcessor,
    AudioChunk,
    ChunkStatus,
    StreamingProgress
)
from .speaker_embedder import (
    SpeakerEmbedder,
    SpeakerEmbedding,
    EmbeddingLevel
)
from .global_clustering import (
    GlobalSpeakerClustering,
    ClusterResult,
    ClusteringAlgorithm,
    ClusterMethod
)
from .speaker_diarization_v2 import (
    AdvancedSpeakerDiarization,
    DiarizationLevel,
    DiarizationResult
)

# v3.0新增：异步处理和WebSocket
from .async_processor import (
    SemaphoreManager,
    VADDetector,
    ShortTranscriber,
    TaskPriority,
    AsyncTask,
    get_semaphore_manager,
    get_vad_detector,
    get_short_transcriber
)
from .websocket_server import (
    WebSocketSession,
    WebSocketSessionConfig,
    WebSocketConnectionManager,
    WebSocketMessageType,
    TranscriptSegment,
    get_connection_manager
)

# v4.0新增：5大创新功能
from .emotion_intent_analyzer import (
    EmotionIntentAnalyzer,
    EmotionCategory,
    IntentCategory,
    PolitenessLevel,
    VerificationStatus,
    create_analyzer,
)

# v4.1新增：深度学习版本情绪与意图分析器
from .deep_emotion_analyzer import (
    DeepEmotionAnalyzer,
    ModelConfig,
    DeepAnalysisResult,
    TrainingSample,
    TextEncoder,
    AcousticEncoder,
    CrossAttentionFusion,
    ONNXInferenceEngine,
    SemanticRetriever,
    ModelBackend,
    FusionStrategy,
    create_deep_analyzer,
)

# v4.2新增：高级推理引擎与声学编码器
from .advanced_inference_engine import (
    # Provider管理
    ProviderType,
    ProviderPriority,
    ProviderManager,
    
    # 声学模型
    AcousticModelType,
    Wav2Vec2Encoder,
    WhisperAcousticEncoder,
    AcousticEncoderFactory,
    
    # 高级推理引擎
    AdvancedEngineConfig,
    AdvancedONNXInferenceEngine,
    
    # 工具函数
    check_provider_availability,
    print_system_info,
)

# v5.0新增：边缘侧实时情绪感知引擎
from .edge_emotion_engine import (
    # 核心引擎
    EdgeEmotionEngine,
    EdgeEngineConfig,
    
    # 知识蒸馏
    DistillationLoss,
    KnowledgeDistillationTrainer,
    
    # 轻量化模型
    TinyTextEncoder,
    TinyAcousticEncoder,
    TinyMultimodalFusion,
    
    # 动态声学指纹
    VoiceprintEntry,
    DynamicVoiceprintEngine,
    
    # 三维向量数据库
    MultimodalVector,
    MultimodalVectorDatabase,
    
    # 枚举类型
    EmotionLabel,
    IntentLabel,
    DomainType,
    EdgeDeviceType,
    ModelSize,
    
    # 工具函数
    create_edge_engine,
    print_edge_system_info,
)

# v6.0新增：硬件算子级绑定与在线增量学习
# v6.1新增：动态感知校准与自适应步长更新
from .hardware_optimized_engine import (
    # 核心引擎
    HardwareOptimizedEngine,
    
    # CANN引擎
    CANNModel,
    CANNEngineConfig,
    
    # CPU回退引擎
    CPUEngine,
    
    # 智能Delegate
    HardwareDelegate,
    
    # 滑动窗口声纹
    SlidingWindowVoiceprint,
    
    # 会议校准器
    MeetingCalibrator,
    
    # 枚举类型
    HardwareType,
    PrecisionMode,
    InferenceMode,
    CalibrationState,
    
    # v6.1新增：重校准触发类型
    RecalibrationTriggerType,
    LearningRateAdjustReason,
    
    # 配置
    OnlineLearningConfig,
    
    # v6.1新增：数据类
    EnvironmentChangeEvent,
    LearningRateHistory,
    DynamicCalibrationState,
    
    # 工具函数
    create_hardware_engine,
    print_hardware_system_info,
)

from .voiceprint_auditor import (
    VoiceprintAuditor,
    Voiceprint,
    AuditLogEntry,
    PromiseType,
    AuditLogType,
    SpeakerRole,
    create_auditor,
)
from .cross_language_translator import (
    CrossLanguageTranslator,
    LanguageCode,
    PolitenessLevel,
    TranslationResult,
    create_translator,
)
from .knowledge_graph_linker import (
    KnowledgeGraphLinker,
    EntityType,
    RelationType,
    RecommendationType,
    KnowledgeSource,
    Entity,
    Relation,
    KnowledgeDocument,
    Recommendation,
    create_knowledge_linker,
)
from .task_tracker import (
    TaskTracker,
    TaskCard,
    TaskStatus,
    TaskPriority,
    AlertType,
    IntegrationType,
    TaskAlert,
    ProgressReport,
    create_task_tracker,
)

__all__ = [
    # 原有模块
    "AudioProcessor",
    "SpeechRecognizer",
    "SpeakerDiarization",
    "NLPProcessor",
    "OutputGenerator",
    
    # 流式处理
    "StreamingAudioProcessor",
    "ChunkProcessor",
    "AudioChunk",
    "ChunkStatus",
    "StreamingProgress",
    
    # 说话人嵌入
    "SpeakerEmbedder",
    "SpeakerEmbedding",
    "EmbeddingLevel",
    
    # 全局聚类
    "GlobalSpeakerClustering",
    "ClusterResult",
    "ClusteringAlgorithm",
    "ClusterMethod",
    
    # 高级说话人分离
    "AdvancedSpeakerDiarization",
    "DiarizationLevel",
    "DiarizationResult",
    
    # 异步处理
    "SemaphoreManager",
    "VADDetector",
    "ShortTranscriber",
    "TaskPriority",
    "AsyncTask",
    "get_semaphore_manager",
    "get_vad_detector",
    "get_short_transcriber",
    
    # WebSocket
    "WebSocketSession",
    "WebSocketSessionConfig",
    "WebSocketConnectionManager",
    "WebSocketMessageType",
    "TranscriptSegment",
    "get_connection_manager",
    
    # ========================================
    # v4.0新增：5大创新功能
    # ========================================
    
    # 1. 多模态情绪与意图感知
    "EmotionIntentAnalyzer",
    "EmotionCategory",
    "IntentCategory",
    "create_analyzer",
    
    # v4.1新增：深度学习版本情绪与意图分析器
    "DeepEmotionAnalyzer",
    "ModelConfig",
    "DeepAnalysisResult",
    "TrainingSample",
    "TextEncoder",
    "AcousticEncoder",
    "CrossAttentionFusion",
    "ONNXInferenceEngine",
    "SemanticRetriever",
    "ModelBackend",
    "FusionStrategy",
    "create_deep_analyzer",
    
    # v4.2新增：高级推理引擎与声学编码器
    "ProviderType",
    "ProviderPriority",
    "ProviderManager",
    "AcousticModelType",
    "Wav2Vec2Encoder",
    "WhisperAcousticEncoder",
    "AcousticEncoderFactory",
    "AdvancedEngineConfig",
    "AdvancedONNXInferenceEngine",
    "check_provider_availability",
    "print_system_info",
    
    # v5.0新增：边缘侧实时情绪感知引擎
    "EdgeEmotionEngine",
    "EdgeEngineConfig",
    "DistillationLoss",
    "KnowledgeDistillationTrainer",
    "TinyTextEncoder",
    "TinyAcousticEncoder",
    "TinyMultimodalFusion",
    "VoiceprintEntry",
    "DynamicVoiceprintEngine",
    "MultimodalVector",
    "MultimodalVectorDatabase",
    "EmotionLabel",
    "IntentLabel",
    "DomainType",
    "EdgeDeviceType",
    "ModelSize",
    "create_edge_engine",
    "print_edge_system_info",
    
    # v6.0新增：硬件算子级绑定与在线增量学习
    # v6.1新增：动态感知校准与自适应步长更新
    "HardwareOptimizedEngine",
    "CANNModel",
    "CANNEngineConfig",
    "CPUEngine",
    "HardwareDelegate",
    "SlidingWindowVoiceprint",
    "MeetingCalibrator",
    "HardwareType",
    "PrecisionMode",
    "InferenceMode",
    "CalibrationState",
    # v6.1新增枚举
    "RecalibrationTriggerType",
    "LearningRateAdjustReason",
    "OnlineLearningConfig",
    # v6.1新增数据类
    "EnvironmentChangeEvent",
    "LearningRateHistory",
    "DynamicCalibrationState",
    "create_hardware_engine",
    "print_hardware_system_info",
    
    # 2. 基于声纹的自动化合规审计
    "VoiceprintAuditor",
    "Voiceprint",
    "AuditLogEntry",
    "PromiseType",
    "AuditLogType",
    "SpeakerRole",
    "VerificationStatus",
    "create_auditor",
    
    # 3. 跨语言实时文化适配翻译
    "CrossLanguageTranslator",
    "LanguageCode",
    "PolitenessLevel",
    "TranslationResult",
    "create_translator",
    
    # 4. 动态知识图谱关联
    "KnowledgeGraphLinker",
    "EntityType",
    "RelationType",
    "RecommendationType",
    "KnowledgeSource",
    "Entity",
    "Relation",
    "KnowledgeDocument",
    "Recommendation",
    "create_knowledge_linker",
    
    # 5. 待办事项智能生命周期追踪
    "TaskTracker",
    "TaskCard",
    "TaskStatus",
    "TaskPriority",
    "AlertType",
    "IntegrationType",
    "TaskAlert",
    "ProgressReport",
    "create_task_tracker",
]
