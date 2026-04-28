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

# v2.1新增：异步处理和WebSocket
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
    "get_connection_manager"
]
