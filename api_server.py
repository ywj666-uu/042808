#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能会议记录生成器 - FastAPI Web服务（v3.0）

提供RESTful API接口 + WebSocket实时交互

核心特性：
1. 信号量限流（防止GPU内存溢出）
2. WebSocket实时转录（边说边出字幕）
3. 异步端点（不阻塞事件循环）
4. Celery分布式任务（可选）
"""

import os
import sys
import uuid
import asyncio
import json
from datetime import datetime
from typing import Optional, List, Dict, Any, Union
from pathlib import Path
from enum import Enum
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor
import functools

import uvicorn
from fastapi import (
    FastAPI, 
    UploadFile, 
    File, 
    Form, 
    HTTPException, 
    BackgroundTasks, 
    Depends,
    WebSocket,
    WebSocketDisconnect,
    Request
)
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from modules import (
    AudioProcessor,
    SpeechRecognizer,
    NLPProcessor,
    OutputGenerator,
    SemaphoreManager,
    VADDetector,
    ShortTranscriber,
    TaskPriority,
    AsyncTask,
    get_semaphore_manager,
    get_vad_detector,
    get_short_transcriber
)
from modules.streaming_audio_processor import (
    StreamingAudioProcessor,
    ChunkProcessor,
    AudioChunk,
    StreamingProgress
)
from modules.speaker_embedder import SpeakerEmbedder, EmbeddingLevel
from modules.global_clustering import GlobalSpeakerClustering, ClusteringAlgorithm
from modules.speaker_diarization_v2 import (
    AdvancedSpeakerDiarization,
    DiarizationLevel,
    DiarizationResult
)


# ==================== Pydantic模型定义 ====================

class TaskStatus(str, Enum):
    """任务状态枚举"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class DiarizationLevelEnum(str, Enum):
    """说话人分离等级枚举"""
    DISABLED = "disabled"
    SIMPLE = "simple"
    MFCC = "mfcc"
    WHISPER = "whisper"
    PYANNOTE = "pyannote"


class OutputFormatEnum(str, Enum):
    """输出格式枚举"""
    MARKDOWN = "markdown"
    JSON = "json"
    HTML = "html"
    ALL = "all"


class VADMode(str, Enum):
    """VAD模式"""
    DISABLED = "disabled"
    ENERGY = "energy"
    SILERO = "silero"


class TranscriptionRequest(BaseModel):
    """转录请求模型"""
    language: Optional[str] = Field(None, description="语言代码，如'zh'、'en'")
    num_speakers: Optional[int] = Field(None, description="指定说话人数量，不指定则自动检测")
    diarization_level: Optional[DiarizationLevelEnum] = Field(
        DiarizationLevelEnum.WHISPER,
        description="说话人分离等级"
    )
    use_streaming: bool = Field(True, description="是否使用流式处理")
    output_format: OutputFormatEnum = Field(
        OutputFormatEnum.MARKDOWN,
        description="输出格式"
    )
    enable_keywords: bool = Field(True, description="是否提取关键词")
    enable_summary: bool = Field(True, description="是否生成摘要")
    enable_topics: bool = Field(True, description="是否提取关键议题")
    priority: str = Field("normal", description="任务优先级: low, normal, high")


class TaskInfo(BaseModel):
    """任务信息模型"""
    task_id: str
    status: TaskStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: float = 0.0
    current_stage: str = "initializing"
    error_message: Optional[str] = None
    file_name: Optional[str] = None
    file_size: Optional[int] = None


class TranscriptionResult(BaseModel):
    """转录结果模型"""
    task_id: str
    status: TaskStatus
    meeting_time: str
    audio_file: str
    audio_duration: float
    language: str
    num_speakers: int
    diarization_level: str
    
    segments: List[Dict[str, Any]]
    full_text: str
    
    keywords: Optional[List[Dict[str, Any]]] = None
    summary: Optional[Dict[str, Any]] = None
    topics: Optional[List[Dict[str, Any]]] = None
    
    output_files: Optional[Dict[str, str]] = None
    created_at: datetime


class WebSocketSessionRequest(BaseModel):
    """WebSocket会话创建请求"""
    session_id: Optional[str] = Field(None, description="会话ID（可选，自动生成）")
    language: Optional[str] = Field("zh", description="语言代码")
    vad_mode: VADMode = Field(VADMode.ENERGY, description="VAD模式")
    enable_partial: bool = Field(True, description="是否启用部分转录")
    partial_interval: float = Field(2.0, description="部分转录间隔（秒）")


class WebSocketSessionResponse(BaseModel):
    """WebSocket会话响应"""
    session_id: str
    status: str
    created_at: datetime
    websocket_url: str


# ==================== 全局状态管理 ====================

class TaskManager:
    """任务管理器"""
    
    def __init__(self):
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._results: Dict[str, Any] = {}
        self._task_promises: Dict[str, asyncio.Future] = {}
    
    def create_task(
        self,
        file_name: Optional[str] = None,
        file_size: Optional[int] = None
    ) -> str:
        """创建新任务"""
        task_id = str(uuid.uuid4())
        
        self._tasks[task_id] = {
            "task_id": task_id,
            "status": TaskStatus.PENDING,
            "created_at": datetime.now(),
            "started_at": None,
            "completed_at": None,
            "progress": 0.0,
            "current_stage": "initializing",
            "error_message": None,
            "file_name": file_name,
            "file_size": file_size
        }
        
        return task_id
    
    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """获取任务信息"""
        return self._tasks.get(task_id)
    
    def update_task(
        self,
        task_id: str,
        status: Optional[TaskStatus] = None,
        progress: Optional[float] = None,
        current_stage: Optional[str] = None,
        error_message: Optional[str] = None,
        started: bool = False,
        completed: bool = False
    ):
        """更新任务状态"""
        if task_id not in self._tasks:
            return
        
        task = self._tasks[task_id]
        
        if status:
            task["status"] = status
        if progress is not None:
            task["progress"] = min(100.0, max(0.0, progress))
        if current_stage:
            task["current_stage"] = current_stage
        if error_message:
            task["error_message"] = error_message
        if started:
            task["started_at"] = datetime.now()
        if completed:
            task["completed_at"] = datetime.now()
    
    def set_result(self, task_id: str, result: Any):
        """保存任务结果"""
        self._results[task_id] = result
    
    def get_result(self, task_id: str) -> Optional[Any]:
        """获取任务结果"""
        return self._results.get(task_id)
    
    def list_tasks(self) -> List[Dict[str, Any]]:
        """列出所有任务"""
        return list(self._tasks.values())
    
    def set_task_promise(self, task_id: str, future: asyncio.Future):
        """设置任务Promise（用于异步等待）"""
        self._task_promises[task_id] = future
    
    def resolve_task_promise(self, task_id: str, result: Any):
        """解析任务Promise"""
        if task_id in self._task_promises:
            future = self._task_promises[task_id]
            if not future.done():
                future.set_result(result)
            del self._task_promises[task_id]


# 全局管理器实例
task_manager = TaskManager()

# 线程池（用于阻塞操作）
executor = ThreadPoolExecutor(max_workers=4)


# ==================== 处理器初始化 ====================

class ServiceComponents:
    """服务组件（懒加载单例）"""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self.config = Config()
        self.config.ensure_directories()
        
        # 懒加载组件
        self._audio_processor = None
        self._speech_recognizer = None
        self._nlp_processor = None
        self._output_generator = None
        self._advanced_diarization = None
        self._semaphore_manager = None
        self._vad_detector = None
        self._short_transcriber = None
        
        self._initialized = True
    
    @property
    def audio_processor(self):
        if self._audio_processor is None:
            self._audio_processor = AudioProcessor(self.config)
        return self._audio_processor
    
    @property
    def speech_recognizer(self):
        if self._speech_recognizer is None:
            self._speech_recognizer = SpeechRecognizer(self.config)
        return self._speech_recognizer
    
    @property
    def nlp_processor(self):
        if self._nlp_processor is None:
            self._nlp_processor = NLPProcessor(self.config)
        return self._nlp_processor
    
    @property
    def output_generator(self):
        if self._output_generator is None:
            self._output_generator = OutputGenerator(self.config)
        return self._output_generator
    
    @property
    def advanced_diarization(self):
        if self._advanced_diarization is None:
            whisper_model = None
            if self._speech_recognizer is not None:
                whisper_model = self._speech_recognizer.model
            
            self._advanced_diarization = AdvancedSpeakerDiarization(
                config=self.config,
                whisper_model=whisper_model
            )
        return self._advanced_diarization
    
    @property
    def semaphore_manager(self):
        if self._semaphore_manager is None:
            self._semaphore_manager = get_semaphore_manager(
                max_gpu_tasks=self.config.MAX_GPU_TASKS,
                max_cpu_tasks=self.config.MAX_CPU_TASKS
            )
        return self._semaphore_manager
    
    @property
    def vad_detector(self):
        if self._vad_detector is None:
            self._vad_detector = get_vad_detector(
                sample_rate=self.config.AUDIO_SAMPLE_RATE,
                vad_type=self.config.VAD_TYPE,
                energy_threshold=self.config.VAD_ENERGY_THRESHOLD,
                silero_threshold=self.config.SILERO_VAD_THRESHOLD
            )
        return self._vad_detector
    
    @property
    def short_transcriber(self):
        if self._short_transcriber is None:
            self._short_transcriber = get_short_transcriber(
                sample_rate=self.config.AUDIO_SAMPLE_RATE,
                model_size=self.config.SHORT_TRANSCRIBE_MODEL
            )
        return self._short_transcriber


# 全局组件实例
components = ServiceComponents()


# ==================== FastAPI应用 ====================

app = FastAPI(
    title="智能会议记录生成器 API (v3.0)",
    description="自动将音频转换为结构化会议记录的Web服务，支持实时WebSocket转录",
    version="3.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== 异步任务处理 ====================

async def process_transcription_task_async(
    task_id: str,
    audio_path: str,
    request: TranscriptionRequest
):
    """异步处理转录任务（使用信号量限流）"""
    try:
        task_manager.update_task(
            task_id,
            status=TaskStatus.PROCESSING,
            started=True,
            current_stage="initializing",
            progress=5.0
        )
        
        semaphore_manager = components.semaphore_manager
        
        # 映射优先级
        priority_map = {
            "low": TaskPriority.LOW,
            "normal": TaskPriority.NORMAL,
            "high": TaskPriority.HIGH
        }
        priority = priority_map.get(request.priority, TaskPriority.NORMAL)
        
        # 定义实际处理函数
        async def actual_processing():
            config = components.config
            audio_processor = components.audio_processor
            speech_recognizer = components.speech_recognizer
            nlp_processor = components.nlp_processor
            output_generator = components.output_generator
            
            # 步骤1: 获取音频信息
            task_manager.update_task(
                task_id,
                current_stage="analyzing_audio",
                progress=10.0
            )
            
            audio_duration = audio_processor.get_audio_duration(audio_path)
            
            # 步骤2: 语音识别
            task_manager.update_task(
                task_id,
                current_stage="speech_recognition",
                progress=20.0
            )
            
            loop = asyncio.get_event_loop()
            transcription_result = await loop.run_in_executor(
                executor,
                functools.partial(
                    speech_recognizer.recognize,
                    audio_path=audio_path,
                    language=request.language
                )
            )
            
            transcription_segments = transcription_result["segments"]
            full_text = transcription_result["text"]
            detected_language = transcription_result["language"]
            
            task_manager.update_task(
                task_id,
                current_stage="speech_recognition_completed",
                progress=50.0
            )
            
            # 步骤3: 说话人分离
            aligned_segments = transcription_segments
            
            if request.diarization_level != DiarizationLevelEnum.DISABLED:
                task_manager.update_task(
                    task_id,
                    current_stage="speaker_diarization",
                    progress=55.0
                )
                
                level_map = {
                    DiarizationLevelEnum.DISABLED: DiarizationLevel.LEVEL_0_DISABLED,
                    DiarizationLevelEnum.SIMPLE: DiarizationLevel.LEVEL_1_SIMPLE,
                    DiarizationLevelEnum.MFCC: DiarizationLevel.LEVEL_2_MFCC,
                    DiarizationLevelEnum.WHISPER: DiarizationLevel.LEVEL_3_WHISPER,
                    DiarizationLevelEnum.PYANNOTE: DiarizationLevel.LEVEL_4_PYANNOTE,
                }
                
                target_level = level_map.get(request.diarization_level, DiarizationLevel.LEVEL_3_WHISPER)
                
                try:
                    diarization = components.advanced_diarization
                    
                    diarization_result = await loop.run_in_executor(
                        executor,
                        functools.partial(
                            diarization.diarize,
                            audio_path=audio_path,
                            transcription_segments=transcription_segments,
                            num_speakers=request.num_speakers,
                            level=target_level,
                            use_streaming=request.use_streaming
                        )
                    )
                    
                    aligned_segments = diarization.align_with_transcription(
                        diarization_result,
                        transcription_segments
                    )
                    
                    task_manager.update_task(
                        task_id,
                        current_stage="speaker_diarization_completed",
                        progress=70.0
                    )
                    
                except Exception as e:
                    print(f"说话人分离失败: {e}，继续不分离的处理")
                    for seg in aligned_segments:
                        seg["speaker"] = "SPEAKER_00"
                        seg["speaker_label"] = 0
            else:
                for seg in aligned_segments:
                    seg["speaker"] = "SPEAKER_00"
                    seg["speaker_label"] = 0
            
            # 步骤4: NLP处理
            task_manager.update_task(
                task_id,
                current_stage="nlp_processing",
                progress=75.0
            )
            
            keywords = None
            summary = None
            topics = None
            
            if request.enable_keywords and full_text.strip():
                keywords = await loop.run_in_executor(
                    executor,
                    functools.partial(nlp_processor.extract_keywords, full_text)
                )
            
            task_manager.update_task(task_id, progress=80.0)
            
            if request.enable_summary and full_text.strip():
                summary = await loop.run_in_executor(
                    executor,
                    functools.partial(nlp_processor.generate_summary, full_text)
                )
            
            task_manager.update_task(task_id, progress=85.0)
            
            if request.enable_topics and aligned_segments:
                topics = await loop.run_in_executor(
                    executor,
                    functools.partial(nlp_processor.extract_key_topics, aligned_segments)
                )
            
            task_manager.update_task(
                task_id,
                current_stage="nlp_completed",
                progress=90.0
            )
            
            # 步骤5: 生成输出文件
            meeting_data = {
                "meeting_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "audio_file": os.path.basename(audio_path),
                "audio_duration": audio_duration,
                "language": detected_language,
                "num_speakers": len(set(s.get("speaker", "UNKNOWN") for s in aligned_segments)),
                
                "segments": aligned_segments,
                "full_text": full_text,
                
                "keywords": keywords,
                "summary": summary,
                "topics": topics
            }
            
            output_path = os.path.join(config.OUTPUT_DIR, f"result_{task_id}")
            
            output_files = {}
            
            if request.output_format == OutputFormatEnum.ALL:
                output_files = output_generator.generate(
                    meeting_data,
                    output_format="both",
                    output_path=output_path
                )
                html_path = f"{output_path}.html"
                output_generator.generate_html(meeting_data, html_path)
                output_files["html"] = html_path
            else:
                format_map = {
                    OutputFormatEnum.MARKDOWN: "markdown",
                    OutputFormatEnum.JSON: "json",
                    OutputFormatEnum.HTML: "html",
                }
                
                if request.output_format == OutputFormatEnum.HTML:
                    html_path = f"{output_path}.html"
                    output_generator.generate_html(meeting_data, html_path)
                    output_files = {"html": html_path}
                else:
                    output_files = output_generator.generate(
                        meeting_data,
                        output_format=format_map.get(request.output_format, "markdown"),
                        output_path=output_path
                    )
            
            task_manager.update_task(
                task_id,
                progress=95.0,
                current_stage="generating_output"
            )
            
            result = {
                "task_id": task_id,
                "status": TaskStatus.COMPLETED,
                "meeting_time": meeting_data["meeting_time"],
                "audio_file": meeting_data["audio_file"],
                "audio_duration": audio_duration,
                "language": detected_language,
                "num_speakers": meeting_data["num_speakers"],
                "diarization_level": request.diarization_level.value,
                
                "segments": aligned_segments,
                "full_text": full_text,
                
                "keywords": keywords,
                "summary": summary,
                "topics": topics,
                
                "output_files": output_files,
                "created_at": datetime.now()
            }
            
            return result
        
        # 使用信号量保护执行
        result = await semaphore_manager.run_with_gpu_lock(
            coro=actual_processing(),
            task_id=task_id,
            priority=priority,
            timeout=components.config.TASK_TIMEOUT
        )
        
        # 保存结果
        task_manager.set_result(task_id, result)
        
        # 标记完成
        task_manager.update_task(
            task_id,
            status=TaskStatus.COMPLETED,
            progress=100.0,
            current_stage="completed",
            completed=True
        )
        
        # 解析Promise
        task_manager.resolve_task_promise(task_id, result)
        
        # 清理临时文件
        try:
            if os.path.exists(audio_path) and "temp" in audio_path:
                os.remove(audio_path)
        except:
            pass
        
    except Exception as e:
        import traceback
        error_message = f"处理失败: {str(e)}\n{traceback.format_exc()}"
        
        task_manager.update_task(
            task_id,
            status=TaskStatus.FAILED,
            error_message=error_message,
            completed=True
        )
        
        print(error_message)


# ==================== WebSocket实时转录管理 ====================

class RealTimeTranscriptionSession:
    """实时转录会话"""
    
    def __init__(
        self,
        session_id: str,
        websocket: WebSocket,
        language: str = "zh",
        vad_mode: VADMode = VADMode.ENERGY,
        enable_partial: bool = True,
        partial_interval: float = 2.0
    ):
        self.session_id = session_id
        self.websocket = websocket
        self.language = language
        self.vad_mode = vad_mode
        self.enable_partial = enable_partial
        self.partial_interval = partial_interval
        
        self.audio_buffer = bytes()
        self.audio_segments: List[Dict[str, Any]] = []
        self.transcript_segments: List[Dict[str, Any]] = []
        self.full_text = ""
        
        self.is_voice_active = False
        self.last_partial_time = 0.0
        self.accumulated_audio = bytes()
        
        # 采样率
        self.sample_rate = 16000
        self.channels = 1
        
        self._running = True
        self._processing_task: Optional[asyncio.Task] = None
    
    async def send_json(self, message: Dict[str, Any]):
        """发送JSON消息"""
        try:
            await self.websocket.send_json(message)
        except Exception as e:
            print(f"WebSocket发送失败: {e}")
    
    async def receive_audio(self, audio_bytes: bytes):
        """接收音频数据"""
        self.audio_buffer += audio_bytes
        self.accumulated_audio += audio_bytes
        
        # VAD检测
        if self.vad_mode != VADMode.DISABLED:
            await self._check_vad()
        
        # 部分转录（每隔一定时间）
        current_time = time.time()
        if self.enable_partial and (current_time - self.last_partial_time) > self.partial_interval:
            await self._do_partial_transcription()
            self.last_partial_time = current_time
    
    async def _check_vad(self):
        """检测语音活动"""
        try:
            import numpy as np
            import struct
            
            # 转换为numpy数组
            if len(self.accumulated_audio) < 3200:  # 100ms at 16kHz
                return
            
            # 转换为float32
            audio_array = np.frombuffer(self.accumulated_audio, dtype=np.int16).astype(np.float32) / 32768.0
            
            # VAD检测
            vad_detector = components.vad_detector
            voice_segments = vad_detector.detect_voice_activity(
                audio_array,
                self.sample_rate,
                min_speech_duration=components.config.VAD_MIN_SPEECH_DURATION,
                min_silence_duration=components.config.VAD_MIN_SILENCE_DURATION
            )
            
            if voice_segments and not self.is_voice_active:
                self.is_voice_active = True
                await self.send_json({
                    "type": "vad_start",
                    "session_id": self.session_id,
                    "timestamp": time.time()
                })
            
            elif not voice_segments and self.is_voice_active:
                self.is_voice_active = False
                await self.send_json({
                    "type": "vad_end",
                    "session_id": self.session_id,
                    "timestamp": time.time()
                })
                
                # 语音结束，执行最终转录
                if len(self.accumulated_audio) > 0:
                    await self._do_final_transcription()
                    self.accumulated_audio = bytes()
                    
        except Exception as e:
            print(f"VAD检测失败: {e}")
    
    async def _do_partial_transcription(self):
        """执行部分转录"""
        if len(self.accumulated_audio) < 8000:  # 500ms minimum
            return
        
        try:
            import numpy as np
            
            # 转换音频
            audio_array = np.frombuffer(self.accumulated_audio, dtype=np.int16).astype(np.float32) / 32768.0
            
            # 使用短时转录器
            short_transcriber = components.short_transcriber
            
            result = await short_transcriber.transcribe_short(
                audio_array,
                self.sample_rate,
                language=self.language
            )
            
            partial_text = result.get("text", "")
            
            if partial_text.strip():
                await self.send_json({
                    "type": "transcript_partial",
                    "session_id": self.session_id,
                    "text": partial_text,
                    "timestamp": time.time()
                })
                
        except Exception as e:
            print(f"部分转录失败: {e}")
    
    async def _do_final_transcription(self):
        """执行最终转录"""
        if len(self.accumulated_audio) < 8000:
            return
        
        try:
            import numpy as np
            import time
            
            # 转换音频
            audio_array = np.frombuffer(self.accumulated_audio, dtype=np.int16).astype(np.float32) / 32768.0
            
            # 使用短时转录器
            short_transcriber = components.short_transcriber
            
            result = await short_transcriber.transcribe_short(
                audio_array,
                self.sample_rate,
                language=self.language
            )
            
            final_text = result.get("text", "")
            
            if final_text.strip():
                segment_id = f"seg_{len(self.transcript_segments)}"
                
                segment = {
                    "id": segment_id,
                    "text": final_text,
                    "start_time": time.time() - len(audio_array) / self.sample_rate,
                    "end_time": time.time(),
                    "language": self.language
                }
                
                self.transcript_segments.append(segment)
                self.full_text += " " + final_text
                
                await self.send_json({
                    "type": "transcript_final",
                    "session_id": self.session_id,
                    "segment_id": segment_id,
                    "text": final_text,
                    "timestamp": time.time()
                })
                
        except Exception as e:
            print(f"最终转录失败: {e}")
    
    async def flush(self):
        """刷新缓冲并完成转录"""
        if len(self.accumulated_audio) > 0:
            await self._do_final_transcription()
        
        # 发送最终结果
        await self.send_json({
            "type": "session_end",
            "session_id": self.session_id,
            "final_text": self.full_text,
            "segments_count": len(self.transcript_segments),
            "segments": self.transcript_segments
        })
    
    def stop(self):
        """停止会话"""
        self._running = False
        if self._processing_task:
            self._processing_task.cancel()


class WebSocketManager:
    """WebSocket连接管理器"""
    
    def __init__(self):
        self._sessions: Dict[str, RealTimeTranscriptionSession] = {}
    
    async def connect(
        self,
        websocket: WebSocket,
        session_id: str,
        language: str = "zh",
        vad_mode: VADMode = VADMode.ENERGY
    ) -> RealTimeTranscriptionSession:
        """建立连接"""
        await websocket.accept()
        
        session = RealTimeTranscriptionSession(
            session_id=session_id,
            websocket=websocket,
            language=language,
            vad_mode=vad_mode
        )
        
        self._sessions[session_id] = session
        
        await session.send_json({
            "type": "connected",
            "session_id": session_id,
            "message": "WebSocket连接成功"
        })
        
        return session
    
    def disconnect(self, session_id: str):
        """断开连接"""
        if session_id in self._sessions:
            self._sessions[session_id].stop()
            del self._sessions[session_id]
    
    def get_session(self, session_id: str) -> Optional[RealTimeTranscriptionSession]:
        """获取会话"""
        return self._sessions.get(session_id)


# 全局WebSocket管理器
import time
ws_manager = WebSocketManager()


# ==================== API路由 ====================

@app.get("/")
async def root():
    """根路径 - 服务信息"""
    return {
        "name": "智能会议记录生成器 API (v3.0)",
        "version": "3.0.0",
        "status": "running",
        "docs": "/docs",
        "endpoints": {
            "转录API": "/api/v1/transcribe",
            "任务管理": "/api/v1/tasks",
            "系统状态": "/api/v1/system/status",
            "WebSocket": "/ws/realtime/{session_id}"
        },
        "features": [
            "信号量限流 (GPU: 2个任务, CPU: 4个任务)",
            "WebSocket实时转录 (边说边出字幕)",
            "VAD语音活动检测 (能量基 + Silero模型)",
            "异步任务处理 (不阻塞事件循环)"
        ]
    }


@app.get("/api/v1/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/v1/system/status")
async def system_status():
    """系统状态"""
    semaphore_manager = components.semaphore_manager
    
    stats = semaphore_manager.get_stats()
    
    return {
        "timestamp": datetime.now().isoformat(),
        "semaphore_stats": stats,
        "active_tasks": len(task_manager.list_tasks()),
        "active_websocket_sessions": len(ws_manager._sessions)
    }


# ---------- 完整转录API ----------

@app.post("/api/v1/transcribe", response_model=TaskInfo)
async def transcribe_audio(
    background_tasks: BackgroundTasks,
    audio_file: UploadFile = File(..., description="音频文件（wav/mp3/m4a等）"),
    language: Optional[str] = Form(None),
    num_speakers: Optional[int] = Form(None),
    diarization_level: DiarizationLevelEnum = Form(DiarizationLevelEnum.WHISPER),
    use_streaming: bool = Form(True),
    output_format: OutputFormatEnum = Form(OutputFormatEnum.MARKDOWN),
    enable_keywords: bool = Form(True),
    enable_summary: bool = Form(True),
    enable_topics: bool = Form(True),
    priority: str = Form("normal")
):
    """
    提交音频转录任务（异步处理，带信号量限流）
    
    支持的音频格式：wav, mp3, m4a, flac, ogg, wma
    
    返回任务ID，可通过 /api/v1/tasks/{task_id} 查询处理状态
    """
    config = components.config
    config.ensure_directories()
    
    task_id = task_manager.create_task(
        file_name=audio_file.filename,
        file_size=None
    )
    
    file_ext = os.path.splitext(audio_file.filename)[1] if audio_file.filename else ".wav"
    temp_file_path = os.path.join(config.TEMP_DIR, f"{task_id}{file_ext}")
    
    try:
        contents = await audio_file.read()
        with open(temp_file_path, "wb") as f:
            f.write(contents)
        
        file_size = len(contents)
        task_info = task_manager.get_task(task_id)
        if task_info:
            task_info["file_size"] = file_size
        
        request = TranscriptionRequest(
            language=language,
            num_speakers=num_speakers,
            diarization_level=diarization_level,
            use_streaming=use_streaming,
            output_format=output_format,
            enable_keywords=enable_keywords,
            enable_summary=enable_summary,
            enable_topics=enable_topics,
            priority=priority
        )
        
        # 创建后台异步任务
        background_tasks.add_task(
            process_transcription_task_async,
            task_id,
            temp_file_path,
            request
        )
        
    except Exception as e:
        task_manager.update_task(
            task_id,
            status=TaskStatus.FAILED,
            error_message=f"文件保存失败: {str(e)}",
            completed=True
        )
    
    task_info = task_manager.get_task(task_id)
    return TaskInfo(**task_info)


@app.get("/api/v1/tasks")
async def list_tasks():
    """列出所有任务"""
    tasks = task_manager.list_tasks()
    
    result = []
    for task in tasks:
        result.append(TaskInfo(**task))
    
    return {"tasks": result, "count": len(result)}


@app.get("/api/v1/tasks/{task_id}")
async def get_task_status(task_id: str):
    """获取任务状态"""
    task = task_manager.get_task(task_id)
    
    if not task:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
    
    return TaskInfo(**task)


@app.get("/api/v1/results/{task_id}")
async def get_task_result(task_id: str):
    """获取任务结果"""
    task = task_manager.get_task(task_id)
    
    if not task:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
    
    if task["status"] != TaskStatus.COMPLETED:
        raise HTTPException(
            status_code=400,
            detail=f"任务尚未完成，当前状态: {task['status'].value}"
        )
    
    result = task_manager.get_result(task_id)
    
    if not result:
        raise HTTPException(status_code=404, detail=f"任务结果 {task_id} 不存在")
    
    return result


@app.get("/api/v1/download/{task_id}/{format}")
async def download_result(task_id: str, format: str):
    """下载输出文件"""
    result = task_manager.get_result(task_id)
    
    if not result:
        raise HTTPException(status_code=404, detail=f"任务结果 {task_id} 不存在")
    
    output_files = result.get("output_files", {})
    
    if format not in output_files:
        raise HTTPException(
            status_code=404,
            detail=f"格式 {format} 的文件不存在，可用格式: {list(output_files.keys())}"
        )
    
    file_path = output_files[format]
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"文件不存在: {file_path}")
    
    media_types = {
        "markdown": "text/markdown",
        "json": "application/json",
        "html": "text/html"
    }
    
    return FileResponse(
        path=file_path,
        media_type=media_types.get(format, "application/octet-stream"),
        filename=os.path.basename(file_path)
    )


# ---------- WebSocket实时转录 ----------

@app.post("/api/v1/session/create", response_model=WebSocketSessionResponse)
async def create_realtime_session(request: WebSocketSessionRequest):
    """创建实时转录会话"""
    session_id = request.session_id or str(uuid.uuid4())
    
    return WebSocketSessionResponse(
        session_id=session_id,
        status="created",
        created_at=datetime.now(),
        websocket_url=f"/ws/realtime/{session_id}"
    )


@app.websocket("/ws/realtime/{session_id}")
async def websocket_realtime_transcription(
    websocket: WebSocket,
    session_id: str,
    language: str = "zh",
    vad_mode: str = "energy"
):
    """
    WebSocket实时转录端点
    
    消息格式（JSON）：
    - 控制消息: {"type": "ping", ...}
    - 音频数据: {"type": "audio", "data": "base64编码的音频数据"}
    - 文本消息: {"type": "text", "text": "文本内容"}
    
    服务端返回：
    - {"type": "connected", "session_id": "..."}
    - {"type": "vad_start", "timestamp": ...}
    - {"type": "vad_end", "timestamp": ...}
    - {"type": "transcript_partial", "text": "...", "timestamp": ...}
    - {"type": "transcript_final", "segment_id": "...", "text": "...", "timestamp": ...}
    - {"type": "session_end", "final_text": "...", "segments": [...]}
    """
    try:
        vad_mode_enum = VADMode(vad_mode)
    except ValueError:
        vad_mode_enum = VADMode.ENERGY
    
    session = await ws_manager.connect(
        websocket=websocket,
        session_id=session_id,
        language=language,
        vad_mode=vad_mode_enum
    )
    
    try:
        while True:
            try:
                data = await websocket.receive()
                
                if "bytes" in data:
                    await session.receive_audio(data["bytes"])
                
                elif "text" in data:
                    try:
                        message = json.loads(data["text"])
                        msg_type = message.get("type", "")
                        
                        if msg_type == "ping":
                            await session.send_json({
                                "type": "pong",
                                "timestamp": time.time()
                            })
                        
                        elif msg_type == "flush":
                            await session.flush()
                        
                        elif msg_type == "audio":
                            import base64
                            audio_b64 = message.get("data", "")
                            if audio_b64:
                                audio_bytes = base64.b64decode(audio_b64)
                                await session.receive_audio(audio_bytes)
                        
                        elif msg_type == "config":
                            new_language = message.get("language")
                            if new_language:
                                session.language = new_language
                            
                            new_vad = message.get("vad_mode")
                            if new_vad:
                                try:
                                    session.vad_mode = VADMode(new_vad)
                                except:
                                    pass
                            
                            await session.send_json({
                                "type": "config_ack",
                                "language": session.language,
                                "vad_mode": session.vad_mode.value
                            })
                    
                    except json.JSONDecodeError:
                        pass
            
            except WebSocketDisconnect:
                break
    
    except Exception as e:
        print(f"WebSocket会话错误: {e}")
    
    finally:
        try:
            await session.flush()
        except:
            pass
        ws_manager.disconnect(session_id)


# ---------- 同步API（用于测试） ----------

@app.post("/api/v1/transcribe/sync")
async def transcribe_audio_sync(
    audio_file: UploadFile = File(..., description="音频文件"),
    language: Optional[str] = Form(None),
    num_speakers: Optional[int] = Form(None),
    diarization_level: DiarizationLevelEnum = Form(DiarizationLevelEnum.WHISPER),
    use_streaming: bool = Form(True),
    output_format: OutputFormatEnum = Form(OutputFormatEnum.MARKDOWN)
):
    """
    同步转录API（仅用于测试，不建议生产环境使用）
    
    警告：此接口会阻塞等待处理完成，对于长音频可能超时
    """
    config = components.config
    config.ensure_directories()
    
    task_id = task_manager.create_task(
        file_name=audio_file.filename
    )
    
    file_ext = os.path.splitext(audio_file.filename)[1] if audio_file.filename else ".wav"
    temp_file_path = os.path.join(config.TEMP_DIR, f"{task_id}{file_ext}")
    
    contents = await audio_file.read()
    with open(temp_file_path, "wb") as f:
        f.write(contents)
    
    request = TranscriptionRequest(
        language=language,
        num_speakers=num_speakers,
        diarization_level=diarization_level,
        use_streaming=use_streaming,
        output_format=output_format,
        enable_keywords=True,
        enable_summary=True,
        enable_topics=True,
        priority="high"
    )
    
    await process_transcription_task_async(task_id, temp_file_path, request)
    
    result = task_manager.get_result(task_id)
    
    if not result:
        raise HTTPException(status_code=500, detail="处理失败")
    
    return result


# ==================== 启动服务器 ====================

def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False
):
    """启动API服务器"""
    print("=" * 70)
    print("  智能会议记录生成器 API 服务 (v3.0)")
    print("=" * 70)
    print(f"  访问地址: http://{host}:{port}")
    print(f"  API文档: http://{host}:{port}/docs")
    print(f"  交互式文档: http://{host}:{port}/redoc")
    print()
    print("  核心功能:")
    print("  ✓ 信号量限流 (GPU: 2个任务, CPU: 4个任务)")
    print("  ✓ WebSocket实时转录 (边说边出字幕)")
    print("  ✓ VAD语音活动检测 (能量基 + Silero模型)")
    print("  ✓ 异步任务处理 (不阻塞事件循环)")
    print("=" * 70)
    
    uvicorn.run(
        "api_server:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="智能会议记录生成器 API 服务器 (v3.0)")
    parser.add_argument("--host", default="0.0.0.0", help="绑定地址")
    parser.add_argument("--port", type=int, default=8000, help="端口号")
    parser.add_argument("--reload", action="store_true", help="自动重载（开发模式）")
    
    args = parser.parse_args()
    
    run_server(
        host=args.host,
        port=args.port,
        reload=args.reload
    )
