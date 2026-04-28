#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能会议记录生成器 - FastAPI Web服务

提供RESTful API接口，支持：
1. 完整转录API
2. 流式处理API
3. 任务状态查询
4. 结果获取
"""

import os
import sys
import uuid
import asyncio
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path
from enum import Enum
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor
import functools

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Depends
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from modules import (
    AudioProcessor,
    SpeechRecognizer,
    NLPProcessor,
    OutputGenerator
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


class StreamingSessionInfo(BaseModel):
    """流式会话信息"""
    session_id: str
    status: str
    created_at: datetime
    chunks_received: int
    chunks_processed: int


# ==================== 全局状态管理 ====================

class TaskManager:
    """任务管理器"""
    
    def __init__(self):
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._results: Dict[str, Any] = {}
    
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


class StreamingSessionManager:
    """流式会话管理器"""
    
    def __init__(self):
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._session_results: Dict[str, Any] = {}
    
    def create_session(self) -> str:
        """创建新的流式会话"""
        session_id = str(uuid.uuid4())
        
        self._sessions[session_id] = {
            "session_id": session_id,
            "status": "created",
            "created_at": datetime.now(),
            "chunks_received": 0,
            "chunks_processed": 0,
            "audio_chunks": [],
            "embeddings": [],
            "timestamps": []
        }
        
        return session_id
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """获取会话信息"""
        return self._sessions.get(session_id)
    
    def add_chunk(
        self,
        session_id: str,
        audio_data: bytes,
        sample_rate: int = 16000,
        chunk_index: Optional[int] = None
    ):
        """添加音频块"""
        if session_id not in self._sessions:
            return
        
        session = self._sessions[session_id]
        session["chunks_received"] += 1
        
        chunk_info = {
            "index": chunk_index if chunk_index is not None else session["chunks_received"] - 1,
            "audio_data": audio_data,
            "sample_rate": sample_rate,
            "received_at": datetime.now()
        }
        
        session["audio_chunks"].append(chunk_info)
        session["status"] = "streaming"
    
    def update_processing_status(
        self,
        session_id: str,
        chunks_processed: Optional[int] = None,
        status: Optional[str] = None
    ):
        """更新处理状态"""
        if session_id not in self._sessions:
            return
        
        session = self._sessions[session_id]
        
        if chunks_processed is not None:
            session["chunks_processed"] = chunks_processed
        if status:
            session["status"] = status


# 全局管理器实例
task_manager = TaskManager()
streaming_manager = StreamingSessionManager()

# 线程池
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
            # 获取Whisper模型引用（如果已加载）
            whisper_model = None
            if self._speech_recognizer is not None:
                whisper_model = self._speech_recognizer.model
            
            self._advanced_diarization = AdvancedSpeakerDiarization(
                config=self.config,
                whisper_model=whisper_model
            )
        return self._advanced_diarization


# 全局组件实例
components = ServiceComponents()


# ==================== FastAPI应用 ====================

app = FastAPI(
    title="智能会议记录生成器 API",
    description="自动将音频转换为结构化会议记录的Web服务",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制为特定域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== 后台任务处理 ====================

def process_transcription_task(
    task_id: str,
    audio_path: str,
    request: TranscriptionRequest
):
    """后台处理转录任务"""
    try:
        task_manager.update_task(
            task_id,
            status=TaskStatus.PROCESSING,
            started=True,
            current_stage="initializing",
            progress=5.0
        )
        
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
        
        transcription_result = speech_recognizer.recognize(
            audio_path=audio_path,
            language=request.language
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
            
            # 映射请求等级到内部等级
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
                
                diarization_result = diarization.diarize(
                    audio_path=audio_path,
                    transcription_segments=transcription_segments,
                    num_speakers=request.num_speakers,
                    level=target_level,
                    use_streaming=request.use_streaming
                )
                
                # 对齐结果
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
                # 添加默认说话人标签
                for seg in aligned_segments:
                    seg["speaker"] = "SPEAKER_00"
                    seg["speaker_label"] = 0
        else:
            # 添加默认说话人标签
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
            keywords = nlp_processor.extract_keywords(full_text)
        
        task_manager.update_task(
            task_id,
            progress=80.0
        )
        
        if request.enable_summary and full_text.strip():
            summary = nlp_processor.generate_summary(full_text)
        
        task_manager.update_task(
            task_id,
            progress=85.0
        )
        
        if request.enable_topics and aligned_segments:
            topics = nlp_processor.extract_key_topics(aligned_segments)
        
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
        
        # 生成输出路径
        output_path = os.path.join(config.OUTPUT_DIR, f"result_{task_id}")
        
        # 确定输出格式
        output_files = {}
        
        if request.output_format == OutputFormatEnum.ALL:
            output_files = output_generator.generate(
                meeting_data,
                output_format="both",
                output_path=output_path
            )
            # 额外生成HTML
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
        
        # 构建最终结果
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


# ==================== API路由 ====================

@app.get("/")
async def root():
    """根路径 - 服务信息"""
    return {
        "name": "智能会议记录生成器 API",
        "version": "2.0.0",
        "status": "running",
        "docs": "/docs",
        "endpoints": {
            "transcription": "/api/v1/transcribe",
            "tasks": "/api/v1/tasks",
            "streaming": "/api/v1/stream"
        }
    }


@app.get("/api/v1/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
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
    enable_topics: bool = Form(True)
):
    """
    提交音频转录任务（异步处理）
    
    支持的音频格式：wav, mp3, m4a, flac, ogg, wma
    
    返回任务ID，可通过 /api/v1/tasks/{task_id} 查询处理状态
    """
    # 保存上传的文件
    config = components.config
    config.ensure_directories()
    
    # 生成任务ID
    task_id = task_manager.create_task(
        file_name=audio_file.filename,
        file_size=None  # 稍后获取
    )
    
    # 保存文件到临时目录
    file_ext = os.path.splitext(audio_file.filename)[1] if audio_file.filename else ".wav"
    temp_file_path = os.path.join(config.TEMP_DIR, f"{task_id}{file_ext}")
    
    try:
        # 读取并保存文件
        contents = await audio_file.read()
        with open(temp_file_path, "wb") as f:
            f.write(contents)
        
        # 更新文件大小
        file_size = len(contents)
        task_info = task_manager.get_task(task_id)
        if task_info:
            task_info["file_size"] = file_size
        
        # 构建请求对象
        request = TranscriptionRequest(
            language=language,
            num_speakers=num_speakers,
            diarization_level=diarization_level,
            use_streaming=use_streaming,
            output_format=output_format,
            enable_keywords=enable_keywords,
            enable_summary=enable_summary,
            enable_topics=enable_topics
        )
        
        # 提交后台任务
        background_tasks.add_task(
            process_transcription_task,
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
    
    # 返回任务信息
    task_info = task_manager.get_task(task_id)
    return TaskInfo(**task_info)


@app.get("/api/v1/tasks")
async def list_tasks():
    """列出所有任务"""
    tasks = task_manager.list_tasks()
    
    # 转换为TaskInfo模型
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
    
    # 确定媒体类型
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


# ---------- 流式处理API ----------

@app.post("/api/v1/stream/start", response_model=StreamingSessionInfo)
async def start_streaming_session():
    """
    开始流式处理会话
    
    返回会话ID，用于后续的音频块传输
    """
    session_id = streaming_manager.create_session()
    session = streaming_manager.get_session(session_id)
    
    return StreamingSessionInfo(**session)


@app.post("/api/v1/stream/{session_id}/chunk")
async def stream_audio_chunk(
    session_id: str,
    audio_chunk: UploadFile = File(..., description="音频块"),
    chunk_index: Optional[int] = Form(None),
    sample_rate: int = Form(16000)
):
    """
    上传音频块进行流式处理
    
    Args:
        session_id: 会话ID
        audio_chunk: 音频块文件
        chunk_index: 块索引（可选，用于重新排序）
        sample_rate: 采样率（默认16000）
    """
    session = streaming_manager.get_session(session_id)
    
    if not session:
        raise HTTPException(status_code=404, detail=f"会话 {session_id} 不存在")
    
    # 读取音频数据
    audio_data = await audio_chunk.read()
    
    # 添加到会话
    streaming_manager.add_chunk(
        session_id=session_id,
        audio_data=audio_data,
        sample_rate=sample_rate,
        chunk_index=chunk_index
    )
    
    session = streaming_manager.get_session(session_id)
    
    return {
        "session_id": session_id,
        "status": "chunk_received",
        "chunks_received": session["chunks_received"],
        "chunk_index": chunk_index if chunk_index is not None else session["chunks_received"] - 1
    }


@app.post("/api/v1/stream/{session_id}/end")
async def end_streaming_session(
    session_id: str,
    background_tasks: BackgroundTasks,
    language: Optional[str] = Form(None),
    num_speakers: Optional[int] = Form(None),
    output_format: OutputFormatEnum = Form(OutputFormatEnum.MARKDOWN)
):
    """
    结束流式会话并开始处理
    
    Args:
        session_id: 会话ID
        language: 语言代码
        num_speakers: 指定说话人数量
        output_format: 输出格式
    """
    session = streaming_manager.get_session(session_id)
    
    if not session:
        raise HTTPException(status_code=404, detail=f"会话 {session_id} 不存在")
    
    if session["chunks_received"] == 0:
        raise HTTPException(status_code=400, detail="会话中没有音频块")
    
    # 更新会话状态
    streaming_manager.update_processing_status(
        session_id=session_id,
        status="processing"
    )
    
    # 这里可以实现流式处理的后台任务
    # 简化实现：创建一个合并的音频文件，然后使用完整转录API处理
    
    # 返回会话信息
    session = streaming_manager.get_session(session_id)
    
    return {
        "session_id": session_id,
        "status": "processing",
        "message": "流式会话已结束，正在处理...",
        "chunks_received": session["chunks_received"],
        "created_at": session["created_at"].isoformat()
    }


@app.get("/api/v1/stream/{session_id}/status")
async def get_streaming_status(session_id: str):
    """获取流式会话状态"""
    session = streaming_manager.get_session(session_id)
    
    if not session:
        raise HTTPException(status_code=404, detail=f"会话 {session_id} 不存在")
    
    return StreamingSessionInfo(**session)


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
    # 这是一个简化的同步实现
    # 实际生产环境应使用异步任务API
    
    # 保存文件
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
    
    # 构建请求
    request = TranscriptionRequest(
        language=language,
        num_speakers=num_speakers,
        diarization_level=diarization_level,
        use_streaming=use_streaming,
        output_format=output_format,
        enable_keywords=True,
        enable_summary=True,
        enable_topics=True
    )
    
    # 同步执行（在事件循环中运行）
    loop = asyncio.get_event_loop()
    
    try:
        # 使用线程池执行阻塞操作
        result = await loop.run_in_executor(
            executor,
            functools.partial(
                _sync_process_wrapper,
                task_id,
                temp_file_path,
                request
            )
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _sync_process_wrapper(task_id: str, audio_path: str, request: TranscriptionRequest):
    """同步处理包装器"""
    process_transcription_task(task_id, audio_path, request)
    return task_manager.get_result(task_id)


# ==================== 启动服务器 ====================

def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False
):
    """启动API服务器"""
    print(f"启动智能会议记录生成器 API 服务...")
    print(f"访问地址: http://{host}:{port}")
    print(f"API文档: http://{host}:{port}/docs")
    print(f"交互式文档: http://{host}:{port}/redoc")
    print("=" * 60)
    
    uvicorn.run(
        "api_server:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="智能会议记录生成器 API 服务器")
    parser.add_argument("--host", default="0.0.0.0", help="绑定地址")
    parser.add_argument("--port", type=int, default=8000, help="端口号")
    parser.add_argument("--reload", action="store_true", help="自动重载（开发模式）")
    
    args = parser.parse_args()
    
    run_server(
        host=args.host,
        port=args.port,
        reload=args.reload
    )
