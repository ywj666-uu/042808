#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Celery分布式任务队列模块

用于将CPU/GPU密集型任务（如Whisper推理、说话人分离）
分发到多个Worker进程/机器执行

核心特性：
1. 分布式任务执行
2. 任务状态追踪
3. 结果存储
4. 任务重试机制
5. 任务超时控制

依赖：
- Redis 或 RabbitMQ（作为Broker）
- Celery
"""

import os
import sys
import uuid
import time
from datetime import datetime
from typing import Optional, Dict, Any, List
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 尝试导入Celery
try:
    from celery import Celery, Task
    from celery.signals import worker_process_init, worker_process_shutdown
    from celery.utils.log import get_task_logger
    
    CELERY_AVAILABLE = True
except ImportError:
    CELERY_AVAILABLE = False
    print("警告: Celery未安装，分布式任务功能将不可用")
    print("安装命令: pip install celery redis")

from config import Config


# ==================== 全局变量 ====================

# 懒加载的组件（每个Worker进程独立加载）
_worker_components = {
    "speech_recognizer": None,
    "nlp_processor": None,
    "output_generator": None,
    "advanced_diarization": None,
    "config": None
}

_task_logger = None


# ==================== Celery配置 ====================

def get_celery_config() -> Dict[str, Any]:
    """获取Celery配置"""
    config = Config()
    
    # 从环境变量或配置读取Broker URL
    broker_url = os.environ.get(
        "CELERY_BROKER_URL",
        getattr(config, 'CELERY_BROKER_URL', "redis://localhost:6379/0")
    )
    
    result_backend = os.environ.get(
        "CELERY_RESULT_BACKEND",
        getattr(config, 'CELERY_RESULT_BACKEND', "redis://localhost:6379/1")
    )
    
    return {
        "broker_url": broker_url,
        "result_backend": result_backend,
        
        # 任务序列化
        "task_serializer": "json",
        "result_serializer": "json",
        "accept_content": ["json"],
        
        # 时区
        "enable_utc": True,
        "timezone": "Asia/Shanghai",
        
        # 任务超时
        "task_time_limit": 3600,  # 1小时硬超时
        "task_soft_time_limit": 3300,  # 55分钟软超时
        
        # 任务重试
        "task_acks_late": True,
        "worker_prefetch_multiplier": 1,
        
        # 结果过期时间
        "result_expires": 86400,  # 24小时
        
        # 任务路由
        "task_routes": {
            "celery_tasks.transcribe_audio_task": {"queue": "transcription"},
            "celery_tasks.speaker_diarization_task": {"queue": "diarization"},
            "celery_tasks.nlp_processing_task": {"queue": "nlp"},
            "celery_tasks.full_transcription_task": {"queue": "full"}
        }
    }


# 创建Celery应用（如果Celery可用）
if CELERY_AVAILABLE:
    celery_app = Celery(
        "meeting_minutes",
        broker=get_celery_config()["broker_url"]
    )
    
    # 应用配置
    celery_app.config_from_object(get_celery_config())
    
    # 获取日志记录器
    _task_logger = get_task_logger(__name__)


# ==================== Worker进程初始化 ====================

def _init_worker_components():
    """初始化Worker进程的组件（每个Worker独立加载）"""
    global _worker_components
    
    if _worker_components["config"] is None:
        _worker_components["config"] = Config()
        _worker_components["config"].ensure_directories()
    
    if _task_logger:
        _task_logger.info("Worker进程组件初始化...")


if CELERY_AVAILABLE:
    @worker_process_init.connect
    def on_worker_process_init(**kwargs):
        """Worker进程启动时初始化"""
        _init_worker_components()
        if _task_logger:
            _task_logger.info("Worker进程初始化完成")
    
    
    @worker_process_shutdown.connect
    def on_worker_process_shutdown(**kwargs):
        """Worker进程关闭时清理"""
        if _task_logger:
            _task_logger.info("Worker进程关闭")


# ==================== 辅助函数 ====================

def _get_or_create_components():
    """获取或创建组件（懒加载）"""
    global _worker_components
    
    if _worker_components["speech_recognizer"] is None:
        from modules import SpeechRecognizer
        _worker_components["speech_recognizer"] = SpeechRecognizer(_worker_components["config"])
    
    if _worker_components["nlp_processor"] is None:
        from modules import NLPProcessor
        _worker_components["nlp_processor"] = NLPProcessor(_worker_components["config"])
    
    if _worker_components["output_generator"] is None:
        from modules import OutputGenerator
        _worker_components["output_generator"] = OutputGenerator(_worker_components["config"])
    
    if _worker_components["advanced_diarization"] is None:
        from modules.speaker_diarization_v2 import AdvancedSpeakerDiarization, DiarizationLevel
        
        # 获取Whisper模型引用
        whisper_model = None
        if _worker_components["speech_recognizer"] is not None:
            whisper_model = _worker_components["speech_recognizer"].model
        
        _worker_components["advanced_diarization"] = AdvancedSpeakerDiarization(
            config=_worker_components["config"],
            whisper_model=whisper_model,
            preferred_level=DiarizationLevel.LEVEL_3_WHISPER
        )
    
    return _worker_components


# ==================== Celery任务定义 ====================

if CELERY_AVAILABLE:
    
    class BaseTask(Task):
        """基础任务类"""
        abstract = True
        
        def on_success(self, retval, task_id, args, kwargs):
            """任务成功回调"""
            if _task_logger:
                _task_logger.info(f"任务成功: {task_id}")
        
        def on_failure(self, exc, task_id, args, kwargs, einfo):
            """任务失败回调"""
            if _task_logger:
                _task_logger.error(f"任务失败: {task_id}, 错误: {exc}")
        
        def on_retry(self, exc, task_id, args, kwargs, einfo):
            """任务重试回调"""
            if _task_logger:
                _task_logger.warning(f"任务重试: {task_id}, 原因: {exc}")
    
    
    @celery_app.task(
        bind=True,
        base=BaseTask,
        name="celery_tasks.transcribe_audio_task",
        max_retries=3,
        default_retry_delay=60  # 60秒后重试
    )
    def transcribe_audio_task(
        self,
        audio_path: str,
        language: Optional[str] = None,
        use_streaming: bool = True
    ) -> Dict[str, Any]:
        """
        语音识别任务
        
        Args:
            audio_path: 音频文件路径
            language: 语言代码
            use_streaming: 是否使用流式处理
            
        Returns:
            转录结果
        """
        if _task_logger:
            _task_logger.info(f"开始语音识别任务: {audio_path}")
        
        try:
            components = _get_or_create_components()
            recognizer = components["speech_recognizer"]
            
            # 执行识别
            result = recognizer.recognize(audio_path, language)
            
            if _task_logger:
                _task_logger.info(f"语音识别任务完成: {len(result.get('segments', []))} 个分段")
            
            return {
                "task_id": self.request.id,
                "status": "success",
                "audio_path": audio_path,
                "result": result,
                "completed_at": datetime.now().isoformat()
            }
            
        except Exception as exc:
            if _task_logger:
                _task_logger.error(f"语音识别任务失败: {exc}")
            # 重试
            raise self.retry(exc=exc)
    
    
    @celery_app.task(
        bind=True,
        base=BaseTask,
        name="celery_tasks.speaker_diarization_task",
        max_retries=2,
        default_retry_delay=30
    )
    def speaker_diarization_task(
        self,
        audio_path: str,
        transcription_segments: Optional[List[Dict[str, Any]]] = None,
        num_speakers: Optional[int] = None,
        diarization_level: str = "whisper"
    ) -> Dict[str, Any]:
        """
        说话人分离任务
        
        Args:
            audio_path: 音频文件路径
            transcription_segments: 语音识别分段（用于对齐）
            num_speakers: 指定说话人数量
            diarization_level: 分离等级
            
        Returns:
            说话人分离结果
        """
        if _task_logger:
            _task_logger.info(f"开始说话人分离任务: {audio_path}")
        
        try:
            from modules.speaker_diarization_v2 import DiarizationLevel
            
            components = _get_or_create_components()
            diarization = components["advanced_diarization"]
            
            # 映射等级
            level_map = {
                "disabled": DiarizationLevel.LEVEL_0_DISABLED,
                "simple": DiarizationLevel.LEVEL_1_SIMPLE,
                "mfcc": DiarizationLevel.LEVEL_2_MFCC,
                "whisper": DiarizationLevel.LEVEL_3_WHISPER,
                "pyannote": DiarizationLevel.LEVEL_4_PYANNOTE,
            }
            
            target_level = level_map.get(diarization_level, DiarizationLevel.LEVEL_3_WHISPER)
            
            # 执行分离
            result = diarization.diarize(
                audio_path=audio_path,
                transcription_segments=transcription_segments,
                num_speakers=num_speakers,
                level=target_level,
                use_streaming=True
            )
            
            # 对齐结果
            if transcription_segments:
                aligned_segments = diarization.align_with_transcription(
                    result,
                    transcription_segments
                )
            else:
                aligned_segments = result.segments
            
            if _task_logger:
                _task_logger.info(f"说话人分离任务完成: {result.num_speakers} 个说话人")
            
            return {
                "task_id": self.request.id,
                "status": "success",
                "audio_path": audio_path,
                "num_speakers": result.num_speakers,
                "level_used": result.level_used.value,
                "segments": [
                    {k: v for k, v in seg.items() if k != "audio"}
                    for seg in aligned_segments
                ],
                "speaker_stats": result.speaker_stats,
                "completed_at": datetime.now().isoformat()
            }
            
        except Exception as exc:
            if _task_logger:
                _task_logger.error(f"说话人分离任务失败: {exc}")
            raise self.retry(exc=exc)
    
    
    @celery_app.task(
        bind=True,
        base=BaseTask,
        name="celery_tasks.nlp_processing_task",
        max_retries=2,
        default_retry_delay=30
    )
    def nlp_processing_task(
        self,
        full_text: str,
        segments: Optional[List[Dict[str, Any]]] = None,
        enable_keywords: bool = True,
        enable_summary: bool = True,
        enable_topics: bool = True
    ) -> Dict[str, Any]:
        """
        NLP处理任务
        
        Args:
            full_text: 完整文本
            segments: 分段列表（用于议题提取）
            enable_keywords: 是否提取关键词
            enable_summary: 是否生成摘要
            enable_topics: 是否提取议题
            
        Returns:
            NLP处理结果
        """
        if _task_logger:
            _task_logger.info("开始NLP处理任务")
        
        try:
            components = _get_or_create_components()
            nlp_processor = components["nlp_processor"]
            
            result = {
                "keywords": None,
                "summary": None,
                "topics": None
            }
            
            # 提取关键词
            if enable_keywords and full_text.strip():
                result["keywords"] = nlp_processor.extract_keywords(full_text)
            
            # 生成摘要
            if enable_summary and full_text.strip():
                result["summary"] = nlp_processor.generate_summary(full_text)
            
            # 提取议题
            if enable_topics and segments:
                result["topics"] = nlp_processor.extract_key_topics(segments)
            
            if _task_logger:
                _task_logger.info("NLP处理任务完成")
            
            return {
                "task_id": self.request.id,
                "status": "success",
                "result": result,
                "completed_at": datetime.now().isoformat()
            }
            
        except Exception as exc:
            if _task_logger:
                _task_logger.error(f"NLP处理任务失败: {exc}")
            raise self.retry(exc=exc)
    
    
    @celery_app.task(
        bind=True,
        base=BaseTask,
        name="celery_tasks.full_transcription_task",
        max_retries=2,
        default_retry_delay=60
    )
    def full_transcription_task(
        self,
        audio_path: str,
        language: Optional[str] = None,
        num_speakers: Optional[int] = None,
        diarization_level: str = "whisper",
        output_format: str = "markdown",
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        完整转录任务（一站式处理）
        
        包含：语音识别 → 说话人分离 → NLP处理 → 输出生成
        
        Args:
            audio_path: 音频文件路径
            language: 语言代码
            num_speakers: 指定说话人数量
            diarization_level: 分离等级
            output_format: 输出格式
            output_path: 输出路径
            
        Returns:
            完整处理结果
        """
        if _task_logger:
            _task_logger.info(f"开始完整转录任务: {audio_path}")
        
        try:
            config = Config()
            components = _get_or_create_components()
            
            # 步骤1: 语音识别
            if _task_logger:
                _task_logger.info("步骤1: 语音识别")
            
            recognizer = components["speech_recognizer"]
            transcription_result = recognizer.recognize(audio_path, language)
            
            transcription_segments = transcription_result["segments"]
            full_text = transcription_result["text"]
            detected_language = transcription_result["language"]
            
            # 更新任务进度
            self.update_state(
                state="PROGRESS",
                meta={
                    "current": "speech_recognition",
                    "step": 1,
                    "total": 4,
                    "progress": 25
                }
            )
            
            # 步骤2: 说话人分离
            if _task_logger:
                _task_logger.info("步骤2: 说话人分离")
            
            diarization = components["advanced_diarization"]
            
            from modules.speaker_diarization_v2 import DiarizationLevel
            level_map = {
                "disabled": DiarizationLevel.LEVEL_0_DISABLED,
                "simple": DiarizationLevel.LEVEL_1_SIMPLE,
                "mfcc": DiarizationLevel.LEVEL_2_MFCC,
                "whisper": DiarizationLevel.LEVEL_3_WHISPER,
                "pyannote": DiarizationLevel.LEVEL_4_PYANNOTE,
            }
            
            target_level = level_map.get(diarization_level, DiarizationLevel.LEVEL_3_WHISPER)
            
            diarization_result = diarization.diarize(
                audio_path=audio_path,
                transcription_segments=transcription_segments,
                num_speakers=num_speakers,
                level=target_level,
                use_streaming=True
            )
            
            aligned_segments = diarization.align_with_transcription(
                diarization_result,
                transcription_segments
            )
            
            self.update_state(
                state="PROGRESS",
                meta={
                    "current": "speaker_diarization",
                    "step": 2,
                    "total": 4,
                    "progress": 50
                }
            )
            
            # 步骤3: NLP处理
            if _task_logger:
                _task_logger.info("步骤3: NLP处理")
            
            nlp_processor = components["nlp_processor"]
            
            keywords = None
            summary = None
            topics = None
            
            if full_text.strip():
                keywords = nlp_processor.extract_keywords(full_text)
                summary = nlp_processor.generate_summary(full_text)
            
            if aligned_segments:
                topics = nlp_processor.extract_key_topics(aligned_segments)
            
            self.update_state(
                state="PROGRESS",
                meta={
                    "current": "nlp_processing",
                    "step": 3,
                    "total": 4,
                    "progress": 75
                }
            )
            
            # 步骤4: 组装会议数据
            if _task_logger:
                _task_logger.info("步骤4: 组装结果")
            
            # 计算音频时长
            from modules import AudioProcessor
            audio_processor = AudioProcessor(config)
            audio_duration = audio_processor.get_audio_duration(audio_path)
            
            # 计算说话人统计
            from collections import defaultdict
            speaker_stats = defaultdict(lambda: {"duration": 0.0, "segments": 0})
            
            for seg in aligned_segments:
                speaker = seg.get("speaker", "UNKNOWN")
                start = seg.get("start", 0)
                end = seg.get("end", 0)
                speaker_stats[speaker]["duration"] += (end - start)
                speaker_stats[speaker]["segments"] += 1
            
            meeting_data = {
                "meeting_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "audio_file": audio_path,
                "audio_duration": audio_duration,
                "language": detected_language,
                "num_speakers": diarization_result.num_speakers,
                "diarization_level": diarization_result.level_used.value,
                "speaker_stats": dict(speaker_stats),
                
                "segments": aligned_segments,
                "full_text": full_text,
                
                "keywords": keywords,
                "summary": summary,
                "topics": topics,
                
                "processing_info": {
                    "task_id": self.request.id,
                    "diarization_level_used": diarization_result.level_used.value
                }
            }
            
            # 生成输出文件
            output_generator = components["output_generator"]
            
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"meeting_minutes_{timestamp}"
                output_path = os.path.join(config.OUTPUT_DIR, filename)
            
            output_files = output_generator.generate(
                meeting_data,
                output_format=output_format,
                output_path=output_path
            )
            
            self.update_state(
                state="PROGRESS",
                meta={
                    "current": "output_generation",
                    "step": 4,
                    "total": 4,
                    "progress": 95
                }
            )
            
            if _task_logger:
                _task_logger.info(f"完整转录任务完成，输出文件: {output_files}")
            
            return {
                "task_id": self.request.id,
                "status": "success",
                "meeting_data": meeting_data,
                "output_files": output_files,
                "completed_at": datetime.now().isoformat()
            }
            
        except Exception as exc:
            if _task_logger:
                _task_logger.error(f"完整转录任务失败: {exc}")
            raise self.retry(exc=exc)


# ==================== 工具函数 ====================

def check_celery_available() -> bool:
    """检查Celery是否可用"""
    return CELERY_AVAILABLE


def submit_full_transcription(
    audio_path: str,
    language: Optional[str] = None,
    num_speakers: Optional[int] = None,
    diarization_level: str = "whisper",
    output_format: str = "markdown",
    output_path: Optional[str] = None
) -> Optional[str]:
    """
    提交完整转录任务到Celery队列
    
    Args:
        audio_path: 音频文件路径
        language: 语言代码
        num_speakers: 指定说话人数量
        diarization_level: 分离等级
        output_format: 输出格式
        output_path: 输出路径
        
    Returns:
        任务ID（如果Celery可用）
    """
    if not CELERY_AVAILABLE:
        print("错误: Celery未安装，无法提交任务")
        return None
    
    # 提交任务
    task = full_transcription_task.delay(
        audio_path=audio_path,
        language=language,
        num_speakers=num_speakers,
        diarization_level=diarization_level,
        output_format=output_format,
        output_path=output_path
    )
    
    print(f"任务已提交，任务ID: {task.id}")
    return task.id


def get_task_status(task_id: str) -> Optional[Dict[str, Any]]:
    """
    获取Celery任务状态
    
    Args:
        task_id: 任务ID
        
    Returns:
        任务状态信息
    """
    if not CELERY_AVAILABLE:
        return None
    
    try:
        task = full_transcription_task.AsyncResult(task_id)
        
        status_info = {
            "task_id": task_id,
            "status": task.status,
            "ready": task.ready(),
            "successful": task.successful() if task.ready() else None,
        }
        
        if task.ready():
            if task.successful():
                status_info["result"] = task.result
            else:
                status_info["error"] = str(task.result)
        else:
            # 获取进度信息
            try:
                info = task.info
                if info:
                    status_info["progress"] = info
            except:
                pass
        
        return status_info
        
    except Exception as e:
        print(f"获取任务状态失败: {e}")
        return None


# ==================== 测试入口 ====================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Celery任务管理工具")
    parser.add_argument("--worker", action="store_true", help="启动Worker")
    parser.add_argument("--beat", action="store_true", help="启动Beat调度器")
    parser.add_argument("--queue", default="full", help="指定队列")
    parser.add_argument("--concurrency", type=int, default=2, help="并发数")
    
    args = parser.parse_args()
    
    if not CELERY_AVAILABLE:
        print("错误: Celery未安装，请先安装: pip install celery redis")
        sys.exit(1)
    
    # 启动Worker
    if args.worker:
        print(f"启动Celery Worker，队列: {args.queue}，并发数: {args.concurrency}")
        
        # 构造启动参数
        worker_argv = [
            "worker",
            f"--queues={args.queue}",
            f"--concurrency={args.concurrency}",
            "--loglevel=info",
            "--pool=solo"  # 对于GPU任务，建议使用solo或eventlet
        ]
        
        if args.beat:
            worker_argv.append("--beat")
        
        celery_app.worker_main(argv=worker_argv)
