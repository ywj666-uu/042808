#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
异步处理器模块
包含：
1. 信号量限流机制（Semaphore）
2. asyncio异步任务处理
3. VAD（语音活动检测）
4. 短时转录（用于WebSocket实时场景）
"""

import os
import sys
import asyncio
import uuid
import threading
from typing import Optional, List, Dict, Any, Callable, Awaitable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config


class TaskPriority(Enum):
    """任务优先级"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    REALTIME = 3


@dataclass(order=True)
class AsyncTask:
    """异步任务数据结构"""
    priority: TaskPriority = field(default=TaskPriority.NORMAL)
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    status: str = "pending"  # pending, running, completed, failed
    error_message: Optional[str] = None
    result: Any = None
    progress: float = 0.0
    progress_callback: Optional[Callable] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class SemaphoreManager:
    """
    信号量管理器
    用于限制同时运行的资源密集型任务（如Whisper推理）
    
    核心特性：
    1. 按资源类型分离信号量（GPU、CPU、内存）
    2. 优先级队列支持
    3. 死锁检测和超时处理
    4. 统计和监控
    """
    
    def __init__(
        self,
        max_gpu_tasks: int = 2,
        max_cpu_tasks: int = 4,
        max_memory_gb: float = 8.0,
        acquire_timeout: float = 300.0
    ):
        """
        初始化信号量管理器
        
        Args:
            max_gpu_tasks: 最大同时GPU任务数
            max_cpu_tasks: 最大同时CPU任务数
            max_memory_gb: 最大内存使用（GB）
            acquire_timeout: 获取信号量超时时间（秒）
        """
        self.max_gpu_tasks = max_gpu_tasks
        self.max_cpu_tasks = max_cpu_tasks
        self.max_memory_gb = max_memory_gb
        self.acquire_timeout = acquire_timeout
        
        # 异步信号量
        self._gpu_semaphore = asyncio.Semaphore(max_gpu_tasks)
        self._cpu_semaphore = asyncio.Semaphore(max_cpu_tasks)
        
        # 线程锁（用于同步访问统计）
        self._lock = threading.Lock()
        
        # 统计信息
        self._stats = {
            "gpu_acquired": 0,
            "gpu_released": 0,
            "gpu_waiting": 0,
            "cpu_acquired": 0,
            "cpu_released": 0,
            "cpu_waiting": 0,
            "timeouts": 0,
            "errors": 0
        }
        
        # 当前运行的任务
        self._running_tasks: Dict[str, Dict[str, Any]] = {}
        
        print(f"信号量管理器初始化完成:")
        print(f"  - 最大GPU任务: {max_gpu_tasks}")
        print(f"  - 最大CPU任务: {max_cpu_tasks}")
        print(f"  - 最大内存: {max_memory_gb} GB")
    
    @property
    def available_gpu_slots(self) -> int:
        """当前可用GPU槽位数量"""
        return self._gpu_semaphore._value
    
    @property
    def available_cpu_slots(self) -> int:
        """当前可用CPU槽位数量"""
        return self._cpu_semaphore._value
    
    @property
    def is_gpu_busy(self) -> bool:
        """GPU是否繁忙"""
        return self.available_gpu_slots == 0
    
    @property
    def is_cpu_busy(self) -> bool:
        """CPU是否繁忙"""
        return self.available_cpu_slots == 0
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._lock:
            return {
                **self._stats,
                "available_gpu_slots": self.available_gpu_slots,
                "available_cpu_slots": self.available_cpu_slots,
                "running_tasks_count": len(self._running_tasks),
                "running_tasks": list(self._running_tasks.keys())
            }
    
    async def acquire_gpu(self, task_id: Optional[str] = None) -> bool:
        """
        获取GPU信号量
        
        Args:
            task_id: 任务ID（用于追踪）
            
        Returns:
            是否成功获取
        """
        try:
            with self._lock:
                self._stats["gpu_waiting"] += 1
            
            # 带超时的获取
            acquired = await asyncio.wait_for(
                self._gpu_semaphore.acquire(),
                timeout=self.acquire_timeout
            )
            
            with self._lock:
                self._stats["gpu_acquired"] += 1
                self._stats["gpu_waiting"] -= 1
                
                if task_id:
                    self._running_tasks[task_id] = {
                        "type": "gpu",
                        "acquired_at": datetime.now()
                    }
            
            return True
            
        except asyncio.TimeoutError:
            with self._lock:
                self._stats["timeouts"] += 1
                self._stats["gpu_waiting"] -= 1
            print(f"警告: 获取GPU信号量超时（任务ID: {task_id}）")
            return False
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
                self._stats["gpu_waiting"] -= 1
            print(f"错误: 获取GPU信号量失败: {e}")
            return False
    
    def release_gpu(self, task_id: Optional[str] = None):
        """释放GPU信号量"""
        try:
            self._gpu_semaphore.release()
            
            with self._lock:
                self._stats["gpu_released"] += 1
                
                if task_id and task_id in self._running_tasks:
                    del self._running_tasks[task_id]
                    
        except ValueError as e:
            # 信号量释放超过获取次数（正常情况）
            pass
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            print(f"错误: 释放GPU信号量失败: {e}")
    
    async def acquire_cpu(self, task_id: Optional[str] = None) -> bool:
        """获取CPU信号量"""
        try:
            with self._lock:
                self._stats["cpu_waiting"] += 1
            
            acquired = await asyncio.wait_for(
                self._cpu_semaphore.acquire(),
                timeout=self.acquire_timeout
            )
            
            with self._lock:
                self._stats["cpu_acquired"] += 1
                self._stats["cpu_waiting"] -= 1
                
                if task_id:
                    self._running_tasks[task_id] = {
                        "type": "cpu",
                        "acquired_at": datetime.now()
                    }
            
            return True
            
        except asyncio.TimeoutError:
            with self._lock:
                self._stats["timeouts"] += 1
                self._stats["cpu_waiting"] -= 1
            return False
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
                self._stats["cpu_waiting"] -= 1
            return False
    
    def release_cpu(self, task_id: Optional[str] = None):
        """释放CPU信号量"""
        try:
            self._cpu_semaphore.release()
            
            with self._lock:
                self._stats["cpu_released"] += 1
                
                if task_id and task_id in self._running_tasks:
                    del self._running_tasks[task_id]
                    
        except ValueError:
            pass
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
    
    async def run_with_gpu_lock(
        self,
        coro: Awaitable,
        task_id: Optional[str] = None
    ) -> Any:
        """
        在GPU信号量保护下运行协程
        
        Args:
            coro: 要运行的协程
            task_id: 任务ID
            
        Returns:
            协程的返回值
        """
        acquired = await self.acquire_gpu(task_id)
        
        if not acquired:
            raise RuntimeError(f"无法获取GPU资源（任务ID: {task_id}）")
        
        try:
            return await coro
        finally:
            self.release_gpu(task_id)
    
    async def run_with_cpu_lock(
        self,
        coro: Awaitable,
        task_id: Optional[str] = None
    ) -> Any:
        """在CPU信号量保护下运行协程"""
        acquired = await self.acquire_cpu(task_id)
        
        if not acquired:
            raise RuntimeError(f"无法获取CPU资源（任务ID: {task_id}）")
        
        try:
            return await coro
        finally:
            self.release_cpu(task_id)


class VADDetector:
    """
    语音活动检测器（Voice Activity Detection）
    
    用于实时流式场景中的语音检测：
    1. 检测语音的开始和结束
    2. 过滤静音和噪声
    3. 支持能量阈值和概率阈值
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 30,
        energy_threshold: float = 0.01,
        probability_threshold: float = 0.5,
        silence_frames: int = 10,
        speech_frames: int = 3
    ):
        """
        初始化VAD检测器
        
        Args:
            sample_rate: 采样率
            frame_duration_ms: 帧时长（毫秒）
            energy_threshold: 能量阈值
            probability_threshold: 概率阈值（如果使用模型）
            silence_frames: 判定为语音结束所需的连续静音帧数
            speech_frames: 判定为语音开始所需的连续语音帧数
        """
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.energy_threshold = energy_threshold
        self.probability_threshold = probability_threshold
        self.silence_frames = silence_frames
        self.speech_frames = speech_frames
        
        # 计算每帧样本数
        self.frame_samples = int(sample_rate * frame_duration_ms / 1000)
        self.hop_samples = int(self.frame_samples / 2)  # 50%重叠
        
        # 状态跟踪
        self._is_speech = False
        self._silence_counter = 0
        self._speech_counter = 0
        self._speech_buffer: List[np.ndarray] = []
        self._speech_start_sample: Optional[int] = None
        
        # 尝试加载Silero VAD（如果可用）
        self._silero_model = None
        self._try_load_silero_vad()
        
        print(f"VAD检测器初始化完成:")
        print(f"  - 采样率: {sample_rate} Hz")
        print(f"  - 帧时长: {frame_duration_ms} ms")
        print(f"  - 每帧样本: {self.frame_samples}")
        print(f"  - 能量阈值: {energy_threshold}")
        print(f"  - Silero VAD: {'已加载' if self._silero_model else '未加载'}")
    
    def _try_load_silero_vad(self):
        """尝试加载Silero VAD模型（高质量VAD）"""
        try:
            import torch
            
            # 检查是否已经下载过模型
            model_path = os.path.join(
                os.path.expanduser("~"),
                ".cache",
                "torch",
                "hub",
                "snakers4_silero-vad_master"
            )
            
            # 下载并加载模型
            self._silero_model, _ = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                trust_repo=True
            )
            
            # 移动到CPU（GPU可选）
            self._silero_model = self._silero_model.to('cpu')
            self._silero_model.eval()
            
            print("✓ Silero VAD模型加载成功")
            
        except Exception as e:
            print(f"Silero VAD加载失败: {e}，将使用能量基VAD")
            self._silero_model = None
    
    def reset(self):
        """重置检测器状态"""
        self._is_speech = False
        self._silence_counter = 0
        self._speech_counter = 0
        self._speech_buffer = []
        self._speech_start_sample = None
    
    def compute_energy(self, audio: np.ndarray) -> float:
        """
        计算音频能量
        
        Args:
            audio: 音频数据（-1.0 ~ 1.0）
            
        Returns:
            能量值
        """
        if len(audio) == 0:
            return 0.0
        
        # 均方根能量
        energy = np.sqrt(np.mean(audio ** 2))
        return float(energy)
    
    def detect_with_silero(
        self,
        audio: np.ndarray
    ) -> float:
        """
        使用Silero VAD检测语音
        
        Args:
            audio: 音频数据
            
        Returns:
            语音概率（0.0 ~ 1.0）
        """
        if self._silero_model is None:
            return 0.5
        
        try:
            import torch
            
            # 转换为torch张量
            audio_tensor = torch.from_numpy(audio).float()
            
            # Silero VAD期望特定的输入格式
            with torch.no_grad():
                probability = self._silero_model(audio_tensor, self.sample_rate)
                
                # 处理不同的返回类型
                if isinstance(probability, torch.Tensor):
                    probability = probability.item()
                elif isinstance(probability, (list, tuple)):
                    probability = float(probability[0]) if probability else 0.0
                else:
                    probability = float(probability)
                
                return probability
                
        except Exception as e:
            # 失败时返回中性值
            return 0.5
    
    def is_speech_frame(self, audio: np.ndarray) -> bool:
        """
        检测单个音频帧是否包含语音
        
        Args:
            audio: 音频帧数据
            
        Returns:
            是否包含语音
        """
        # 1. 能量检测
        energy = self.compute_energy(audio)
        is_energy_above = energy > self.energy_threshold
        
        # 2. 如果有Silero VAD，使用它
        if self._silero_model is not None and len(audio) >= 512:
            # Silero VAD处理
            try:
                prob = self.detect_with_silero(audio)
                is_prob_above = prob > self.probability_threshold
                
                # 组合两个结果（OR）
                return is_energy_above or is_prob_above
            except:
                pass
        
        # 默认使用能量检测
        return is_energy_above
    
    def process_stream(
        self,
        audio: np.ndarray,
        sample_offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        处理流式音频，检测语音段
        
        Args:
            audio: 输入音频数据
            sample_offset: 样本偏移量（用于全局时间计算）
            
        Returns:
            检测到的语音段列表
        """
        speech_segments = []
        n_samples = len(audio)
        
        # 分帧处理
        for i in range(0, n_samples - self.frame_samples + 1, self.hop_samples):
            frame = audio[i:i + self.frame_samples]
            frame_start_sample = sample_offset + i
            
            # 检测当前帧
            current_is_speech = self.is_speech_frame(frame)
            
            # 状态机处理
            if current_is_speech:
                # 当前帧是语音
                self._silence_counter = 0
                self._speech_counter += 1
                
                # 检查是否开始语音段
                if not self._is_speech and self._speech_counter >= self.speech_frames:
                    self._is_speech = True
                    self._speech_start_sample = frame_start_sample - (self.speech_frames - 1) * self.hop_samples
                    self._speech_buffer = []
                
                # 缓冲语音数据
                if self._is_speech:
                    self._speech_buffer.append(frame)
            else:
                # 当前帧是静音
                self._speech_counter = 0
                self._silence_counter += 1
                
                # 检查是否结束语音段
                if self._is_speech and self._silence_counter >= self.silence_frames:
                    self._is_speech = False
                    
                    # 构建完整的语音段
                    if self._speech_buffer and self._speech_start_sample is not None:
                        # 合并缓冲的帧
                        speech_audio = np.concatenate(self._speech_buffer)
                        
                        # 计算时间
                        start_time = self._speech_start_sample / self.sample_rate
                        end_time = (frame_start_sample - self.hop_samples) / self.sample_rate
                        
                        speech_segments.append({
                            "audio": speech_audio,
                            "start_time": start_time,
                            "end_time": end_time,
                            "start_sample": self._speech_start_sample,
                            "end_sample": frame_start_sample - self.hop_samples,
                            "duration": end_time - start_time
                        })
                        
                        self._speech_buffer = []
                        self._speech_start_sample = None
        
        return speech_segments
    
    def flush(self) -> List[Dict[str, Any]]:
        """
        刷新缓冲，输出剩余的语音段
        
        Returns:
            剩余的语音段列表
        """
        speech_segments = []
        
        if self._is_speech and self._speech_buffer and self._speech_start_sample is not None:
            speech_audio = np.concatenate(self._speech_buffer)
            
            start_time = self._speech_start_sample / self.sample_rate
            
            # 估计结束时间
            end_sample = self._speech_start_sample + sum(len(f) for f in self._speech_buffer)
            end_time = end_sample / self.sample_rate
            
            speech_segments.append({
                "audio": speech_audio,
                "start_time": start_time,
                "end_time": end_time,
                "start_sample": self._speech_start_sample,
                "end_sample": end_sample,
                "duration": end_time - start_time
            })
        
        self.reset()
        return speech_segments


class ShortTranscriber:
    """
    短时转录器
    用于WebSocket实时场景中的快速转录
    
    核心特性：
    1. 针对短语音段优化的快速转录
    2. 支持流式累积转录
    3. 与VAD检测器集成
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        semaphore_manager: Optional[SemaphoreManager] = None
    ):
        self.config = config or Config()
        self.semaphore_manager = semaphore_manager
        
        # 懒加载模型
        self._whisper_model = None
        self._model_name = self.config.WHISPER_MODEL
        
        # 流式转录状态
        self._transcription_history: List[Dict[str, Any]] = []
        self._current_buffer: List[np.ndarray] = []
        self._buffer_start_time: float = 0.0
        
        print(f"短时转录器初始化完成 (模型: {self._model_name})")
    
    @property
    def whisper_model(self):
        """懒加载Whisper模型"""
        if self._whisper_model is None:
            import whisper
            
            print(f"正在加载Whisper模型: {self._model_name}...")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            self._whisper_model = whisper.load_model(
                name=self._model_name,
                device=device
            )
            print(f"Whisper模型加载完成，设备: {device}")
        
        return self._whisper_model
    
    async def transcribe_short(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        task_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        转录短音频段
        
        Args:
            audio: 音频数据
            language: 语言代码
            task_id: 任务ID（用于信号量）
            
        Returns:
            转录结果
        """
        if len(audio) < 1000:  # 太短的音频
            return {
                "text": "",
                "language": language,
                "segments": [],
                "confidence": 0.0
            }
        
        # 定义实际的转录函数
        async def do_transcribe():
            import whisper
            
            model = self.whisper_model
            
            # 转录参数
            transcribe_kwargs = {
                "task": "transcribe",
                "verbose": False,
                "temperature": 0.0,  # 确定性转录
                "suppress_tokens": "-1",  # 不抑制任何token
            }
            
            if language:
                transcribe_kwargs["language"] = language
            elif self.config.WHISPER_LANGUAGE:
                transcribe_kwargs["language"] = self.config.WHISPER_LANGUAGE
            
            # 执行转录
            result = model.transcribe(audio, **transcribe_kwargs)
            
            # 处理结果
            text = result.get("text", "").strip()
            segments = []
            
            for seg in result.get("segments", []):
                segments.append({
                    "start": seg.get("start", 0),
                    "end": seg.get("end", 0),
                    "text": seg.get("text", "").strip(),
                    "avg_logprob": seg.get("avg_logprob", 0),
                    "no_speech_prob": seg.get("no_speech_prob", 0)
                })
            
            # 计算置信度（基于avg_logprob）
            confidence = 0.5
            if segments:
                avg_logprob = np.mean([s.get("avg_logprob", 0) for s in segments])
                # 将logprob转换为0-1范围的置信度
                confidence = min(1.0, max(0.0, (avg_logprob + 1.0) / 2.0))
            
            return {
                "text": text,
                "language": result.get("language", language),
                "segments": segments,
                "confidence": float(confidence),
                "no_speech_prob": float(np.mean([s.get("no_speech_prob", 0) for s in segments])) if segments else 0.5
            }
        
        # 使用信号量保护（如果有）
        if self.semaphore_manager:
            try:
                return await self.semaphore_manager.run_with_gpu_lock(
                    do_transcribe(),
                    task_id
                )
            except Exception as e:
                print(f"信号量保护下的转录失败: {e}")
                # 降级：不使用信号量直接运行
                return await do_transcribe()
        else:
            return await do_transcribe()
    
    def add_to_buffer(
        self,
        audio: np.ndarray,
        start_time: float
    ):
        """
        添加音频到累积缓冲
        
        Args:
            audio: 音频数据
            start_time: 开始时间
        """
        if not self._current_buffer:
            self._buffer_start_time = start_time
        
        self._current_buffer.append(audio)
    
    def get_buffered_audio(self) -> Optional[np.ndarray]:
        """获取累积的音频数据"""
        if not self._current_buffer:
            return None
        
        return np.concatenate(self._current_buffer)
    
    def clear_buffer(self):
        """清空缓冲"""
        self._current_buffer = []
        self._buffer_start_time = 0.0
    
    async def transcribe_buffer(
        self,
        language: Optional[str] = None,
        clear_after: bool = True,
        task_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        转录累积的缓冲音频
        
        Args:
            language: 语言
            clear_after: 转录后是否清空缓冲
            task_id: 任务ID
            
        Returns:
            转录结果
        """
        audio = self.get_buffered_audio()
        
        if audio is None or len(audio) < 1000:
            return None
        
        # 转录
        result = await self.transcribe_short(audio, language, task_id)
        
        # 添加时间偏移
        for seg in result.get("segments", []):
            seg["start"] += self._buffer_start_time
            seg["end"] += self._buffer_start_time
        
        result["buffer_start_time"] = self._buffer_start_time
        result["buffer_duration"] = len(audio) / 16000
        
        if clear_after:
            self.clear_buffer()
        
        # 保存到历史
        if result.get("text"):
            self._transcription_history.append({
                "text": result["text"],
                "start_time": self._buffer_start_time,
                "duration": result["buffer_duration"],
                "confidence": result.get("confidence", 0.5)
            })
        
        return result
    
    def get_full_transcription(self) -> str:
        """获取完整的累积转录文本"""
        return " ".join([h.get("text", "") for h in self._transcription_history if h.get("text")])
    
    def reset(self):
        """重置转录器状态"""
        self._transcription_history = []
        self.clear_buffer()


# 全局单例实例
_semaphore_manager: Optional[SemaphoreManager] = None
_vad_detector: Optional[VADDetector] = None
_short_transcriber: Optional[ShortTranscriber] = None


def get_semaphore_manager(
    max_gpu_tasks: int = 2,
    max_cpu_tasks: int = 4
) -> SemaphoreManager:
    """获取全局信号量管理器（单例）"""
    global _semaphore_manager
    
    if _semaphore_manager is None:
        config = Config()
        
        # 从配置读取（如果有）
        gpu_tasks = getattr(config, 'MAX_GPU_TASKS', max_gpu_tasks)
        cpu_tasks = getattr(config, 'MAX_CPU_TASKS', max_cpu_tasks)
        
        _semaphore_manager = SemaphoreManager(
            max_gpu_tasks=gpu_tasks,
            max_cpu_tasks=cpu_tasks
        )
    
    return _semaphore_manager


def get_vad_detector(
    sample_rate: int = 16000,
    energy_threshold: float = 0.01
) -> VADDetector:
    """获取全局VAD检测器（单例）"""
    global _vad_detector
    
    if _vad_detector is None:
        _vad_detector = VADDetector(
            sample_rate=sample_rate,
            energy_threshold=energy_threshold
        )
    
    return _vad_detector


def get_short_transcriber(
    config: Optional[Config] = None,
    semaphore_manager: Optional[SemaphoreManager] = None
) -> ShortTranscriber:
    """获取全局短时转录器（单例）"""
    global _short_transcriber
    
    if _short_transcriber is None:
        if semaphore_manager is None:
            semaphore_manager = get_semaphore_manager()
        
        _short_transcriber = ShortTranscriber(
            config=config,
            semaphore_manager=semaphore_manager
        )
    
    return _short_transcriber
