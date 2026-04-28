#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WebSocket实时服务模块
实现真正的"边说边出字幕"体验

核心特性：
1. WebSocket连接管理
2. 实时音频接收和缓冲
3. VAD语音活动检测
4. 短时实时转录
5. 说话人分离（可选）
6. 结果实时推送
"""

import os
import sys
import asyncio
import uuid
import json
import struct
from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path

import numpy as np
import torch
from fastapi import WebSocket
from fastapi.websockets import WebSocketState

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from .async_processor import (
    SemaphoreManager,
    VADDetector,
    ShortTranscriber,
    get_semaphore_manager,
    get_vad_detector,
    get_short_transcriber
)


class WebSocketMessageType(Enum):
    """WebSocket消息类型"""
    # 控制消息
    PING = "ping"
    PONG = "pong"
    ERROR = "error"
    
    # 会话管理
    SESSION_CREATE = "session_create"
    SESSION_JOIN = "session_join"
    SESSION_LEAVE = "session_leave"
    SESSION_INFO = "session_info"
    
    # 配置消息
    CONFIG_UPDATE = "config_update"
    CONFIG_ACK = "config_ack"
    
    # 音频数据
    AUDIO_DATA = "audio_data"
    AUDIO_ACK = "audio_ack"
    
    # VAD事件
    VAD_START = "vad_start"
    VAD_END = "vad_end"
    VAD_EVENT = "vad_event"
    
    # 转录结果
    TRANSCRIPT_PARTIAL = "transcript_partial"  # 部分结果（实时）
    TRANSCRIPT_FINAL = "transcript_final"      # 最终结果
    TRANSCRIPT_SPEAKER = "transcript_speaker"  # 说话人信息
    
    # 会话结束
    FINAL_TRANSCRIPT = "final_transcript"      # 完整转录
    SESSION_END = "session_end"


@dataclass
class WebSocketSessionConfig:
    """WebSocket会话配置"""
    # 音频配置
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2  # 16-bit
    audio_format: str = "pcm"  # pcm, opus, wav
    
    # VAD配置
    vad_enabled: bool = True
    vad_energy_threshold: float = 0.01
    vad_silence_frames: int = 10
    
    # 转录配置
    language: Optional[str] = None
    enable_partial_transcript: bool = True
    partial_interval_ms: int = 500  # 部分结果推送间隔
    enable_speaker_diarization: bool = False
    
    # 缓冲配置
    max_buffer_duration: float = 30.0  # 最大缓冲时长（秒）
    flush_interval: float = 10.0  # 定时刷新间隔（秒）


@dataclass
class TranscriptSegment:
    """转录片段"""
    text: str
    start_time: float
    end_time: float
    confidence: float
    is_partial: bool = False
    speaker: Optional[str] = None
    speaker_label: Optional[int] = None


class WebSocketSession:
    """
    WebSocket会话管理
    
    管理单个客户端连接的所有状态：
    1. 音频缓冲和处理
    2. VAD状态
    3. 转录状态
    4. 结果历史
    """
    
    def __init__(
        self,
        session_id: str,
        websocket: WebSocket,
        config: Optional[WebSocketSessionConfig] = None,
        semaphore_manager: Optional[SemaphoreManager] = None,
        vad_detector: Optional[VADDetector] = None,
        short_transcriber: Optional[ShortTranscriber] = None
    ):
        self.session_id = session_id
        self.websocket = websocket
        self.config = config or WebSocketSessionConfig()
        
        # 组件
        self.semaphore_manager = semaphore_manager or get_semaphore_manager()
        self.vad_detector = vad_detector or get_vad_detector(
            sample_rate=self.config.sample_rate,
            energy_threshold=self.config.vad_energy_threshold
        )
        self.short_transcriber = short_transcriber or get_short_transcriber(
            semaphore_manager=self.semaphore_manager
        )
        
        # 会话状态
        self.created_at = datetime.now()
        self.is_active = True
        self.total_audio_samples = 0
        self.total_audio_duration = 0.0
        
        # 音频缓冲
        self._audio_buffer: List[np.ndarray] = []
        self._buffer_start_sample: int = 0
        self._last_flush_time = datetime.now()
        
        # VAD状态
        self._vad_is_speech = False
        self._vad_speech_segments: List[Dict[str, Any]] = []
        self._current_speech_start: Optional[float] = None
        
        # 转录历史
        self._transcript_history: List[TranscriptSegment] = []
        self._partial_transcript: Optional[TranscriptSegment] = None
        self._last_partial_time = datetime.now()
        
        # 任务ID（用于信号量追踪）
        self._task_id = str(uuid.uuid4())
        
        # 统计信息
        self._stats = {
            "audio_packets_received": 0,
            "vad_events_detected": 0,
            "transcriptions_performed": 0,
            "errors_occurred": 0
        }
    
    @property
    def current_time(self) -> float:
        """当前音频时间（秒）"""
        return self.total_audio_samples / self.config.sample_rate
    
    async def send_message(self, message_type: WebSocketMessageType, data: Dict[str, Any]):
        """
        发送WebSocket消息
        
        Args:
            message_type: 消息类型
            data: 消息数据
        """
        if self.websocket.client_state != WebSocketState.CONNECTED:
            return
        
        message = {
            "type": message_type.value,
            "timestamp": datetime.now().isoformat(),
            "session_id": self.session_id,
            "data": data
        }
        
        try:
            await self.websocket.send_json(message)
        except Exception as e:
            print(f"发送WebSocket消息失败: {e}")
            self._stats["errors_occurred"] += 1
    
    async def send_ping(self):
        """发送心跳"""
        await self.send_message(WebSocketMessageType.PING, {
            "timestamp": datetime.now().isoformat()
        })
    
    async def send_error(self, error_message: str, error_code: int = 500):
        """发送错误消息"""
        await self.send_message(WebSocketMessageType.ERROR, {
            "error_message": error_message,
            "error_code": error_code
        })
    
    async def send_vad_event(self, event_type: str, start_time: float, end_time: Optional[float] = None):
        """发送VAD事件"""
        data = {
            "event_type": event_type,
            "start_time": start_time,
            "is_speech": self._vad_is_speech
        }
        
        if end_time is not None:
            data["end_time"] = end_time
            data["duration"] = end_time - start_time
        
        await self.send_message(WebSocketMessageType.VAD_EVENT, data)
        self._stats["vad_events_detected"] += 1
    
    async def send_partial_transcript(self, text: str, start_time: float, confidence: float = 0.5):
        """发送部分转录结果（实时）"""
        segment = TranscriptSegment(
            text=text,
            start_time=start_time,
            end_time=self.current_time,
            confidence=confidence,
            is_partial=True
        )
        
        self._partial_transcript = segment
        
        await self.send_message(WebSocketMessageType.TRANSCRIPT_PARTIAL, {
            "text": text,
            "start_time": start_time,
            "end_time": self.current_time,
            "confidence": confidence,
            "is_partial": True
        })
    
    async def send_final_transcript(self, segment: TranscriptSegment):
        """发送最终转录结果"""
        self._transcript_history.append(segment)
        
        await self.send_message(WebSocketMessageType.TRANSCRIPT_FINAL, {
            "text": segment.text,
            "start_time": segment.start_time,
            "end_time": segment.end_time,
            "confidence": segment.confidence,
            "speaker": segment.speaker,
            "is_partial": False
        })
        
        self._stats["transcriptions_performed"] += 1
    
    async def send_session_info(self):
        """发送会话信息"""
        info = {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "is_active": self.is_active,
            "total_audio_duration": self.total_audio_duration,
            "total_transcripts": len(self._transcript_history),
            "config": asdict(self.config),
            "stats": self._stats.copy()
        }
        
        await self.send_message(WebSocketMessageType.SESSION_INFO, info)
    
    def update_config(self, new_config: Dict[str, Any]):
        """更新会话配置"""
        for key, value in new_config.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        # 重新初始化VAD检测器（如果配置改变）
        if any(k in new_config for k in ['sample_rate', 'vad_energy_threshold', 'vad_silence_frames']):
            self.vad_detector = get_vad_detector(
                sample_rate=self.config.sample_rate,
                energy_threshold=self.config.vad_energy_threshold
            )
    
    async def process_audio_data(
        self,
        audio_bytes: bytes,
        is_binary: bool = True
    ):
        """
        处理接收到的音频数据
        
        Args:
            audio_bytes: 音频数据（字节）
            is_binary: 是否为二进制格式
        """
        self._stats["audio_packets_received"] += 1
        
        try:
            # 解析音频数据
            if self.config.audio_format == "pcm":
                # PCM格式：转换为numpy数组
                if self.config.sample_width == 2:  # 16-bit
                    audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
                    audio = audio / 32768.0  # 归一化到 -1.0 ~ 1.0
                elif self.config.sample_width == 4:  # 32-bit float
                    audio = np.frombuffer(audio_bytes, dtype=np.float32)
                else:
                    raise ValueError(f"不支持的采样宽度: {self.config.sample_width}")
                
                # 处理多声道
                if self.config.channels > 1:
                    # 简单地取平均（转换为单声道）
                    audio = audio.reshape(-1, self.config.channels).mean(axis=1)
            else:
                # 其他格式（如OPUS）- 需要额外解码
                raise ValueError(f"不支持的音频格式: {self.config.audio_format}")
            
            # 更新统计
            self.total_audio_samples += len(audio)
            self.total_audio_duration = self.total_audio_samples / self.config.sample_rate
            
            # 处理VAD（如果启用）
            if self.config.vad_enabled:
                await self._process_with_vad(audio)
            else:
                # 无VAD模式：直接缓冲并定时转录
                await self._process_without_vad(audio)
            
            # 发送确认
            await self.send_message(WebSocketMessageType.AUDIO_ACK, {
                "samples_received": len(audio),
                "total_duration": self.total_audio_duration
            })
            
        except Exception as e:
            print(f"处理音频数据失败: {e}")
            await self.send_error(f"音频处理失败: {str(e)}")
            self._stats["errors_occurred"] += 1
    
    async def _process_with_vad(self, audio: np.ndarray):
        """
        使用VAD处理音频
        
        流程：
        1. VAD检测语音活动
        2. 语音开始：开始缓冲
        3. 语音结束：转录并推送结果
        """
        # 计算当前音频的时间偏移
        sample_offset = self.total_audio_samples - len(audio)
        
        # 执行VAD检测
        speech_segments = self.vad_detector.process_stream(
            audio,
            sample_offset=sample_offset
        )
        
        # 处理检测到的语音段
        for segment in speech_segments:
            # 通知VAD开始事件
            if not self._vad_is_speech:
                self._vad_is_speech = True
                self._current_speech_start = segment["start_time"]
                await self.send_vad_event("start", segment["start_time"])
            
            # 缓冲语音数据
            self._audio_buffer.append(segment["audio"])
            
            # 定期推送部分结果（如果启用）
            if self.config.enable_partial_transcript:
                now = datetime.now()
                elapsed_ms = (now - self._last_partial_time).total_seconds() * 1000
                
                if elapsed_ms >= self.config.partial_interval_ms:
                    await self._do_partial_transcription()
        
        # 检查是否需要结束当前语音段
        # （VAD检测器的flush会处理这个）
    
    async def _process_without_vad(self, audio: np.ndarray):
        """
        无VAD模式处理
        
        简单地缓冲音频，定时刷新转录
        """
        self._audio_buffer.append(audio)
        
        # 检查缓冲大小
        current_buffer_duration = sum(len(b) for b in self._audio_buffer) / self.config.sample_rate
        
        # 超过最大缓冲或超过刷新间隔
        now = datetime.now()
        time_since_flush = (now - self._last_flush_time).total_seconds()
        
        if (current_buffer_duration >= self.config.max_buffer_duration or
            time_since_flush >= self.config.flush_interval):
            
            if self._audio_buffer:
                await self._do_final_transcription()
    
    async def _do_partial_transcription(self):
        """执行部分转录（实时）"""
        if not self._audio_buffer:
            return
        
        # 合并缓冲
        audio = np.concatenate(self._audio_buffer)
        
        if len(audio) < 1000:  # 太短
            return
        
        # 转录
        try:
            result = await self.short_transcriber.transcribe_short(
                audio=audio,
                language=self.config.language,
                task_id=self._task_id
            )
            
            text = result.get("text", "").strip()
            
            if text:
                # 计算开始时间
                start_time = self._buffer_start_sample / self.config.sample_rate if self._audio_buffer else 0.0
                
                # 发送部分结果
                await self.send_partial_transcript(
                    text=text,
                    start_time=start_time,
                    confidence=result.get("confidence", 0.5)
                )
                
                self._last_partial_time = datetime.now()
                
        except Exception as e:
            print(f"部分转录失败: {e}")
    
    async def _do_final_transcription(self):
        """执行最终转录"""
        if not self._audio_buffer:
            return
        
        # 合并缓冲
        audio = np.concatenate(self._audio_buffer)
        buffer_start_sample = self._buffer_start_sample
        buffer_start_time = buffer_start_sample / self.config.sample_rate
        
        if len(audio) < 1000:  # 太短
            self._audio_buffer = []
            return
        
        # 转录
        try:
            result = await self.short_transcriber.transcribe_short(
                audio=audio,
                language=self.config.language,
                task_id=self._task_id
            )
            
            text = result.get("text", "").strip()
            no_speech_prob = result.get("no_speech_prob", 0.0)
            
            # 检查是否为静音
            if no_speech_prob > 0.9 or not text:
                # 可能是静音，跳过
                self._audio_buffer = []
                self._buffer_start_sample = self.total_audio_samples
                self._last_flush_time = datetime.now()
                return
            
            # 创建最终转录片段
            buffer_duration = len(audio) / self.config.sample_rate
            segment = TranscriptSegment(
                text=text,
                start_time=buffer_start_time,
                end_time=buffer_start_time + buffer_duration,
                confidence=result.get("confidence", 0.5),
                is_partial=False
            )
            
            # 发送最终结果
            await self.send_final_transcript(segment)
            
            # 发送VAD结束事件（如果有）
            if self._vad_is_speech:
                self._vad_is_speech = False
                if self._current_speech_start is not None:
                    await self.send_vad_event(
                        "end",
                        start_time=self._current_speech_start,
                        end_time=segment.end_time
                    )
                    self._current_speech_start = None
            
            # 清空缓冲
            self._audio_buffer = []
            self._buffer_start_sample = self.total_audio_samples
            self._last_flush_time = datetime.now()
            self._partial_transcript = None
            
        except Exception as e:
            print(f"最终转录失败: {e}")
            await self.send_error(f"转录失败: {str(e)}")
    
    async def flush(self) -> List[TranscriptSegment]:
        """
        刷新所有缓冲，完成剩余的转录
        
        Returns:
            完整的转录历史
        """
        # 刷新VAD检测器
        remaining_segments = self.vad_detector.flush()
        
        for segment in remaining_segments:
            self._audio_buffer.append(segment["audio"])
        
        # 转录剩余缓冲
        if self._audio_buffer:
            await self._do_final_transcription()
        
        # 发送完整转录
        full_transcript = self.get_full_transcript()
        
        await self.send_message(WebSocketMessageType.FINAL_TRANSCRIPT, {
            "segments": [asdict(s) for s in self._transcript_history],
            "full_text": full_transcript,
            "total_segments": len(self._transcript_history),
            "total_duration": self.total_audio_duration
        })
        
        return self._transcript_history.copy()
    
    def get_full_transcript(self) -> str:
        """获取完整转录文本"""
        return " ".join([s.text for s in self._transcript_history if s.text.strip()])
    
    def get_transcript_segments(self) -> List[Dict[str, Any]]:
        """获取转录片段列表"""
        return [asdict(s) for s in self._transcript_history]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取会话统计"""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "total_audio_duration": self.total_audio_duration,
            "total_transcripts": len(self._transcript_history),
            **self._stats
        }


class WebSocketConnectionManager:
    """
    WebSocket连接管理器
    
    管理所有活跃的WebSocket连接和会话
    """
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self._active_connections: Dict[str, WebSocketSession] = {}
        self._lock = asyncio.Lock()
        
        # 组件
        self.semaphore_manager = get_semaphore_manager()
        
        print("WebSocket连接管理器初始化完成")
    
    async def connect(
        self,
        websocket: WebSocket,
        session_id: Optional[str] = None
    ) -> WebSocketSession:
        """
        接受新的WebSocket连接
        
        Args:
            websocket: WebSocket连接
            session_id: 可选的会话ID（用于重新连接）
            
        Returns:
            WebSocketSession对象
        """
        async with self._lock:
            # 生成会话ID
            if session_id is None or session_id not in self._active_connections:
                session_id = str(uuid.uuid4())
            
            # 创建会话
            session = WebSocketSession(
                session_id=session_id,
                websocket=websocket,
                semaphore_manager=self.semaphore_manager
            )
            
            # 保存会话
            self._active_connections[session_id] = session
            
            print(f"新WebSocket连接: {session_id}")
            print(f"当前活跃连接数: {len(self._active_connections)}")
            
            return session
    
    async def disconnect(self, session_id: str):
        """断开连接"""
        async with self._lock:
            if session_id in self._active_connections:
                session = self._active_connections[session_id]
                
                # 刷新剩余缓冲
                try:
                    await session.flush()
                except:
                    pass
                
                # 标记为不活跃
                session.is_active = False
                
                # 从活跃列表移除
                del self._active_connections[session_id]
                
                print(f"WebSocket连接断开: {session_id}")
                print(f"当前活跃连接数: {len(self._active_connections)}")
    
    def get_session(self, session_id: str) -> Optional[WebSocketSession]:
        """获取会话"""
        return self._active_connections.get(session_id)
    
    def get_all_sessions(self) -> Dict[str, WebSocketSession]:
        """获取所有活跃会话"""
        return self._active_connections.copy()
    
    async def broadcast(self, message_type: WebSocketMessageType, data: Dict[str, Any]):
        """广播消息到所有连接"""
        for session in self._active_connections.values():
            try:
                await session.send_message(message_type, data)
            except:
                pass
    
    def get_stats(self) -> Dict[str, Any]:
        """获取管理器统计"""
        return {
            "active_connections": len(self._active_connections),
            "session_ids": list(self._active_connections.keys()),
            "semaphore_stats": self.semaphore_manager.get_stats()
        }


# 全局单例
_connection_manager: Optional[WebSocketConnectionManager] = None


def get_connection_manager(
    config: Optional[Config] = None
) -> WebSocketConnectionManager:
    """获取全局WebSocket连接管理器（单例）"""
    global _connection_manager
    
    if _connection_manager is None:
        _connection_manager = WebSocketConnectionManager(config)
    
    return _connection_manager
