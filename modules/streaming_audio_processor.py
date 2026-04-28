import os
import uuid
from typing import Optional, List, Dict, Any, Callable, Generator, Tuple
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

from pydub import AudioSegment
import numpy as np
import torchaudio
import torch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class ChunkStatus(Enum):
    """音频块处理状态"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AudioChunk:
    """音频块数据结构"""
    chunk_id: str
    chunk_index: int
    start_time: float
    end_time: float
    duration: float
    is_overlap: bool = False
    overlap_with_previous: float = 0.0
    audio_path: Optional[str] = None
    audio_data: Optional[np.ndarray] = None
    sample_rate: int = 16000
    
    # 处理结果
    status: ChunkStatus = ChunkStatus.PENDING
    transcription: Optional[Dict[str, Any]] = None
    speaker_embedding: Optional[np.ndarray] = None
    error_message: Optional[str] = None


@dataclass
class StreamingProgress:
    """流式处理进度"""
    total_chunks: int
    processed_chunks: int
    current_chunk_index: int
    progress_percent: float
    status: str


class StreamingAudioProcessor:
    """
    流式音频处理器
    支持将长音频切分为固定时长的块进行处理，有效控制内存占用
    
    核心特性：
    1. 分块处理：将长音频切分为固定时长的块
    2. 重叠窗口：相邻块之间有重叠，避免边界信息丢失
    3. 流式生成器：支持逐个处理块
    4. 回调机制：支持进度通知
    """
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.config.ensure_directories()
        
        # 流式处理配置
        self.chunk_duration = getattr(self.config, 'CHUNK_DURATION', 30.0)  # 30秒每块
        self.overlap_duration = getattr(self.config, 'CHUNK_OVERLAP', 2.0)  # 2秒重叠
        self.min_chunk_duration = getattr(self.config, 'MIN_CHUNK_DURATION', 5.0)  # 最小块时长
        
        # 状态管理
        self._active_chunks: Dict[str, AudioChunk] = {}
        self._progress_callback: Optional[Callable] = None
    
    def set_progress_callback(self, callback: Callable[[StreamingProgress], None]):
        """设置进度回调函数"""
        self._progress_callback = callback
    
    def chunk_audio_file(
        self,
        audio_path: str,
        chunk_duration: Optional[float] = None,
        overlap_duration: Optional[float] = None
    ) -> List[AudioChunk]:
        """
        将音频文件切分为多个块
        
        Args:
            audio_path: 音频文件路径
            chunk_duration: 每个块的时长（秒），默认30秒
            overlap_duration: 相邻块的重叠时长（秒），默认2秒
            
        Returns:
            音频块列表
        """
        chunk_duration = chunk_duration or self.chunk_duration
        overlap_duration = overlap_duration or self.overlap_duration
        
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        print(f"正在切分音频: {audio_path}")
        print(f"块时长: {chunk_duration}秒, 重叠: {overlap_duration}秒")
        
        # 加载音频
        audio = AudioSegment.from_file(str(audio_path))
        total_duration = len(audio) / 1000.0
        
        print(f"音频总时长: {total_duration:.2f}秒")
        
        # 计算分块
        chunks = []
        chunk_index = 0
        current_time = 0.0
        
        # 有效步长 = 块时长 - 重叠时长
        step_duration = chunk_duration - overlap_duration
        
        while current_time < total_duration:
            # 计算当前块的时间范围
            chunk_start = current_time
            chunk_end = min(current_time + chunk_duration, total_duration)
            
            # 检查是否是最后一个块且太短
            actual_duration = chunk_end - chunk_start
            if actual_duration < self.min_chunk_duration and chunk_index > 0:
                # 合并到前一个块
                if chunks:
                    last_chunk = chunks[-1]
                    last_chunk.end_time = chunk_end
                    last_chunk.duration = last_chunk.end_time - last_chunk.start_time
                break
            
            # 创建音频块
            chunk = AudioChunk(
                chunk_id=f"chunk_{chunk_index:04d}_{uuid.uuid4().hex[:8]}",
                chunk_index=chunk_index,
                start_time=chunk_start,
                end_time=chunk_end,
                duration=actual_duration,
                is_overlap=chunk_index > 0,
                overlap_with_previous=overlap_duration if chunk_index > 0 else 0.0,
                sample_rate=self.config.AUDIO_SAMPLE_RATE
            )
            
            # 提取音频数据
            start_ms = int(chunk_start * 1000)
            end_ms = int(chunk_end * 1000)
            chunk_audio = audio[start_ms:end_ms]
            
            # 转换为numpy数组（float32, -1.0 ~ 1.0）
            chunk.audio_data = self._audio_to_numpy(chunk_audio)
            
            chunks.append(chunk)
            self._active_chunks[chunk.chunk_id] = chunk
            
            # 移动到下一个块
            current_time += step_duration
            chunk_index += 1
        
        print(f"音频切分完成，共 {len(chunks)} 个块")
        
        return chunks
    
    def _audio_to_numpy(self, audio_segment: AudioSegment) -> np.ndarray:
        """
        将pydub AudioSegment转换为numpy数组
        
        Args:
            audio_segment: pydub音频段
            
        Returns:
            numpy数组，shape=(samples,)，范围-1.0 ~ 1.0
        """
        # 确保是单声道、目标采样率
        audio_segment = audio_segment.set_channels(1)
        audio_segment = audio_segment.set_frame_rate(self.config.AUDIO_SAMPLE_RATE)
        
        # 转换为numpy数组
        samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32)
        
        # 归一化到 -1.0 ~ 1.0
        max_value = float(2 ** (audio_segment.sample_width * 8 - 1))
        samples = samples / max_value
        
        return samples
    
    def chunk_generator(
        self,
        audio_path: str,
        chunk_duration: Optional[float] = None,
        yield_on_disk: bool = False
    ) -> Generator[AudioChunk, None, None]:
        """
        流式生成音频块（逐个生成，节省内存）
        
        Args:
            audio_path: 音频文件路径
            chunk_duration: 块时长
            yield_on_disk: 是否将块保存到磁盘再生成（更节省内存）
            
        Yields:
            AudioChunk对象
        """
        chunk_duration = chunk_duration or self.chunk_duration
        overlap_duration = self.overlap_duration
        
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 加载音频信息（不加载全部数据）
        audio = AudioSegment.from_file(str(audio_path))
        total_duration = len(audio) / 1000.0
        
        chunk_index = 0
        current_time = 0.0
        step_duration = chunk_duration - overlap_duration
        
        while current_time < total_duration:
            chunk_start = current_time
            chunk_end = min(current_time + chunk_duration, total_duration)
            actual_duration = chunk_end - chunk_start
            
            # 检查最后一个块
            if actual_duration < self.min_chunk_duration and chunk_index > 0:
                break
            
            # 创建块
            chunk = AudioChunk(
                chunk_id=f"chunk_{chunk_index:04d}_{uuid.uuid4().hex[:8]}",
                chunk_index=chunk_index,
                start_time=chunk_start,
                end_time=chunk_end,
                duration=actual_duration,
                is_overlap=chunk_index > 0,
                overlap_with_previous=overlap_duration if chunk_index > 0 else 0.0,
                sample_rate=self.config.AUDIO_SAMPLE_RATE
            )
            
            # 提取音频
            start_ms = int(chunk_start * 1000)
            end_ms = int(chunk_end * 1000)
            chunk_audio = audio[start_ms:end_ms]
            
            if yield_on_disk:
                # 保存到磁盘
                temp_filename = f"{chunk.chunk_id}.wav"
                temp_path = os.path.join(self.config.TEMP_DIR, temp_filename)
                chunk_audio.export(temp_path, format='wav')
                chunk.audio_path = temp_path
            else:
                # 保存在内存
                chunk.audio_data = self._audio_to_numpy(chunk_audio)
            
            # 更新进度
            self._active_chunks[chunk.chunk_id] = chunk
            
            yield chunk
            
            # 清理
            if yield_on_disk and chunk.audio_path and os.path.exists(chunk.audio_path):
                try:
                    os.remove(chunk.audio_path)
                except:
                    pass
            
            current_time += step_duration
            chunk_index += 1
    
    def get_total_chunks(
        self,
        audio_path: str,
        chunk_duration: Optional[float] = None
    ) -> int:
        """
        计算音频会被切分为多少个块（不实际切分）
        
        Args:
            audio_path: 音频文件路径
            chunk_duration: 块时长
            
        Returns:
            块数量
        """
        chunk_duration = chunk_duration or self.chunk_duration
        
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 获取音频时长
        try:
            audio = AudioSegment.from_file(str(audio_path))
            total_duration = len(audio) / 1000.0
        except:
            # 备用方法
            import librosa
            y, sr = librosa.load(str(audio_path), sr=None, duration=0.1)
            total_duration = librosa.get_duration(path=str(audio_path))
        
        step_duration = chunk_duration - self.overlap_duration
        if step_duration <= 0:
            step_duration = chunk_duration
        
        num_chunks = int(np.ceil((total_duration - self.overlap_duration) / step_duration))
        return max(1, num_chunks)
    
    def update_chunk_status(
        self,
        chunk_id: str,
        status: ChunkStatus,
        transcription: Optional[Dict[str, Any]] = None,
        speaker_embedding: Optional[np.ndarray] = None,
        error_message: Optional[str] = None
    ):
        """更新音频块的处理状态和结果"""
        if chunk_id in self._active_chunks:
            chunk = self._active_chunks[chunk_id]
            chunk.status = status
            if transcription is not None:
                chunk.transcription = transcription
            if speaker_embedding is not None:
                chunk.speaker_embedding = speaker_embedding
            if error_message is not None:
                chunk.error_message = error_message
    
    def get_all_results(self) -> List[Dict[str, Any]]:
        """获取所有已处理块的结果"""
        results = []
        for chunk in self._active_chunks.values():
            if chunk.status == ChunkStatus.COMPLETED:
                result = {
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": chunk.chunk_index,
                    "start_time": chunk.start_time,
                    "end_time": chunk.end_time,
                    "duration": chunk.duration,
                    "transcription": chunk.transcription,
                    "speaker_embedding": chunk.speaker_embedding.tolist() if chunk.speaker_embedding is not None else None
                }
                results.append(result)
        
        # 按chunk_index排序
        results.sort(key=lambda x: x["chunk_index"])
        return results
    
    def merge_chunk_transcriptions(self, chunks: List[AudioChunk]) -> Dict[str, Any]:
        """
        合并多个音频块的转录结果
        
        Args:
            chunks: 音频块列表（已处理完成）
            
        Returns:
            合并后的转录结果
        """
        # 按时间排序
        sorted_chunks = sorted(chunks, key=lambda c: c.start_time)
        
        all_segments = []
        full_text_parts = []
        language = None
        
        for chunk in sorted_chunks:
            if chunk.transcription and chunk.status == ChunkStatus.COMPLETED:
                trans = chunk.transcription
                
                # 更新语言
                if language is None and trans.get("language"):
                    language = trans["language"]
                
                # 收集分段（调整时间戳）
                for seg in trans.get("segments", []):
                    adjusted_seg = seg.copy()
                    adjusted_seg["start"] = chunk.start_time + seg.get("start", 0)
                    adjusted_seg["end"] = chunk.start_time + seg.get("end", 0)
                    adjusted_seg["chunk_id"] = chunk.chunk_id
                    adjusted_seg["chunk_index"] = chunk.chunk_index
                    all_segments.append(adjusted_seg)
                
                # 收集文本
                if trans.get("text"):
                    full_text_parts.append(trans["text"])
        
        # 合并文本
        full_text = " ".join(full_text_parts)
        
        # 按时间排序所有分段
        all_segments.sort(key=lambda x: x["start"])
        
        # 重新分配segment ID
        for i, seg in enumerate(all_segments):
            seg["id"] = i
        
        return {
            "text": full_text,
            "language": language,
            "segments": all_segments,
            "chunk_count": len(sorted_chunks)
        }
    
    def cleanup(self):
        """清理临时资源"""
        # 清理临时文件
        for chunk in self._active_chunks.values():
            if chunk.audio_path and os.path.exists(chunk.audio_path):
                try:
                    os.remove(chunk.audio_path)
                except:
                    pass
        
        self._active_chunks.clear()


class ChunkProcessor:
    """
    音频块处理器
    负责处理单个音频块：语音识别 + 说话人嵌入提取
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        speech_recognizer=None,
        speaker_embedder=None
    ):
        self.config = config or Config()
        self.speech_recognizer = speech_recognizer
        self.speaker_embedder = speaker_embedder
    
    def process_chunk(
        self,
        chunk: AudioChunk,
        language: Optional[str] = None,
        extract_embedding: bool = True
    ) -> AudioChunk:
        """
        处理单个音频块
        
        Args:
            chunk: 音频块
            language: 语言代码
            extract_embedding: 是否提取说话人嵌入
            
        Returns:
            处理后的音频块
        """
        try:
            chunk.status = ChunkStatus.PROCESSING
            
            # 1. 语音识别
            if self.speech_recognizer:
                # 根据chunk的数据来源处理
                if chunk.audio_data is not None:
                    # 内存中的numpy数据
                    transcription = self._transcribe_numpy(chunk.audio_data, chunk.sample_rate, language)
                elif chunk.audio_path and os.path.exists(chunk.audio_path):
                    # 磁盘文件
                    transcription = self.speech_recognizer.recognize(chunk.audio_path, language)
                else:
                    raise ValueError("音频块没有有效数据")
                
                chunk.transcription = transcription
            
            # 2. 说话人嵌入提取
            if extract_embedding and self.speaker_embedder:
                if chunk.audio_data is not None:
                    embedding = self.speaker_embedder.extract_embedding(
                        chunk.audio_data,
                        chunk.sample_rate
                    )
                    chunk.speaker_embedding = embedding
            
            chunk.status = ChunkStatus.COMPLETED
            
        except Exception as e:
            chunk.status = ChunkStatus.FAILED
            chunk.error_message = str(e)
        
        return chunk
    
    def _transcribe_numpy(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        转录numpy数组格式的音频
        
        Args:
            audio_data: numpy音频数据
            sample_rate: 采样率
            language: 语言
            
        Returns:
            转录结果
        """
        import whisper
        import torch
        
        if self.speech_recognizer is None or self.speech_recognizer.model is None:
            raise RuntimeError("语音识别模型未加载")
        
        model = self.speech_recognizer.model
        
        # 确保音频是float32格式
        audio = audio_data.astype(np.float32)
        
        # 如果采样率不对，需要重采样
        if sample_rate != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
        
        # 转录
        transcribe_kwargs = {"task": "transcribe", "verbose": False}
        if language:
            transcribe_kwargs["language"] = language
        
        result = model.transcribe(audio, **transcribe_kwargs)
        
        # 处理结果
        processed_result = {
            "text": result.get("text", ""),
            "language": result.get("language", language),
            "segments": []
        }
        
        for segment in result.get("segments", []):
            processed_segment = {
                "id": segment.get("id"),
                "start": segment.get("start"),
                "end": segment.get("end"),
                "text": segment.get("text", "").strip(),
                "avg_logprob": segment.get("avg_logprob"),
                "no_speech_prob": segment.get("no_speech_prob")
            }
            processed_result["segments"].append(processed_segment)
        
        return processed_result
