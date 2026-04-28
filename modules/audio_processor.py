import os
import uuid
from pathlib import Path
from typing import Optional, Tuple

from pydub import AudioSegment
import numpy as np
import torchaudio
import torch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class AudioProcessor:
    """音频预处理模块，支持多种音频格式转换和预处理"""
    
    SUPPORTED_FORMATS = ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.wma']
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.config.ensure_directories()
    
    def load_audio(self, file_path: str) -> Tuple[torch.Tensor, int]:
        """
        加载音频文件，自动处理格式转换
        
        Args:
            file_path: 音频文件路径
            
        Returns:
            (waveform, sample_rate): 音频张量和采样率
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {file_path}")
        
        if file_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(f"不支持的音频格式: {file_path.suffix}，支持的格式: {self.SUPPORTED_FORMATS}")
        
        # 转换为标准WAV格式（Whisper和pyannote需要）
        temp_wav_path = self._convert_to_wav(file_path)
        
        # 加载音频
        waveform, sample_rate = torchaudio.load(temp_wav_path)
        
        # 重采样到目标采样率
        if sample_rate != self.config.AUDIO_SAMPLE_RATE:
            waveform = self._resample(waveform, sample_rate, self.config.AUDIO_SAMPLE_RATE)
            sample_rate = self.config.AUDIO_SAMPLE_RATE
        
        # 转换为单声道
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        return waveform, sample_rate
    
    def _convert_to_wav(self, input_path: Path) -> str:
        """
        将音频文件转换为标准WAV格式
        
        Args:
            input_path: 输入音频文件路径
            
        Returns:
            转换后的WAV文件路径
        """
        # 如果已经是WAV格式，直接返回
        if input_path.suffix.lower() == '.wav':
            return str(input_path)
        
        # 生成临时文件名
        temp_filename = f"{uuid.uuid4()}.wav"
        temp_path = os.path.join(self.config.TEMP_DIR, temp_filename)
        
        # 使用pydub转换格式
        audio = AudioSegment.from_file(str(input_path))
        
        # 转换为单声道、16位、目标采样率
        audio = audio.set_channels(self.config.AUDIO_CHANNELS)
        audio = audio.set_frame_rate(self.config.AUDIO_SAMPLE_RATE)
        audio = audio.set_sample_width(2)  # 16位
        
        # 导出为WAV
        audio.export(temp_path, format='wav')
        
        return temp_path
    
    def _resample(self, waveform: torch.Tensor, original_rate: int, target_rate: int) -> torch.Tensor:
        """
        重采样音频
        
        Args:
            waveform: 音频张量
            original_rate: 原始采样率
            target_rate: 目标采样率
            
        Returns:
            重采样后的音频张量
        """
        resampler = torchaudio.transforms.Resample(
            orig_freq=original_rate,
            new_freq=target_rate
        )
        return resampler(waveform)
    
    def get_audio_duration(self, file_path: str) -> float:
        """
        获取音频时长（秒）
        
        Args:
            file_path: 音频文件路径
            
        Returns:
            时长（秒）
        """
        try:
            audio = AudioSegment.from_file(file_path)
            return len(audio) / 1000.0
        except Exception as e:
            # 尝试用torchaudio
            try:
                waveform, sample_rate = torchaudio.load(file_path)
                return waveform.shape[1] / sample_rate
            except:
                raise RuntimeError(f"无法获取音频时长: {e}")
    
    def split_audio(self, file_path: str, segments: list) -> list:
        """
        根据时间戳分割音频
        
        Args:
            file_path: 音频文件路径
            segments: 分割段列表，每个元素包含 start 和 end 时间（秒）
            
        Returns:
            分割后的音频片段路径列表
        """
        audio = AudioSegment.from_file(file_path)
        result = []
        
        for i, segment in enumerate(segments):
            start_ms = int(segment['start'] * 1000)
            end_ms = int(segment['end'] * 1000)
            
            segment_audio = audio[start_ms:end_ms]
            
            temp_filename = f"segment_{i}_{uuid.uuid4()}.wav"
            temp_path = os.path.join(self.config.TEMP_DIR, temp_filename)
            
            segment_audio.export(temp_path, format='wav')
            result.append({
                'start': segment['start'],
                'end': segment['end'],
                'audio_path': temp_path
            })
        
        return result
    
    def cleanup_temp_files(self):
        """清理临时文件"""
        import shutil
        if os.path.exists(self.config.TEMP_DIR):
            shutil.rmtree(self.config.TEMP_DIR)
            os.makedirs(self.config.TEMP_DIR)
