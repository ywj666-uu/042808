import os
from typing import Optional, List, Dict, Any, Tuple, Union
from enum import Enum
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class EmbeddingLevel(Enum):
    """说话人嵌入质量等级"""
    LEVEL_0_NONE = "none"              # 无嵌入
    LEVEL_1_MFCC = "mfcc"              # 基础MFCC特征
    LEVEL_2_WHISPER = "whisper"        # Whisper中间层特征
    LEVEL_3_PYANNOTE = "pyannote"      # pyannote专业嵌入


@dataclass
class SpeakerEmbedding:
    """说话人嵌入数据结构"""
    embedding: np.ndarray
    level: EmbeddingLevel
    duration: float
    start_time: float
    end_time: float
    metadata: Dict[str, Any] = None


class SpeakerEmbedder:
    """
    说话人嵌入提取器
    支持多层次的嵌入提取，带有自动降级策略
    
    支持的嵌入等级（从低到高）：
    1. LEVEL_1_MFCC: 基础MFCC特征（轻量级，零依赖）
    2. LEVEL_2_WHISPER: Whisper中间层特征（使用已加载的Whisper模型）
    3. LEVEL_3_PYANNOTE: pyannote专业嵌入（需要HuggingFace Token）
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        whisper_model=None,
        preferred_level: EmbeddingLevel = EmbeddingLevel.LEVEL_2_WHISPER
    ):
        self.config = config or Config()
        self.whisper_model = whisper_model
        self.preferred_level = preferred_level
        
        # 各等级的可用性
        self._available_levels = {
            EmbeddingLevel.LEVEL_0_NONE: True,
            EmbeddingLevel.LEVEL_1_MFCC: True,  # 始终可用
            EmbeddingLevel.LEVEL_2_WHISPER: False,
            EmbeddingLevel.LEVEL_3_PYANNOTE: False
        }
        
        # pyannote嵌入模型
        self._pyannote_embedder = None
        
        # 初始化检查
        self._init_availability()
    
    def _init_availability(self):
        """初始化各等级的可用性"""
        # LEVEL_2_WHISPER: 检查Whisper模型
        if self.whisper_model is not None:
            self._available_levels[EmbeddingLevel.LEVEL_2_WHISPER] = True
        
        # LEVEL_3_PYANNOTE: 检查pyannote
        try:
            auth_token = self.config.PYANNOTE_AUTH_TOKEN
            if auth_token:
                from pyannote.audio import Model
                # 尝试加载嵌入模型
                self._pyannote_embedder = Model.from_pretrained(
                    "pyannote/embedding",
                    use_auth_token=auth_token
                )
                self._available_levels[EmbeddingLevel.LEVEL_3_PYANNOTE] = True
                print("已加载 pyannote/embedding 模型（最高质量）")
        except Exception as e:
            print(f"pyannote嵌入模型加载失败: {e}，将使用较低等级的嵌入")
    
    def get_best_available_level(self) -> EmbeddingLevel:
        """获取当前可用的最高质量嵌入等级"""
        # 按优先级检查
        priority_order = [
            EmbeddingLevel.LEVEL_3_PYANNOTE,
            EmbeddingLevel.LEVEL_2_WHISPER,
            EmbeddingLevel.LEVEL_1_MFCC,
            EmbeddingLevel.LEVEL_0_NONE
        ]
        
        for level in priority_order:
            if self._available_levels.get(level, False):
                return level
        
        return EmbeddingLevel.LEVEL_0_NONE
    
    def extract_embedding(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        level: Optional[EmbeddingLevel] = None,
        start_time: float = 0.0,
        end_time: Optional[float] = None
    ) -> SpeakerEmbedding:
        """
        提取说话人嵌入
        
        Args:
            audio_data: 音频数据，numpy数组，shape=(samples,)
            sample_rate: 采样率
            level: 指定嵌入等级，None则使用最佳可用等级
            start_time: 音频开始时间（用于元数据）
            end_time: 音频结束时间（用于元数据）
            
        Returns:
            SpeakerEmbedding对象
        """
        # 确定使用的等级
        if level is None:
            level = self.get_best_available_level()
        
        # 计算时长
        duration = len(audio_data) / sample_rate
        if end_time is None:
            end_time = start_time + duration
        
        # 根据等级提取嵌入
        embedding = None
        actual_level = EmbeddingLevel.LEVEL_0_NONE
        metadata = {}
        
        # 尝试按顺序降级
        levels_to_try = [level]
        if level == EmbeddingLevel.LEVEL_3_PYANNOTE:
            levels_to_try.extend([
                EmbeddingLevel.LEVEL_2_WHISPER,
                EmbeddingLevel.LEVEL_1_MFCC
            ])
        elif level == EmbeddingLevel.LEVEL_2_WHISPER:
            levels_to_try.append(EmbeddingLevel.LEVEL_1_MFCC)
        
        for try_level in levels_to_try:
            if not self._available_levels.get(try_level, False):
                continue
            
            try:
                if try_level == EmbeddingLevel.LEVEL_3_PYANNOTE:
                    embedding = self._extract_pyannote_embedding(audio_data, sample_rate)
                    actual_level = try_level
                    metadata["extraction_method"] = "pyannote"
                    break
                    
                elif try_level == EmbeddingLevel.LEVEL_2_WHISPER:
                    embedding = self._extract_whisper_embedding(audio_data, sample_rate)
                    actual_level = try_level
                    metadata["extraction_method"] = "whisper"
                    break
                    
                elif try_level == EmbeddingLevel.LEVEL_1_MFCC:
                    embedding = self._extract_mfcc_embedding(audio_data, sample_rate)
                    actual_level = try_level
                    metadata["extraction_method"] = "mfcc"
                    break
                    
            except Exception as e:
                print(f"使用 {try_level.value} 提取嵌入失败: {e}，尝试下一级...")
                continue
        
        # 如果所有方法都失败，使用零向量
        if embedding is None:
            embedding = np.zeros(128, dtype=np.float32)
            actual_level = EmbeddingLevel.LEVEL_0_NONE
            metadata["extraction_method"] = "none"
            metadata["warning"] = "所有嵌入提取方法都失败了，使用零向量"
        
        return SpeakerEmbedding(
            embedding=embedding,
            level=actual_level,
            duration=duration,
            start_time=start_time,
            end_time=end_time,
            metadata=metadata
        )
    
    def _extract_pyannote_embedding(
        self,
        audio_data: np.ndarray,
        sample_rate: int
    ) -> np.ndarray:
        """
        使用pyannote提取专业级说话人嵌入
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
            
        Returns:
            嵌入向量
        """
        if self._pyannote_embedder is None:
            raise RuntimeError("pyannote嵌入模型未加载")
        
        import torch
        import torchaudio
        
        # 转换为torch张量
        waveform = torch.from_numpy(audio_data).float().unsqueeze(0)
        
        # 重采样到16kHz（如果需要）
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=16000
            )
            waveform = resampler(waveform)
            sample_rate = 16000
        
        # 准备输入格式：(batch, channel, samples)
        # pyannote期望: {"waveform": tensor, "sample_rate": int}
        # waveform shape: (channels, samples) 或 (batch, channels, samples)
        if waveform.dim() == 2:
            # (channel, samples) -> 保持不变
            pass
        elif waveform.dim() == 1:
            # (samples,) -> (1, samples)
            waveform = waveform.unsqueeze(0)
        
        # 推理
        with torch.no_grad():
            # 检查模型的forward方法期望的输入格式
            try:
                # 尝试直接调用（新格式）
                embedding = self._pyannote_embedder(waveform)
            except:
                # 尝试字典格式
                try:
                    embedding = self._pyannote_embedder({
                        "waveform": waveform,
                        "sample_rate": sample_rate
                    })
                except:
                    # 最后尝试：如果模型返回的是多维度，取第一个
                    embedding = self._pyannote_embedder(waveform)
            
            # 处理不同的输出格式
            if isinstance(embedding, torch.Tensor):
                if embedding.dim() >= 2:
                    # 如果是 (batch, dim) 或 (segments, dim)
                    embedding = embedding.mean(dim=0)  # 取平均
                embedding = embedding.cpu().numpy()
            else:
                # 如果是numpy数组
                embedding = np.array(embedding)
                if embedding.ndim >= 2:
                    embedding = embedding.mean(axis=0)
        
        # 归一化
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        return embedding.astype(np.float32)
    
    def _extract_whisper_embedding(
        self,
        audio_data: np.ndarray,
        sample_rate: int
    ) -> np.ndarray:
        """
        使用Whisper模型的中间层特征作为说话人嵌入
        
        原理：
        Whisper的编码器输出包含语音的声学特征，
        可以用作轻量级的说话人嵌入
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
            
        Returns:
            嵌入向量
        """
        if self.whisper_model is None:
            raise RuntimeError("Whisper模型未加载")
        
        import whisper
        import torch
        
        # 确保音频是float32
        audio = audio_data.astype(np.float32)
        
        # 重采样到16kHz
        if sample_rate != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
        
        # Whisper期望30秒的音频，进行padding或trimming
        if len(audio) < 30 * 16000:
            # padding
            padding = 30 * 16000 - len(audio)
            audio = np.pad(audio, (0, padding), mode='constant')
        elif len(audio) > 30 * 16000:
            # 取中间30秒
            start = (len(audio) - 30 * 16000) // 2
            audio = audio[start:start + 30 * 16000]
        
        # 转换为mel频谱
        mel = whisper.log_mel_spectrogram(audio)
        
        # 添加batch维度
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)
        
        # 获取编码器输出
        device = next(self.whisper_model.parameters()).device
        mel = mel.to(device)
        
        with torch.no_grad():
            # 通过Whisper编码器
            audio_features = self.whisper_model.encoder(mel)
            
            # 取平均作为嵌入
            # audio_features shape: (batch, n_frames, n_features)
            if audio_features.dim() == 3:
                embedding = audio_features.mean(dim=1)  # 在时间维度取平均
                embedding = embedding.squeeze(0)  # 移除batch维度
            else:
                embedding = audio_features.mean(dim=0)
            
            embedding = embedding.cpu().numpy()
        
        # 归一化
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        return embedding.astype(np.float32)
    
    def _extract_mfcc_embedding(
        self,
        audio_data: np.ndarray,
        sample_rate: int
    ) -> np.ndarray:
        """
        提取MFCC特征作为基础说话人嵌入
        
        这是最轻量级的方法，零额外依赖（使用numpy实现基础MFCC）
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
            
        Returns:
            嵌入向量
        """
        try:
            import librosa
            
            # 提取MFCC特征
            mfccs = librosa.feature.mfcc(
                y=audio_data,
                sr=sample_rate,
                n_mfcc=20,
                n_fft=512,
                hop_length=256
            )
            
            # 计算统计特征（均值、方差、偏度、峰度）
            mean_mfcc = np.mean(mfccs, axis=1)
            std_mfcc = np.std(mfccs, axis=1)
            
            # 计算delta和delta-delta
            delta_mfcc = librosa.feature.delta(mfccs)
            delta2_mfcc = librosa.feature.delta(mfccs, order=2)
            
            mean_delta = np.mean(delta_mfcc, axis=1)
            mean_delta2 = np.mean(delta2_mfcc, axis=1)
            
            # 拼接所有特征
            embedding = np.concatenate([
                mean_mfcc,
                std_mfcc,
                mean_delta,
                mean_delta2
            ])
            
        except ImportError:
            # 如果没有librosa，使用更简单的特征
            embedding = self._simple_spectral_features(audio_data, sample_rate)
        
        # 归一化
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        return embedding.astype(np.float32)
    
    def _simple_spectral_features(
        self,
        audio_data: np.ndarray,
        sample_rate: int
    ) -> np.ndarray:
        """
        使用numpy实现的简单频谱特征（无外部依赖）
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
            
        Returns:
            特征向量
        """
        # 分帧
        frame_length = int(0.025 * sample_rate)  # 25ms
        hop_length = int(0.010 * sample_rate)   # 10ms
        
        features = []
        
        # 能量特征
        energy = np.array([
            np.sum(audio_data[i:i+frame_length]**2)
            for i in range(0, len(audio_data) - frame_length, hop_length)
        ])
        
        # 过零率
        zero_crossings = np.array([
            np.sum(np.abs(np.diff(np.sign(audio_data[i:i+frame_length])))) / 2
            for i in range(0, len(audio_data) - frame_length, hop_length)
        ])
        
        # 频谱质心（使用FFT近似）
        spectral_centroids = []
        for i in range(0, len(audio_data) - frame_length, hop_length):
            frame = audio_data[i:i+frame_length]
            fft = np.fft.fft(frame)
            freqs = np.fft.fftfreq(len(frame), 1/sample_rate)
            
            # 只取正频率
            positive_idx = freqs >= 0
            magnitude = np.abs(fft[positive_idx])
            freqs_pos = freqs[positive_idx]
            
            if np.sum(magnitude) > 0:
                centroid = np.sum(freqs_pos * magnitude) / np.sum(magnitude)
            else:
                centroid = 0
            spectral_centroids.append(centroid)
        
        spectral_centroids = np.array(spectral_centroids)
        
        # 统计特征
        for feat in [energy, zero_crossings, spectral_centroids]:
            if len(feat) > 0:
                features.extend([
                    np.mean(feat),
                    np.std(feat),
                    np.median(feat),
                    np.max(feat),
                    np.min(feat)
                ])
            else:
                features.extend([0, 0, 0, 0, 0])
        
        # 填充到固定长度（128维）
        embedding = np.array(features, dtype=np.float32)
        if len(embedding) < 128:
            embedding = np.pad(embedding, (0, 128 - len(embedding)), mode='constant')
        else:
            embedding = embedding[:128]
        
        return embedding
    
    def extract_embeddings_batch(
        self,
        audio_chunks: List[Any],
        level: Optional[EmbeddingLevel] = None
    ) -> List[SpeakerEmbedding]:
        """
        批量提取嵌入
        
        Args:
            audio_chunks: 音频块列表，每个包含audio_data和sample_rate
            level: 嵌入等级
            
        Returns:
            嵌入列表
        """
        embeddings = []
        
        for chunk in audio_chunks:
            audio_data = getattr(chunk, 'audio_data', None)
            if audio_data is None and hasattr(chunk, 'get'):
                audio_data = chunk.get('audio_data')
            
            sample_rate = getattr(chunk, 'sample_rate', 16000)
            if sample_rate == 16000 and hasattr(chunk, 'get'):
                sample_rate = chunk.get('sample_rate', 16000)
            
            start_time = getattr(chunk, 'start_time', 0.0)
            end_time = getattr(chunk, 'end_time', None)
            
            if audio_data is not None:
                embedding = self.extract_embedding(
                    audio_data=audio_data,
                    sample_rate=sample_rate,
                    level=level,
                    start_time=start_time,
                    end_time=end_time
                )
                embeddings.append(embedding)
        
        return embeddings
    
    def get_embedding_dim(self, level: Optional[EmbeddingLevel] = None) -> int:
        """
        获取指定等级的嵌入维度
        
        Args:
            level: 嵌入等级
            
        Returns:
            维度大小
        """
        if level is None:
            level = self.get_best_available_level()
        
        dim_map = {
            EmbeddingLevel.LEVEL_0_NONE: 128,
            EmbeddingLevel.LEVEL_1_MFCC: 80,    # 20*4
            EmbeddingLevel.LEVEL_2_WHISPER: 512,  # Whisper编码器输出维度
            EmbeddingLevel.LEVEL_3_PYANNOTE: 512  # pyannote嵌入维度
        }
        
        return dim_map.get(level, 128)
