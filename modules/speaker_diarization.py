import os
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path

import torch
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class SpeakerDiarization:
    """说话人分离模块，使用pyannote.audio"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.pipeline = None
        self._load_pipeline()
    
    def _load_pipeline(self):
        """加载pyannote说话人分离pipeline"""
        try:
            from pyannote.audio import Pipeline
            
            auth_token = self.config.PYANNOTE_AUTH_TOKEN
            
            if not auth_token:
                print("警告: 未设置PYANNOTE_AUTH_TOKEN环境变量")
                print("请访问 https://huggingface.co/settings/tokens 获取访问令牌")
                print("并访问 https://huggingface.co/pyannote/speaker-diarization-3.1 接受用户协议")
                print("或者设置环境变量: export PYANNOTE_AUTH_TOKEN='your_token'")
                print("当前将使用简化的说话人分离模式...")
                return
            
            print("正在加载pyannote说话人分离模型...")
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=auth_token
            )
            print("pyannote模型加载完成!")
            
        except ImportError:
            print("警告: pyannote.audio未安装，将使用简化的说话人分离模式")
            print("安装命令: pip install pyannote.audio")
        except Exception as e:
            print(f"警告: 加载pyannote模型失败: {e}")
            print("将使用简化的说话人分离模式")
    
    def diarize(self, audio_path: str) -> List[Dict[str, Any]]:
        """
        对音频进行说话人分离
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            说话人分离结果列表，每个元素包含:
            - speaker: 说话人标识
            - start: 开始时间（秒）
            - end: 结束时间（秒）
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 如果pyannote可用，使用它
        if self.pipeline is not None:
            return self._diarize_with_pyannote(audio_path)
        else:
            # 否则使用简化的时间分割方法
            return self._diarize_simple(audio_path)
    
    def _diarize_with_pyannote(self, audio_path: Path) -> List[Dict[str, Any]]:
        """使用pyannote进行说话人分离"""
        print("正在使用pyannote进行说话人分离...")
        
        # 准备推理参数
        diarization_kwargs = {}
        
        if self.config.NUM_SPEAKERS is not None:
            diarization_kwargs["num_speakers"] = self.config.NUM_SPEAKERS
        else:
            if self.config.MIN_SPEAKERS is not None:
                diarization_kwargs["min_speakers"] = self.config.MIN_SPEAKERS
            if self.config.MAX_SPEAKERS is not None:
                diarization_kwargs["max_speakers"] = self.config.MAX_SPEAKERS
        
        # 执行说话人分离
        diarization = self.pipeline(str(audio_path), **diarization_kwargs)
        
        # 处理结果
        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "speaker": speaker,
                "start": turn.start,
                "end": turn.end
            })
        
        # 合并同一说话人的连续片段
        merged_segments = self._merge_consecutive_speakers(segments)
        
        print(f"说话人分离完成，检测到 {len(set(s['speaker'] for s in merged_segments))} 个说话人")
        
        return merged_segments
    
    def _diarize_simple(self, audio_path: Path) -> List[Dict[str, Any]]:
        """
        简化的说话人分离方法
        基于音频能量和停顿进行分割，不进行真正的说话人聚类
        """
        print("正在使用简化模式进行说话人分离...")
        
        import librosa
        import numpy as np
        
        # 加载音频
        y, sr = librosa.load(str(audio_path), sr=self.config.AUDIO_SAMPLE_RATE)
        
        # 计算短时能量
        frame_length = 2048
        hop_length = 512
        energy = np.array([
            sum(abs(y[i:i+frame_length]**2))
            for i in range(0, len(y), hop_length)
        ])
        
        # 归一化能量
        if len(energy) > 0:
            energy = energy / np.max(energy)
        
        # 检测静音段（能量低于阈值）
        silence_threshold = 0.05
        min_silence_frames = 10  # 约0.3秒
        
        is_silence = energy < silence_threshold
        
        # 找到语音段的边界
        segments = []
        in_speech = False
        speech_start = 0
        
        for i, silent in enumerate(is_silence):
            time = i * hop_length / sr
            
            if not silent and not in_speech:
                # 语音开始
                in_speech = True
                speech_start = time
            elif silent and in_speech:
                # 检查是否是足够长的静音
                silence_end = i
                while silence_end < len(is_silence) and is_silence[silence_end]:
                    silence_end += 1
                
                if silence_end - i >= min_silence_frames:
                    # 语音结束
                    in_speech = False
                    segments.append({
                        "speaker": "SPEAKER_00",  # 暂时都标记为同一个说话人
                        "start": speech_start,
                        "end": time
                    })
        
        # 处理最后一个语音段
        if in_speech:
            segments.append({
                "speaker": "SPEAKER_00",
                "start": speech_start,
                "end": len(y) / sr
            })
        
        # 简单的说话人聚类（基于段长度和位置）
        # 这只是一个非常简单的近似，实际应该使用语音特征进行聚类
        segments = self._simple_speaker_clustering(segments)
        
        print(f"简化说话人分离完成，生成 {len(segments)} 个分段")
        
        return segments
    
    def _simple_speaker_clustering(self, segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        简单的说话人聚类
        基于分段交替模式，假设对话是交替进行的
        """
        if not segments:
            return segments
        
        # 计算平均分段时长
        durations = [s["end"] - s["start"] for s in segments]
        avg_duration = np.mean(durations) if durations else 2.0
        
        # 使用K-Means进行简单的聚类（基于段索引的奇偶性作为初始猜测）
        # 实际上，这只是一个模拟，真正的聚类需要语音特征
        num_speakers = self.config.NUM_SPEAKERS or 2
        
        result = []
        for i, segment in enumerate(segments):
            # 简单地根据索引分配说话人
            # 这是一个非常简化的方法
            speaker_idx = i % num_speakers
            result.append({
                "speaker": f"SPEAKER_{speaker_idx:02d}",
                "start": segment["start"],
                "end": segment["end"]
            })
        
        return result
    
    def _merge_consecutive_speakers(self, segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """合并同一说话人的连续片段"""
        if not segments:
            return segments
        
        merged = []
        current_segment = segments[0].copy()
        
        for segment in segments[1:]:
            if segment["speaker"] == current_segment["speaker"]:
                # 合并：更新结束时间
                current_segment["end"] = segment["end"]
            else:
                # 不同说话人，保存当前，开始新的
                merged.append(current_segment)
                current_segment = segment.copy()
        
        # 添加最后一个
        merged.append(current_segment)
        
        return merged
    
    def align_with_transcription(
        self,
        diarization_segments: List[Dict[str, Any]],
        transcription_segments: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        将说话人分离结果与语音识别结果对齐
        
        Args:
            diarization_segments: 说话人分离结果
            transcription_segments: 语音识别结果（带时间戳）
            
        Returns:
            对齐后的结果，包含说话人、时间戳和文本
        """
        print("正在对齐说话人分离和语音识别结果...")
        
        aligned_segments = []
        
        for trans_segment in transcription_segments:
            trans_start = trans_segment["start"]
            trans_end = trans_segment["end"]
            trans_mid = (trans_start + trans_end) / 2
            
            # 找到最匹配的说话人分段
            best_speaker = "UNKNOWN"
            best_overlap = 0
            
            for dia_segment in diarization_segments:
                dia_start = dia_segment["start"]
                dia_end = dia_segment["end"]
                
                # 计算重叠
                overlap_start = max(trans_start, dia_start)
                overlap_end = min(trans_end, dia_end)
                overlap = max(0, overlap_end - overlap_start)
                
                # 也检查中心点是否在这个分段内
                if dia_start <= trans_mid <= dia_end:
                    overlap += (trans_end - trans_start) * 0.5
                
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = dia_segment["speaker"]
            
            aligned_segment = {
                "speaker": best_speaker,
                "start": trans_start,
                "end": trans_end,
                "text": trans_segment["text"],
                "avg_logprob": trans_segment.get("avg_logprob"),
                "no_speech_prob": trans_segment.get("no_speech_prob")
            }
            aligned_segments.append(aligned_segment)
        
        print(f"对齐完成，共 {len(aligned_segments)} 个对齐后的分段")
        
        return aligned_segments
