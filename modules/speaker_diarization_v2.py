import os
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config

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
    ClusteringAlgorithm
)


class DiarizationLevel(Enum):
    """说话人分离质量等级"""
    LEVEL_0_DISABLED = "disabled"              # 禁用说话人分离
    LEVEL_1_SIMPLE = "simple"                  # 简单轮流标记（保底）
    LEVEL_2_MFCC = "mfcc"                      # MFCC特征 + 聚类
    LEVEL_3_WHISPER = "whisper"                # Whisper特征 + 聚类
    LEVEL_4_PYANNOTE = "pyannote"              # pyannote专业模型


@dataclass
class DiarizationResult:
    """说话人分离结果"""
    segments: List[Dict[str, Any]]
    level_used: DiarizationLevel
    num_speakers: int
    speaker_stats: Dict[str, Dict[str, Any]]
    metadata: Dict[str, Any] = None


class AdvancedSpeakerDiarization:
    """
    高级说话人分离模块
    整合流式处理、多级降级策略、全局聚类
    
    核心特性：
    1. 流式处理：支持长音频分块处理
    2. 多级降级：从专业模型到简单方法的自动降级
    3. 全局聚类：使用多种聚类算法，自动确定说话人数量
    4. 上下文平滑：利用时间相关性提高准确性
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        whisper_model=None,
        preferred_level: DiarizationLevel = DiarizationLevel.LEVEL_3_WHISPER
    ):
        self.config = config or Config()
        self.whisper_model = whisper_model
        self.preferred_level = preferred_level
        
        # 初始化各组件
        self._init_components()
        
        # 进度回调
        self._progress_callback: Optional[Callable] = None
    
    def _init_components(self):
        """初始化各组件"""
        # 流式音频处理器
        self.streaming_processor = StreamingAudioProcessor(self.config)
        
        # 说话人嵌入提取器
        self.embedder = SpeakerEmbedder(
            config=self.config,
            whisper_model=self.whisper_model
        )
        
        # 全局聚类引擎
        self.clustering = GlobalSpeakerClustering(self.config)
        
        # 检查各等级的可用性
        self._level_availability = self._check_level_availability()
        
        print(f"说话人分离模块初始化完成")
        print(f"可用等级: {[k.value for k, v in self._level_availability.items() if v]}")
    
    def _check_level_availability(self) -> Dict[DiarizationLevel, bool]:
        """检查各分离等级的可用性"""
        availability = {
            DiarizationLevel.LEVEL_0_DISABLED: True,
            DiarizationLevel.LEVEL_1_SIMPLE: True,
            DiarizationLevel.LEVEL_2_MFCC: True,
            DiarizationLevel.LEVEL_3_WHISPER: False,
            DiarizationLevel.LEVEL_4_PYANNOTE: False
        }
        
        # 检查LEVEL_3_WHISPER
        best_embed_level = self.embedder.get_best_available_level()
        if best_embed_level >= EmbeddingLevel.LEVEL_2_WHISPER:
            availability[DiarizationLevel.LEVEL_3_WHISPER] = True
        
        # 检查LEVEL_4_PYANNOTE
        if best_embed_level >= EmbeddingLevel.LEVEL_3_PYANNOTE:
            availability[DiarizationLevel.LEVEL_4_PYANNOTE] = True
            # 同时检查完整的pyannote pipeline
            try:
                auth_token = self.config.PYANNOTE_AUTH_TOKEN
                if auth_token:
                    from pyannote.audio import Pipeline
                    # 只是检查是否可以导入，不实际加载
                    availability[DiarizationLevel.LEVEL_4_PYANNOTE] = True
            except:
                pass
        
        return availability
    
    def get_best_available_level(self) -> DiarizationLevel:
        """获取当前可用的最高质量分离等级"""
        priority_order = [
            DiarizationLevel.LEVEL_4_PYANNOTE,
            DiarizationLevel.LEVEL_3_WHISPER,
            DiarizationLevel.LEVEL_2_MFCC,
            DiarizationLevel.LEVEL_1_SIMPLE,
            DiarizationLevel.LEVEL_0_DISABLED
        ]
        
        for level in priority_order:
            if self._level_availability.get(level, False):
                return level
        
        return DiarizationLevel.LEVEL_1_SIMPLE
    
    def set_progress_callback(self, callback: Callable[[StreamingProgress], None]):
        """设置进度回调"""
        self._progress_callback = callback
        self.streaming_processor.set_progress_callback(callback)
    
    def diarize(
        self,
        audio_path: str,
        transcription_segments: Optional[List[Dict[str, Any]]] = None,
        num_speakers: Optional[int] = None,
        level: Optional[DiarizationLevel] = None,
        use_streaming: bool = True
    ) -> DiarizationResult:
        """
        执行说话人分离
        
        Args:
            audio_path: 音频文件路径
            transcription_segments: 语音识别结果（可选，用于对齐）
            num_speakers: 指定说话人数量
            level: 指定分离等级
            use_streaming: 是否使用流式处理
            
        Returns:
            DiarizationResult对象
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 确定使用的等级
        if level is None:
            level = self.get_best_available_level()
        
        # 更新配置中的说话人数量
        if num_speakers is not None:
            self.clustering.fixed_num_speakers = num_speakers
        
        print(f"\n{'='*60}")
        print(f"说话人分离开始")
        print(f"{'='*60}")
        print(f"目标等级: {level.value}")
        print(f"指定说话人数量: {num_speakers if num_speakers else '自动检测'}")
        print(f"使用流式处理: {use_streaming}")
        
        # 按等级执行分离
        result = None
        actual_level = DiarizationLevel.LEVEL_0_DISABLED
        
        # 尝试按优先级执行
        levels_to_try = [level]
        if level == DiarizationLevel.LEVEL_4_PYANNOTE:
            levels_to_try.extend([
                DiarizationLevel.LEVEL_3_WHISPER,
                DiarizationLevel.LEVEL_2_MFCC,
                DiarizationLevel.LEVEL_1_SIMPLE
            ])
        elif level == DiarizationLevel.LEVEL_3_WHISPER:
            levels_to_try.extend([
                DiarizationLevel.LEVEL_2_MFCC,
                DiarizationLevel.LEVEL_1_SIMPLE
            ])
        elif level == DiarizationLevel.LEVEL_2_MFCC:
            levels_to_try.append(DiarizationLevel.LEVEL_1_SIMPLE)
        
        for try_level in levels_to_try:
            if not self._level_availability.get(try_level, False):
                continue
            
            try:
                print(f"\n尝试使用 {try_level.value} 等级...")
                
                if try_level == DiarizationLevel.LEVEL_4_PYANNOTE:
                    result = self._diarize_pyannote(str(audio_path), num_speakers)
                elif try_level == DiarizationLevel.LEVEL_3_WHISPER:
                    result = self._diarize_embedding_based(
                        str(audio_path),
                        transcription_segments,
                        num_speakers,
                        EmbeddingLevel.LEVEL_2_WHISPER,
                        use_streaming
                    )
                elif try_level == DiarizationLevel.LEVEL_2_MFCC:
                    result = self._diarize_embedding_based(
                        str(audio_path),
                        transcription_segments,
                        num_speakers,
                        EmbeddingLevel.LEVEL_1_MFCC,
                        use_streaming
                    )
                elif try_level == DiarizationLevel.LEVEL_1_SIMPLE:
                    result = self._diarize_simple(str(audio_path), transcription_segments)
                
                actual_level = try_level
                print(f"{try_level.value} 等级执行成功!")
                break
                
            except Exception as e:
                print(f"{try_level.value} 等级执行失败: {e}")
                print(f"尝试下一个降级等级...")
                continue
        
        if result is None:
            # 所有等级都失败，使用最简单的方法
            print("\n所有高级方法都失败，使用保底方法...")
            result = self._diarize_simple(str(audio_path), transcription_segments)
            actual_level = DiarizationLevel.LEVEL_1_SIMPLE
        
        # 计算说话人统计
        speaker_stats = self._compute_speaker_stats(result.segments)
        
        print(f"\n{'='*60}")
        print(f"说话人分离完成")
        print(f"{'='*60}")
        print(f"实际使用等级: {actual_level.value}")
        print(f"检测到的说话人数量: {len(speaker_stats)}")
        
        for speaker, stats in speaker_stats.items():
            print(f"  - {speaker}: {stats['segments']} 次发言, 共 {stats['duration']:.2f}秒")
        
        return DiarizationResult(
            segments=result.segments,
            level_used=actual_level,
            num_speakers=len(speaker_stats),
            speaker_stats=speaker_stats,
            metadata=result.metadata if hasattr(result, 'metadata') else {}
        )
    
    def _diarize_pyannote(
        self,
        audio_path: str,
        num_speakers: Optional[int] = None
    ) -> DiarizationResult:
        """使用pyannote进行专业级说话人分离"""
        try:
            from pyannote.audio import Pipeline
            
            auth_token = self.config.PYANNOTE_AUTH_TOKEN
            if not auth_token:
                raise RuntimeError("未设置PYANNOTE_AUTH_TOKEN")
            
            print("正在加载pyannote说话人分离pipeline...")
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=auth_token
            )
            
            # 准备参数
            diarization_kwargs = {}
            if num_speakers is not None:
                diarization_kwargs["num_speakers"] = num_speakers
            else:
                if self.config.MIN_SPEAKERS is not None:
                    diarization_kwargs["min_speakers"] = self.config.MIN_SPEAKERS
                if self.config.MAX_SPEAKERS is not None:
                    diarization_kwargs["max_speakers"] = self.config.MAX_SPEAKERS
            
            print("正在执行pyannote说话人分离...")
            diarization = pipeline(audio_path, **diarization_kwargs)
            
            # 处理结果
            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    "speaker": speaker,
                    "start": turn.start,
                    "end": turn.end
                })
            
            # 合并同一说话人的连续片段
            segments = self._merge_consecutive_speakers(segments)
            
            return DiarizationResult(
                segments=segments,
                level_used=DiarizationLevel.LEVEL_4_PYANNOTE,
                num_speakers=len(set(s["speaker"] for s in segments)),
                speaker_stats={},
                metadata={"method": "pyannote"}
            )
            
        except Exception as e:
            raise RuntimeError(f"pyannote说话人分离失败: {e}")
    
    def _diarize_embedding_based(
        self,
        audio_path: str,
        transcription_segments: Optional[List[Dict[str, Any]]],
        num_speakers: Optional[int],
        embedding_level: EmbeddingLevel,
        use_streaming: bool = True
    ) -> DiarizationResult:
        """
        基于嵌入的说话人分离
        
        流程：
        1. 音频分块（流式或一次性）
        2. 提取每个块的说话人嵌入
        3. 全局聚类
        4. 与语音识别结果对齐
        """
        print(f"使用嵌入级别: {embedding_level.value}")
        
        # 步骤1: 音频分块和嵌入提取
        if use_streaming:
            embeddings, timestamps, chunks = self._extract_embeddings_streaming(
                audio_path,
                embedding_level
            )
        else:
            embeddings, timestamps = self._extract_embeddings_batch(
                audio_path,
                embedding_level
            )
            chunks = None
        
        if not embeddings:
            raise RuntimeError("未能提取到任何嵌入向量")
        
        print(f"成功提取 {len(embeddings)} 个嵌入向量")
        
        # 步骤2: 全局聚类
        print("执行全局聚类...")
        cluster_result = self.clustering.cluster(
            embeddings=[e.embedding for e in embeddings],
            timestamps=timestamps,
            num_speakers=num_speakers
        )
        
        print(f"聚类完成，检测到 {cluster_result.num_clusters} 个说话人")
        if cluster_result.metrics:
            print(f"轮廓系数: {cluster_result.metrics.get('silhouette_score', 0):.4f}")
        
        # 步骤3: 构建分段（带说话人标签）
        segments = []
        
        if transcription_segments:
            # 使用语音识别的分段进行对齐
            segments = self._align_with_transcription(
                cluster_result,
                transcription_segments,
                embeddings,
                timestamps
            )
        else:
            # 使用音频块的时间戳
            for i, embedding in enumerate(embeddings):
                if i < len(cluster_result.labels):
                    label = cluster_result.labels[i]
                    speaker = cluster_result.speaker_mapping.get(
                        label,
                        f"SPEAKER_{label:02d}"
                    )
                else:
                    speaker = "UNKNOWN"
                    label = -1
                
                segments.append({
                    "speaker": speaker,
                    "speaker_label": int(label),
                    "start": embedding.start_time,
                    "end": embedding.end_time,
                    "text": ""  # 没有语音识别结果时文本为空
                })
        
        # 合并同一说话人的连续片段
        segments = self._merge_consecutive_speakers(segments)
        
        return DiarizationResult(
            segments=segments,
            level_used=DiarizationLevel.LEVEL_3_WHISPER if embedding_level >= EmbeddingLevel.LEVEL_2_WHISPER else DiarizationLevel.LEVEL_2_MFCC,
            num_speakers=cluster_result.num_clusters,
            speaker_stats={},
            metadata={
                "method": "embedding_clustering",
                "embedding_level": embedding_level.value,
                "clustering_algorithm": cluster_result.algorithm,
                "silhouette_score": cluster_result.metrics.get("silhouette_score", 0) if cluster_result.metrics else 0
            }
        )
    
    def _extract_embeddings_streaming(
        self,
        audio_path: str,
        embedding_level: EmbeddingLevel
    ) -> Tuple[List[SpeakerEmbedding], List[Tuple[float, float]], List[AudioChunk]]:
        """流式提取嵌入"""
        print("使用流式处理模式提取嵌入...")
        
        # 切分音频
        chunks = self.streaming_processor.chunk_audio_file(audio_path)
        
        if not chunks:
            raise RuntimeError("音频切分失败")
        
        embeddings = []
        timestamps = []
        
        total_chunks = len(chunks)
        
        for i, chunk in enumerate(chunks):
            # 更新进度
            if self._progress_callback:
                progress = StreamingProgress(
                    total_chunks=total_chunks,
                    processed_chunks=i,
                    current_chunk_index=i,
                    progress_percent=(i / total_chunks) * 100,
                    status="extracting_embeddings"
                )
                self._progress_callback(progress)
            
            print(f"  处理块 {i+1}/{total_chunks} (时间: {chunk.start_time:.1f}s - {chunk.end_time:.1f}s)")
            
            # 提取嵌入
            if chunk.audio_data is not None:
                try:
                    embedding = self.embedder.extract_embedding(
                        audio_data=chunk.audio_data,
                        sample_rate=chunk.sample_rate,
                        level=embedding_level,
                        start_time=chunk.start_time,
                        end_time=chunk.end_time
                    )
                    embeddings.append(embedding)
                    timestamps.append((chunk.start_time, chunk.end_time))
                except Exception as e:
                    print(f"    警告: 提取嵌入失败: {e}")
        
        # 最终进度
        if self._progress_callback:
            progress = StreamingProgress(
                total_chunks=total_chunks,
                processed_chunks=total_chunks,
                current_chunk_index=total_chunks - 1,
                progress_percent=100,
                status="embeddings_extracted"
            )
            self._progress_callback(progress)
        
        return embeddings, timestamps, chunks
    
    def _extract_embeddings_batch(
        self,
        audio_path: str,
        embedding_level: EmbeddingLevel
    ) -> Tuple[List[SpeakerEmbedding], List[Tuple[float, float]]]:
        """批量提取嵌入（非流式）"""
        print("使用批量处理模式提取嵌入...")
        
        import librosa
        
        # 加载音频
        y, sr = librosa.load(audio_path, sr=16000)
        total_duration = len(y) / sr
        
        # 使用更小的块进行更精细的分离
        chunk_duration = 3.0  # 3秒每块
        chunk_samples = int(chunk_duration * sr)
        hop_samples = int(chunk_duration * sr * 0.5)  # 50%重叠
        
        embeddings = []
        timestamps = []
        
        total_chunks = max(1, int((len(y) - chunk_samples) / hop_samples) + 1)
        
        for i in range(0, len(y), hop_samples):
            chunk_idx = i // hop_samples
            
            if self._progress_callback:
                progress = StreamingProgress(
                    total_chunks=total_chunks,
                    processed_chunks=chunk_idx,
                    current_chunk_index=chunk_idx,
                    progress_percent=(chunk_idx / total_chunks) * 100,
                    status="extracting_embeddings"
                )
                self._progress_callback(progress)
            
            # 提取块
            chunk_end = min(i + chunk_samples, len(y))
            chunk_data = y[i:chunk_end]
            
            # 跳过太短的块
            if len(chunk_data) < sr:  # 小于1秒
                continue
            
            start_time = i / sr
            end_time = chunk_end / sr
            
            print(f"  处理块 {chunk_idx+1}/{total_chunks} (时间: {start_time:.1f}s - {end_time:.1f}s)")
            
            try:
                embedding = self.embedder.extract_embedding(
                    audio_data=chunk_data,
                    sample_rate=sr,
                    level=embedding_level,
                    start_time=start_time,
                    end_time=end_time
                )
                embeddings.append(embedding)
                timestamps.append((start_time, end_time))
            except Exception as e:
                print(f"    警告: 提取嵌入失败: {e}")
        
        return embeddings, timestamps
    
    def _align_with_transcription(
        self,
        cluster_result: ClusterResult,
        transcription_segments: List[Dict[str, Any]],
        embeddings: List[SpeakerEmbedding],
        timestamps: List[Tuple[float, float]]
    ) -> List[Dict[str, Any]]:
        """将聚类结果与语音识别分段对齐"""
        aligned_segments = []
        
        for trans_seg in transcription_segments:
            trans_start = trans_seg.get("start", 0)
            trans_end = trans_seg.get("end", 0)
            trans_mid = (trans_start + trans_end) / 2
            
            # 找到时间最接近的嵌入
            best_idx = 0
            best_distance = float('inf')
            
            for i, (emb_start, emb_end) in enumerate(timestamps):
                emb_mid = (emb_start + emb_end) / 2
                distance = abs(trans_mid - emb_mid)
                
                if distance < best_distance:
                    best_distance = distance
                    best_idx = i
            
            # 获取说话人标签
            if best_idx < len(cluster_result.labels):
                label = cluster_result.labels[best_idx]
                speaker = cluster_result.speaker_mapping.get(
                    label,
                    f"SPEAKER_{label:02d}"
                )
            else:
                speaker = "UNKNOWN"
                label = -1
            
            aligned_seg = trans_seg.copy()
            aligned_seg["speaker"] = speaker
            aligned_seg["speaker_label"] = int(label)
            aligned_segments.append(aligned_seg)
        
        return aligned_segments
    
    def _diarize_simple(
        self,
        audio_path: str,
        transcription_segments: Optional[List[Dict[str, Any]]]
    ) -> DiarizationResult:
        """
        简化的说话人分离（保底方案）
        
        改进：不再简单轮流标记，而是使用：
        1. 基于能量的语音活动检测
        2. 基于MFCC特征的简单聚类
        3. 对话模式分析
        """
        print("使用简化模式进行说话人分离...")
        
        try:
            import librosa
            
            # 加载音频
            y, sr = librosa.load(audio_path, sr=16000)
            
            # 如果有语音识别结果，使用其分段
            if transcription_segments:
                segments = []
                
                # 提取每个分段的MFCC特征
                features = []
                valid_segments = []
                
                for seg in transcription_segments:
                    start = seg.get("start", 0)
                    end = seg.get("end", 0)
                    
                    start_sample = int(start * sr)
                    end_sample = int(end * sr)
                    
                    if end_sample > len(y):
                        end_sample = len(y)
                    
                    if start_sample >= end_sample:
                        continue
                    
                    audio_chunk = y[start_sample:end_sample]
                    
                    # 跳过太短的片段
                    if len(audio_chunk) < sr * 0.5:  # 小于0.5秒
                        continue
                    
                    # 提取MFCC特征
                    try:
                        mfccs = librosa.feature.mfcc(
                            y=audio_chunk,
                            sr=sr,
                            n_mfcc=13
                        )
                        feature = np.concatenate([
                            np.mean(mfccs, axis=1),
                            np.std(mfccs, axis=1)
                        ])
                        features.append(feature)
                        valid_segments.append(seg)
                    except:
                        continue
                
                if features and len(features) >= 2:
                    # 使用K-Means聚类
                    X = np.array(features)
                    
                    # 自动确定聚类数量（简单方法：尝试2-5个簇，选择轮廓系数最好的）
                    best_k = 2
                    best_score = -1
                    
                    for k in range(2, min(6, len(features))):
                        try:
                            # 使用层次聚类
                            labels, _ = self.clustering._agglomerative_clustering(X, k)
                            score = self.clustering._silhouette_score(X, labels)
                            
                            if score > best_score:
                                best_score = score
                                best_k = k
                        except:
                            continue
                    
                    # 执行最终聚类
                    labels, _ = self.clustering._agglomerative_clustering(X, best_k)
                    
                    # 构建结果
                    for i, seg in enumerate(valid_segments):
                        if i < len(labels):
                            label = labels[i]
                            speaker = f"SPEAKER_{label:02d}"
                        else:
                            speaker = "SPEAKER_00"
                        
                        result_seg = seg.copy()
                        result_seg["speaker"] = speaker
                        result_seg["speaker_label"] = int(label) if i < len(labels) else 0
                        segments.append(result_seg)
                    
                    print(f"简化聚类完成，检测到 {best_k} 个说话人（轮廓系数: {best_score:.4f}）")
                    
                    return DiarizationResult(
                        segments=segments,
                        level_used=DiarizationLevel.LEVEL_1_SIMPLE,
                        num_speakers=best_k,
                        speaker_stats={},
                        metadata={
                            "method": "simple_mfcc_clustering",
                            "num_clusters": best_k,
                            "silhouette_score": best_score
                        }
                    )
            
            # 如果没有语音识别结果或特征提取失败
            # 使用基于能量的分段
            print("使用基于能量的语音活动检测...")
            
            # 计算短时能量
            frame_length = 2048
            hop_length = 512
            
            energy = np.array([
                np.sum(y[i:i+frame_length]**2)
                for i in range(0, len(y) - frame_length, hop_length)
            ])
            
            if len(energy) == 0:
                return DiarizationResult(
                    segments=[{"speaker": "SPEAKER_00", "start": 0, "end": len(y)/sr, "text": ""}],
                    level_used=DiarizationLevel.LEVEL_1_SIMPLE,
                    num_speakers=1,
                    speaker_stats={},
                    metadata={"method": "energy_based_single_speaker"}
                )
            
            # 归一化能量
            energy = energy / np.max(energy)
            
            # 检测语音段
            silence_threshold = 0.05
            min_silence_frames = 10  # 约0.3秒
            
            is_silence = energy < silence_threshold
            
            segments = []
            in_speech = False
            speech_start_frame = 0
            
            for i, silent in enumerate(is_silence):
                time = i * hop_length / sr
                
                if not silent and not in_speech:
                    # 语音开始
                    in_speech = True
                    speech_start_frame = i
                elif silent and in_speech:
                    # 检查是否是足够长的静音
                    silence_end = i
                    while silence_end < len(is_silence) and is_silence[silence_end]:
                        silence_end += 1
                    
                    if silence_end - i >= min_silence_frames:
                        # 语音结束
                        in_speech = False
                        start_time = speech_start_frame * hop_length / sr
                        end_time = time
                        
                        segments.append({
                            "speaker": "SPEAKER_00",  # 暂时标记
                            "start": start_time,
                            "end": end_time,
                            "text": ""
                        })
            
            # 处理最后一个语音段
            if in_speech:
                start_time = speech_start_frame * hop_length / sr
                end_time = len(y) / sr
                segments.append({
                    "speaker": "SPEAKER_00",
                    "start": start_time,
                    "end": end_time,
                    "text": ""
                })
            
            if not segments:
                # 没有检测到语音段，创建一个整段
                segments.append({
                    "speaker": "SPEAKER_00",
                    "start": 0,
                    "end": len(y) / sr,
                    "text": ""
                })
            
            # 如果有多个分段，尝试简单的交替模式
            num_speakers = self.config.NUM_SPEAKERS or 2
            
            for i, seg in enumerate(segments):
                # 使用分段的特征尝试简单区分
                # 这里使用简化的方法：基于段索引的奇偶性
                # 实际应该使用更多特征
                speaker_idx = i % num_speakers
                seg["speaker"] = f"SPEAKER_{speaker_idx:02d}"
                seg["speaker_label"] = speaker_idx
            
            return DiarizationResult(
                segments=segments,
                level_used=DiarizationLevel.LEVEL_1_SIMPLE,
                num_speakers=num_speakers,
                speaker_stats={},
                metadata={
                    "method": "energy_based_with_alternation",
                    "assumed_num_speakers": num_speakers
                }
            )
            
        except Exception as e:
            print(f"简化分离也失败了: {e}")
            # 最后保底：所有内容标记为同一个说话人
            return DiarizationResult(
                segments=[{"speaker": "SPEAKER_00", "start": 0, "end": 0, "text": ""}],
                level_used=DiarizationLevel.LEVEL_0_DISABLED,
                num_speakers=1,
                speaker_stats={},
                metadata={"method": "fallback_single_speaker"}
            )
    
    def _merge_consecutive_speakers(self, segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """合并同一说话人的连续片段"""
        if not segments:
            return segments
        
        merged = []
        current_segment = segments[0].copy()
        
        for segment in segments[1:]:
            current_speaker = current_segment.get("speaker", "UNKNOWN")
            next_speaker = segment.get("speaker", "UNKNOWN")
            
            # 检查是否是同一个说话人
            if current_speaker == next_speaker:
                # 合并
                current_segment["end"] = segment["end"]
                # 合并文本（如果有）
                if "text" in current_segment and "text" in segment:
                    current_segment["text"] = current_segment["text"] + " " + segment["text"]
            else:
                # 不同说话人，保存当前，开始新的
                merged.append(current_segment)
                current_segment = segment.copy()
        
        # 添加最后一个
        merged.append(current_segment)
        
        return merged
    
    def _compute_speaker_stats(self, segments: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """计算说话人统计信息"""
        stats = defaultdict(lambda: {"duration": 0.0, "segments": 0, "words": 0})
        
        for seg in segments:
            speaker = seg.get("speaker", "UNKNOWN")
            
            # 时长
            start = seg.get("start", 0)
            end = seg.get("end", 0)
            duration = end - start
            stats[speaker]["duration"] += duration
            
            # 分段数
            stats[speaker]["segments"] += 1
            
            # 词数（如果有文本）
            text = seg.get("text", "")
            if text:
                # 简单统计词数
                # 中文：字符数
                # 英文：空格分隔的词数
                has_chinese = any('\u4e00' <= c <= '\u9fff' for c in text)
                if has_chinese:
                    word_count = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
                else:
                    word_count = len(text.split())
                stats[speaker]["words"] += word_count
        
        return dict(stats)
    
    def align_with_transcription(
        self,
        diarization_result: DiarizationResult,
        transcription_segments: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        将说话人分离结果与语音识别结果对齐
        
        Args:
            diarization_result: 说话人分离结果
            transcription_segments: 语音识别分段
            
        Returns:
            对齐后的分段列表
        """
        if not diarization_result.segments:
            # 没有分离结果，所有标记为UNKNOWN
            result = []
            for seg in transcription_segments:
                aligned = seg.copy()
                aligned["speaker"] = "UNKNOWN"
                aligned["speaker_label"] = -1
                result.append(aligned)
            return result
        
        aligned_segments = []
        
        for trans_seg in transcription_segments:
            trans_start = trans_seg.get("start", 0)
            trans_end = trans_seg.get("end", 0)
            trans_mid = (trans_start + trans_end) / 2
            
            # 找到最匹配的说话人分段
            best_speaker = "UNKNOWN"
            best_label = -1
            best_overlap = 0
            
            for dia_seg in diarization_result.segments:
                dia_start = dia_seg.get("start", 0)
                dia_end = dia_seg.get("end", 0)
                
                # 计算重叠
                overlap_start = max(trans_start, dia_start)
                overlap_end = min(trans_end, dia_end)
                overlap = max(0, overlap_end - overlap_start)
                
                # 也检查中心点
                if dia_start <= trans_mid <= dia_end:
                    overlap += (trans_end - trans_start) * 0.5
                
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = dia_seg.get("speaker", "UNKNOWN")
                    best_label = dia_seg.get("speaker_label", -1)
            
            aligned_seg = trans_seg.copy()
            aligned_seg["speaker"] = best_speaker
            aligned_seg["speaker_label"] = int(best_label)
            aligned_segments.append(aligned_seg)
        
        return aligned_segments
