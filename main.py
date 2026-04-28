#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能会议记录生成器 v3.0
Smart Meeting Minutes Generator v3.0

核心特性：
【v1.0 基础功能】
1. 语音识别：OpenAI Whisper
2. 说话人分离：pyannote.audio（支持降级策略）
3. NLP处理：spaCy关键词提取、摘要生成、议题提取
4. 输出格式：Markdown、JSON、HTML

【v2.0 流式处理架构】
1. 音频分块：30秒块 + 2秒重叠
2. 全局聚类：多种算法（K-Means、层次聚类、DBSCAN、谱聚类）
3. 4级降级策略：pyannote → whisper → mfcc → simple

【v3.0 异步化与实时交互】
1. 信号量限流：限制同时运行的GPU任务（默认2个），防止内存溢出
2. WebSocket实时转录：边说边出字幕，VAD触发转录
3. VAD语音检测：能量基检测 + Silero VAD模型
4. 短时转录器：针对短语音段优化的快速转录
5. Celery分布式任务：可选的分布式任务队列
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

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
from modules.speaker_embedder import (
    SpeakerEmbedder,
    SpeakerEmbedding,
    EmbeddingLevel
)
from modules.global_clustering import (
    GlobalSpeakerClustering,
    ClusterResult,
    ClusteringAlgorithm
)
from modules.speaker_diarization_v2 import (
    AdvancedSpeakerDiarization,
    DiarizationLevel,
    DiarizationResult
)


class MeetingMinutesGeneratorV2:
    """会议记录生成器 v2 - 整合流式处理和高级说话人分离"""
    
    def __init__(
        self,
        config: Optional[Config] = None,
        use_streaming: bool = True,
        diarization_level: Optional[DiarizationLevel] = None
    ):
        self.config = config or Config()
        self.config.ensure_directories()
        
        self.use_streaming = use_streaming
        self.diarization_level = diarization_level
        
        # 进度回调
        self._progress_callback = None
        
        # 懒加载组件
        self._audio_processor = None
        self._speech_recognizer = None
        self._nlp_processor = None
        self._output_generator = None
        self._streaming_processor = None
        self._advanced_diarization = None
        
        print("=" * 60)
        print("智能会议记录生成器 v2.0 初始化")
        print("=" * 60)
        print(f"流式处理: {'启用' if use_streaming else '禁用'}")
        print(f"目标说话人分离等级: {diarization_level.value if diarization_level else '自动选择'}")
        print("=" * 60)
    
    def set_progress_callback(self, callback):
        """设置进度回调"""
        self._progress_callback = callback
    
    @property
    def audio_processor(self):
        if self._audio_processor is None:
            self._audio_processor = AudioProcessor(self.config)
        return self._audio_processor
    
    @property
    def speech_recognizer(self):
        if self._speech_recognizer is None:
            print("正在加载Whisper语音识别模型...")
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
    def streaming_processor(self):
        if self._streaming_processor is None:
            self._streaming_processor = StreamingAudioProcessor(self.config)
        return self._streaming_processor
    
    @property
    def advanced_diarization(self):
        if self._advanced_diarization is None:
            # 获取Whisper模型引用
            whisper_model = None
            if self._speech_recognizer is not None:
                whisper_model = self._speech_recognizer.model
            
            self._advanced_diarization = AdvancedSpeakerDiarization(
                config=self.config,
                whisper_model=whisper_model,
                preferred_level=self.diarization_level or DiarizationLevel.LEVEL_3_WHISPER
            )
            
            if self._progress_callback:
                self._advanced_diarization.set_progress_callback(self._progress_callback)
        
        return self._advanced_diarization
    
    def process_audio(
        self,
        audio_path: str,
        language: Optional[str] = None,
        num_speakers: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        处理音频文件（v2版本，支持流式处理）
        
        Args:
            audio_path: 音频文件路径
            language: 指定语言
            num_speakers: 指定说话人数量
            
        Returns:
            完整的会议数据字典
        """
        print("\n" + "=" * 60)
        print("开始处理音频")
        print("=" * 60)
        print(f"处理开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"音频文件: {audio_path}")
        
        audio_file = Path(audio_path)
        if not audio_file.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 步骤1: 获取音频信息
        print("\n" + "-" * 60)
        print("步骤 1: 音频分析")
        print("-" * 60)
        
        audio_duration = self.audio_processor.get_audio_duration(audio_path)
        print(f"音频时长: {self._format_duration(audio_duration)}")
        
        # 估计块数量
        if self.use_streaming:
            chunk_duration = self.config.CHUNK_DURATION
            chunk_overlap = self.config.CHUNK_OVERLAP
            step_duration = chunk_duration - chunk_overlap
            estimated_chunks = max(1, int((audio_duration - chunk_overlap) / step_duration) + 1)
            print(f"预计分块数量: {estimated_chunks} (块大小: {chunk_duration}秒, 重叠: {chunk_overlap}秒)")
        
        # 步骤2: 语音识别
        print("\n" + "-" * 60)
        print("步骤 2: 语音识别")
        print("-" * 60)
        
        if self.use_streaming and audio_duration > self.config.CHUNK_DURATION * 2:
            # 长音频使用流式识别
            transcription_result = self._transcribe_streaming(
                audio_path=str(audio_file),
                language=language
            )
        else:
            # 短音频直接识别
            transcription_result = self.speech_recognizer.recognize(
                audio_path=str(audio_file),
                language=language
            )
        
        transcription_segments = transcription_result["segments"]
        full_text = transcription_result["text"]
        detected_language = transcription_result["language"]
        
        print(f"识别完成，共 {len(transcription_segments)} 个分段")
        print(f"检测语言: {detected_language}")
        print(f"总文本长度: {len(full_text)} 字符")
        
        # 步骤3: 说话人分离
        print("\n" + "-" * 60)
        print("步骤 3: 说话人分离")
        print("-" * 60)
        
        if self.diarization_level == DiarizationLevel.LEVEL_0_DISABLED:
            # 禁用说话人分离
            print("说话人分离已禁用，所有内容标记为 SPEAKER_00")
            for seg in transcription_segments:
                seg["speaker"] = "SPEAKER_00"
                seg["speaker_label"] = 0
            aligned_segments = transcription_segments
            diarization_level_used = DiarizationLevel.LEVEL_0_DISABLED
        else:
            # 使用高级说话人分离
            try:
                diarization_result = self.advanced_diarization.diarize(
                    audio_path=str(audio_file),
                    transcription_segments=transcription_segments,
                    num_speakers=num_speakers,
                    level=self.diarization_level,
                    use_streaming=self.use_streaming
                )
                
                aligned_segments = self.advanced_diarization.align_with_transcription(
                    diarization_result,
                    transcription_segments
                )
                
                diarization_level_used = diarization_result.level_used
                
            except Exception as e:
                print(f"说话人分离失败: {e}")
                print("使用保底方案：所有内容标记为 SPEAKER_00")
                for seg in transcription_segments:
                    seg["speaker"] = "SPEAKER_00"
                    seg["speaker_label"] = 0
                aligned_segments = transcription_segments
                diarization_level_used = DiarizationLevel.LEVEL_0_DISABLED
        
        # 统计说话人信息
        speaker_stats = self._compute_speaker_stats(aligned_segments)
        num_speakers_detected = len(speaker_stats)
        
        print(f"\n说话人分离完成")
        print(f"实际使用等级: {diarization_level_used.value}")
        print(f"检测到说话人数量: {num_speakers_detected}")
        
        for speaker, stats in speaker_stats.items():
            print(f"  - {speaker}: {stats['segments']} 次发言, 共 {self._format_duration(stats['duration'])}")
        
        # 步骤4: NLP处理
        print("\n" + "-" * 60)
        print("步骤 4: NLP处理（关键词、摘要、议题）")
        print("-" * 60)
        
        keywords = None
        summary = None
        topics = None
        
        if full_text.strip():
            # 提取关键词
            print("正在提取关键词...")
            keywords = self.nlp_processor.extract_keywords(full_text)
            
            if keywords:
                print(f"提取到 {len(keywords)} 个关键词")
                print("前5个关键词:")
                for kw in keywords[:5]:
                    print(f"  - {kw['word']} (分数: {kw['score']:.4f}, 出现: {kw['count']}次)")
            
            # 生成摘要
            print("\n正在生成会议摘要...")
            summary = self.nlp_processor.generate_summary(full_text)
            
            if summary and summary.get('summary'):
                print(f"摘要生成完成: {summary['summary_sentence_count']}/{summary['original_sentence_count']} 句话")
                summary_preview = summary['summary'][:150]
                if len(summary['summary']) > 150:
                    summary_preview += "..."
                print(f"摘要预览: {summary_preview}")
            
            # 提取关键议题
            if aligned_segments:
                print("\n正在提取关键议题...")
                topics = self.nlp_processor.extract_key_topics(aligned_segments)
                
                if topics:
                    print(f"提取到 {len(topics)} 个关键议题")
                    for i, topic in enumerate(topics[:3], 1):
                        keywords_str = ", ".join(kw["word"] for kw in topic.get("keywords", [])[:3])
                        print(f"  议题 {i}: {keywords_str} ({topic.get('segment_count', 0)} 个相关分段)")
        
        # 步骤5: 组装结果
        print("\n" + "-" * 60)
        print("步骤 5: 组装会议数据")
        print("-" * 60)
        
        meeting_data = {
            "meeting_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "audio_file": str(audio_file),
            "audio_duration": audio_duration,
            "language": detected_language,
            "num_speakers": num_speakers_detected,
            "diarization_level": diarization_level_used.value,
            "speaker_stats": speaker_stats,
            
            "segments": aligned_segments,
            "full_text": full_text,
            
            "keywords": keywords,
            "summary": summary,
            "topics": topics,
            
            "processing_info": {
                "used_streaming": self.use_streaming,
                "diarization_level_used": diarization_level_used.value,
                "whisper_model": self.config.WHISPER_MODEL
            }
        }
        
        print("会议数据组装完成!")
        
        return meeting_data
    
    def _transcribe_streaming(
        self,
        audio_path: str,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        流式语音识别
        
        Args:
            audio_path: 音频文件路径
            language: 语言
            
        Returns:
            转录结果
        """
        print("使用流式处理模式进行语音识别...")
        
        # 切分音频
        chunks = self.streaming_processor.chunk_audio_file(audio_path)
        
        if not chunks:
            # 切分失败，回退到普通识别
            print("音频切分失败，回退到普通识别模式...")
            return self.speech_recognizer.recognize(audio_path, language)
        
        total_chunks = len(chunks)
        all_transcriptions = []
        chunk_count = 0
        
        # 确保模型已加载
        _ = self.speech_recognizer.model
        
        # 处理每个块
        for chunk in chunks:
            chunk_count += 1
            
            # 更新进度
            if self._progress_callback:
                progress = StreamingProgress(
                    total_chunks=total_chunks,
                    processed_chunks=chunk_count - 1,
                    current_chunk_index=chunk_count - 1,
                    progress_percent=(chunk_count - 1) / total_chunks * 100,
                    status="transcribing"
                )
                self._progress_callback(progress)
            
            print(f"  处理块 {chunk_count}/{total_chunks} (时间: {chunk.start_time:.1f}s - {chunk.end_time:.1f}s)")
            
            if chunk.audio_data is not None:
                # 识别内存中的音频
                transcription = self._transcribe_chunk(
                    chunk.audio_data,
                    chunk.sample_rate,
                    language,
                    chunk.start_time
                )
                all_transcriptions.append(transcription)
        
        # 合并所有转录结果
        merged_result = self._merge_transcriptions(all_transcriptions)
        
        print(f"流式识别完成，共处理 {len(chunks)} 个块")
        
        return merged_result
    
    def _transcribe_chunk(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        language: Optional[str],
        time_offset: float = 0.0
    ) -> Dict[str, Any]:
        """
        转录单个音频块
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
            language: 语言
            time_offset: 时间偏移（用于调整时间戳）
            
        Returns:
            转录结果
        """
        import whisper
        import torch
        
        model = self.speech_recognizer.model
        
        # 确保音频是float32
        audio = audio_data.astype(np.float32)
        
        # 重采样到16kHz
        if sample_rate != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
        
        # 转录参数
        transcribe_kwargs = {"task": "transcribe", "verbose": False}
        if language:
            transcribe_kwargs["language"] = language
        elif self.config.WHISPER_LANGUAGE:
            transcribe_kwargs["language"] = self.config.WHISPER_LANGUAGE
        
        # 执行识别
        result = model.transcribe(audio, **transcribe_kwargs)
        
        # 调整时间戳
        segments = []
        for seg in result.get("segments", []):
            adjusted_seg = seg.copy()
            adjusted_seg["start"] = time_offset + seg.get("start", 0)
            adjusted_seg["end"] = time_offset + seg.get("end", 0)
            adjusted_seg["chunk_offset"] = time_offset
            segments.append(adjusted_seg)
        
        return {
            "text": result.get("text", ""),
            "language": result.get("language"),
            "segments": segments,
            "chunk_offset": time_offset
        }
    
    def _merge_transcriptions(
        self,
        transcriptions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        合并多个转录结果
        
        Args:
            transcriptions: 转录结果列表
            
        Returns:
            合并后的结果
        """
        if not transcriptions:
            return {"text": "", "language": None, "segments": []}
        
        # 合并文本
        full_text_parts = []
        all_segments = []
        language = None
        
        for trans in transcriptions:
            if language is None and trans.get("language"):
                language = trans["language"]
            
            if trans.get("text"):
                full_text_parts.append(trans["text"])
            
            all_segments.extend(trans.get("segments", []))
        
        # 按时间排序
        all_segments.sort(key=lambda x: x.get("start", 0))
        
        # 重新分配segment ID
        for i, seg in enumerate(all_segments):
            seg["id"] = i
        
        return {
            "text": " ".join(full_text_parts),
            "language": language,
            "segments": all_segments,
            "chunk_count": len(transcriptions)
        }
    
    def _compute_speaker_stats(
        self,
        segments: List[Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """计算说话人统计信息"""
        from collections import defaultdict
        
        stats = defaultdict(lambda: {"duration": 0.0, "segments": 0, "words": 0})
        
        for seg in segments:
            speaker = seg.get("speaker", "UNKNOWN")
            
            # 时长
            start = seg.get("start", 0)
            end = seg.get("end", 0)
            stats[speaker]["duration"] += (end - start)
            
            # 分段数
            stats[speaker]["segments"] += 1
            
            # 词数
            text = seg.get("text", "")
            if text:
                has_chinese = any('\u4e00' <= c <= '\u9fff' for c in text)
                if has_chinese:
                    word_count = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
                else:
                    word_count = len(text.split())
                stats[speaker]["words"] += word_count
        
        return dict(stats)
    
    def generate_output(
        self,
        meeting_data: Dict[str, Any],
        output_path: Optional[str] = None,
        output_format: str = "markdown"
    ) -> Dict[str, str]:
        """
        生成输出文件
        
        Args:
            meeting_data: 会议数据
            output_path: 输出路径
            output_format: 输出格式
            
        Returns:
            输出文件路径字典
        """
        print("\n" + "-" * 60)
        print("步骤 6: 生成输出文件")
        print("-" * 60)
        
        result = {}
        
        if output_format in ["markdown", "both"]:
            md_result = self.output_generator.generate(
                meeting_data=meeting_data,
                output_format="markdown",
                output_path=output_path
            )
            result.update(md_result)
        
        if output_format in ["json", "both"]:
            json_result = self.output_generator.generate(
                meeting_data=meeting_data,
                output_format="json",
                output_path=output_path
            )
            result.update(json_result)
        
        if output_format == "html":
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"meeting_minutes_{timestamp}"
                output_path = os.path.join(self.config.OUTPUT_DIR, filename)
            
            html_path = f"{output_path}.html"
            self.output_generator.generate_html(meeting_data, html_path)
            result["html"] = html_path
        
        print("\n" + "=" * 60)
        print("处理完成!")
        print("=" * 60)
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        if result:
            print("\n生成的文件:")
            for fmt, path in result.items():
                print(f"  - [{fmt.upper()}] {path}")
        
        return result
    
    def run(
        self,
        audio_path: str,
        output_path: Optional[str] = None,
        output_format: str = "markdown",
        language: Optional[str] = None,
        num_speakers: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        完整运行流程
        
        Args:
            audio_path: 音频文件路径
            output_path: 输出路径
            output_format: 输出格式
            language: 语言
            num_speakers: 说话人数量
            
        Returns:
            包含会议数据和输出路径的结果
        """
        # 处理音频
        meeting_data = self.process_audio(
            audio_path=audio_path,
            language=language,
            num_speakers=num_speakers
        )
        
        # 生成输出
        output_files = self.generate_output(
            meeting_data=meeting_data,
            output_path=output_path,
            output_format=output_format
        )
        
        return {
            "meeting_data": meeting_data,
            "output_files": output_files
        }
    
    def _format_duration(self, seconds: float) -> str:
        """格式化时长"""
        if seconds < 60:
            return f"{seconds:.1f}秒"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}分钟"
        else:
            hours = seconds / 3600
            return f"{hours:.2f}小时"


def run_api_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """启动API服务器"""
    from api_server import run_server
    run_server(host=host, port=port, reload=reload)


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description="智能会议记录生成器 v2.0 - 自动将音频转换为结构化会议记录",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本用法
  python main.py --input meeting.wav
  
  # 使用流式处理（长音频推荐）
  python main.py --input long_meeting.mp3 --streaming
  
  # 指定说话人分离等级
  python main.py --input meeting.wav --diarization-level whisper
  
  # 禁用说话人分离
  python main.py --input meeting.wav --diarization-level disabled
  
  # 启动API服务
  python main.py --api
  python main.py --api --host 0.0.0.0 --port 8000
  
  # 完整参数示例
  python main.py --input meeting.mp3 \
                 --output ./output/meeting_2024 \
                 --format both \
                 --language zh \
                 --num-speakers 3 \
                 --model small \
                 --streaming \
                 --diarization-level whisper
        """
    )
    
    # 模式选择
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--api",
        action="store_true",
        help="启动API服务模式"
    )
    
    # API服务参数
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="API服务绑定地址 (默认: 0.0.0.0)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="API服务端口 (默认: 8000) - 同时支持HTTP和WebSocket"
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="启用自动重载（开发模式）"
    )
    
    # v3.0 WebSocket演示
    parser.add_argument(
        "--demo",
        action="store_true",
        help="启动后打开WebSocket实时转录演示页面"
    )
    
    # 音频处理参数
    parser.add_argument(
        "--input", "-i",
        default=None,
        help="输入音频文件路径（支持wav、mp3、m4a、flac、ogg等格式）"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="输出文件路径（不含扩展名）"
    )
    parser.add_argument(
        "--format", "-f",
        choices=["markdown", "json", "html", "both"],
        default="markdown",
        help="输出格式 (默认: markdown)"
    )
    parser.add_argument(
        "--language", "-l",
        default=None,
        help="指定语言代码（如zh=中文, en=英文），不指定则自动检测"
    )
    parser.add_argument(
        "--num-speakers", "-n",
        type=int,
        default=None,
        help="指定说话人数量，不指定则自动检测"
    )
    
    # Whisper模型
    parser.add_argument(
        "--model", "-m",
        choices=["tiny", "base", "small", "medium", "large"],
        default="base",
        help="Whisper模型大小 (默认: base)"
    )
    
    # 流式处理
    parser.add_argument(
        "--streaming", "-s",
        action="store_true",
        help="启用流式处理（长音频推荐，内存更友好）"
    )
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="禁用流式处理"
    )
    
    # 说话人分离等级
    parser.add_argument(
        "--diarization-level", "-d",
        choices=["disabled", "simple", "mfcc", "whisper", "pyannote"],
        default="whisper",
        help="说话人分离等级 (默认: whisper)\n"
             "  disabled: 禁用分离\n"
             "  simple: 简单模式（保底）\n"
             "  mfcc: MFCC特征 + 聚类\n"
             "  whisper: Whisper特征 + 聚类（推荐）\n"
             "  pyannote: 专业模型（需要HuggingFace Token）"
    )
    
    # 解析参数
    args = parser.parse_args()
    
    # 处理模式
    if args.api:
        # API服务模式
        print("=" * 70)
        print("智能会议记录生成器 API 服务 v3.0")
        print("=" * 70)
        print(f"服务地址: http://{args.host}:{args.port}")
        print(f"API文档: http://{args.host}:{args.port}/docs")
        print(f"交互式文档: http://{args.host}:{args.port}/redoc")
        print()
        print("v3.0 新增功能:")
        print("  ✓ 信号量限流 (GPU: 2个任务, CPU: 4个任务)")
        print("  ✓ WebSocket实时转录 (边说边出字幕)")
        print("  ✓ VAD语音活动检测 (能量基 + Silero模型)")
        print("  ✓ WebSocket端点: /ws/realtime/{session_id}")
        print()
        if args.demo:
            print(f"演示页面: http://localhost:{args.port}/static/realtime_demo.html")
        print("=" * 70)
        
        # 启动服务
        run_api_server(
            host=args.host,
            port=args.port,
            reload=args.reload
        )
        return
    
    # 命令行处理模式
    if not args.input:
        parser.print_help()
        print("\n错误: 请指定输入音频文件 (--input) 或启动API服务 (--api)")
        sys.exit(1)
    
    # 检查输入文件
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 输入文件不存在: {args.input}")
        sys.exit(1)
    
    # 检查文件格式
    supported_formats = ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.wma']
    if input_path.suffix.lower() not in supported_formats:
        print(f"警告: 文件格式 {input_path.suffix} 可能不被支持")
        print(f"支持的格式: {', '.join(supported_formats)}")
    
    # 确定流式处理
    use_streaming = args.streaming
    if args.no_streaming:
        use_streaming = False
    
    # 确定说话人分离等级
    diarization_level_map = {
        "disabled": DiarizationLevel.LEVEL_0_DISABLED,
        "simple": DiarizationLevel.LEVEL_1_SIMPLE,
        "mfcc": DiarizationLevel.LEVEL_2_MFCC,
        "whisper": DiarizationLevel.LEVEL_3_WHISPER,
        "pyannote": DiarizationLevel.LEVEL_4_PYANNOTE,
    }
    diarization_level = diarization_level_map.get(
        args.diarization_level,
        DiarizationLevel.LEVEL_3_WHISPER
    )
    
    # 更新配置
    config = Config()
    config.WHISPER_MODEL = args.model
    
    # 创建生成器并运行
    try:
        generator = MeetingMinutesGeneratorV2(
            config=config,
            use_streaming=use_streaming,
            diarization_level=diarization_level
        )
        
        result = generator.run(
            audio_path=str(input_path),
            output_path=args.output,
            output_format=args.format,
            language=args.language,
            num_speakers=args.num_speakers
        )
        
        # 输出总结
        print("\n" + "=" * 60)
        print("任务完成!")
        print("=" * 60)
        
        meeting_data = result.get("meeting_data", {})
        if meeting_data:
            print(f"\n处理信息:")
            print(f"  - 音频时长: {generator._format_duration(meeting_data.get('audio_duration', 0))}")
            print(f"  - 检测语言: {meeting_data.get('language', '未知')}")
            print(f"  - 说话人数量: {meeting_data.get('num_speakers', 0)}")
            print(f"  - 分离等级: {meeting_data.get('diarization_level', '未知')}")
        
        if result.get("output_files"):
            print(f"\n输出文件:")
            for fmt, path in result["output_files"].items():
                print(f"  - {fmt.upper()}: {path}")
        
        # 提示信息
        print("\n提示:")
        print("  - 要使用pyannote专业说话人分离，请设置HuggingFace访问令牌")
        print("  - 令牌获取: https://huggingface.co/settings/tokens")
        print("  - 接受协议: https://huggingface.co/pyannote/speaker-diarization-3.1")
        print("  - 设置环境变量: $env:PYANNOTE_AUTH_TOKEN='your_token' (Windows PowerShell)")
        
    except KeyboardInterrupt:
        print("\n\n用户中断操作")
        sys.exit(0)
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
