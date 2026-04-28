#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能会议记录生成器
Smart Meeting Minutes Generator

功能：
1. 音频文件语音识别（使用Whisper）
2. 说话人分离（使用pyannote.audio或简化模式）
3. 关键词提取和会议摘要生成
4. 输出结构化会议记录（Markdown/JSON/HTML）
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from modules import (
    AudioProcessor,
    SpeechRecognizer,
    SpeakerDiarization,
    NLPProcessor,
    OutputGenerator
)


class MeetingMinutesGenerator:
    """会议记录生成器主类"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.config.ensure_directories()
        
        # 初始化各模块
        print("正在初始化各模块...")
        self.audio_processor = AudioProcessor(self.config)
        self.speech_recognizer = SpeechRecognizer(self.config)
        self.speaker_diarization = SpeakerDiarization(self.config)
        self.nlp_processor = NLPProcessor(self.config)
        self.output_generator = OutputGenerator(self.config)
        print("所有模块初始化完成!\n")
    
    def process_audio(
        self,
        audio_path: str,
        language: Optional[str] = None,
        num_speakers: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        处理音频文件，生成完整的会议数据
        
        Args:
            audio_path: 音频文件路径
            language: 指定语言（如'zh'、'en'），None则自动检测
            num_speakers: 指定说话人数量，None则自动检测
            
        Returns:
            完整的会议数据字典
        """
        print("=" * 60)
        print("智能会议记录生成器")
        print("=" * 60)
        print(f"处理开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"音频文件: {audio_path}")
        
        # 检查文件是否存在
        audio_file = Path(audio_path)
        if not audio_file.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 获取音频信息
        print("\n" + "-" * 60)
        print("步骤 1: 音频预处理")
        print("-" * 60)
        
        audio_duration = self.audio_processor.get_audio_duration(audio_path)
        print(f"音频时长: {self._format_duration(audio_duration)}")
        
        # 步骤2: 语音识别
        print("\n" + "-" * 60)
        print("步骤 2: 语音识别")
        print("-" * 60)
        
        transcription_result = self.speech_recognizer.recognize(
            audio_path=audio_path,
            language=language
        )
        
        transcription_text = transcription_result["text"]
        transcription_segments = transcription_result["segments"]
        detected_language = transcription_result["language"]
        
        print(f"识别完成，共 {len(transcription_segments)} 个分段")
        print(f"检测语言: {detected_language}")
        print(f"总文本长度: {len(transcription_text)} 字符")
        
        if len(transcription_text) < 10:
            print("警告: 识别到的文本过短，可能音频质量不佳或静音过多")
        
        # 步骤3: 说话人分离
        print("\n" + "-" * 60)
        print("步骤 3: 说话人分离")
        print("-" * 60)
        
        # 临时更新说话人数量配置
        original_num_speakers = self.config.NUM_SPEAKERS
        if num_speakers is not None:
            self.config.NUM_SPEAKERS = num_speakers
        
        try:
            diarization_segments = self.speaker_diarization.diarize(audio_path)
            print(f"检测到 {len(diarization_segments)} 个说话人分段")
            
            # 获取唯一说话人数量
            unique_speakers = set(s["speaker"] for s in diarization_segments)
            print(f"检测到 {len(unique_speakers)} 个不同的说话人")
            
        except Exception as e:
            print(f"说话人分离失败: {e}")
            print("将使用基于分段的简单说话人标记...")
            # 创建简单的说话人标记
            diarization_segments = []
            for i, seg in enumerate(transcription_segments):
                diarization_segments.append({
                    "speaker": f"SPEAKER_{(i % 2):02d}",
                    "start": seg["start"],
                    "end": seg["end"]
                })
        
        # 恢复原始配置
        self.config.NUM_SPEAKERS = original_num_speakers
        
        # 步骤4: 对齐说话人和识别结果
        print("\n" + "-" * 60)
        print("步骤 4: 对齐说话人分离和语音识别结果")
        print("-" * 60)
        
        aligned_segments = self.speaker_diarization.align_with_transcription(
            diarization_segments=diarization_segments,
            transcription_segments=transcription_segments
        )
        
        print(f"对齐完成，共 {len(aligned_segments)} 个分段")
        
        # 统计各说话人的发言时间
        speaker_stats = {}
        for seg in aligned_segments:
            speaker = seg["speaker"]
            duration = seg["end"] - seg["start"]
            if speaker not in speaker_stats:
                speaker_stats[speaker] = {"duration": 0, "segments": 0}
            speaker_stats[speaker]["duration"] += duration
            speaker_stats[speaker]["segments"] += 1
        
        print("\n说话人统计:")
        for speaker, stats in speaker_stats.items():
            print(f"  - {speaker}: {stats['segments']} 次发言, 共 {self._format_duration(stats['duration'])}")
        
        # 步骤5: NLP处理
        print("\n" + "-" * 60)
        print("步骤 5: NLP处理（关键词提取、摘要生成）")
        print("-" * 60)
        
        # 提取所有文本
        full_text = " ".join(seg["text"] for seg in aligned_segments if seg["text"].strip())
        
        # 提取关键词
        print("正在提取关键词...")
        keywords = self.nlp_processor.extract_keywords(
            text=full_text,
            top_n=self.config.KEYWORD_TOP_N
        )
        
        print(f"提取到 {len(keywords)} 个关键词")
        if keywords:
            print("前10个关键词:")
            for kw in keywords[:10]:
                print(f"  - {kw['word']} (分数: {kw['score']:.4f}, 出现: {kw['count']}次)")
        
        # 生成摘要
        print("\n正在生成会议摘要...")
        summary = self.nlp_processor.generate_summary(
            text=full_text,
            max_sentences=self.config.SUMMARY_MAX_SENTENCES
        )
        
        print(f"摘要生成完成: {summary['summary_sentence_count']}/{summary['original_sentence_count']} 句话")
        if summary['summary']:
            print(f"\n摘要预览:")
            print(f"  {summary['summary'][:200]}..." if len(summary['summary']) > 200 else f"  {summary['summary']}")
        
        # 提取关键议题
        print("\n正在提取关键议题...")
        topics = self.nlp_processor.extract_key_topics(
            segments=aligned_segments,
            num_topics=5
        )
        
        print(f"提取到 {len(topics)} 个关键议题")
        for i, topic in enumerate(topics, 1):
            keywords_str = ", ".join(kw["word"] for kw in topic.get("keywords", [])[:3])
            print(f"  议题 {i}: {keywords_str} ({topic.get('segment_count', 0)} 个相关分段)")
        
        # 步骤6: 组装完整数据
        print("\n" + "-" * 60)
        print("步骤 6: 组装会议数据")
        print("-" * 60)
        
        meeting_data = {
            "meeting_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "audio_file": str(audio_file),
            "audio_duration": audio_duration,
            "language": detected_language,
            "num_speakers": len(unique_speakers) if 'unique_speakers' in locals() else 0,
            "speaker_stats": speaker_stats,
            
            "segments": aligned_segments,
            "full_text": full_text,
            
            "keywords": keywords,
            "summary": summary,
            "topics": topics,
            
            "transcription_result": transcription_result,
            "diarization_segments": diarization_segments
        }
        
        print("会议数据组装完成!")
        
        return meeting_data
    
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
            output_path: 输出路径（不含扩展名）
            output_format: 输出格式: "markdown", "json", "html", "both" (markdown+json)
            
        Returns:
            生成的文件路径字典
        """
        print("\n" + "-" * 60)
        print("步骤 7: 生成输出文件")
        print("-" * 60)
        
        result = {}
        
        # 生成Markdown
        if output_format in ["markdown", "both"]:
            md_path = self.output_generator.generate(
                meeting_data=meeting_data,
                output_format="markdown",
                output_path=output_path
            )
            result.update(md_path)
        
        # 生成JSON
        if output_format in ["json", "both"]:
            json_path = self.output_generator.generate(
                meeting_data=meeting_data,
                output_format="json",
                output_path=output_path
            )
            result.update(json_path)
        
        # 生成HTML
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


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description="智能会议记录生成器 - 自动将音频转换为结构化会议记录",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本用法
  python main.py --input meeting.wav
  
  # 指定输出格式和路径
  python main.py --input meeting.mp3 --output ./output/meeting_2024 --format both
  
  # 指定语言和说话人数量
  python main.py --input meeting.wav --language zh --num-speakers 3
  
  # 生成HTML格式
  python main.py --input meeting.wav --format html
        """
    )
    
    # 必需参数
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="输入音频文件路径（支持wav、mp3、m4a、flac、ogg等格式）"
    )
    
    # 输出参数
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="输出文件路径（不含扩展名），默认为outputs/meeting_minutes_时间戳"
    )
    
    parser.add_argument(
        "--format", "-f",
        choices=["markdown", "json", "html", "both"],
        default="markdown",
        help="输出格式: markdown(默认), json, html, both(markdown+json)"
    )
    
    # 识别参数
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
    
    # Whisper模型选择
    parser.add_argument(
        "--model", "-m",
        choices=["tiny", "base", "small", "medium", "large"],
        default="base",
        help="Whisper模型大小: tiny(最快,最低质量), base(默认), small, medium, large(最慢,最高质量)"
    )
    
    # 解析参数
    args = parser.parse_args()
    
    # 更新配置
    config = Config()
    config.WHISPER_MODEL = args.model
    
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
    
    # 创建生成器并运行
    try:
        generator = MeetingMinutesGenerator(config)
        
        result = generator.run(
            audio_path=str(input_path),
            output_path=args.output,
            output_format=args.format,
            language=args.language,
            num_speakers=args.num_speakers
        )
        
        print("\n" + "=" * 60)
        print("任务完成!")
        print("=" * 60)
        
        if result["output_files"]:
            print("\n输出文件:")
            for fmt, path in result["output_files"].items():
                print(f"  - {fmt.upper()}: {path}")
        
        print("\n提示:")
        print("  - 如果使用pyannote.audio进行说话人分离，需要设置HuggingFace访问令牌")
        print("  - 令牌获取: https://huggingface.co/settings/tokens")
        print("  - 设置环境变量: export PYANNOTE_AUTH_TOKEN='your_token'")
        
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
