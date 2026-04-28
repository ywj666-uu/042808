import os
from typing import Optional, List, Dict, Any
from pathlib import Path

import whisper
import torch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class SpeechRecognizer:
    """语音识别模块，使用OpenAI Whisper"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """加载Whisper模型"""
        print(f"正在加载Whisper模型: {self.config.WHISPER_MODEL}...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {device}")
        
        self.model = whisper.load_model(
            name=self.config.WHISPER_MODEL,
            device=device
        )
        print("Whisper模型加载完成!")
    
    def recognize(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        """
        对音频文件进行语音识别
        
        Args:
            audio_path: 音频文件路径
            language: 指定语言，为None则自动检测
            
        Returns:
            包含识别结果的字典，包含:
            - text: 完整文本
            - segments: 分段识别结果（带时间戳）
            - language: 检测到的语言
        """
        if self.model is None:
            self._load_model()
        
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        # 设置识别参数
        transcribe_kwargs = {
            "task": "transcribe",
            "verbose": False
        }
        
        # 如果指定了语言
        if language or self.config.WHISPER_LANGUAGE:
            transcribe_kwargs["language"] = language or self.config.WHISPER_LANGUAGE
        
        # 执行识别
        print(f"正在识别音频: {audio_path}...")
        result = self.model.transcribe(str(audio_path), **transcribe_kwargs)
        
        # 处理结果
        processed_result = {
            "text": result.get("text", ""),
            "language": result.get("language", self.config.WHISPER_LANGUAGE),
            "segments": []
        }
        
        # 处理分段结果
        for segment in result.get("segments", []):
            processed_segment = {
                "id": segment.get("id"),
                "start": segment.get("start"),
                "end": segment.get("end"),
                "text": segment.get("text", "").strip(),
                "tokens": segment.get("tokens", []),
                "avg_logprob": segment.get("avg_logprob"),
                "compression_ratio": segment.get("compression_ratio"),
                "no_speech_prob": segment.get("no_speech_prob")
            }
            processed_result["segments"].append(processed_segment)
        
        print(f"识别完成，共 {len(processed_result['segments'])} 个分段")
        print(f"检测到的语言: {processed_result['language']}")
        
        return processed_result
    
    def recognize_with_timestamps(self, audio_path: str) -> List[Dict[str, Any]]:
        """
        获取带详细时间戳的识别结果
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            分段列表，每个分段包含时间戳和文本
        """
        result = self.recognize(audio_path)
        return result["segments"]
    
    def get_word_timestamps(self, audio_path: str) -> List[Dict[str, Any]]:
        """
        获取词级别的时间戳（需要使用支持词级时间戳的模型）
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            词级别时间戳列表
        """
        # Whisper的word_timestamps需要额外处理
        # 这里使用segment级别的近似
        segments = self.recognize_with_timestamps(audio_path)
        
        word_timestamps = []
        for segment in segments:
            # 简单地将文本按空格或标点分割
            # 注意：这不是真正的词级时间戳，只是近似
            words = self._split_text_to_words(segment["text"])
            if not words:
                continue
            
            # 计算每个词的近似时间
            duration = segment["end"] - segment["start"]
            avg_duration_per_word = duration / len(words)
            
            for i, word in enumerate(words):
                word_start = segment["start"] + i * avg_duration_per_word
                word_end = word_start + avg_duration_per_word
                
                word_timestamps.append({
                    "word": word,
                    "start": word_start,
                    "end": word_end,
                    "segment_id": segment["id"]
                })
        
        return word_timestamps
    
    def _split_text_to_words(self, text: str) -> List[str]:
        """
        将文本分割为词
        
        Args:
            text: 输入文本
            
        Returns:
            词列表
        """
        import re
        
        # 移除标点符号
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # 分割为词
        # 对于中文，这里简单地按字符分割（实际应该使用分词工具）
        # 但为了保持模块独立性，这里只做简单分割
        words = []
        
        # 检查是否包含中文字符
        has_chinese = any('\u4e00' <= c <= '\u9fff' for c in text)
        
        if has_chinese:
            # 中文：按字符分割，但跳过空格
            words = [c for c in text if c.strip()]
        else:
            # 英文：按空格分割
            words = text.split()
        
        return [w for w in words if w.strip()]
    
    def detect_language(self, audio_path: str) -> str:
        """
        检测音频的语言
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            检测到的语言代码
        """
        if self.model is None:
            self._load_model()
        
        # 加载音频
        audio = whisper.load_audio(str(audio_path))
        audio = whisper.pad_or_trim(audio)
        
        # 制作梅尔频谱图
        mel = whisper.log_mel_spectrogram(audio).to(self.model.device)
        
        # 检测语言
        _, probs = self.model.detect_language(mel)
        detected_language = max(probs, key=probs.get)
        
        return detected_language
