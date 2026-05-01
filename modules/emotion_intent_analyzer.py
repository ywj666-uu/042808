#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模态情绪与意图感知模块

核心功能：
1. 声学情绪分析：语速、音调、能量、停顿等声学特征
2. 文本情感分析：基于语义的情绪识别
3. 多模态融合：结合声学和文本特征
4. 意图识别：识别发言意图（同意、反对、疑问、提议等）
5. 实时追踪：参会者情绪波动追踪

情绪类型：
- 正面：自信、愉悦、兴奋、肯定
- 负面：焦虑、犹豫、愤怒、怀疑、无奈
- 中性：平静、陈述、说明

意图类型：
- 同意/确认
- 反对/质疑
- 疑问/询问
- 提议/建议
- 承诺/保证
- 请求/需求
- 陈述/说明
"""

import os
import sys
import re
import math
import json
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import defaultdict, deque

# 尝试导入numpy和scipy
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("警告: numpy未安装，声学分析功能将受限")

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    print("警告: librosa未安装，高级声学特征提取将受限")


# ==================== 枚举定义 ====================

class EmotionCategory(str, Enum):
    """情绪类别"""
    # 正面情绪
    CONFIDENT = "confident"      # 自信
    HAPPY = "happy"              # 愉悦
    EXCITED = "excited"          # 兴奋
    SURE = "sure"                # 肯定
    
    # 负面情绪
    ANXIOUS = "anxious"          # 焦虑
    HESITANT = "hesitant"        # 犹豫
    ANGRY = "angry"              # 愤怒
    DOUBTFUL = "doubtful"        # 怀疑
    HELPLESS = "helpless"        # 无奈
    
    # 中性情绪
    NEUTRAL = "neutral"          # 中性
    CALM = "calm"                # 平静
    STATING = "stating"          # 陈述


class IntentCategory(str, Enum):
    """意图类别"""
    AGREE = "agree"              # 同意/确认
    DISAGREE = "disagree"        # 反对/质疑
    QUESTION = "question"        # 疑问/询问
    PROPOSAL = "proposal"        # 提议/建议
    PROMISE = "promise"          # 承诺/保证
    REQUEST = "request"          # 请求/需求
    STATEMENT = "statement"      # 陈述/说明
    UNCERTAIN = "uncertain"      # 不确定


# ==================== 数据结构 ====================

@dataclass
class AcousticFeatures:
    """声学特征"""
    # 语速特征
    speech_rate: float = 0.0      # 语速（音节/秒）
    pause_count: int = 0          # 停顿次数
    avg_pause_duration: float = 0.0  # 平均停顿时长（秒）
    long_pause_count: int = 0     # 长停顿次数（>0.5秒）
    
    # 音调特征
    avg_pitch: float = 0.0        # 平均基频（Hz）
    pitch_range: float = 0.0      # 音调范围
    pitch_std: float = 0.0        # 音调标准差
    pitch_variability: float = 0.0  # 音调变化率
    
    # 能量特征
    avg_energy: float = 0.0       # 平均能量
    energy_range: float = 0.0     # 能量范围
    energy_std: float = 0.0       # 能量标准差
    peak_energy_ratio: float = 0.0  # 峰值能量比
    
    # 频谱特征
    spectral_centroid: float = 0.0  # 频谱质心
    spectral_bandwidth: float = 0.0  # 频谱带宽
    spectral_flux: float = 0.0      # 频谱通量
    
    # 语音质量
    jitter: float = 0.0          # 基频抖动（声音稳定性）
    shimmer: float = 0.0         # 振幅抖动
    
    # 计算特征
    speech_rate_ratio: float = 1.0   # 语速相对比（与基准相比）
    pitch_stability: float = 1.0     # 音调稳定性


@dataclass
class TextEmotionResult:
    """文本情感分析结果"""
    # 基础情感
    positive_score: float = 0.0     # 正面情感分数
    negative_score: float = 0.0     # 负面情感分数
    neutral_score: float = 0.0      # 中性情感分数
    
    # 具体情绪
    dominant_emotion: EmotionCategory = EmotionCategory.NEUTRAL
    emotion_scores: Dict[str, float] = field(default_factory=dict)
    
    # 情绪强度
    intensity: float = 0.5           # 情绪强度（0-1）
    
    # 情感词
    positive_words: List[str] = field(default_factory=list)
    negative_words: List[str] = field(default_factory=list)
    
    # 语气词
    modal_particles: List[str] = field(default_factory=list)  # 语气词（吧、啊、呢、吗等）


@dataclass
class IntentResult:
    """意图识别结果"""
    primary_intent: IntentCategory = IntentCategory.STATEMENT
    secondary_intent: Optional[IntentCategory] = None
    
    intent_scores: Dict[str, float] = field(default_factory=dict)
    
    confidence: float = 0.0          # 置信度
    
    # 支持证据
    evidence_phrases: List[str] = field(default_factory=list)  # 支持该意图的短语
    question_words: List[str] = field(default_factory=list)    # 疑问词
    modal_verbs: List[str] = field(default_factory=list)       # 情态动词


@dataclass
class MultiModalEmotionResult:
    """多模态情绪分析结果"""
    # 时间信息
    segment_id: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    
    # 说话人
    speaker: str = "UNKNOWN"
    
    # 各模态结果
    acoustic_features: Optional[AcousticFeatures] = None
    text_emotion: Optional[TextEmotionResult] = None
    intent_result: Optional[IntentResult] = None
    
    # 融合结果
    final_emotion: EmotionCategory = EmotionCategory.NEUTRAL
    final_intent: IntentCategory = IntentCategory.STATEMENT
    
    emotion_confidence: float = 0.5
    intent_confidence: float = 0.5
    
    # 综合评估
    is_anxious: bool = False           # 是否焦虑
    is_hesitant: bool = False          # 是否犹豫
    is_confident: bool = False         # 是否自信
    is_promising: bool = False         # 是否有承诺
    
    # 风险标记
    risk_flags: List[str] = field(default_factory=list)  # 风险标记（如"高焦虑"、"犹豫"）
    attention_required: bool = False   # 需要主持人关注


@dataclass
class SpeakerEmotionProfile:
    """参会者情绪画像"""
    speaker: str = ""
    
    # 情绪统计
    emotion_distribution: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    intent_distribution: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    
    # 情绪趋势
    emotion_trend: List[Dict[str, Any]] = field(default_factory=list)  # 时间序列情绪
    
    # 风险统计
    anxious_count: int = 0
    hesitant_count: int = 0
    confident_count: int = 0
    promise_count: int = 0
    
    # 声学特征基线
    baseline_acoustics: Optional[AcousticFeatures] = None
    
    # 综合评分
    anxiety_level: float = 0.0         # 焦虑程度（0-1）
    confidence_level: float = 0.5      # 自信程度（0-1）
    engagement_level: float = 0.5      # 参与程度（0-1）


@dataclass
class MeetingEmotionSummary:
    """会议情绪摘要"""
    meeting_id: str = ""
    
    # 整体情绪分布
    overall_emotion: EmotionCategory = EmotionCategory.NEUTRAL
    emotion_distribution: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    
    # 意图分布
    intent_distribution: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    
    # 参会者画像
    speaker_profiles: Dict[str, SpeakerEmotionProfile] = field(default_factory=dict)
    
    # 关键情绪时刻
    critical_moments: List[Dict[str, Any]] = field(default_factory=list)
    
    # 风险评估
    risk_assessment: Dict[str, Any] = field(default_factory=dict)
    
    # 主持人建议
    host_suggestions: List[str] = field(default_factory=list)


# ==================== 情感词典 ====================

CHINESE_EMOTION_LEXICON = {
    # 正面情感词
    "positive": {
        "很好": 0.9, "不错": 0.7, "可以": 0.6, "行": 0.6,
        "好的": 0.8, "没问题": 0.8, "同意": 0.8, "赞成": 0.9,
        "支持": 0.8, "认可": 0.8, "满意": 0.8, "高兴": 0.9,
        "开心": 0.9, "兴奋": 0.9, "期待": 0.7, "有信心": 0.9,
        "自信": 0.9, "肯定": 0.8, "确定": 0.8, "一定": 0.8,
        "必须": 0.7, "绝对": 0.9, "完全": 0.7, "确实": 0.7,
        "优秀": 0.9, "出色": 0.9, "精彩": 0.9, "完美": 0.9,
        "棒": 0.8, "赞": 0.9, "牛": 0.7, "厉害": 0.8,
        "保证": 0.7, "承诺": 0.7, "确保": 0.7, "一定做到": 0.9,
    },
    
    # 负面情感词
    "negative": {
        "不好": 0.8, "不行": 0.8, "可能不行": 0.6, "有点问题": 0.5,
        "问题": 0.5, "困难": 0.6, "麻烦": 0.6, "担忧": 0.7,
        "担心": 0.7, "焦虑": 0.8, "紧张": 0.7, "压力": 0.6,
        "犹豫": 0.7, "迟疑": 0.7, "纠结": 0.7, "不确定": 0.6,
        "可能": 0.4, "也许": 0.4, "大概": 0.4, "差不多": 0.4,
        "应该吧": 0.3, "可能吧": 0.3, "尽量": 0.4, "努力": 0.3,
        "试试": 0.4, "看看": 0.3, "考虑": 0.4, "研究": 0.4,
        "讨论": 0.3, "沟通": 0.3, "协调": 0.3, "协商": 0.3,
        "生气": 0.9, "愤怒": 0.9, "不满": 0.7, "失望": 0.7,
        "遗憾": 0.6, "可惜": 0.6, "难过": 0.7, "伤心": 0.8,
    },
    
    # 疑问词
    "question_words": {
        "什么": 0.8, "怎么": 0.8, "为什么": 0.9, "谁": 0.7,
        "哪里": 0.7, "哪": 0.7, "多少": 0.7, "几": 0.6,
        "何时": 0.7, "时候": 0.5, "吗": 0.6, "呢": 0.4,
        "吧": 0.3, "啊": 0.2, "呀": 0.3, "呗": 0.3,
        "能否": 0.7, "是否": 0.7, "有没有": 0.7, "是不是": 0.7,
        "能不能": 0.7, "可以吗": 0.7, "行吗": 0.7, "好吗": 0.6,
    },
    
    # 情态动词
    "modal_verbs": {
        "会": 0.5, "能": 0.6, "可以": 0.6, "可能": 0.4,
        "应该": 0.6, "应当": 0.7, "必须": 0.9, "需要": 0.7,
        "要": 0.6, "得": 0.6, "愿": 0.5, "愿意": 0.6,
        "肯": 0.5, "肯定": 0.8, "一定": 0.9, "必定": 0.9,
        "势必": 0.9, "也许": 0.4, "或许": 0.4, "大概": 0.4,
        "恐怕": 0.3, "只怕": 0.3, "可能吧": 0.3, "说不定": 0.3,
    },
    
    # 承诺/保证相关词
    "promise_words": {
        "保证": 0.8, "承诺": 0.8, "确保": 0.8, "一定": 0.8,
        "肯定": 0.7, "绝对": 0.9, "必定": 0.9, "势必": 0.9,
        "负责": 0.7, "承担": 0.7, "担保": 0.9, "打包票": 0.9,
        "没问题": 0.7, "交给我": 0.8, "我来": 0.6, "我负责": 0.8,
        "一定做到": 0.9, "确保完成": 0.9, "按时交付": 0.8,
    },
    
    # 犹豫/不确定相关词
    "hesitant_words": {
        "可能": 0.6, "也许": 0.6, "大概": 0.6, "差不多": 0.5,
        "应该吧": 0.7, "可能吧": 0.7, "尽量": 0.5, "努力": 0.4,
        "试试": 0.5, "看看": 0.4, "考虑考虑": 0.7, "研究研究": 0.6,
        "讨论讨论": 0.5, "沟通沟通": 0.5, "协调协调": 0.5,
        "这个那个": 0.8, "那个": 0.3, "这个": 0.3,
        "嗯": 0.2, "啊": 0.2, "呃": 0.5, "那个": 0.3,
        "然后": 0.2, "就是": 0.2, "其实": 0.3, "怎么说呢": 0.7,
    },
    
    # 焦虑/紧张相关词
    "anxiety_words": {
        "担心": 0.8, "担忧": 0.8, "焦虑": 0.9, "紧张": 0.8,
        "压力": 0.7, "困难": 0.7, "麻烦": 0.7, "问题": 0.6,
        "挑战": 0.5, "风险": 0.7, "隐患": 0.8, "危机": 0.9,
        "怕": 0.7, "害怕": 0.9, "恐惧": 0.9, "忧虑": 0.8,
        "心急": 0.7, "着急": 0.7, "紧迫": 0.7, "紧急": 0.8,
    },
    
    # 自信/肯定相关词
    "confidence_words": {
        "肯定": 0.8, "确定": 0.8, "一定": 0.8, "绝对": 0.9,
        "完全": 0.7, "确实": 0.7, "的确": 0.7, "毫无疑问": 0.9,
        "毋庸置疑": 0.9, "显而易见": 0.8, "当然": 0.8,
        "自然": 0.6, "本来": 0.5, "原本": 0.5, "就是": 0.4,
        "自信": 0.9, "有信心": 0.8, "把握": 0.7, "胸有成竹": 0.9,
    },
}


# ==================== 规则模板 ====================

INTENT_PATTERNS = {
    IntentCategory.AGREE: [
        r"同意|赞成|支持|没问题|可以|行|好的|没问题|我同意|我赞成",
        r"说得对|有道理|没错|正是如此|确实",
        r"我也这么|我也认为|我也觉得",
    ],
    
    IntentCategory.DISAGREE: [
        r"不同意|不赞成|反对|不支持|不行|不好|有问题",
        r"我觉得不对|我不这么认为|我有不同意见",
        r"但是|不过|然而|可是|话虽如此",
    ],
    
    IntentCategory.QUESTION: [
        r"什么|怎么|为什么|谁|哪里|哪|多少|几|何时",
        r"吗\??|呢\??|能否|是否|有没有|是不是|能不能",
        r"可以吗|行吗|好吗|对吗|是吧",
    ],
    
    IntentCategory.PROPOSAL: [
        r"我建议|我提议|建议|提议|要不|不如|我们可以",
        r"应该|应当|需要|要|得|必须",
        r"考虑一下|研究一下|讨论一下",
    ],
    
    IntentCategory.PROMISE: [
        r"保证|承诺|确保|一定做到|一定完成|我负责",
        r"交给我|没问题|我来|我保证|我承诺",
        r"按时|按期|如期|确保交付|确保完成",
    ],
    
    IntentCategory.REQUEST: [
        r"请|请求|要求|需要|希望|想要|能不能|可以不可以",
        r"麻烦|帮忙|协助|支持|配合",
        r"希望能够|请求|恳请|要求",
    ],
}


# ==================== 情绪与意图分析器 ====================

class EmotionIntentAnalyzer:
    """多模态情绪与意图分析器"""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        language: str = "zh"
    ):
        self.sample_rate = sample_rate
        self.language = language
        
        # 情感词典
        self.lexicon = CHINESE_EMOTION_LEXICON
        
        # 基线声学特征（用于对比）
        self._baseline_acoustics: Optional[AcousticFeatures] = None
        
        # 历史分析结果
        self._history: List[MultiModalEmotionResult] = []
        
        # 参会者画像
        self._speaker_profiles: Dict[str, SpeakerEmotionProfile] = {}
    
    def analyze_text_emotion(self, text: str) -> TextEmotionResult:
        """
        分析文本情感
        
        Args:
            text: 文本内容
            
        Returns:
            文本情感分析结果
        """
        result = TextEmotionResult()
        
        if not text or not text.strip():
            return result
        
        text_lower = text.lower()
        
        # 统计各类型词
        positive_count = 0
        negative_count = 0
        question_count = 0
        hesitant_count = 0
        anxiety_count = 0
        confidence_count = 0
        promise_count = 0
        
        total_score = 0.0
        
        # 正面情感词
        for word, score in self.lexicon["positive"].items():
            if word in text_lower:
                count = text_lower.count(word)
                positive_count += count
                total_score += score * count
                result.positive_words.append(word)
        
        # 负面情感词
        for word, score in self.lexicon["negative"].items():
            if word in text_lower:
                count = text_lower.count(word)
                negative_count += count
                total_score -= score * count
                result.negative_words.append(word)
        
        # 疑问词
        for word, score in self.lexicon["question_words"].items():
            if word in text_lower:
                question_count += text_lower.count(word)
                result.modal_particles.append(word)
        
        # 犹豫词
        for word, score in self.lexicon["hesitant_words"].items():
            if word in text_lower:
                hesitant_count += text_lower.count(word)
        
        # 焦虑词
        for word, score in self.lexicon["anxiety_words"].items():
            if word in text_lower:
                anxiety_count += text_lower.count(word)
        
        # 自信词
        for word, score in self.lexicon["confidence_words"].items():
            if word in text_lower:
                confidence_count += text_lower.count(word)
        
        # 承诺词
        for word, score in self.lexicon["promise_words"].items():
            if word in text_lower:
                promise_count += text_lower.count(word)
        
        # 计算情感分数
        total_words = max(1, positive_count + negative_count + 1)
        
        result.positive_score = positive_count / total_words
        result.negative_score = negative_count / total_words
        result.neutral_score = max(0, 1 - result.positive_score - result.negative_score)
        
        # 计算情绪强度
        result.intensity = min(1.0, abs(total_score) / max(1, positive_count + negative_count) * 0.5 + 0.5)
        
        # 确定主导情绪
        emotion_scores = {
            EmotionCategory.NEUTRAL: result.neutral_score * 0.8,
            EmotionCategory.HAPPY: result.positive_score * 0.9,
            EmotionCategory.CONFIDENT: confidence_count / total_words * 0.9,
            EmotionCategory.SURE: confidence_count / total_words * 0.8,
            EmotionCategory.ANXIOUS: anxiety_count / total_words * 0.9,
            EmotionCategory.HESITANT: hesitant_count / total_words * 0.8,
            EmotionCategory.DOUBTFUL: question_count / total_words * 0.5,
            EmotionCategory.ANGRY: 0.0,  # 需要更复杂的检测
        }
        
        result.emotion_scores = {k.value: v for k, v in emotion_scores.items()}
        
        # 找出最高分情绪
        dominant = max(emotion_scores.items(), key=lambda x: x[1])
        result.dominant_emotion = dominant[0]
        
        return result
    
    def analyze_intent(self, text: str) -> IntentResult:
        """
        分析文本意图
        
        Args:
            text: 文本内容
            
        Returns:
            意图识别结果
        """
        result = IntentResult()
        
        if not text or not text.strip():
            return result
        
        text_lower = text.lower()
        
        # 初始化分数
        scores = {
            IntentCategory.STATEMENT: 0.3,  # 默认陈述
            IntentCategory.AGREE: 0.0,
            IntentCategory.DISAGREE: 0.0,
            IntentCategory.QUESTION: 0.0,
            IntentCategory.PROPOSAL: 0.0,
            IntentCategory.PROMISE: 0.0,
            IntentCategory.REQUEST: 0.0,
            IntentCategory.UNCERTAIN: 0.0,
        }
        
        evidence_phrases = []
        question_words = []
        modal_verbs = []
        
        # 匹配意图模式
        for intent, patterns in INTENT_PATTERNS.items():
            for pattern in patterns:
                matches = re.findall(pattern, text_lower)
                if matches:
                    scores[intent] += len(matches) * 0.3
                    evidence_phrases.extend(matches)
        
        # 检查疑问词
        for word, score in self.lexicon["question_words"].items():
            if word in text_lower:
                count = text_lower.count(word)
                scores[IntentCategory.QUESTION] += count * score * 0.5
                question_words.append(word)
        
        # 检查情态动词
        for word, score in self.lexicon["modal_verbs"].items():
            if word in text_lower:
                count = text_lower.count(word)
                modal_verbs.append(word)
                
                # 区分不同情态动词
                if word in ["必须", "一定", "肯定", "绝对"]:
                    scores[IntentCategory.PROMISE] += count * score * 0.3
                elif word in ["可能", "也许", "大概", "恐怕"]:
                    scores[IntentCategory.UNCERTAIN] += count * (1 - score) * 0.3
        
        # 检查承诺词
        for word, score in self.lexicon["promise_words"].items():
            if word in text_lower:
                count = text_lower.count(word)
                scores[IntentCategory.PROMISE] += count * score * 0.5
        
        # 检查犹豫词
        for word, score in self.lexicon["hesitant_words"].items():
            if word in text_lower:
                count = text_lower.count(word)
                scores[IntentCategory.UNCERTAIN] += count * score * 0.3
        
        # 归一化分数
        total_score = sum(scores.values())
        if total_score > 0:
            scores = {k: v / total_score for k, v in scores.items()}
        
        result.intent_scores = {k.value: v for k, v in scores.items()}
        
        # 找出主要意图和次要意图
        sorted_intents = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        result.primary_intent = sorted_intents[0][0]
        result.confidence = sorted_intents[0][1]
        
        if len(sorted_intents) > 1 and sorted_intents[1][1] > 0.2:
            result.secondary_intent = sorted_intents[1][0]
        
        result.evidence_phrases = list(set(evidence_phrases))[:10]
        result.question_words = list(set(question_words))
        result.modal_verbs = list(set(modal_verbs))
        
        return result
    
    def extract_acoustic_features(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000
    ) -> AcousticFeatures:
        """
        提取声学特征
        
        Args:
            audio_data: 音频数据（numpy数组）
            sample_rate: 采样率
            
        Returns:
            声学特征
        """
        features = AcousticFeatures()
        
        if not NUMPY_AVAILABLE:
            return features
        
        if len(audio_data) == 0:
            return features
        
        try:
            # 基础统计
            duration = len(audio_data) / sample_rate
            
            # 能量特征
            energy = audio_data ** 2
            features.avg_energy = float(np.mean(energy))
            features.energy_std = float(np.std(energy))
            features.energy_range = float(np.max(energy) - np.min(energy))
            
            if features.avg_energy > 0:
                features.peak_energy_ratio = float(np.max(energy) / features.avg_energy)
            
            # 如果有librosa，提取更高级特征
            if LIBROSA_AVAILABLE:
                try:
                    # 基频（F0）
                    f0, voiced_flag, voiced_probs = librosa.pyin(
                        audio_data,
                        fmin=librosa.note_to_hz('C2'),
                        fmax=librosa.note_to_hz('C7'),
                        sr=sample_rate
                    )
                    
                    # 过滤掉0值
                    f0_valid = f0[f0 > 0]
                    if len(f0_valid) > 0:
                        features.avg_pitch = float(np.mean(f0_valid))
                        features.pitch_std = float(np.std(f0_valid))
                        features.pitch_range = float(np.max(f0_valid) - np.min(f0_valid))
                        
                        # 音调变化率
                        if len(f0_valid) > 1:
                            pitch_diff = np.diff(f0_valid)
                            features.pitch_variability = float(np.mean(np.abs(pitch_diff)))
                    
                    # 语速估计（基于浊音段）
                    voiced_count = np.sum(voiced_flag)
                    if duration > 0:
                        features.speech_rate = voiced_count / duration
                    
                    # 停顿检测
                    silence_threshold = np.mean(np.abs(audio_data)) * 0.1
                    is_silence = np.abs(audio_data) < silence_threshold
                    
                    # 找到连续静音段
                    silence_regions = []
                    current_silence = 0
                    
                    for i, silent in enumerate(is_silence):
                        if silent:
                            current_silence += 1
                        else:
                            if current_silence > sample_rate * 0.1:  # 100ms以上才算停顿
                                silence_regions.append(current_silence / sample_rate)
                            current_silence = 0
                    
                    features.pause_count = len(silence_regions)
                    if silence_regions:
                        features.avg_pause_duration = float(np.mean(silence_regions))
                        features.long_pause_count = sum(1 for s in silence_regions if s > 0.5)
                    
                    # 频谱特征
                    spectral_centroid = librosa.feature.spectral_centroid(
                        y=audio_data, sr=sample_rate
                    )
                    features.spectral_centroid = float(np.mean(spectral_centroid))
                    
                    spectral_bandwidth = librosa.feature.spectral_bandwidth(
                        y=audio_data, sr=sample_rate
                    )
                    features.spectral_bandwidth = float(np.mean(spectral_bandwidth))
                    
                except Exception as e:
                    print(f"Librosa特征提取失败: {e}")
            
            # 与基线比较
            if self._baseline_acoustics:
                if self._baseline_acoustics.speech_rate > 0:
                    features.speech_rate_ratio = features.speech_rate / self._baseline_acoustics.speech_rate
                
                if features.pitch_std > 0 and self._baseline_acoustics.pitch_std > 0:
                    features.pitch_stability = features.pitch_std / self._baseline_acoustics.pitch_std
                    
        except Exception as e:
            print(f"声学特征提取失败: {e}")
        
        return features
    
    def analyze_multimodal(
        self,
        text: str,
        audio_data: Optional[np.ndarray] = None,
        sample_rate: int = 16000,
        speaker: str = "UNKNOWN",
        segment_id: str = "",
        start_time: float = 0.0,
        end_time: float = 0.0
    ) -> MultiModalEmotionResult:
        """
        多模态情绪与意图分析
        
        Args:
            text: 文本内容
            audio_data: 音频数据（可选）
            sample_rate: 采样率
            speaker: 说话人
            segment_id: 分段ID
            start_time: 开始时间
            end_time: 结束时间
            
        Returns:
            多模态分析结果
        """
        result = MultiModalEmotionResult(
            segment_id=segment_id or str(uuid.uuid4())[:8],
            start_time=start_time,
            end_time=end_time,
            speaker=speaker
        )
        
        # 1. 文本分析
        result.text_emotion = self.analyze_text_emotion(text)
        result.intent_result = self.analyze_intent(text)
        
        # 2. 声学分析（如果有音频数据）
        if audio_data is not None and NUMPY_AVAILABLE:
            result.acoustic_features = self.extract_acoustic_features(audio_data, sample_rate)
        
        # 3. 多模态融合
        result = self._fuse_multimodal(result)
        
        # 4. 风险标记
        result = self._mark_risks(result)
        
        # 5. 更新历史和画像
        self._history.append(result)
        self._update_speaker_profile(result)
        
        return result
    
    def _fuse_multimodal(self, result: MultiModalEmotionResult) -> MultiModalEmotionResult:
        """
        多模态融合
        
        融合策略：
        - 文本情感为主（60%）
        - 声学特征为辅（40%）
        - 意图单独分析
        """
        # 基础分数从文本获取
        text_emotion = result.text_emotion
        intent_result = result.intent_result
        
        if not text_emotion:
            return result
        
        # 获取文本情绪分数
        emotion_scores = text_emotion.emotion_scores.copy()
        
        # 如果有声学特征，调整分数
        if result.acoustic_features:
            acoustics = result.acoustic_features
            
            # 语速过快可能表示焦虑或紧张
            if acoustics.speech_rate_ratio > 1.3:
                emotion_scores[EmotionCategory.ANXIOUS.value] += 0.2
                emotion_scores[EmotionCategory.HESITANT.value] += 0.1
            
            # 语速过慢可能表示犹豫或思考
            elif acoustics.speech_rate_ratio < 0.7:
                emotion_scores[EmotionCategory.HESITANT.value] += 0.2
            
            # 音调不稳定可能表示焦虑
            if acoustics.pitch_stability > 1.5:
                emotion_scores[EmotionCategory.ANXIOUS.value] += 0.15
            
            # 长停顿可能表示犹豫
            if acoustics.long_pause_count > 2:
                emotion_scores[EmotionCategory.HESITANT.value] += 0.15
        
        # 确定最终情绪
        if emotion_scores:
            sorted_emotions = sorted(
                emotion_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )
            result.final_emotion = EmotionCategory(sorted_emotions[0][0])
            result.emotion_confidence = sorted_emotions[0][1]
        
        # 意图从文本获取
        if intent_result:
            result.final_intent = intent_result.primary_intent
            result.intent_confidence = intent_result.confidence
        
        # 标记特殊状态
        emotion_str = result.final_emotion.value
        
        result.is_anxious = emotion_str in [
            EmotionCategory.ANXIOUS.value,
            EmotionCategory.DOUBTFUL.value
        ] or (result.acoustic_features and result.acoustic_features.speech_rate_ratio > 1.3)
        
        result.is_hesitant = emotion_str in [
            EmotionCategory.HESITANT.value,
            EmotionCategory.UNCERTAIN.value
        ] or (result.intent_result and result.intent_result.primary_intent == IntentCategory.UNCERTAIN)
        
        result.is_confident = emotion_str in [
            EmotionCategory.CONFIDENT.value,
            EmotionCategory.SURE.value
        ]
        
        # 检查承诺
        result.is_promising = (
            result.intent_result and 
            result.intent_result.primary_intent == IntentCategory.PROMISE
        )
        
        return result
    
    def _mark_risks(self, result: MultiModalEmotionResult) -> MultiModalEmotionResult:
        """标记风险"""
        risk_flags = []
        
        # 高焦虑
        if result.is_anxious and result.emotion_confidence > 0.5:
            risk_flags.append("高焦虑")
            result.attention_required = True
        
        # 犹豫
        if result.is_hesitant and result.emotion_confidence > 0.5:
            risk_flags.append("犹豫")
        
        # 承诺性发言（需要记录）
        if result.is_promising:
            risk_flags.append("承诺性发言")
        
        # 声学异常
        if result.acoustic_features:
            if result.acoustic_features.speech_rate_ratio > 1.5:
                risk_flags.append("语速过快")
            elif result.acoustic_features.speech_rate_ratio < 0.5:
                risk_flags.append("语速过慢")
            
            if result.acoustic_features.long_pause_count > 3:
                risk_flags.append("频繁停顿")
        
        result.risk_flags = risk_flags
        result.attention_required = len(risk_flags) > 0
        
        return result
    
    def _update_speaker_profile(self, result: MultiModalEmotionResult):
        """更新参会者画像"""
        speaker = result.speaker
        
        if speaker not in self._speaker_profiles:
            self._speaker_profiles[speaker] = SpeakerEmotionProfile(speaker=speaker)
        
        profile = self._speaker_profiles[speaker]
        
        # 更新分布
        profile.emotion_distribution[result.final_emotion.value] += 1
        profile.intent_distribution[result.final_intent.value] += 1
        
        # 更新计数
        if result.is_anxious:
            profile.anxious_count += 1
        if result.is_hesitant:
            profile.hesitant_count += 1
        if result.is_confident:
            profile.confident_count += 1
        if result.is_promising:
            profile.promise_count += 1
        
        # 更新情绪趋势
        profile.emotion_trend.append({
            "time": result.start_time,
            "emotion": result.final_emotion.value,
            "confidence": result.emotion_confidence,
            "risk_flags": result.risk_flags.copy()
        })
        
        # 设置基线（前几个片段作为基线）
        if result.acoustic_features and len(profile.emotion_trend) < 5:
            if profile.baseline_acoustics is None:
                profile.baseline_acoustics = result.acoustic_features
        
        # 计算综合评分
        total_segments = len(profile.emotion_trend)
        if total_segments > 0:
            profile.anxiety_level = profile.anxious_count / total_segments
            profile.confidence_level = profile.confident_count / total_segments
            
            # 参与程度基于发言次数和情绪多样性
            profile.engagement_level = min(1.0, total_segments / 10.0)
    
    def generate_meeting_summary(self, meeting_id: str = "") -> MeetingEmotionSummary:
        """
        生成会议情绪摘要
        
        Args:
            meeting_id: 会议ID
            
        Returns:
            会议情绪摘要
        """
        summary = MeetingEmotionSummary(meeting_id=meeting_id or str(uuid.uuid4())[:8])
        
        if not self._history:
            return summary
        
        # 统计整体情绪分布
        for result in self._history:
            summary.emotion_distribution[result.final_emotion.value] += 1
            summary.intent_distribution[result.final_intent.value] += 1
            
            # 记录关键时刻
            if result.attention_required:
                summary.critical_moments.append({
                    "segment_id": result.segment_id,
                    "start_time": result.start_time,
                    "speaker": result.speaker,
                    "emotion": result.final_emotion.value,
                    "intent": result.final_intent.value,
                    "risk_flags": result.risk_flags,
                })
        
        # 确定整体情绪
        if summary.emotion_distribution:
            sorted_emotions = sorted(
                summary.emotion_distribution.items(),
                key=lambda x: x[1],
                reverse=True
            )
            summary.overall_emotion = EmotionCategory(sorted_emotions[0][0])
        
        # 参会者画像
        summary.speaker_profiles = self._speaker_profiles.copy()
        
        # 风险评估
        summary.risk_assessment = self._assess_risks()
        
        # 主持人建议
        summary.host_suggestions = self._generate_host_suggestions(summary)
        
        return summary
    
    def _assess_risks(self) -> Dict[str, Any]:
        """评估会议风险"""
        risks = {
            "overall_risk_level": "low",
            "high_risk_speakers": [],
            "critical_moments_count": 0,
            "promise_count": 0,
            "anxiety_count": 0,
        }
        
        total_segments = len(self._history)
        if total_segments == 0:
            return risks
        
        # 统计风险
        for result in self._history:
            if result.attention_required:
                risks["critical_moments_count"] += 1
            if result.is_promising:
                risks["promise_count"] += 1
            if result.is_anxious:
                risks["anxiety_count"] += 1
        
        # 检查参会者风险
        for speaker, profile in self._speaker_profiles.items():
            if profile.anxiety_level > 0.3:
                risks["high_risk_speakers"].append({
                    "speaker": speaker,
                    "anxiety_level": profile.anxiety_level,
                    "hesitant_count": profile.hesitant_count,
                })
        
        # 确定整体风险等级
        risk_ratio = risks["critical_moments_count"] / total_segments
        if risk_ratio > 0.3:
            risks["overall_risk_level"] = "high"
        elif risk_ratio > 0.15:
            risks["overall_risk_level"] = "medium"
        
        return risks
    
    def _generate_host_suggestions(self, summary: MeetingEmotionSummary) -> List[str]:
        """生成主持人建议"""
        suggestions = []
        
        # 高风险参会者
        high_risk = summary.risk_assessment.get("high_risk_speakers", [])
        for risk in high_risk:
            if risk["anxiety_level"] > 0.5:
                suggestions.append(
                    f"建议关注参会者 {risk['speaker']}，其焦虑程度较高（{risk['anxiety_level']:.0%}），"
                    f"可适当询问其顾虑或提供支持"
                )
            elif risk["hesitant_count"] > 3:
                suggestions.append(
                    f"参会者 {risk['speaker']} 表现出犹豫（{risk['hesitant_count']}次），"
                    f"建议邀请其明确表达观点"
                )
        
        # 承诺性发言
        if summary.risk_assessment.get("promise_count", 0) > 0:
            suggestions.append(
                f"会议中有 {summary.risk_assessment['promise_count']} 条承诺性发言，"
                f"建议记录并跟进执行情况"
            )
        
        # 整体情绪
        if summary.overall_emotion in [EmotionCategory.ANXIOUS, EmotionCategory.HESITANT]:
            suggestions.append(
                "会议整体情绪偏负面，建议主持人适当调节气氛，"
                "确认参会者是否有未表达的顾虑"
            )
        
        # 如果没有特别建议
        if not suggestions:
            suggestions.append(
                "会议情绪整体平稳，建议继续保持当前节奏，"
                "关注关键决议的跟进落实"
            )
        
        return suggestions
    
    def set_baseline(self, acoustics: AcousticFeatures):
        """设置基线声学特征"""
        self._baseline_acoustics = acoustics
    
    def get_history(self) -> List[MultiModalEmotionResult]:
        """获取历史分析结果"""
        return self._history.copy()
    
    def get_speaker_profile(self, speaker: str) -> Optional[SpeakerEmotionProfile]:
        """获取参会者画像"""
        return self._speaker_profiles.get(speaker)


# ==================== 工具函数 ====================

def create_analyzer(sample_rate: int = 16000, language: str = "zh") -> EmotionIntentAnalyzer:
    """创建情绪与意图分析器"""
    return EmotionIntentAnalyzer(sample_rate=sample_rate, language=language)


# ==================== 简单测试 ====================

if __name__ == "__main__":
    analyzer = create_analyzer()
    
    # 测试文本
    test_texts = [
        ("我完全同意这个方案，肯定能行！", "SPEAKER_00"),
        ("这个...可能...有点问题吧？让我再考虑考虑...", "SPEAKER_01"),
        ("我保证按时完成，交给我没问题！", "SPEAKER_02"),
        ("为什么要这么做？有没有其他方案？", "SPEAKER_03"),
        ("我建议我们先进行试点，看看效果再说。", "SPEAKER_00"),
    ]
    
    print("=" * 70)
    print("多模态情绪与意图分析器 - 测试")
    print("=" * 70)
    
    for text, speaker in test_texts:
        print(f"\n{'='*60}")
        print(f"说话人: {speaker}")
        print(f"文本: {text}")
        print(f"{'='*60}")
        
        result = analyzer.analyze_multimodal(
            text=text,
            speaker=speaker,
            start_time=0.0,
            end_time=5.0
        )
        
        print(f"情绪: {result.final_emotion.value} (置信度: {result.emotion_confidence:.2f})")
        print(f"意图: {result.final_intent.value} (置信度: {result.intent_confidence:.2f})")
        print(f"是否焦虑: {result.is_anxious}")
        print(f"是否犹豫: {result.is_hesitant}")
        print(f"是否自信: {result.is_confident}")
        print(f"是否承诺: {result.is_promising}")
        print(f"风险标记: {result.risk_flags}")
        
        if result.text_emotion:
            print(f"\n文本情感分数:")
            print(f"  正面: {result.text_emotion.positive_score:.2f}")
            print(f"  负面: {result.text_emotion.negative_score:.2f}")
            print(f"  中性: {result.text_emotion.neutral_score:.2f}")
        
        if result.intent_result:
            print(f"\n意图证据: {result.intent_result.evidence_phrases}")
    
    # 生成会议摘要
    print("\n" + "=" * 70)
    print("会议情绪摘要")
    print("=" * 70)
    
    summary = analyzer.generate_meeting_summary("test_meeting_001")
    
    print(f"整体情绪: {summary.overall_emotion.value}")
    print(f"情绪分布: {dict(summary.emotion_distribution)}")
    print(f"意图分布: {dict(summary.intent_distribution)}")
    print(f"关键时刻: {len(summary.critical_moments)} 个")
    
    print(f"\n风险评估:")
    print(f"  整体风险等级: {summary.risk_assessment['overall_risk_level']}")
    print(f"  高风险参会者: {summary.risk_assessment['high_risk_speakers']}")
    
    print(f"\n主持人建议:")
    for i, suggestion in enumerate(summary.host_suggestions, 1):
        print(f"  {i}. {suggestion}")
    
    # 参会者画像
    print(f"\n参会者画像:")
    for speaker, profile in summary.speaker_profiles.items():
        print(f"\n  {speaker}:")
        print(f"    焦虑程度: {profile.anxiety_level:.0%}")
        print(f"    自信程度: {profile.confidence_level:.0%}")
        print(f"    参与程度: {profile.engagement_level:.0%}")
        print(f"    情绪分布: {dict(profile.emotion_distribution)}")
