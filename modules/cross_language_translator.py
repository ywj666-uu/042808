#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨语言实时文化适配翻译模块

核心功能：
1. 基础翻译：支持多语言互译
2. 文化适配：根据目标语言文化习惯调整措辞
3. 客套话转换：中式客套话 → 得体商务英语
4. 礼貌语转换：直接表达 → 委婉表达
5. 实时翻译：支持流式处理

文化适配规则：
- 中式客套："我尽量" → 英文直接"I will do my best"
- 英文直接："You must" → 中文委婉"请务必"
- 数字表达：中文"万" → 英文"ten thousand"
- 称呼方式：中文"李总" → 英文"Mr. Li"
"""

import os
import sys
import re
import json
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import defaultdict


# ==================== 枚举定义 ====================

class LanguageCode(str, Enum):
    """语言代码"""
    ZH = "zh"           # 中文
    EN = "en"           # 英文
    JA = "ja"           # 日文
    KO = "ko"           # 韩文
    FR = "fr"           # 法文
    DE = "de"           # 德文
    ES = "es"           # 西班牙文


class PolitenessLevel(str, Enum):
    """礼貌程度"""
    INFORMAL = "informal"        # 非正式（朋友间）
    NEUTRAL = "neutral"          # 中性（普通场合）
    POLITE = "polite"            # 礼貌（商务场合）
    FORMAL = "formal"            # 正式（官方场合）
    HUMBLE = "humble"            # 谦卑（中文特有）


class FormalityAdjustment(str, Enum):
    """正式度调整方向"""
    MORE_FORMAL = "more_formal"        # 更正式
    LESS_FORMAL = "less_formal"        # 更随意
    MORE_DIRECT = "more_direct"        # 更直接
    MORE_INDIRECT = "more_indirect"    # 更委婉


# ==================== 数据结构 ====================

@dataclass
class CulturalHint:
    """文化提示"""
    original_phrase: str                    # 原始短语
    translated_phrase: str                  # 翻译后短语
    cultural_note: str                      # 文化说明
    adjustment_type: str                    # 调整类型
    importance: int = 1                     # 重要程度（1-5）


@dataclass
class TranslationResult:
    """翻译结果"""
    original_text: str                      # 原始文本
    translated_text: str                    # 翻译文本
    source_language: LanguageCode           # 源语言
    target_language: LanguageCode           # 目标语言
    
    # 文化适配信息
    cultural_adjustments: List[CulturalHint] = field(default_factory=list)
    politeness_adjusted: bool = False      # 是否调整了礼貌程度
    original_politeness: PolitenessLevel = PolitenessLevel.NEUTRAL
    adjusted_politeness: PolitenessLevel = PolitenessLevel.NEUTRAL
    
    # 元数据
    confidence: float = 0.0                 # 翻译置信度
    translation_engine: str = "rule_based"  # 翻译引擎
    processed_at: datetime = field(default_factory=datetime.now)
    
    # 备用翻译
    alternative_translations: List[str] = field(default_factory=list)


@dataclass
class CultureMapping:
    """文化映射规则"""
    source_phrase: str                      # 源语言短语
    target_phrase: str                      # 目标语言短语
    source_lang: LanguageCode               # 源语言
    target_lang: LanguageCode               # 目标语言
    
    # 调整类型
    adjustment_type: str = "politeness"     # politeness, idiom, number, title
    
    # 上下文
    context_tags: List[str] = field(default_factory=list)  # business, casual, official
    
    # 文化说明
    cultural_note: str = ""
    
    # 优先级
    priority: int = 0


@dataclass
class RealTimeTranslationSession:
    """实时翻译会话"""
    session_id: str
    source_language: LanguageCode
    target_language: LanguageCode
    politeness_level: PolitenessLevel
    
    # 历史记录
    translation_history: List[TranslationResult] = field(default_factory=list)
    
    # 统计
    total_translations: int = 0
    cultural_adjustments_count: int = 0
    
    # 时间戳
    created_at: datetime = field(default_factory=datetime.now)


# ==================== 文化映射规则库 ====================

# 中文 → 英文：客套话和委婉表达
CHINESE_TO_ENGLISH_POLITENESS = [
    # 中式委婉 → 英文直接
    ("我尽量", "I will do my best", 
     "中文'尽量'常表示承诺程度较低，英文需明确表达努力程度"),
    ("我看看", "Let me look into it",
     "中文'看看'常表示需要时间考虑，英文用'look into'更专业"),
    ("我考虑一下", "Let me think about it",
     "中文'考虑一下'可能表示拒绝，英文需保持中立"),
    ("我们研究研究", "We need to discuss this further",
     "中文叠词'研究研究'常表示需要更多讨论"),
    ("差不多", "Almost there",
     "中文'差不多'含义模糊，英文需明确表示接近完成"),
    ("还行", "It's okay",
     "中文'还行'常表示不太满意，英文保持中性"),
    
    # 中式谦卑 → 英文正常
    ("哪里哪里", "Thank you for the compliment",
     "中式自谦，英文应直接接受赞美"),
    ("过奖了", "I appreciate your kind words",
     "中式自谦，英文应礼貌回应"),
    ("不敢当", "Thank you, that's very kind",
     "中式自谦，英文应感谢"),
    ("献丑了", "I hope you enjoy it",
     "中式自谦，英文应表达希望对方喜欢"),
    
    # 中式客套 → 英文实用
    ("有空来玩", "Let's get together sometime",
     "中文客套话，不表示真正的邀请，英文保持委婉"),
    ("改天请你吃饭", "We should have dinner sometime",
     "中文客套话，英文保持委婉，不承诺具体时间"),
    ("慢走", "Take care",
     "中式送别语，英文用'take care'更自然"),
    ("留步", "Goodbye",
     "中式送别语，英文直接说再见"),
    
    # 称呼方式
    ("李总", "Mr. Li",
     "中文'总'表示职位高，英文用'Mr./Ms.'加姓氏"),
    ("王经理", "Manager Wang",
     "中文职位称呼，英文可用职位加姓氏"),
    ("张工", "Engineer Zhang",
     "中文对工程师的尊称，英文用'Eingineer'"),
    ("刘姐", "Ms. Liu",
     "中文非正式尊称，英文用'Ms.'"),
    ("陈哥", "Mr. Chen",
     "中文非正式尊称，英文用'Mr.'"),
]

# 英文 → 中文：直接表达 → 委婉表达
ENGLISH_TO_CHINESE_POLITENESS = [
    # 英文直接命令 → 中文委婉
    ("You must", "请务必",
     "英文直接命令，中文需更委婉"),
    ("You have to", "需要",
     "英文直接表达义务，中文保持委婉"),
    ("You should", "建议",
     "英文建议，中文可用'建议'保持礼貌"),
    ("I need", "我需要",
     "英文直接需求，中文保持直接但礼貌"),
    
    # 英文直接拒绝 → 中文委婉
    ("No", "恐怕不行",
     "英文直接拒绝，中文常用'恐怕'缓冲"),
    ("I can't", "我可能没法",
     "英文直接表达能力限制，中文更委婉"),
    ("That's impossible", "这可能有难度",
     "英文直接否定，中文用'有难度'更委婉"),
    
    # 英文直接赞美 → 中文自谦
    ("You are great", "您过奖了",
     "英文直接赞美，中文常用自谦回应"),
    ("Excellent work", "做得还不够",
     "英文赞美，中文可用自谦表示还有提升空间"),
    
    # 数字和单位
    ("ten thousand", "一万",
     "英文万的表达，中文用'万'"),
    ("hundred thousand", "十万",
     "英文十万的表达"),
    ("million", "一百万",
     "英文百万的表达"),
    
    # 日期格式
    ("January", "一月",
     "英文月份"),
    ("February", "二月",
     "英文月份"),
    ("March", "三月",
     "英文月份"),
    ("April", "四月",
     "英文月份"),
    ("May", "五月",
     "英文月份"),
    ("June", "六月",
     "英文月份"),
    ("July", "七月",
     "英文月份"),
    ("August", "八月",
     "英文月份"),
    ("September", "九月",
     "英文月份"),
    ("October", "十月",
     "英文月份"),
    ("November", "十一月",
     "英文月份"),
    ("December", "十二月",
     "英文月份"),
]

# 商务用语映射
BUSINESS_PHRASES = [
    # 中英双向商务用语
    ("请知悉", "Please note", "zh", "en"),
    ("请查收", "Please find attached", "zh", "en"),
    ("请审阅", "Please review", "zh", "en"),
    ("请确认", "Please confirm", "zh", "en"),
    ("请回复", "Please reply", "zh", "en"),
    
    ("如有问题", "If you have any questions", "zh", "en"),
    ("请随时联系", "Please feel free to contact me", "zh", "en"),
    ("期待回复", "Looking forward to your reply", "zh", "en"),
    ("感谢理解", "Thank you for your understanding", "zh", "en"),
    ("感谢支持", "Thank you for your support", "zh", "en"),
    
    # 会议相关
    ("会议纪要", "Meeting minutes", "zh", "en"),
    ("行动项", "Action items", "zh", "en"),
    ("待办事项", "To-do items", "zh", "en"),
    ("跟进", "Follow up", "zh", "en"),
    ("落实", "Implement", "zh", "en"),
    
    # 财务相关
    ("预算", "Budget", "zh", "en"),
    ("成本", "Cost", "zh", "en"),
    ("投资", "Investment", "zh", "en"),
    ("回报", "Return", "zh", "en"),
    ("审批", "Approval", "zh", "en"),
]

# 礼貌程度词汇映射
POLITENESS_VOCABULARY = {
    LanguageCode.ZH: {
        PolitenessLevel.INFORMAL: ["啥", "咋", "呗", "啦", "哦"],
        PolitenessLevel.NEUTRAL: ["请", "麻烦", "谢谢", "好的"],
        PolitenessLevel.POLITE: ["烦请", "恳请", "承蒙", "不胜感激"],
        PolitenessLevel.FORMAL: ["兹", "特", "谨", "此"],
        PolitenessLevel.HUMBLE: ["敝", "拙", "鄙", "小"],
    },
    LanguageCode.EN: {
        PolitenessLevel.INFORMAL: ["hey", "hi", "ya", "gonna", "wanna"],
        PolitenessLevel.NEUTRAL: ["please", "thank you", "could", "would"],
        PolitenessLevel.POLITE: ["I would appreciate", "would you mind", 
                                  "if you could", "I was wondering if"],
        PolitenessLevel.FORMAL: ["Please be advised", "This is to inform",
                                  "Pursuant to", "In accordance with"],
    },
}


# ==================== 翻译引擎接口 ====================

class BaseTranslationEngine:
    """基础翻译引擎"""
    
    def translate(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode
    ) -> Tuple[str, float]:
        """
        翻译文本
        
        Args:
            text: 源文本
            source_lang: 源语言
            target_lang: 目标语言
            
        Returns:
            (翻译文本, 置信度)
        """
        raise NotImplementedError("子类必须实现此方法")


class RuleBasedTranslationEngine(BaseTranslationEngine):
    """基于规则的翻译引擎（用于演示）"""
    
    def __init__(self):
        # 简单词汇映射
        self._zh_en_dict = {
            "你好": "Hello",
            "谢谢": "Thank you",
            "再见": "Goodbye",
            "请": "Please",
            "好的": "Okay",
            "是": "Yes",
            "不是": "No",
            "会议": "Meeting",
            "项目": "Project",
            "工作": "Work",
            "任务": "Task",
            "报告": "Report",
            "计划": "Plan",
            "方案": "Solution",
            "我们": "We",
            "他们": "They",
            "我": "I",
            "你": "You",
            "他": "He",
            "她": "She",
        }
        
        self._en_zh_dict = {v: k for k, v in self._zh_en_dict.items()}
    
    def translate(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode
    ) -> Tuple[str, float]:
        """简单规则翻译"""
        
        # 检查是否是相同语言
        if source_lang == target_lang:
            return text, 1.0
        
        # 中文 → 英文
        if source_lang == LanguageCode.ZH and target_lang == LanguageCode.EN:
            return self._translate_zh_en(text)
        
        # 英文 → 中文
        if source_lang == LanguageCode.EN and target_lang == LanguageCode.ZH:
            return self._translate_en_zh(text)
        
        # 其他语言组合（暂不支持）
        return text, 0.0
    
    def _translate_zh_en(self, text: str) -> Tuple[str, float]:
        """中文→英文"""
        words = []
        matched = 0
        total_chars = len(text)
        
        # 简单的逐词翻译
        for chinese, english in self._zh_en_dict.items():
            if chinese in text:
                text = text.replace(chinese, english + " ")
                matched += len(chinese)
        
        # 计算置信度
        confidence = matched / total_chars if total_chars > 0 else 0.3
        
        # 清理多余空格
        text = " ".join(text.split())
        
        return text, confidence
    
    def _translate_en_zh(self, text: str) -> Tuple[str, float]:
        """英文→中文"""
        text_lower = text.lower()
        words = []
        matched = 0
        total_words = len(text.split())
        
        for english, chinese in self._en_zh_dict.items():
            if english.lower() in text_lower:
                # 简单替换
                text = text.replace(english, chinese)
                text = text.replace(english.lower(), chinese)
                matched += 1
        
        confidence = matched / total_words if total_words > 0 else 0.3
        
        return text, confidence


# ==================== 文化适配器 ====================

class CulturalAdapter:
    """文化适配器"""
    
    def __init__(self):
        # 加载规则
        self._rules = self._load_rules()
    
    def _load_rules(self) -> Dict[str, List[CultureMapping]]:
        """加载规则"""
        rules = defaultdict(list)
        
        # 中文→英文 礼貌规则
        for source, target, note in CHINESE_TO_ENGLISH_POLITENESS:
            mapping = CultureMapping(
                source_phrase=source,
                target_phrase=target,
                source_lang=LanguageCode.ZH,
                target_lang=LanguageCode.EN,
                adjustment_type="politeness",
                cultural_note=note,
                priority=len(source),  # 长短语优先
            )
            key = f"{LanguageCode.ZH.value}_{LanguageCode.EN.value}"
            rules[key].append(mapping)
        
        # 英文→中文 礼貌规则
        for source, target, note in ENGLISH_TO_CHINESE_POLITENESS:
            mapping = CultureMapping(
                source_phrase=source,
                target_phrase=target,
                source_lang=LanguageCode.EN,
                target_lang=LanguageCode.ZH,
                adjustment_type="politeness",
                cultural_note=note,
                priority=len(source),
            )
            key = f"{LanguageCode.EN.value}_{LanguageCode.ZH.value}"
            rules[key].append(mapping)
        
        # 商务用语
        for source, target, src_lang, tgt_lang in BUSINESS_PHRASES:
            mapping = CultureMapping(
                source_phrase=source,
                target_phrase=target,
                source_lang=LanguageCode(src_lang),
                target_lang=LanguageCode(tgt_lang),
                adjustment_type="business",
                context_tags=["business", "formal"],
                priority=len(source),
            )
            key = f"{src_lang}_{tgt_lang}"
            rules[key].append(mapping)
        
        # 按优先级排序（长短语优先）
        for key in rules:
            rules[key].sort(key=lambda x: -x.priority)
        
        return dict(rules)
    
    def adapt(
        self,
        text: str,
        translated_text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        target_politeness: Optional[PolitenessLevel] = None,
        context_tags: Optional[List[str]] = None
    ) -> Tuple[str, List[CulturalHint]]:
        """
        文化适配
        
        Args:
            text: 原始文本
            translated_text: 翻译后的文本
            source_lang: 源语言
            target_lang: 目标语言
            target_politeness: 目标礼貌程度
            context_tags: 上下文标签
            
        Returns:
            (适配后的文本, 文化提示列表)
        """
        hints = []
        adapted_text = translated_text
        
        # 获取规则
        key = f"{source_lang.value}_{target_lang.value}"
        rules = self._rules.get(key, [])
        
        # 应用规则
        for rule in rules:
            # 检查上下文匹配
            if context_tags and rule.context_tags:
                if not any(tag in rule.context_tags for tag in context_tags):
                    continue
            
            # 检查源文本是否包含短语
            if rule.source_phrase in text:
                # 替换翻译
                if rule.source_phrase in translated_text:
                    adapted_text = adapted_text.replace(
                        rule.source_phrase,
                        rule.target_phrase
                    )
                
                # 创建提示
                hint = CulturalHint(
                    original_phrase=rule.source_phrase,
                    translated_phrase=rule.target_phrase,
                    cultural_note=rule.cultural_note,
                    adjustment_type=rule.adjustment_type,
                )
                hints.append(hint)
        
        # 礼貌程度调整
        if target_politeness:
            politeness_hints = self._adjust_politeness(
                adapted_text,
                target_lang,
                target_politeness
            )
            hints.extend(politeness_hints)
        
        return adapted_text, hints
    
    def _adjust_politeness(
        self,
        text: str,
        lang: LanguageCode,
        target_politeness: PolitenessLevel
    ) -> List[CulturalHint]:
        """调整礼貌程度"""
        hints = []
        
        # 获取该语言的礼貌词汇
        vocab = POLITENESS_VOCABULARY.get(lang, {})
        
        # 简单的礼貌度检测（实际需要更复杂的NLP）
        current_level = self._detect_politeness(text, lang)
        
        if current_level != target_politeness:
            hint = CulturalHint(
                original_phrase="",
                translated_phrase="",
                cultural_note=f"礼貌程度从 {current_level.value} 调整为 {target_politeness.value}",
                adjustment_type="politeness_level",
            )
            hints.append(hint)
        
        return hints
    
    def _detect_politeness(
        self,
        text: str,
        lang: LanguageCode
    ) -> PolitenessLevel:
        """检测文本的礼貌程度"""
        vocab = POLITENESS_VOCABULARY.get(lang, {})
        
        text_lower = text.lower()
        
        # 从高到低检查
        for level in [
            PolitenessLevel.FORMAL,
            PolitenessLevel.HUMBLE,
            PolitenessLevel.POLITE,
            PolitenessLevel.INFORMAL,
        ]:
            words = vocab.get(level, [])
            for word in words:
                if word.lower() in text_lower:
                    return level
        
        return PolitenessLevel.NEUTRAL
    
    def detect_politeness(
        self,
        text: str,
        lang: LanguageCode
    ) -> PolitenessLevel:
        """检测礼貌程度（公开方法）"""
        return self._detect_politeness(text, lang)


# ==================== 跨语言翻译器 ====================

class CrossLanguageTranslator:
    """
    跨语言实时文化适配翻译器
    
    核心功能：
    1. 基础翻译
    2. 文化适配
    3. 礼貌程度调整
    4. 实时翻译会话管理
    """
    
    def __init__(
        self,
        default_source_lang: LanguageCode = LanguageCode.ZH,
        default_target_lang: LanguageCode = LanguageCode.EN,
        default_politeness: PolitenessLevel = PolitenessLevel.POLITE,
    ):
        self.default_source_lang = default_source_lang
        self.default_target_lang = default_target_lang
        self.default_politeness = default_politeness
        
        # 翻译引擎
        self._translation_engine = RuleBasedTranslationEngine()
        
        # 文化适配器
        self._cultural_adapter = CulturalAdapter()
        
        # 会话管理
        self._sessions: Dict[str, RealTimeTranslationSession] = {}
    
    def translate(
        self,
        text: str,
        source_lang: Optional[LanguageCode] = None,
        target_lang: Optional[LanguageCode] = None,
        target_politeness: Optional[PolitenessLevel] = None,
        context_tags: Optional[List[str]] = None,
        apply_cultural_adaptation: bool = True,
    ) -> TranslationResult:
        """
        翻译文本
        
        Args:
            text: 源文本
            source_lang: 源语言
            target_lang: 目标语言
            target_politeness: 目标礼貌程度
            context_tags: 上下文标签（business, casual, formal等）
            apply_cultural_adaptation: 是否应用文化适配
            
        Returns:
            翻译结果
        """
        # 使用默认值
        source_lang = source_lang or self.default_source_lang
        target_lang = target_lang or self.default_target_lang
        target_politeness = target_politeness or self.default_politeness
        
        # 1. 基础翻译
        translated_text, confidence = self._translation_engine.translate(
            text,
            source_lang,
            target_lang
        )
        
        # 检测原始礼貌程度
        original_politeness = self._cultural_adapter.detect_politeness(
            text,
            source_lang
        )
        
        # 2. 文化适配
        cultural_hints = []
        if apply_cultural_adaptation:
            translated_text, cultural_hints = self._cultural_adapter.adapt(
                text,
                translated_text,
                source_lang,
                target_lang,
                target_politeness,
                context_tags
            )
        
        # 3. 创建结果
        result = TranslationResult(
            original_text=text,
            translated_text=translated_text,
            source_language=source_lang,
            target_language=target_lang,
            cultural_adjustments=cultural_hints,
            politeness_adjusted=len(cultural_hints) > 0,
            original_politeness=original_politeness,
            adjusted_politeness=target_politeness,
            confidence=confidence,
        )
        
        return result
    
    def create_session(
        self,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        politeness_level: PolitenessLevel = PolitenessLevel.POLITE,
        session_id: Optional[str] = None,
    ) -> RealTimeTranslationSession:
        """
        创建实时翻译会话
        
        Args:
            source_lang: 源语言
            target_lang: 目标语言
            politeness_level: 礼貌程度
            session_id: 会话ID（可选）
            
        Returns:
            翻译会话
        """
        import uuid
        
        session_id = session_id or str(uuid.uuid4())
        
        session = RealTimeTranslationSession(
            session_id=session_id,
            source_language=source_lang,
            target_language=target_lang,
            politeness_level=politeness_level,
        )
        
        self._sessions[session_id] = session
        
        return session
    
    def translate_in_session(
        self,
        session_id: str,
        text: str,
        context_tags: Optional[List[str]] = None,
    ) -> Optional[TranslationResult]:
        """
        在会话中翻译
        
        Args:
            session_id: 会话ID
            text: 文本
            context_tags: 上下文标签
            
        Returns:
            翻译结果
        """
        session = self._sessions.get(session_id)
        if not session:
            return None
        
        result = self.translate(
            text=text,
            source_lang=session.source_language,
            target_lang=session.target_language,
            target_politeness=session.politeness_level,
            context_tags=context_tags,
        )
        
        # 更新会话统计
        session.translation_history.append(result)
        session.total_translations += 1
        session.cultural_adjustments_count += len(result.cultural_adjustments)
        
        return result
    
    def get_session(self, session_id: str) -> Optional[RealTimeTranslationSession]:
        """获取会话"""
        return self._sessions.get(session_id)
    
    def close_session(self, session_id: str):
        """关闭会话"""
        if session_id in self._sessions:
            del self._sessions[session_id]
    
    def set_translation_engine(self, engine: BaseTranslationEngine):
        """设置翻译引擎"""
        self._translation_engine = engine


# ==================== 工具函数 ====================

def create_translator(
    source_lang: str = "zh",
    target_lang: str = "en",
    politeness: str = "polite"
) -> CrossLanguageTranslator:
    """创建翻译器"""
    lang_map = {
        "zh": LanguageCode.ZH,
        "en": LanguageCode.EN,
        "ja": LanguageCode.JA,
        "ko": LanguageCode.KO,
    }
    
    politeness_map = {
        "informal": PolitenessLevel.INFORMAL,
        "neutral": PolitenessLevel.NEUTRAL,
        "polite": PolitenessLevel.POLITE,
        "formal": PolitenessLevel.FORMAL,
        "humble": PolitenessLevel.HUMBLE,
    }
    
    return CrossLanguageTranslator(
        default_source_lang=lang_map.get(source_lang, LanguageCode.ZH),
        default_target_lang=lang_map.get(target_lang, LanguageCode.EN),
        default_politeness=politeness_map.get(politeness, PolitenessLevel.POLITE),
    )


# ==================== 简单测试 ====================

if __name__ == "__main__":
    print("=" * 70)
    print("跨语言实时文化适配翻译模块 - 测试")
    print("=" * 70)
    
    # 创建翻译器
    translator = create_translator(
        source_lang="zh",
        target_lang="en",
        politeness="polite"
    )
    
    # 测试1: 中式客套话翻译
    print("\n" + "=" * 60)
    print("测试1: 中式客套话 → 英文（文化适配）")
    print("=" * 60)
    
    test_phrases_zh_en = [
        ("我尽量", ["business"]),
        ("我考虑一下", ["business"]),
        ("哪里哪里", ["casual"]),
        ("李总", ["business"]),
        ("有空来玩", ["casual"]),
    ]
    
    for phrase, context in test_phrases_zh_en:
        result = translator.translate(
            text=phrase,
            source_lang=LanguageCode.ZH,
            target_lang=LanguageCode.EN,
            context_tags=context,
            apply_cultural_adaptation=True
        )
        
        print(f"\n原文: {phrase}")
        print(f"翻译: {result.translated_text}")
        print(f"置信度: {result.confidence:.2f}")
        print(f"原始礼貌度: {result.original_politeness.value}")
        print(f"调整后礼貌度: {result.adjusted_politeness.value}")
        
        if result.cultural_adjustments:
            print(f"文化调整 ({len(result.cultural_adjustments)} 处):")
            for hint in result.cultural_adjustments:
                print(f"  - 类型: {hint.adjustment_type}")
                print(f"    说明: {hint.cultural_note}")
    
    # 测试2: 英文直接表达 → 中文委婉
    print("\n" + "=" * 60)
    print("测试2: 英文直接表达 → 中文委婉（文化适配）")
    print("=" * 60)
    
    test_phrases_en_zh = [
        ("You must do this", ["business"]),
        ("No, that's not possible", ["business"]),
        ("You are excellent", ["casual"]),
    ]
    
    for phrase, context in test_phrases_en_zh:
        result = translator.translate(
            text=phrase,
            source_lang=LanguageCode.EN,
            target_lang=LanguageCode.ZH,
            context_tags=context,
            apply_cultural_adaptation=True
        )
        
        print(f"\n原文: {phrase}")
        print(f"翻译: {result.translated_text}")
        
        if result.cultural_adjustments:
            print(f"文化调整 ({len(result.cultural_adjustments)} 处):")
            for hint in result.cultural_adjustments:
                print(f"  - 说明: {hint.cultural_note}")
    
    # 测试3: 商务用语
    print("\n" + "=" * 60)
    print("测试3: 商务用语翻译")
    print("=" * 60)
    
    business_phrases = [
        ("请知悉", ["business", "formal"]),
        ("请查收", ["business", "formal"]),
        ("期待回复", ["business", "formal"]),
    ]
    
    for phrase, context in business_phrases:
        result = translator.translate(
            text=phrase,
            source_lang=LanguageCode.ZH,
            target_lang=LanguageCode.EN,
            context_tags=context,
            apply_cultural_adaptation=True
        )
        
        print(f"\n中文: {phrase}")
        print(f"英文: {result.translated_text}")
    
    # 测试4: 实时翻译会话
    print("\n" + "=" * 60)
    print("测试4: 实时翻译会话")
    print("=" * 60)
    
    session = translator.create_session(
        source_lang=LanguageCode.ZH,
        target_lang=LanguageCode.EN,
        politeness_level=PolitenessLevel.POLITE,
    )
    
    print(f"会话ID: {session.session_id}")
    print(f"源语言: {session.source_language.value}")
    print(f"目标语言: {session.target_language.value}")
    print(f"礼貌程度: {session.politeness_level.value}")
    
    # 在会话中翻译
    conversation = [
        "李总，这个项目请您审阅。",
        "我考虑一下，有问题再联系你。",
        "好的，期待您的回复。",
    ]
    
    print(f"\n模拟会议对话:")
    for i, text in enumerate(conversation, 1):
        result = translator.translate_in_session(
            session_id=session.session_id,
            text=text,
            context_tags=["business", "formal"],
        )
        
        if result:
            print(f"\n  {i}. 中文: {text}")
            print(f"     英文: {result.translated_text}")
            if result.cultural_adjustments:
                print(f"     [文化调整: {len(result.cultural_adjustments)} 处]")
    
    # 会话统计
    print(f"\n会话统计:")
    print(f"  总翻译数: {session.total_translations}")
    print(f"  文化调整数: {session.cultural_adjustments_count}")
    print(f"  历史记录数: {len(session.translation_history)}")
    
    print("\n" + "=" * 70)
    print("测试完成")
    print("=" * 70)
