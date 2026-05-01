#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于声纹的自动化合规审计模块

核心功能：
1. 声纹注册与验证：识别特定人员（如财务负责人、高管）
2. 承诺性发言检测：自动检测承诺、保证、确认等关键语句
3. 不可篡改审计日志：带时间戳、哈希值、数字签名
4. 关键人员管理：管理需要特别关注的角色
5. 合规报告生成：生成满足金融/政务场景的合规报告

设计思路：
- 声纹识别：使用MFCC特征 + 余弦相似度（轻量级方案）
- 审计日志：区块链式哈希链，确保不可篡改
- 关键人员：可配置的角色和权限
"""

import os
import sys
import re
import json
import hashlib
import hmac
import uuid
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import defaultdict
from pathlib import Path

# 尝试导入依赖
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("警告: numpy未安装，声纹识别功能将受限")

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    print("警告: librosa未安装，高级声纹特征提取将受限")


# ==================== 枚举定义 ====================

class SpeakerRole(str, Enum):
    """说话人角色"""
    CEO = "ceo"                    # 首席执行官
    CFO = "cfo"                    # 财务负责人
    COO = "coo"                    # 首席运营官
    LEGAL = "legal"                # 法务负责人
    COMPLIANCE = "compliance"      # 合规负责人
    AUDITOR = "auditor"            # 审计人员
    EXECUTIVE = "executive"        # 高管
    MANAGER = "manager"            # 经理
    EMPLOYEE = "employee"          # 普通员工
    GUEST = "guest"                # 访客


class PromiseType(str, Enum):
    """承诺类型"""
    FINANCIAL = "financial"        # 财务承诺（预算、支出、投资）
    DEADLINE = "deadline"          # 时间承诺（截止日期、交付时间）
    QUALITY = "quality"            # 质量承诺
    COMPLIANCE = "compliance"      # 合规承诺
    STRATEGIC = "strategic"        # 战略承诺
    GENERAL = "general"            # 一般承诺


class AuditLogType(str, Enum):
    """审计日志类型"""
    PROMISE = "promise"            # 承诺性发言
    AGREEMENT = "agreement"        # 协议达成
    DECISION = "decision"          # 决策
    CONFLICT = "conflict"          # 冲突/异议
    COMPLIANCE_CHECK = "compliance_check"  # 合规检查
    SYSTEM = "system"              # 系统事件


class VerificationStatus(str, Enum):
    """验证状态"""
    VERIFIED = "verified"          # 已验证
    UNVERIFIED = "unverified"      # 未验证
    MISMATCH = "mismatch"          # 不匹配
    AMBIGUOUS = "ambiguous"        # 模糊


# ==================== 数据结构 ====================

@dataclass
class Voiceprint:
    """声纹数据"""
    speaker_id: str                    # 说话人ID
    speaker_name: str                  # 说话人姓名
    role: SpeakerRole = SpeakerRole.EMPLOYEE
    
    # 特征数据
    mfcc_features: Optional[np.ndarray] = None  # MFCC特征（numpy数组）
    mfcc_mean: List[float] = field(default_factory=list)  # MFCC均值（用于序列化）
    mfcc_std: List[float] = field(default_factory=list)   # MFCC标准差
    
    # 注册信息
    registered_at: datetime = field(default_factory=datetime.now)
    sample_count: int = 0              # 注册样本数量
    
    # 元数据
    department: str = ""               # 部门
    position: str = ""                 # 职位
    is_key_personnel: bool = False     # 是否关键人员
    
    # 用于JSON序列化
    def to_dict(self) -> Dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "role": self.role.value,
            "mfcc_mean": self.mfcc_mean,
            "mfcc_std": self.mfcc_std,
            "registered_at": self.registered_at.isoformat(),
            "sample_count": self.sample_count,
            "department": self.department,
            "position": self.position,
            "is_key_personnel": self.is_key_personnel,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Voiceprint':
        vp = cls(
            speaker_id=data["speaker_id"],
            speaker_name=data["speaker_name"],
            role=SpeakerRole(data.get("role", "employee")),
            mfcc_mean=data.get("mfcc_mean", []),
            mfcc_std=data.get("mfcc_std", []),
            sample_count=data.get("sample_count", 0),
            department=data.get("department", ""),
            position=data.get("position", ""),
            is_key_personnel=data.get("is_key_personnel", False),
        )
        
        if "registered_at" in data:
            vp.registered_at = datetime.fromisoformat(data["registered_at"])
        
        # 重建numpy数组
        if vp.mfcc_mean:
            vp.mfcc_features = np.array(vp.mfcc_mean)
        
        return vp


@dataclass
class PromiseDetection:
    """承诺检测结果"""
    text: str                         # 原始文本
    promise_type: PromiseType         # 承诺类型
    confidence: float                 # 置信度
    
    # 关键信息提取
    amount: Optional[float] = None    # 金额（如果是财务承诺）
    currency: str = "CNY"             # 货币
    deadline: Optional[str] = None    # 截止日期
    subject: str = ""                 # 承诺主题
    
    # 匹配的关键词
    matched_keywords: List[str] = field(default_factory=list)
    
    # 时间信息
    start_time: float = 0.0
    end_time: float = 0.0


@dataclass
class AuditLogEntry:
    """审计日志条目（不可篡改）"""
    # 基础信息
    log_id: str                       # 日志ID（UUID）
    log_type: AuditLogType           # 日志类型
    timestamp: datetime               # 时间戳（UTC）
    
    # 说话人信息
    speaker_id: str                   # 说话人ID
    speaker_name: str                 # 说话人姓名
    speaker_role: SpeakerRole         # 说话人角色
    verification_status: VerificationStatus  # 声纹验证状态
    verification_confidence: float    # 验证置信度
    
    # 内容信息
    content: str                      # 内容（文本）
    promise_detection: Optional[Dict[str, Any]] = None  # 承诺检测结果
    
    # 不可篡改验证
    previous_hash: str = ""           # 前一条日志哈希（区块链式）
    current_hash: str = ""            # 当前日志哈希
    signature: str = ""               # 数字签名（HMAC）
    
    # 元数据
    meeting_id: str = ""              # 会议ID
    segment_id: str = ""              # 分段ID
    audio_hash: str = ""              # 音频哈希（可选）
    
    # 序列化
    def to_dict(self) -> Dict[str, Any]:
        return {
            "log_id": self.log_id,
            "log_type": self.log_type.value,
            "timestamp": self.timestamp.isoformat(),
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "speaker_role": self.speaker_role.value,
            "verification_status": self.verification_status.value,
            "verification_confidence": self.verification_confidence,
            "content": self.content,
            "promise_detection": self.promise_detection,
            "previous_hash": self.previous_hash,
            "current_hash": self.current_hash,
            "signature": self.signature,
            "meeting_id": self.meeting_id,
            "segment_id": self.segment_id,
            "audio_hash": self.audio_hash,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AuditLogEntry':
        entry = cls(
            log_id=data["log_id"],
            log_type=AuditLogType(data["log_type"]),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            speaker_id=data["speaker_id"],
            speaker_name=data["speaker_name"],
            speaker_role=SpeakerRole(data["speaker_role"]),
            verification_status=VerificationStatus(data["verification_status"]),
            verification_confidence=data.get("verification_confidence", 0.0),
            content=data["content"],
            promise_detection=data.get("promise_detection"),
            previous_hash=data.get("previous_hash", ""),
            current_hash=data.get("current_hash", ""),
            signature=data.get("signature", ""),
            meeting_id=data.get("meeting_id", ""),
            segment_id=data.get("segment_id", ""),
            audio_hash=data.get("audio_hash", ""),
        )
        return entry
    
    def calculate_hash(self) -> str:
        """计算当前日志的哈希值"""
        hash_content = (
            f"{self.log_id}|{self.timestamp.isoformat()}|"
            f"{self.speaker_id}|{self.content}|"
            f"{self.previous_hash}"
        )
        return hashlib.sha256(hash_content.encode('utf-8')).hexdigest()


@dataclass
class ComplianceReport:
    """合规报告"""
    report_id: str
    generated_at: datetime
    meeting_id: str
    
    # 统计信息
    total_promises: int = 0
    verified_promises: int = 0
    key_personnel_promises: int = 0
    
    # 按类型统计
    promise_by_type: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    promise_by_role: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    
    # 关键承诺
    critical_promises: List[Dict[str, Any]] = field(default_factory=list)
    
    # 验证统计
    verification_stats: Dict[str, Any] = field(default_factory=dict)
    
    # 风险评估
    risk_assessment: Dict[str, Any] = field(default_factory=dict)
    
    # 建议
    recommendations: List[str] = field(default_factory=list)


# ==================== 承诺检测规则 ====================

PROMISE_PATTERNS = {
    PromiseType.FINANCIAL: [
        (r"(\d+(?:\.\d+)?)\s*[万万亿亿]?\s*[元块]", "金额"),
        (r"预算\s*(\d+(?:\.\d+)?)", "预算"),
        (r"投资\s*(\d+(?:\.\d+)?)", "投资"),
        (r"支出\s*(\d+(?:\.\d+)?)", "支出"),
        (r"成本\s*(\d+(?:\.\d+)?)", "成本"),
        (r"人民币\s*(\d+(?:\.\d+)?)", "金额"),
        (r"(\d+(?:\.\d+)?)\s*万", "金额"),
        (r"(\d+(?:\.\d+)?)\s*亿", "金额"),
    ],
    
    PromiseType.DEADLINE: [
        (r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", "日期"),
        (r"(\d{1,2})\s*月\s*(\d{1,2})\s*日", "日期"),
        (r"(\d+)\s*天内", "天数"),
        (r"(\d+)\s*周内", "周数"),
        (r"(\d+)\s*个月内", "月数"),
        (r"(\d+)\s*季度内", "季度"),
        (r"年底", "年底"),
        (r"月末", "月末"),
        (r"季度末", "季度末"),
    ],
    
    PromiseType.QUALITY: [
        (r"保质保量", "质量"),
        (r"高标准", "高标准"),
        (r"零缺陷", "零缺陷"),
        (r"100%|百分之百", "百分比"),
        (r"符合标准", "标准"),
        (r"满足要求", "要求"),
    ],
    
    PromiseType.COMPLIANCE: [
        (r"合规", "合规"),
        (r"符合规定", "规定"),
        (r"合法", "合法"),
        (r"按照流程", "流程"),
        (r"审批", "审批"),
        (r"审核", "审核"),
        (r"审计", "审计"),
    ],
    
    PromiseType.STRATEGIC: [
        (r"战略", "战略"),
        (r"长期", "长期"),
        (r"目标", "目标"),
        (r"愿景", "愿景"),
        (r"规划", "规划"),
        (r"布局", "布局"),
    ],
}

# 承诺触发词（必须包含这些词才可能是承诺）
PROMISE_TRIGGERS = [
    "保证", "承诺", "确保", "一定", "肯定", "绝对", "必定",
    "负责", "承担", "担保", "没问题", "交给我", "我来",
    "按时", "按期", "如期", "确保完成", "确保交付",
    "必须", "应当", "需要", "要", "得",
    "同意", "赞成", "支持", "没问题", "可以", "行",
]

# 金额单位转换
CURRENCY_MULTIPLIERS = {
    "万": 10000,
    "亿": 100000000,
    "千": 1000,
    "百": 100,
}


# ==================== 声纹合规审计器 ====================

class VoiceprintAuditor:
    """
    基于声纹的自动化合规审计器
    
    核心功能：
    1. 声纹注册与验证
    2. 承诺性发言检测
    3. 不可篡改审计日志
    4. 合规报告生成
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        hmac_secret: Optional[str] = None,
        storage_path: Optional[str] = None
    ):
        self.sample_rate = sample_rate
        
        # HMAC密钥（用于数字签名）
        self._hmac_secret = hmac_secret or os.environ.get(
            "AUDITOR_HMAC_SECRET",
            "default_secret_change_in_production"
        ).encode('utf-8')
        
        # 存储路径
        self._storage_path = storage_path
        if self._storage_path:
            os.makedirs(self._storage_path, exist_ok=True)
        
        # 声纹库
        self._voiceprints: Dict[str, Voiceprint] = {}
        
        # 审计日志链（区块链式）
        self._audit_logs: List[AuditLogEntry] = []
        self._last_hash: str = ""
        
        # 阈值
        self._verification_threshold = 0.7  # 声纹验证阈值
        self._promise_confidence_threshold = 0.5  # 承诺检测阈值
        
        # 加载默认关键人员角色
        self._key_roles = {
            SpeakerRole.CEO,
            SpeakerRole.CFO,
            SpeakerRole.COMPLIANCE,
            SpeakerRole.LEGAL,
            SpeakerRole.EXECUTIVE,
        }
    
    # ==================== 声纹管理 ====================
    
    def register_voiceprint(
        self,
        speaker_id: str,
        speaker_name: str,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        role: SpeakerRole = SpeakerRole.EMPLOYEE,
        department: str = "",
        position: str = "",
        is_key_personnel: bool = False
    ) -> Voiceprint:
        """
        注册声纹
        
        Args:
            speaker_id: 说话人ID
            speaker_name: 说话人姓名
            audio_data: 音频数据
            sample_rate: 采样率
            role: 角色
            department: 部门
            position: 职位
            is_key_personnel: 是否关键人员
            
        Returns:
            声纹对象
        """
        # 提取MFCC特征
        mfcc_features = self._extract_mfcc(audio_data, sample_rate)
        
        # 计算均值和标准差（用于比较）
        if mfcc_features is not None and len(mfcc_features) > 0:
            mfcc_mean = list(np.mean(mfcc_features, axis=0))
            mfcc_std = list(np.std(mfcc_features, axis=0))
        else:
            mfcc_mean = []
            mfcc_std = []
        
        # 创建或更新声纹
        if speaker_id in self._voiceprints:
            vp = self._voiceprints[speaker_id]
            vp.sample_count += 1
            
            # 更新特征（简单平均）
            if mfcc_mean and vp.mfcc_mean:
                vp.mfcc_mean = [
                    (old * (vp.sample_count - 1) + new) / vp.sample_count
                    for old, new in zip(vp.mfcc_mean, mfcc_mean)
                ]
        else:
            vp = Voiceprint(
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                role=role,
                mfcc_features=mfcc_features,
                mfcc_mean=mfcc_mean,
                mfcc_std=mfcc_std,
                sample_count=1,
                department=department,
                position=position,
                is_key_personnel=is_key_personnel or role in self._key_roles,
            )
        
        self._voiceprints[speaker_id] = vp
        
        # 持久化
        if self._storage_path:
            self._save_voiceprint(vp)
        
        return vp
    
    def verify_voiceprint(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        claimed_speaker_id: Optional[str] = None
    ) -> Tuple[VerificationStatus, float, Optional[str]]:
        """
        验证声纹
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
            claimed_speaker_id: 声明的说话人ID（可选，用于1:1验证）
            
        Returns:
            (验证状态, 置信度, 匹配的说话人ID)
        """
        if not NUMPY_AVAILABLE or not self._voiceprints:
            return VerificationStatus.UNVERIFIED, 0.0, None
        
        # 提取特征
        mfcc_features = self._extract_mfcc(audio_data, sample_rate)
        if mfcc_features is None or len(mfcc_features) == 0:
            return VerificationStatus.UNVERIFIED, 0.0, None
        
        query_mean = np.mean(mfcc_features, axis=0)
        
        # 1:1验证
        if claimed_speaker_id and claimed_speaker_id in self._voiceprints:
            vp = self._voiceprints[claimed_speaker_id]
            if not vp.mfcc_mean:
                return VerificationStatus.UNVERIFIED, 0.0, claimed_speaker_id
            
            reference_mean = np.array(vp.mfcc_mean)
            similarity = self._cosine_similarity(query_mean, reference_mean)
            
            if similarity >= self._verification_threshold:
                return VerificationStatus.VERIFIED, similarity, claimed_speaker_id
            else:
                return VerificationStatus.MISMATCH, similarity, claimed_speaker_id
        
        # 1:N识别
        best_match = None
        best_similarity = 0.0
        
        for speaker_id, vp in self._voiceprints.items():
            if not vp.mfcc_mean:
                continue
            
            reference_mean = np.array(vp.mfcc_mean)
            similarity = self._cosine_similarity(query_mean, reference_mean)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = speaker_id
        
        if best_match and best_similarity >= self._verification_threshold:
            return VerificationStatus.VERIFIED, best_similarity, best_match
        elif best_match:
            return VerificationStatus.AMBIGUOUS, best_similarity, best_match
        else:
            return VerificationStatus.UNVERIFIED, 0.0, None
    
    def _extract_mfcc(
        self,
        audio_data: np.ndarray,
        sample_rate: int
    ) -> Optional[np.ndarray]:
        """提取MFCC特征"""
        if not LIBROSA_AVAILABLE:
            # 简单替代方案：使用能量统计
            return self._extract_simple_features(audio_data)
        
        try:
            # 重采样到16kHz
            if sample_rate != 16000:
                audio_data = librosa.resample(
                    audio_data, 
                    orig_sr=sample_rate, 
                    target_sr=16000
                )
                sample_rate = 16000
            
            # 提取MFCC
            mfcc = librosa.feature.mfcc(
                y=audio_data,
                sr=sample_rate,
                n_mfcc=13,
                n_fft=512,
                hop_length=256
            )
            
            # 添加一阶和二阶差分
            delta_mfcc = librosa.feature.delta(mfcc)
            delta2_mfcc = librosa.feature.delta(mfcc, order=2)
            
            # 合并
            combined = np.vstack([mfcc, delta_mfcc, delta2_mfcc])
            
            return combined.T  # 转置为 (时间帧, 特征数)
            
        except Exception as e:
            print(f"MFCC提取失败: {e}")
            return self._extract_simple_features(audio_data)
    
    def _extract_simple_features(self, audio_data: np.ndarray) -> Optional[np.ndarray]:
        """提取简单特征（备用方案）"""
        if not NUMPY_AVAILABLE:
            return None
        
        try:
            # 分帧
            frame_size = 512
            hop_size = 256
            num_frames = max(1, (len(audio_data) - frame_size) // hop_size + 1)
            
            features = []
            for i in range(num_frames):
                start = i * hop_size
                end = start + frame_size
                if end > len(audio_data):
                    break
                
                frame = audio_data[start:end]
                
                # 能量特征
                energy = np.mean(frame ** 2)
                energy_std = np.std(frame ** 2)
                
                # 过零率
                zcr = np.mean(np.abs(np.diff(np.sign(frame)))) / 2
                
                features.append([energy, energy_std, zcr])
            
            return np.array(features)
            
        except Exception as e:
            print(f"简单特征提取失败: {e}")
            return None
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """计算余弦相似度"""
        if not NUMPY_AVAILABLE:
            return 0.0
        
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return float(np.dot(a, b) / (norm_a * norm_b))
    
    # ==================== 承诺检测 ====================
    
    def detect_promise(self, text: str) -> Optional[PromiseDetection]:
        """
        检测承诺性发言
        
        Args:
            text: 文本内容
            
        Returns:
            承诺检测结果（如果检测到）
        """
        if not text or not text.strip():
            return None
        
        text_lower = text.lower()
        
        # 1. 检查是否包含承诺触发词
        has_trigger = any(trigger in text_lower for trigger in PROMISE_TRIGGERS)
        if not has_trigger:
            return None
        
        # 2. 检测各类型承诺
        promise_types = []
        matched_keywords = []
        amount = None
        deadline = None
        
        for promise_type, patterns in PROMISE_PATTERNS.items():
            for pattern, _ in patterns:
                matches = re.findall(pattern, text_lower)
                if matches:
                    promise_types.append(promise_type)
                    matched_keywords.extend([str(m) for m in matches])
                    
                    # 提取金额
                    if promise_type == PromiseType.FINANCIAL:
                        for match in matches:
                            if isinstance(match, tuple):
                                num_str = match[0] if match else ""
                            else:
                                num_str = str(match)
                            
                            try:
                                num = float(num_str)
                                
                                # 检查单位
                                for unit, multiplier in CURRENCY_MULTIPLIERS.items():
                                    if unit in text_lower[text_lower.find(num_str):]:
                                        num *= multiplier
                                        break
                                
                                amount = num if amount is None else max(amount, num)
                            except:
                                pass
                    
                    # 提取截止日期
                    if promise_type == PromiseType.DEADLINE:
                        for match in matches:
                            if isinstance(match, tuple):
                                if len(match) >= 3:
                                    try:
                                        year = int(match[0]) if match[0] else datetime.now().year
                                        month = int(match[1])
                                        day = int(match[2])
                                        deadline = f"{year}-{month:02d}-{day:02d}"
                                    except:
                                        pass
                            elif isinstance(match, str):
                                if match in ["年底", "月末", "季度末"]:
                                    deadline = match
        
        # 3. 确定主要承诺类型
        if not promise_types:
            # 没有匹配到具体类型，但有触发词，归为一般承诺
            promise_type = PromiseType.GENERAL
            confidence = 0.5
        else:
            # 统计最多的类型
            from collections import Counter
            type_counts = Counter(promise_types)
            promise_type = type_counts.most_common(1)[0][0]
            
            # 计算置信度
            confidence = min(1.0, 0.5 + len(matched_keywords) * 0.1)
        
        # 4. 确定承诺主题
        subject = self._extract_promise_subject(text)
        
        return PromiseDetection(
            text=text,
            promise_type=promise_type,
            confidence=confidence,
            amount=amount,
            deadline=deadline,
            subject=subject,
            matched_keywords=list(set(matched_keywords))[:10],
        )
    
    def _extract_promise_subject(self, text: str) -> str:
        """提取承诺主题"""
        # 简单实现：提取关键词
        keywords = [
            "项目", "任务", "工作", "报告", "计划", "方案",
            "预算", "投资", "支出", "成本", "费用",
            "交付", "完成", "上线", "发布", "验收",
            "会议", "沟通", "协调", "讨论", "调研",
        ]
        
        for kw in keywords:
            if kw in text:
                return kw
        
        # 默认取前20个字符
        return text[:20] + "..." if len(text) > 20 else text
    
    # ==================== 审计日志 ====================
    
    def create_audit_log(
        self,
        speaker_id: str,
        speaker_name: str,
        speaker_role: SpeakerRole,
        content: str,
        log_type: AuditLogType = AuditLogType.PROMISE,
        verification_status: VerificationStatus = VerificationStatus.UNVERIFIED,
        verification_confidence: float = 0.0,
        promise_detection: Optional[PromiseDetection] = None,
        meeting_id: str = "",
        segment_id: str = "",
        audio_data: Optional[np.ndarray] = None,
    ) -> AuditLogEntry:
        """
        创建审计日志条目（不可篡改）
        
        Args:
            speaker_id: 说话人ID
            speaker_name: 说话人姓名
            speaker_role: 说话人角色
            content: 内容
            log_type: 日志类型
            verification_status: 声纹验证状态
            verification_confidence: 验证置信度
            promise_detection: 承诺检测结果
            meeting_id: 会议ID
            segment_id: 分段ID
            audio_data: 音频数据（用于计算哈希）
            
        Returns:
            审计日志条目
        """
        # 创建日志条目
        entry = AuditLogEntry(
            log_id=str(uuid.uuid4()),
            log_type=log_type,
            timestamp=datetime.now(timezone.utc),
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            speaker_role=speaker_role,
            verification_status=verification_status,
            verification_confidence=verification_confidence,
            content=content,
            promise_detection=(
                asdict(promise_detection) if promise_detection else None
            ),
            previous_hash=self._last_hash,
            meeting_id=meeting_id,
            segment_id=segment_id,
        )
        
        # 计算音频哈希
        if audio_data is not None and NUMPY_AVAILABLE:
            entry.audio_hash = hashlib.sha256(
                audio_data.tobytes()
            ).hexdigest()
        
        # 计算当前哈希
        entry.current_hash = entry.calculate_hash()
        
        # 计算数字签名（HMAC）
        entry.signature = hmac.new(
            self._hmac_secret,
            entry.current_hash.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
        
        # 添加到日志链
        self._audit_logs.append(entry)
        self._last_hash = entry.current_hash
        
        # 持久化
        if self._storage_path:
            self._save_audit_log(entry)
        
        return entry
    
    def verify_log_chain(self) -> Tuple[bool, List[str]]:
        """
        验证整个日志链的完整性
        
        Returns:
            (是否完整, 错误列表)
        """
        errors = []
        previous_hash = ""
        
        for i, entry in enumerate(self._audit_logs):
            # 验证前一个哈希
            if entry.previous_hash != previous_hash:
                errors.append(
                    f"条目 {i} ({entry.log_id}): 前一个哈希不匹配"
                )
            
            # 验证当前哈希
            expected_hash = entry.calculate_hash()
            if entry.current_hash != expected_hash:
                errors.append(
                    f"条目 {i} ({entry.log_id}): 当前哈希不匹配"
                )
            
            # 验证签名
            expected_signature = hmac.new(
                self._hmac_secret,
                expected_hash.encode('utf-8'),
                hashlib.sha256
            ).hexdigest()
            
            if entry.signature != expected_signature:
                errors.append(
                    f"条目 {i} ({entry.log_id}): 签名验证失败"
                )
            
            previous_hash = entry.current_hash
        
        return (len(errors) == 0, errors)
    
    # ==================== 合规报告 ====================
    
    def generate_compliance_report(
        self,
        meeting_id: str = ""
    ) -> ComplianceReport:
        """
        生成合规报告
        
        Args:
            meeting_id: 会议ID（可选，筛选特定会议）
            
        Returns:
            合规报告
        """
        report = ComplianceReport(
            report_id=str(uuid.uuid4()),
            generated_at=datetime.now(timezone.utc),
            meeting_id=meeting_id,
        )
        
        # 筛选日志
        logs = self._audit_logs
        if meeting_id:
            logs = [log for log in logs if log.meeting_id == meeting_id]
        
        if not logs:
            return report
        
        # 统计
        promise_logs = [log for log in logs if log.log_type == AuditLogType.PROMISE]
        
        report.total_promises = len(promise_logs)
        report.verified_promises = sum(
            1 for log in promise_logs
            if log.verification_status == VerificationStatus.VERIFIED
        )
        
        # 按类型和角色统计
        for log in promise_logs:
            # 类型统计
            if log.promise_detection:
                promise_type = log.promise_detection.get("promise_type", "general")
                report.promise_by_type[promise_type] += 1
            
            # 角色统计
            report.promise_by_role[log.speaker_role.value] += 1
            
            # 关键人员承诺
            vp = self._voiceprints.get(log.speaker_id)
            if vp and vp.is_key_personnel:
                report.key_personnel_promises += 1
            
            # 关键承诺（财务、高金额、关键人员）
            is_critical = False
            critical_reasons = []
            
            if log.promise_detection:
                p_type = log.promise_detection.get("promise_type")
                amount = log.promise_detection.get("amount")
                
                if p_type == PromiseType.FINANCIAL.value:
                    is_critical = True
                    critical_reasons.append("财务承诺")
                
                if amount and amount >= 100000:  # 10万以上
                    is_critical = True
                    critical_reasons.append(f"高金额承诺: {amount}元")
            
            if vp and vp.is_key_personnel:
                is_critical = True
                critical_reasons.append(f"关键人员: {log.speaker_name}")
            
            if log.verification_status != VerificationStatus.VERIFIED:
                is_critical = True
                critical_reasons.append(f"未验证: {log.verification_status.value}")
            
            if is_critical:
                report.critical_promises.append({
                    "log_id": log.log_id,
                    "timestamp": log.timestamp.isoformat(),
                    "speaker": log.speaker_name,
                    "role": log.speaker_role.value,
                    "content": log.content,
                    "promise_detection": log.promise_detection,
                    "verification_status": log.verification_status.value,
                    "critical_reasons": critical_reasons,
                })
        
        # 验证统计
        verified_count = sum(
            1 for log in logs
            if log.verification_status == VerificationStatus.VERIFIED
        )
        unverified_count = sum(
            1 for log in logs
            if log.verification_status == VerificationStatus.UNVERIFIED
        )
        mismatch_count = sum(
            1 for log in logs
            if log.verification_status == VerificationStatus.MISMATCH
        )
        
        report.verification_stats = {
            "total": len(logs),
            "verified": verified_count,
            "unverified": unverified_count,
            "mismatch": mismatch_count,
            "verified_rate": verified_count / len(logs) if logs else 0,
        }
        
        # 风险评估
        report.risk_assessment = self._assess_compliance_risks(logs)
        
        # 建议
        report.recommendations = self._generate_recommendations(report)
        
        return report
    
    def _assess_compliance_risks(self, logs: List[AuditLogEntry]) -> Dict[str, Any]:
        """评估合规风险"""
        risks = {
            "overall_risk": "low",
            "risk_factors": [],
            "risk_score": 0.0,
        }
        
        if not logs:
            return risks
        
        risk_score = 0.0
        
        # 检查未验证的承诺
        unverified_promises = sum(
            1 for log in logs
            if log.log_type == AuditLogType.PROMISE
            and log.verification_status != VerificationStatus.VERIFIED
        )
        
        if unverified_promises > 0:
            risk_score += unverified_promises * 0.2
            risks["risk_factors"].append({
                "type": "unverified_promises",
                "count": unverified_promises,
                "description": f"存在 {unverified_promises} 条未验证的承诺性发言",
            })
        
        # 检查关键人员承诺
        key_promises = sum(
            1 for log in logs
            if log.promise_detection
            and self._voiceprints.get(log.speaker_id, None)
            and self._voiceprints[log.speaker_id].is_key_personnel
        )
        
        if key_promises > 0:
            risks["risk_factors"].append({
                "type": "key_personnel_promises",
                "count": key_promises,
                "description": f"关键人员做出 {key_promises} 条承诺，需要重点跟进",
            })
        
        # 检查财务承诺
        financial_promises = sum(
            1 for log in logs
            if log.promise_detection
            and log.promise_detection.get("promise_type") == PromiseType.FINANCIAL.value
        )
        
        if financial_promises > 0:
            risk_score += financial_promises * 0.15
            risks["risk_factors"].append({
                "type": "financial_promises",
                "count": financial_promises,
                "description": f"存在 {financial_promises} 条财务相关承诺",
            })
        
        # 确定风险等级
        if risk_score >= 0.8:
            risks["overall_risk"] = "high"
        elif risk_score >= 0.4:
            risks["overall_risk"] = "medium"
        else:
            risks["overall_risk"] = "low"
        
        risks["risk_score"] = risk_score
        
        return risks
    
    def _generate_recommendations(self, report: ComplianceReport) -> List[str]:
        """生成合规建议"""
        recommendations = []
        
        # 未验证承诺
        unverified = report.total_promises - report.verified_promises
        if unverified > 0:
            recommendations.append(
                f"存在 {unverified} 条未验证的承诺性发言，"
                f"建议进行声纹验证以确保发言人员身份"
            )
        
        # 关键人员承诺
        if report.key_personnel_promises > 0:
            recommendations.append(
                f"关键人员做出 {report.key_personnel_promises} 条承诺，"
                f"建议记录并建立跟进机制"
            )
        
        # 财务承诺
        financial_count = report.promise_by_type.get(PromiseType.FINANCIAL.value, 0)
        if financial_count > 0:
            recommendations.append(
                f"检测到 {financial_count} 条财务相关承诺，"
                f"建议纳入财务审批流程跟踪"
            )
        
        # 高风险
        if report.risk_assessment.get("overall_risk") == "high":
            recommendations.append(
                "本次会议风险等级为 HIGH，建议合规部门进行专项审查"
            )
        
        # 默认建议
        if not recommendations:
            recommendations.append(
                "本次会议合规情况良好，建议继续保持当前的记录和验证流程"
            )
        
        return recommendations
    
    # ==================== 持久化 ====================
    
    def _save_voiceprint(self, vp: Voiceprint):
        """保存声纹"""
        if not self._storage_path:
            return
        
        voiceprint_dir = os.path.join(self._storage_path, "voiceprints")
        os.makedirs(voiceprint_dir, exist_ok=True)
        
        file_path = os.path.join(voiceprint_dir, f"{vp.speaker_id}.json")
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(vp.to_dict(), f, ensure_ascii=False, indent=2)
    
    def _save_audit_log(self, entry: AuditLogEntry):
        """保存审计日志"""
        if not self._storage_path:
            return
        
        logs_dir = os.path.join(self._storage_path, "audit_logs")
        os.makedirs(logs_dir, exist_ok=True)
        
        # 按日期分组
        date_str = entry.timestamp.strftime("%Y%m%d")
        date_dir = os.path.join(logs_dir, date_str)
        os.makedirs(date_dir, exist_ok=True)
        
        file_path = os.path.join(date_dir, f"{entry.log_id}.json")
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(entry.to_dict(), f, ensure_ascii=False, indent=2)
        
        # 追加到链式日志文件
        chain_file = os.path.join(logs_dir, "chain.jsonl")
        with open(chain_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
    
    def load_voiceprints(self, directory: str):
        """从目录加载声纹"""
        if not os.path.exists(directory):
            return
        
        for filename in os.listdir(directory):
            if filename.endswith(".json"):
                file_path = os.path.join(directory, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        vp = Voiceprint.from_dict(data)
                        self._voiceprints[vp.speaker_id] = vp
                except Exception as e:
                    print(f"加载声纹失败 {filename}: {e}")
    
    # ==================== 工具方法 ====================
    
    def get_voiceprint(self, speaker_id: str) -> Optional[Voiceprint]:
        """获取声纹"""
        return self._voiceprints.get(speaker_id)
    
    def list_voiceprints(self) -> List[Voiceprint]:
        """列出所有声纹"""
        return list(self._voiceprints.values())
    
    def get_audit_logs(self, meeting_id: Optional[str] = None) -> List[AuditLogEntry]:
        """获取审计日志"""
        if meeting_id:
            return [log for log in self._audit_logs if log.meeting_id == meeting_id]
        return self._audit_logs.copy()
    
    def set_key_roles(self, roles: set):
        """设置关键人员角色"""
        self._key_roles = roles
    
    def set_thresholds(
        self,
        verification_threshold: Optional[float] = None,
        promise_threshold: Optional[float] = None
    ):
        """设置阈值"""
        if verification_threshold is not None:
            self._verification_threshold = verification_threshold
        if promise_threshold is not None:
            self._promise_confidence_threshold = promise_threshold


# ==================== 工具函数 ====================

def create_auditor(
    sample_rate: int = 16000,
    hmac_secret: Optional[str] = None,
    storage_path: Optional[str] = None
) -> VoiceprintAuditor:
    """创建声纹合规审计器"""
    return VoiceprintAuditor(
        sample_rate=sample_rate,
        hmac_secret=hmac_secret,
        storage_path=storage_path
    )


# ==================== 简单测试 ====================

if __name__ == "__main__":
    print("=" * 70)
    print("基于声纹的自动化合规审计模块 - 测试")
    print("=" * 70)
    
    # 创建审计器
    auditor = create_auditor()
    
    # 测试承诺检测
    print("\n" + "=" * 60)
    print("测试1: 承诺检测")
    print("=" * 60)
    
    test_texts = [
        ("我保证这个项目预算控制在50万以内，年底完成。", SpeakerRole.CFO),
        ("我们一定在本月底交付，质量绝对没问题。", SpeakerRole.MANAGER),
        ("这个投资大概需要3亿，我负责审批流程。", SpeakerRole.CEO),
        ("可能需要再讨论一下，我不太确定。", SpeakerRole.EMPLOYEE),
    ]
    
    for text, role in test_texts:
        print(f"\n文本: {text}")
        print(f"角色: {role.value}")
        
        promise = auditor.detect_promise(text)
        if promise:
            print(f"  承诺类型: {promise.promise_type.value}")
            print(f"  置信度: {promise.confidence:.2f}")
            print(f"  金额: {promise.amount}")
            print(f"  截止日期: {promise.deadline}")
            print(f"  匹配关键词: {promise.matched_keywords}")
        else:
            print("  未检测到承诺")
    
    # 测试审计日志
    print("\n" + "=" * 60)
    print("测试2: 审计日志（不可篡改）")
    print("=" * 60)
    
    # 创建几条日志
    log1 = auditor.create_audit_log(
        speaker_id="cfo_001",
        speaker_name="张财务",
        speaker_role=SpeakerRole.CFO,
        content="我保证这个项目预算控制在50万以内。",
        log_type=AuditLogType.PROMISE,
        verification_status=VerificationStatus.VERIFIED,
        verification_confidence=0.92,
        promise_detection=auditor.detect_promise("我保证这个项目预算控制在50万以内。"),
        meeting_id="meeting_001",
    )
    
    log2 = auditor.create_audit_log(
        speaker_id="manager_001",
        speaker_name="李经理",
        speaker_role=SpeakerRole.MANAGER,
        content="我们一定在本月底交付。",
        log_type=AuditLogType.PROMISE,
        verification_status=VerificationStatus.VERIFIED,
        verification_confidence=0.88,
        promise_detection=auditor.detect_promise("我们一定在本月底交付。"),
        meeting_id="meeting_001",
    )
    
    print(f"\n创建了 {len(auditor.get_audit_logs())} 条审计日志")
    print(f"\n日志1:")
    print(f"  ID: {log1.log_id}")
    print(f"  前哈希: {log1.previous_hash[:16]}...")
    print(f"  当前哈希: {log1.current_hash[:16]}...")
    print(f"  签名: {log1.signature[:16]}...")
    
    print(f"\n日志2:")
    print(f"  ID: {log2.log_id}")
    print(f"  前哈希: {log2.previous_hash[:16]}...")
    print(f"  当前哈希: {log2.current_hash[:16]}...")
    
    # 验证日志链
    print("\n" + "=" * 60)
    print("测试3: 日志链完整性验证")
    print("=" * 60)
    
    is_valid, errors = auditor.verify_log_chain()
    print(f"完整性: {'✓ 完整' if is_valid else '✗ 被篡改'}")
    if errors:
        print(f"错误: {errors}")
    else:
        print("所有日志验证通过！")
    
    # 生成合规报告
    print("\n" + "=" * 60)
    print("测试4: 合规报告生成")
    print("=" * 60)
    
    report = auditor.generate_compliance_report("meeting_001")
    
    print(f"报告ID: {report.report_id}")
    print(f"生成时间: {report.generated_at}")
    print(f"\n统计:")
    print(f"  总承诺数: {report.total_promises}")
    print(f"  已验证: {report.verified_promises}")
    print(f"  关键人员承诺: {report.key_personnel_promises}")
    
    print(f"\n按类型统计: {dict(report.promise_by_type)}")
    print(f"按角色统计: {dict(report.promise_by_role)}")
    
    print(f"\n风险评估:")
    print(f"  整体风险: {report.risk_assessment['overall_risk']}")
    print(f"  风险分数: {report.risk_assessment['risk_score']:.2f}")
    
    print(f"\n建议:")
    for i, rec in enumerate(report.recommendations, 1):
        print(f"  {i}. {rec}")
    
    print("\n" + "=" * 70)
    print("测试完成")
    print("=" * 70)
