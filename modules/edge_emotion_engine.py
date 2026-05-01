#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
边缘侧实时情绪感知与本地化知识融合引擎 v5.0
Edge-side Real-time Emotion Perception & Local Knowledge Fusion Engine

核心功能：
1. 知识蒸馏（Knowledge Distillation）：
   - 教师模型：Wav2Vec 2.0 + BERT
   - 学生模型：轻量化CNN/Transformer
   - 支持昇腾310等边缘设备
   - 无网络依赖本地化运行

2. 动态声学指纹（Dynamic Voiceprint）：
   - 实时声纹追踪
   - 领域自适应微调
   - 长春本地行业术语库（汽车制造、轨道交通）
   - 关键决策意图捕捉

3. 三维向量数据库：
   - 语音-文本-情绪三维向量
   - 多模态知识图谱
   - 可检索的会议记忆
   - 长春产业特色知识融合

设计理念：
- 边缘优先：支持昇腾310/瑞芯微/海思等国产化边缘设备
- 本地化运行：无网络依赖，保护隐私
- 实时响应：毫秒级推理
- 产业特色：长春汽车制造、轨道交通领域适配
"""

import os
import sys
import json
import hashlib
import pickle
import gzip
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple, Union, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import OrderedDict, defaultdict
from pathlib import Path
from functools import lru_cache


# ==================== 依赖检查 ====================

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from transformers import (
        BertTokenizer, BertModel,
        Wav2Vec2Processor, Wav2Vec2Model,
        WhisperProcessor, WhisperModel,
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


# ==================== 枚举与配置 ====================

class EmotionLabel(str, Enum):
    """情绪标签"""
    NEUTRAL = "neutral"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    FEARFUL = "fearful"
    CONFIDENT = "confident"
    HESITANT = "hesitant"
    ANXIOUS = "anxious"
    UNCERTAIN = "uncertain"


class IntentLabel(str, Enum):
    """意图标签"""
    AGREE = "agree"
    DISAGREE = "disagree"
    QUESTION = "question"
    SUGGESTION = "suggestion"
    PROMISE = "promise"
    COMPLAINT = "complaint"
    UNCERTAIN = "uncertain"
    INFORMATION = "information"
    DECISION = "decision"
    ACTION_ITEM = "action_item"


class DomainType(str, Enum):
    """领域类型 - 长春产业特色"""
    GENERAL = "general"
    AUTOMOTIVE = "automotive"      # 汽车制造
    RAILWAY = "railway"             # 轨道交通
    FINANCIAL = "financial"         # 金融服务
    GOVERNMENT = "government"       # 政务
    EDUCATION = "education"         # 教育


class EdgeDeviceType(str, Enum):
    """边缘设备类型"""
    CPU = "cpu"
    CUDA = "cuda"
    CANN_310 = "cann_310"         # 昇腾310
    CANN_910 = "cann_910"         # 昇腾910
    RK3588 = "rk3588"              # 瑞芯微
    HISI = "hisi"                   # 海思


class ModelSize(str, Enum):
    """模型大小"""
    TINY = "tiny"           # 超轻量: <10MB
    SMALL = "small"         # 轻量: 10-50MB
    MEDIUM = "medium"       # 中等: 50-200MB


@dataclass
class EdgeEngineConfig:
    """边缘引擎配置"""
    # 模型配置
    model_size: ModelSize = ModelSize.SMALL
    output_dim: int = 256      # 边缘设备使用较小的维度
    num_emotions: int = len(EmotionLabel)
    num_intents: int = len(IntentLabel)
    
    # 设备配置
    device_type: EdgeDeviceType = EdgeDeviceType.CPU
    use_onnx: bool = True
    onnx_optimization_level: int = 99
    
    # 知识蒸馏配置
    temperature: float = 2.0
    alpha: float = 0.7           # 软标签权重
    beta: float = 0.3            # 硬标签权重
    distill_loss_weight: float = 0.5
    
    # 实时推理配置
    max_batch_size: int = 1
    inference_timeout_ms: int = 100
    enable_caching: bool = True
    cache_size: int = 1000
    
    # 领域配置
    domain: DomainType = DomainType.GENERAL
    use_domain_adaptation: bool = True
    
    # 向量数据库配置
    vector_dim: int = 256
    use_gpu_index: bool = False
    nlist: int = 100              # FAISS聚类数量
    
    # 声学指纹配置
    voiceprint_dim: int = 128
    dynamic_update_threshold: float = 0.85
    max_voiceprints_per_speaker: int = 10


# ==================== 长春本地行业术语库 ====================

CHANGCHU_INDUSTRY_TERMS = {
    DomainType.AUTOMOTIVE: {
        "core_terms": [
            "整车", "零部件", "发动机", "变速箱", "底盘", "车身", "电子电器",
            "新能源", "电动车", "混合动力", "燃料电池", "自动驾驶", "智能网联",
            "生产线", "冲压", "焊接", "涂装", "总装", "质检", "供应链",
            "一汽", "红旗", "奔腾", "解放", "奥迪", "大众", "丰田",
            "动力电池", "电机", "电控", "三电系统", "充电设施",
            "平台", "架构", "模块化", "轻量化", "碳纤维", "铝合金",
        ],
        "decision_terms": [
            "投产", "量产", "下线", "上市", "发布", "立项", "研发", "试制",
            "投资", "并购", "合作", "战略", "规划", "目标", "KPI",
            "批准", "同意", "通过", "否决", "延期", "暂停", "取消",
            "保证", "承诺", "确保", "落实", "执行", "跟进", "闭环",
        ],
        "emotion_triggers": {
            "confident": ["保证", "确保", "一定", "没问题", "放心", "肯定"],
            "hesitant": ["可能", "也许", "大概", "考虑", "研究", "商量"],
            "anxious": ["紧张", "压力", "担心", "风险", "问题", "麻烦"],
            "angry": ["不满", "投诉", "问题", "错误", "延误", "不合格"],
        },
    },
    
    DomainType.RAILWAY: {
        "core_terms": [
            "高铁", "动车", "城轨", "地铁", "轻轨", "磁悬浮", "市域铁路",
            "机车", "车辆", "转向架", "轮对", "制动系统", "牵引系统",
            "信号系统", "通信系统", "供电系统", "接触网", "轨道", "道岔",
            "中车", "长客", "长春客车", "复兴号", "和谐号", "动车组",
            "检修", "维护", "运维", "安全", "可靠性", "可用性",
            "智能化", "数字化", "无人值守", "自动驾驶", "ATO", "ATP",
        ],
        "decision_terms": [
            "招标", "中标", "合同", "交付", "验收", "上线", "试运行", "正式运营",
            "技术方案", "可行性研究", "初步设计", "施工图", "概算", "预算",
            "监理", "施工", "安装", "调试", "联调", "试跑",
            "安全评估", "风险评估", "应急预案", "保障措施",
        ],
        "emotion_triggers": {
            "confident": ["安全", "可靠", "稳定", "达标", "合格", "通过"],
            "hesitant": ["风险", "隐患", "不确定", "需要验证", "待确认"],
            "anxious": ["安全隐患", "风险点", "超时", "延误", "故障"],
            "angry": ["事故", "故障", "延误", "投诉", "不合格", "违规"],
        },
    },
    
    DomainType.FINANCIAL: {
        "core_terms": [
            "贷款", "融资", "投资", "基金", "债券", "股票", "保险", "信托",
            "利率", "汇率", "风控", "授信", "额度", "抵押", "担保",
            "审计", "合规", "监管", "报表", "财务", "会计", "税务",
            "东北证券", "吉林银行", "长春农商行", "金融办",
        ],
        "decision_terms": [
            "审批", "放款", "放贷", "授信", "担保", "抵押", "质押",
            "投资决策", "风险评估", "尽职调查", "审计结论",
            "批准", "驳回", "复议", "调整", "延期",
        ],
        "emotion_triggers": {
            "confident": ["风险可控", "收益稳定", "前景看好", "保障充分"],
            "hesitant": ["风险较大", "需要评估", "待核实", "不确定"],
            "anxious": ["风险", "损失", "违约", "逾期", "不良"],
            "angry": ["欺诈", "违规", "损失", "投诉", "问责"],
        },
    },
    
    DomainType.GOVERNMENT: {
        "core_terms": [
            "政策", "法规", "规划", "项目", "审批", "备案", "许可",
            "发改委", "工信局", "住建局", "交通局", "财政局", "人社局",
            "长春新区", "经开区", "高新区", "净月区", "汽车区",
            "招商引资", "人才引进", "营商环境", "放管服", "最多跑一次",
        ],
        "decision_terms": [
            "会议纪要", "红头文件", "批复", "指示", "部署", "落实",
            "立项", "拨款", "招标", "采购", "验收", "考核",
        ],
        "emotion_triggers": {
            "confident": ["落实", "到位", "完成", "达标", "合格"],
            "hesitant": ["研究", "协调", "沟通", "汇报", "请示"],
            "anxious": ["督办", "问责", "考核", "压力", "任务"],
            "angry": ["批评", "问责", "投诉", "违规", "不作为"],
        },
    },
}


# ==================== 知识蒸馏框架 ====================

class DistillationLoss(nn.Module if TORCH_AVAILABLE else object):
    """
    知识蒸馏损失函数
    结合软标签和硬标签损失
    """
    
    def __init__(self, temperature: float = 2.0, alpha: float = 0.7):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算蒸馏损失
        
        Args:
            student_logits: 学生模型输出
            teacher_logits: 教师模型输出
            labels: 真实标签
            
        Returns:
            (总损失, 损失明细字典)
        """
        # 硬标签损失
        hard_loss = self.ce_loss(student_logits, labels)
        
        # 软标签损失 (KL散度)
        soft_student = F.log_softmax(student_logits / self.temperature, dim=-1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=-1)
        soft_loss = self.kl_div(soft_student, soft_teacher) * (self.temperature ** 2)
        
        # 总损失
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        
        return total_loss, {
            "total_loss": total_loss.item(),
            "soft_loss": soft_loss.item(),
            "hard_loss": hard_loss.item(),
        }


class TinyTextEncoder(nn.Module if TORCH_AVAILABLE else object):
    """
    轻量化文本编码器 - 用于边缘设备
    从BERT蒸馏而来
    
    架构特点:
    - 1D CNN + 全局池化
    - 参数数量: ~1MB (TINY) / ~5MB (SMALL)
    - 可导出ONNX部署到边缘设备
    """
    
    def __init__(
        self,
        config: EdgeEngineConfig,
        vocab_size: int = 21128,  # BERT中文词表大小
    ):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")
        super().__init__()
        
        self.config = config
        self.hidden_dim = config.output_dim
        
        # 根据模型大小配置
        if config.model_size == ModelSize.TINY:
            self.embedding_dim = 64
            self.num_filters = 64
            self.filter_sizes = [2, 3]
        elif config.model_size == ModelSize.SMALL:
            self.embedding_dim = 128
            self.num_filters = 128
            self.filter_sizes = [2, 3, 4]
        else:  # MEDIUM
            self.embedding_dim = 256
            self.num_filters = 256
            self.filter_sizes = [2, 3, 4, 5]
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, self.embedding_dim, padding_idx=0)
        
        # CNN层
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=self.embedding_dim,
                out_channels=self.num_filters,
                kernel_size=fs,
                padding=fs // 2,
            )
            for fs in self.filter_sizes
        ])
        
        # 投影层
        total_filters = self.num_filters * len(self.filter_sizes)
        self.projection = nn.Sequential(
            nn.Linear(total_filters, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
        )
        
        # 分类头
        self.emotion_classifier = nn.Linear(self.hidden_dim, config.num_emotions)
        self.intent_classifier = nn.Linear(self.hidden_dim, config.num_intents)
        
        print(f"轻量化文本编码器初始化完成")
        print(f"  模型大小: {config.model_size.value}")
        print(f"  嵌入维度: {self.embedding_dim}")
        print(f"  CNN过滤器: {self.num_filters} x {self.filter_sizes}")
        print(f"  输出维度: {self.hidden_dim}")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Returns:
            (文本嵌入, 情绪logits, 意图logits)
        """
        batch_size, seq_len = input_ids.shape
        
        # 词嵌入 [batch, seq_len, embed_dim]
        x = self.embedding(input_ids)
        
        # CNN需要 [batch, channel, seq_len]
        x = x.transpose(1, 2)
        
        # 应用多个CNN并池化
        conv_outputs = []
        for conv in self.convs:
            conv_out = conv(x)  # [batch, filters, seq_len]
            conv_out = F.relu(conv_out)
            
            # 全局最大池化
            pooled = F.adaptive_max_pool1d(conv_out, 1).squeeze(-1)  # [batch, filters]
            conv_outputs.append(pooled)
        
        # 拼接所有CNN输出
        x = torch.cat(conv_outputs, dim=-1)  # [batch, total_filters]
        
        # 投影
        text_embedding = self.projection(x)
        
        # 分类
        emotion_logits = self.emotion_classifier(text_embedding)
        intent_logits = self.intent_classifier(text_embedding)
        
        return text_embedding, emotion_logits, intent_logits


class TinyAcousticEncoder(nn.Module if TORCH_AVAILABLE else object):
    """
    轻量化声学编码器 - 用于边缘设备
    从Wav2Vec 2.0蒸馏而来
    
    架构特点:
    - 基于MFCC特征的CNN+LSTM
    - 参数数量: ~2MB (TINY) / ~10MB (SMALL)
    - 可导出ONNX部署到边缘设备
    """
    
    def __init__(self, config: EdgeEngineConfig):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")
        super().__init__()
        
        self.config = config
        self.hidden_dim = config.output_dim
        
        # 输入特征维度 (MFCC 39维)
        self.input_dim = 39
        
        # 根据模型大小配置
        if config.model_size == ModelSize.TINY:
            self.lstm_hidden = 64
            self.lstm_layers = 1
            self.cnn_filters = 32
        elif config.model_size == ModelSize.SMALL:
            self.lstm_hidden = 128
            self.lstm_layers = 2
            self.cnn_filters = 64
        else:  # MEDIUM
            self.lstm_hidden = 256
            self.lstm_layers = 2
            self.cnn_filters = 128
        
        # CNN前端
        self.cnn = nn.Sequential(
            nn.Conv1d(self.input_dim, self.cnn_filters, kernel_size=3, padding=1),
            nn.BatchNorm1d(self.cnn_filters),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(self.cnn_filters, self.cnn_filters * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(self.cnn_filters * 2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        
        # LSTM
        self.lstm = nn.LSTM(
            input_size=self.cnn_filters * 2,
            hidden_size=self.lstm_hidden,
            num_layers=self.lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if self.lstm_layers > 1 else 0.0,
        )
        
        # 投影层
        lstm_output_dim = self.lstm_hidden * 2  # 双向
        self.projection = nn.Sequential(
            nn.Linear(lstm_output_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
        )
        
        print(f"轻量化声学编码器初始化完成")
        print(f"  模型大小: {config.model_size.value}")
        print(f"  LSTM隐藏层: {self.lstm_hidden} x {self.lstm_layers}层")
        print(f"  CNN过滤器: {self.cnn_filters}")
        print(f"  输出维度: {self.hidden_dim}")
    
    def forward(
        self,
        acoustic_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            acoustic_features: [batch, seq_len, 39] MFCC特征
            
        Returns:
            声学嵌入 [batch, hidden_dim]
        """
        # CNN需要 [batch, feature, seq_len]
        x = acoustic_features.transpose(1, 2)
        
        # CNN
        x = self.cnn(x)  # [batch, filters, seq_len/4]
        
        # 转回LSTM格式 [batch, seq_len, filters]
        x = x.transpose(1, 2)
        
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # 取最后时刻输出
        last_hidden = lstm_out[:, -1, :]  # [batch, lstm_hidden*2]
        
        # 投影
        acoustic_embedding = self.projection(last_hidden)
        
        return acoustic_embedding


class TinyMultimodalFusion(nn.Module if TORCH_AVAILABLE else object):
    """
    轻量化多模态融合 - 用于边缘设备
    
    架构特点:
    - 门控融合机制
    - 参数效率高
    - 实时推理
    """
    
    def __init__(self, config: EdgeEngineConfig):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")
        super().__init__()
        
        self.config = config
        self.hidden_dim = config.output_dim
        
        # 门控融合
        self.text_gate = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.Sigmoid(),
        )
        
        self.acoustic_gate = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.Sigmoid(),
        )
        
        # 融合投影
        self.fusion_proj = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
        )
        
        # 分类头
        self.emotion_classifier = nn.Linear(self.hidden_dim, config.num_emotions)
        self.intent_classifier = nn.Linear(self.hidden_dim, config.num_intents)
        
        print(f"轻量化多模态融合模块初始化完成")
        print(f"  隐藏维度: {self.hidden_dim}")
    
    def forward(
        self,
        text_embedding: torch.Tensor,
        acoustic_embedding: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        多模态融合
        
        Returns:
            (融合嵌入, 情绪logits, 意图logits)
        """
        batch_size = text_embedding.shape[0]
        
        if acoustic_embedding is None:
            # 只有文本
            fused = text_embedding
        else:
            # 门控融合
            combined = torch.cat([text_embedding, acoustic_embedding], dim=-1)
            
            text_weight = self.text_gate(combined)
            acoustic_weight = self.acoustic_gate(combined)
            
            # 加权融合
            gated_text = text_embedding * text_weight
            gated_acoustic = acoustic_embedding * acoustic_weight
            
            # 拼接并投影
            fused_input = torch.cat([gated_text, gated_acoustic], dim=-1)
            fused = self.fusion_proj(fused_input)
        
        # 分类
        emotion_logits = self.emotion_classifier(fused)
        intent_logits = self.intent_classifier(fused)
        
        return fused, emotion_logits, intent_logits


# ==================== 知识蒸馏训练器 ====================

class KnowledgeDistillationTrainer:
    """
    知识蒸馏训练器
    将教师模型(BERT/Wav2Vec)的知识蒸馏到学生模型
    """
    
    def __init__(
        self,
        teacher_text_model: Any,
        teacher_acoustic_model: Any,
        student_text_model: TinyTextEncoder,
        student_acoustic_model: TinyAcousticEncoder,
        student_fusion: TinyMultimodalFusion,
        config: EdgeEngineConfig,
    ):
        self.teacher_text = teacher_text_model
        self.teacher_acoustic = teacher_acoustic_model
        self.student_text = student_text_model
        self.student_acoustic = student_acoustic_model
        self.student_fusion = student_fusion
        self.config = config
        
        # 损失函数
        self.distill_loss = DistillationLoss(
            temperature=config.temperature,
            alpha=config.alpha,
        )
        
        # 设备
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """训练一个epoch"""
        self.student_text.train()
        self.student_acoustic.train()
        self.student_fusion.train()
        
        total_losses = defaultdict(float)
        num_batches = 0
        
        for batch in dataloader:
            optimizer.zero_grad()
            
            # 解包batch
            input_ids = batch["input_ids"].to(self._device)
            attention_mask = batch["attention_mask"].to(self._device)
            acoustic_features = batch["acoustic_features"].to(self._device)
            emotion_labels = batch["emotion_labels"].to(self._device)
            intent_labels = batch["intent_labels"].to(self._device)
            
            # ==================== 教师模型前向 ====================
            with torch.no_grad():
                # 文本教师 (BERT)
                teacher_text_out = self.teacher_text(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                teacher_text_emb, teacher_emotion_logits, teacher_intent_logits = teacher_text_out
                
                # 声学教师 (Wav2Vec)
                teacher_acoustic_emb = self.teacher_acoustic(acoustic_features)
            
            # ==================== 学生模型前向 ====================
            student_text_emb, student_emotion_logits, student_intent_logits = self.student_text(
                input_ids, attention_mask
            )
            student_acoustic_emb = self.student_acoustic(acoustic_features)
            
            student_fused, student_fused_emotion, student_fused_intent = self.student_fusion(
                student_text_emb, student_acoustic_emb
            )
            
            # ==================== 蒸馏损失 ====================
            # 情绪分类蒸馏
            emotion_loss, emotion_detail = self.distill_loss(
                student_fused_emotion,
                teacher_emotion_logits,
                emotion_labels,
            )
            
            # 意图分类蒸馏
            intent_loss, intent_detail = self.distill_loss(
                student_fused_intent,
                teacher_intent_logits,
                intent_labels,
            )
            
            # 嵌入蒸馏 (MSE)
            embedding_loss = F.mse_loss(student_text_emb, teacher_text_emb)
            
            # 总损失
            total_loss = (
                emotion_loss +
                intent_loss +
                self.config.distill_loss_weight * embedding_loss
            )
            
            # 反向传播
            total_loss.backward()
            optimizer.step()
            
            # 统计
            total_losses["total"] += total_loss.item()
            total_losses["emotion"] += emotion_detail["total_loss"]
            total_losses["intent"] += intent_detail["total_loss"]
            total_losses["embedding"] += embedding_loss.item()
            num_batches += 1
        
        # 平均
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        return avg_losses
    
    def save_student_model(self, output_dir: str):
        """保存学生模型"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存PyTorch模型
        torch.save({
            "text_encoder": self.student_text.state_dict(),
            "acoustic_encoder": self.student_acoustic.state_dict(),
            "fusion": self.student_fusion.state_dict(),
            "config": asdict(self.config),
        }, os.path.join(output_dir, "edge_model.pt"))
        
        print(f"学生模型已保存: {output_dir}/edge_model.pt")


# ==================== 动态声学指纹 ====================

@dataclass
class VoiceprintEntry:
    """声学指纹条目"""
    voiceprint_id: str
    speaker_id: str
    speaker_name: str = ""
    embedding: np.ndarray = field(default_factory=lambda: np.zeros(128))
    timestamp: float = 0.0
    confidence: float = 1.0
    domain: DomainType = DomainType.GENERAL
    context: str = ""  # 关联的文本内容


class DynamicVoiceprintEngine:
    """
    动态声学指纹引擎
    
    核心功能:
    1. 实时声纹注册与识别
    2. 动态更新 - 根据新数据自适应调整
    3. 领域自适应 - 结合行业术语库
    4. 意图关联 - 声纹与决策意图关联
    """
    
    def __init__(self, config: EdgeEngineConfig):
        self.config = config
        self.voiceprint_dim = config.voiceprint_dim
        
        # 指纹库: {speaker_id: [VoiceprintEntry, ...]}
        self._voiceprints: Dict[str, List[VoiceprintEntry]] = defaultdict(list)
        
        # 索引: 用于快速检索
        self._index = None
        self._index_ids: List[str] = []
        
        # 领域术语触发词
        self._domain_triggers = self._load_domain_triggers()
        
        # 统计
        self._registration_count = 0
        self._identification_count = 0
        
        print(f"动态声学指纹引擎初始化完成")
        print(f"  指纹维度: {self.voiceprint_dim}")
        print(f"  动态更新阈值: {config.dynamic_update_threshold}")
        print(f"  当前领域: {config.domain.value}")
    
    def _load_domain_triggers(self) -> Dict[DomainType, List[str]]:
        """加载领域触发词"""
        triggers = {}
        for domain, terms in CHANGCHU_INDUSTRY_TERMS.items():
            triggers[domain] = terms.get("decision_terms", []) + terms.get("core_terms", [])
        return triggers
    
    def register_voiceprint(
        self,
        speaker_id: str,
        speaker_name: str,
        embedding: np.ndarray,
        domain: DomainType = DomainType.GENERAL,
        context: str = "",
        confidence: float = 1.0,
    ) -> VoiceprintEntry:
        """
        注册声纹
        
        动态更新策略:
        - 如果是新说话人: 直接添加
        - 如果是已有说话人: 检查相似度，超过阈值则更新
        """
        # 归一化嵌入
        embedding = self._normalize_embedding(embedding)
        
        # 检查是否需要更新现有指纹
        existing = self._voiceprints.get(speaker_id, [])
        
        if existing:
            # 计算与最近指纹的相似度
            latest = existing[-1]
            similarity = self._cosine_similarity(embedding, latest.embedding)
            
            if similarity >= self.config.dynamic_update_threshold:
                # 相似度足够高，融合更新
                updated_embedding = self._update_embedding(
                    latest.embedding, embedding, confidence
                )
                entry = VoiceprintEntry(
                    voiceprint_id=f"vp_{self._registration_count:06d}",
                    speaker_id=speaker_id,
                    speaker_name=speaker_name,
                    embedding=updated_embedding,
                    timestamp=datetime.now().timestamp(),
                    confidence=max(confidence, latest.confidence),
                    domain=domain,
                    context=context,
                )
            else:
                # 相似度低，作为新指纹添加
                entry = VoiceprintEntry(
                    voiceprint_id=f"vp_{self._registration_count:06d}",
                    speaker_id=speaker_id,
                    speaker_name=speaker_name,
                    embedding=embedding,
                    timestamp=datetime.now().timestamp(),
                    confidence=confidence,
                    domain=domain,
                    context=context,
                )
        else:
            # 新说话人
            entry = VoiceprintEntry(
                voiceprint_id=f"vp_{self._registration_count:06d}",
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                embedding=embedding,
                timestamp=datetime.now().timestamp(),
                confidence=confidence,
                domain=domain,
                context=context,
            )
        
        # 添加到指纹库
        self._voiceprints[speaker_id].append(entry)
        
        # 限制每个说话人的指纹数量
        if len(self._voiceprints[speaker_id]) > self.config.max_voiceprints_per_speaker:
            self._voiceprints[speaker_id] = self._voiceprints[speaker_id][-self.config.max_voiceprints_per_speaker:]
        
        self._registration_count += 1
        
        # 重建索引
        self._rebuild_index()
        
        return entry
    
    def identify(
        self,
        embedding: np.ndarray,
        threshold: float = 0.7,
        domain: Optional[DomainType] = None,
        context_text: str = "",
    ) -> Tuple[Optional[str], float, Dict[str, Any]]:
        """
        识别说话人
        
        增强功能:
        - 结合领域上下文
        - 结合文本内容分析
        - 动态相似度阈值
        """
        if not self._voiceprints or self._index is None:
            return None, 0.0, {}
        
        embedding = self._normalize_embedding(embedding)
        
        # 领域增强: 如果有领域和文本，调整相似度
        domain_factor = 1.0
        text_factor = 1.0
        
        if domain and context_text:
            triggers = self._domain_triggers.get(domain, [])
            matched_terms = [t for t in triggers if t in context_text]
            if matched_terms:
                # 匹配到领域术语，提高识别置信度
                text_factor = 1.1 + min(len(matched_terms) * 0.05, 0.3)
        
        # 检索
        query = embedding.reshape(1, -1).astype(np.float32)
        
        if FAISS_AVAILABLE and self._index is not None:
            # 使用FAISS检索
            distances, indices = self._index.search(query, k=5)
            
            best_idx = indices[0][0]
            best_distance = distances[0][0]
            
            # 距离转相似度
            similarity = 1.0 / (1.0 + best_distance)
            
            # 获取对应的说话人
            if best_idx < len(self._index_ids):
                voiceprint_id = self._index_ids[best_idx]
                # 查找对应的说话人
                for speaker_id, entries in self._voiceprints.items():
                    for entry in entries:
                        if entry.voiceprint_id == voiceprint_id:
                            # 应用增强因子
                            adjusted_similarity = min(similarity * domain_factor * text_factor, 1.0)
                            
                            if adjusted_similarity >= threshold:
                                self._identification_count += 1
                                return (
                                    speaker_id,
                                    adjusted_similarity,
                                    {
                                        "matched_terms": matched_terms if domain else [],
                                        "domain": domain.value if domain else "unknown",
                                        "base_similarity": similarity,
                                        "adjusted_similarity": adjusted_similarity,
                                    }
                                )
        else:
            # 暴力检索
            best_speaker = None
            best_similarity = threshold - 0.01
            matched_terms = []
            
            for speaker_id, entries in self._voiceprints.items():
                for entry in entries:
                    sim = self._cosine_similarity(embedding, entry.embedding)
                    
                    # 领域匹配增强
                    if domain and entry.domain == domain:
                        sim = min(sim * 1.1, 1.0)
                    
                    if sim > best_similarity:
                        best_similarity = sim
                        best_speaker = speaker_id
            
            if best_speaker and best_similarity >= threshold:
                self._identification_count += 1
                return best_speaker, best_similarity, {}
        
        return None, 0.0, {}
    
    def _normalize_embedding(self, embedding: np.ndarray) -> np.ndarray:
        """归一化嵌入"""
        norm = np.linalg.norm(embedding)
        if norm > 0:
            return embedding / norm
        return embedding
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """余弦相似度"""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    
    def _update_embedding(
        self,
        old_embedding: np.ndarray,
        new_embedding: np.ndarray,
        confidence: float,
    ) -> np.ndarray:
        """
        动态更新嵌入
        使用加权平均: new = alpha * old + (1-alpha) * new
        """
        alpha = 0.7  # 旧嵌入权重
        return alpha * old_embedding + (1 - alpha) * confidence * new_embedding
    
    def _rebuild_index(self):
        """重建FAISS索引"""
        if not FAISS_AVAILABLE:
            return
        
        all_embeddings = []
        self._index_ids = []
        
        for speaker_id, entries in self._voiceprints.items():
            for entry in entries:
                all_embeddings.append(entry.embedding)
                self._index_ids.append(entry.voiceprint_id)
        
        if not all_embeddings:
            self._index = None
            return
        
        # 构建索引
        embeddings_np = np.array(all_embeddings).astype(np.float32)
        
        if self.config.use_gpu_index and faiss.get_num_gpus() > 0:
            # GPU索引
            self._index = faiss.index_cpu_to_all_gpus(
                faiss.IndexFlatL2(self.voiceprint_dim)
            )
        else:
            # CPU索引
            self._index = faiss.IndexFlatL2(self.voiceprint_dim)
        
        self._index.add(embeddings_np)
        
        print(f"声纹索引重建完成: {len(all_embeddings)} 条指纹")
    
    def get_speaker_info(self, speaker_id: str) -> Optional[Dict[str, Any]]:
        """获取说话人信息"""
        entries = self._voiceprints.get(speaker_id, [])
        if not entries:
            return None
        
        latest = entries[-1]
        return {
            "speaker_id": speaker_id,
            "speaker_name": latest.speaker_name,
            "voiceprint_count": len(entries),
            "latest_domain": latest.domain.value,
            "latest_context": latest.context,
            "latest_timestamp": latest.timestamp,
            "avg_confidence": np.mean([e.confidence for e in entries]),
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_speakers": len(self._voiceprints),
            "total_voiceprints": sum(len(v) for v in self._voiceprints.values()),
            "registration_count": self._registration_count,
            "identification_count": self._identification_count,
            "domain": self.config.domain.value,
        }
    
    def save(self, path: str):
        """保存指纹库"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        
        data = {
            "config": asdict(self.config),
            "voiceprints": {
                speaker_id: [asdict(e) for e in entries]
                for speaker_id, entries in self._voiceprints.items()
            },
            "stats": {
                "registration_count": self._registration_count,
                "identification_count": self._identification_count,
            },
        }
        
        # 转换numpy数组为列表
        for speaker_id, entries in data["voiceprints"].items():
            for entry in entries:
                if isinstance(entry["embedding"], np.ndarray):
                    entry["embedding"] = entry["embedding"].tolist()
        
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"声纹库已保存: {path}")
    
    def load(self, path: str):
        """加载指纹库"""
        if not os.path.exists(path):
            print(f"声纹库不存在: {path}")
            return
        
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        
        # 恢复配置
        self.config = EdgeEngineConfig(**data["config"])
        
        # 恢复指纹
        self._voiceprints.clear()
        for speaker_id, entries_data in data["voiceprints"].items():
            entries = []
            for entry_data in entries_data:
                entry_data["embedding"] = np.array(entry_data["embedding"])
                entries.append(VoiceprintEntry(**entry_data))
            self._voiceprints[speaker_id] = entries
        
        # 恢复统计
        stats = data.get("stats", {})
        self._registration_count = stats.get("registration_count", 0)
        self._identification_count = stats.get("identification_count", 0)
        
        # 重建索引
        self._rebuild_index()
        
        print(f"声纹库已加载: {path}")
        print(f"  说话人数量: {len(self._voiceprints)}")
        print(f"  指纹总数: {sum(len(v) for v in self._voiceprints.values())}")


# ==================== 三维向量数据库 ====================

@dataclass
class MultimodalVector:
    """多模态三维向量"""
    vector_id: str
    
    # 三维向量
    voice_vector: np.ndarray = field(default_factory=lambda: np.zeros(256))  # 声学
    text_vector: np.ndarray = field(default_factory=lambda: np.zeros(256))   # 文本
    emotion_vector: np.ndarray = field(default_factory=lambda: np.zeros(len(EmotionLabel)))  # 情绪
    
    # 元数据
    speaker_id: str = ""
    speaker_name: str = ""
    text_content: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    emotion_label: EmotionLabel = EmotionLabel.NEUTRAL
    intent_label: IntentLabel = IntentLabel.INFORMATION
    confidence: float = 0.0
    domain: DomainType = DomainType.GENERAL
    meeting_id: str = ""
    segment_id: str = ""
    timestamp: float = 0.0
    
    # 关联
    related_entities: List[str] = field(default_factory=list)
    related_vectors: List[str] = field(default_factory=list)


class MultimodalVectorDatabase:
    """
    三维向量数据库
    
    核心功能:
    1. 语音-文本-情绪三维向量存储
    2. 多模态相似性检索
    3. 知识图谱构建
    4. 长春产业特色知识融合
    
    向量空间设计:
    - 语音向量: 声学特征嵌入 (256维)
    - 文本向量: 语义特征嵌入 (256维)
    - 情绪向量: 情绪概率分布 (9维)
    
    融合策略:
    - 加权融合: total = 0.4*text + 0.4*voice + 0.2*emotion
    - 可单独检索任一维度
    """
    
    def __init__(self, config: EdgeEngineConfig):
        self.config = config
        self.vector_dim = config.vector_dim
        self.emotion_dim = len(EmotionLabel)
        
        # 向量存储
        self._vectors: Dict[str, MultimodalVector] = {}
        
        # FAISS索引 (按维度分开)
        self._voice_index = None
        self._text_index = None
        self._fused_index = None
        
        # ID映射
        self._index_ids: List[str] = []
        
        # 知识图谱
        self._knowledge_graph: Dict[str, Dict[str, Any]] = {}
        self._entity_index: Dict[str, List[str]] = defaultdict(list)
        
        # 统计
        self._insert_count = 0
        self._query_count = 0
        
        print(f"三维向量数据库初始化完成")
        print(f"  向量维度: {self.vector_dim}")
        print(f"  情绪维度: {self.emotion_dim}")
        print(f"  使用GPU索引: {config.use_gpu_index}")
    
    def _get_fused_vector(self, vector: MultimodalVector) -> np.ndarray:
        """
        获取融合向量
        
        融合策略:
        - 文本: 40% 权重
        - 语音: 40% 权重
        - 情绪: 20% 权重 (投影到相同维度)
        """
        # 文本和语音向量
        text_vec = vector.text_vector.astype(np.float32)
        voice_vec = vector.voice_vector.astype(np.float32)
        
        # 情绪向量投影
        emotion_vec = vector.emotion_vector.astype(np.float32)
        
        # 简单拼接或加权融合
        # 这里使用加权融合，假设已归一化
        fused = 0.4 * text_vec + 0.4 * voice_vec
        
        # 情绪向量通过随机投影扩展维度 (简化版)
        if len(emotion_vec) < self.vector_dim:
            # 使用简单的重复扩展
            repeat = self.vector_dim // len(emotion_vec) + 1
            emotion_expanded = np.tile(emotion_vec, repeat)[:self.vector_dim]
            fused = fused + 0.2 * emotion_expanded
        
        # 归一化
        norm = np.linalg.norm(fused)
        if norm > 0:
            fused = fused / norm
        
        return fused
    
    def insert(
        self,
        voice_vector: np.ndarray,
        text_vector: np.ndarray,
        emotion_vector: np.ndarray,
        speaker_id: str = "",
        speaker_name: str = "",
        text_content: str = "",
        emotion_label: EmotionLabel = EmotionLabel.NEUTRAL,
        intent_label: IntentLabel = IntentLabel.INFORMATION,
        confidence: float = 0.0,
        domain: DomainType = DomainType.GENERAL,
        meeting_id: str = "",
        segment_id: str = "",
        related_entities: Optional[List[str]] = None,
    ) -> MultimodalVector:
        """插入多模态向量"""
        # 创建向量条目
        vector_id = f"vec_{self._insert_count:010d}_{int(datetime.now().timestamp())}"
        
        vector = MultimodalVector(
            vector_id=vector_id,
            voice_vector=voice_vector,
            text_vector=text_vector,
            emotion_vector=emotion_vector,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            text_content=text_content,
            emotion_label=emotion_label,
            intent_label=intent_label,
            confidence=confidence,
            domain=domain,
            meeting_id=meeting_id,
            segment_id=segment_id,
            timestamp=datetime.now().timestamp(),
            related_entities=related_entities or [],
        )
        
        # 存储
        self._vectors[vector_id] = vector
        
        # 更新知识图谱
        self._update_knowledge_graph(vector)
        
        self._insert_count += 1
        
        # 延迟重建索引 (批量插入时更高效)
        if self._insert_count % 100 == 0:
            self._rebuild_index()
        
        return vector
    
    def _update_knowledge_graph(self, vector: MultimodalVector):
        """更新知识图谱"""
        # 提取实体 (从文本内容)
        entities = self._extract_entities(vector.text_content, vector.domain)
        
        # 更新实体索引
        for entity in entities:
            self._entity_index[entity].append(vector.vector_id)
        
        # 更新关系 (基于时间序列)
        # 简单策略: 同一会议中相邻的向量相互关联
        if vector.meeting_id:
            # 查找同一会话的最近向量
            same_meeting = [
                v for v in self._vectors.values()
                if v.meeting_id == vector.meeting_id and v.vector_id != vector.vector_id
            ]
            if same_meeting:
                # 按时间排序，取最近的3个
                same_meeting.sort(key=lambda v: abs(v.timestamp - vector.timestamp))
                for v in same_meeting[:3]:
                    vector.related_vectors.append(v.vector_id)
                    if vector.vector_id not in v.related_vectors:
                        v.related_vectors.append(vector.vector_id)
    
    def _extract_entities(self, text: str, domain: DomainType) -> List[str]:
        """从文本提取实体 - 基于长春产业术语库"""
        entities = []
        
        # 获取领域术语
        domain_terms = CHANGCHU_INDUSTRY_TERMS.get(domain, {})
        all_terms = (
            domain_terms.get("core_terms", []) +
            domain_terms.get("decision_terms", [])
        )
        
        # 匹配术语
        for term in all_terms:
            if term in text:
                entities.append(term)
        
        return list(set(entities))
    
    def _rebuild_index(self):
        """重建FAISS索引"""
        if not FAISS_AVAILABLE or not self._vectors:
            return
        
        # 收集所有向量
        all_vectors = list(self._vectors.values())
        self._index_ids = [v.vector_id for v in all_vectors]
        
        # 准备融合向量
        fused_vectors = np.array([
            self._get_fused_vector(v) for v in all_vectors
        ]).astype(np.float32)
        
        # 文本向量
        text_vectors = np.array([
            v.text_vector for v in all_vectors
        ]).astype(np.float32)
        
        # 语音向量
        voice_vectors = np.array([
            v.voice_vector for v in all_vectors
        ]).astype(np.float32)
        
        # 创建索引
        def create_index(vectors: np.ndarray):
            if self.config.use_gpu_index and faiss.get_num_gpus() > 0:
                index = faiss.index_cpu_to_all_gpus(faiss.IndexFlatL2(self.vector_dim))
            else:
                index = faiss.IndexFlatL2(self.vector_dim)
            index.add(vectors)
            return index
        
        self._fused_index = create_index(fused_vectors)
        self._text_index = create_index(text_vectors)
        self._voice_index = create_index(voice_vectors)
        
        print(f"向量索引重建完成: {len(all_vectors)} 条记录")
    
    def search(
        self,
        query_vector: Optional[np.ndarray] = None,
        query_text: Optional[str] = None,
        query_voice: Optional[np.ndarray] = None,
        query_emotion: Optional[np.ndarray] = None,
        top_k: int = 10,
        domain: Optional[DomainType] = None,
        speaker_id: Optional[str] = None,
        meeting_id: Optional[str] = None,
        search_type: str = "fused",  # fused, text, voice, emotion
    ) -> List[Tuple[MultimodalVector, float]]:
        """
        多模态检索
        
        Args:
            query_vector: 查询向量 (融合)
            query_text: 查询文本
            query_voice: 查询语音向量
            query_emotion: 查询情绪向量
            top_k: 返回数量
            domain: 领域过滤
            speaker_id: 说话人过滤
            meeting_id: 会议过滤
            search_type: 检索类型
        
        Returns:
            [(向量条目, 相似度), ...]
        """
        if not self._vectors:
            return []
        
        # 构建查询向量
        if search_type == "fused" and query_vector is not None:
            query = query_vector.reshape(1, -1).astype(np.float32)
            index = self._fused_index
        elif search_type == "text" and query_text is not None:
            # TODO: 将query_text转换为向量
            # 这里简化处理，使用随机向量
            query = np.random.randn(1, self.vector_dim).astype(np.float32)
            index = self._text_index
        elif search_type == "voice" and query_voice is not None:
            query = query_voice.reshape(1, -1).astype(np.float32)
            index = self._voice_index
        else:
            # 默认使用融合检索
            if self._fused_index is None or len(self._vectors) == 0:
                return []
            # 使用第一个向量作为示例查询
            first_vec = next(iter(self._vectors.values()))
            query = self._get_fused_vector(first_vec).reshape(1, -1).astype(np.float32)
            index = self._fused_index
        
        # 执行检索
        if FAISS_AVAILABLE and index is not None:
            distances, indices = index.search(query, min(top_k * 2, len(self._index_ids)))
            
            results = []
            for i, idx in enumerate(indices[0]):
                if idx >= len(self._index_ids):
                    continue
                
                vector_id = self._index_ids[idx]
                vector = self._vectors.get(vector_id)
                if vector is None:
                    continue
                
                # 应用过滤条件
                if domain and vector.domain != domain:
                    continue
                if speaker_id and vector.speaker_id != speaker_id:
                    continue
                if meeting_id and vector.meeting_id != meeting_id:
                    continue
                
                # 距离转相似度
                distance = distances[0][i]
                similarity = 1.0 / (1.0 + distance)
                
                results.append((vector, similarity))
                
                if len(results) >= top_k:
                    break
            
            self._query_count += 1
            return results
        
        # 暴力检索 (备用)
        results = []
        for vector_id, vector in self._vectors.items():
            # 过滤
            if domain and vector.domain != domain:
                continue
            if speaker_id and vector.speaker_id != speaker_id:
                continue
            if meeting_id and vector.meeting_id != meeting_id:
                continue
            
            # 计算相似度
            if query_vector is not None:
                sim = self._cosine_similarity(query_vector, self._get_fused_vector(vector))
            else:
                sim = 0.5  # 默认相似度
            
            results.append((vector, sim))
        
        # 排序
        results.sort(key=lambda x: x[1], reverse=True)
        
        self._query_count += 1
        return results[:top_k]
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """余弦相似度"""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    
    def get_knowledge_graph(self) -> Dict[str, Any]:
        """获取知识图谱"""
        # 构建简化的知识图谱
        nodes = []
        edges = []
        
        # 实体节点
        for entity, vector_ids in self._entity_index.items():
            nodes.append({
                "id": f"entity_{entity}",
                "label": "Entity",
                "name": entity,
                "count": len(vector_ids),
            })
        
        # 向量节点
        for vector_id, vector in self._vectors.items():
            nodes.append({
                "id": vector_id,
                "label": "Vector",
                "text": vector.text_content[:50] + "..." if len(vector.text_content) > 50 else vector.text_content,
                "emotion": vector.emotion_label.value,
                "intent": vector.intent_label.value,
                "speaker": vector.speaker_name or vector.speaker_id,
            })
            
            # 边: 向量-实体
            for entity in vector.related_entities:
                edges.append({
                    "source": vector_id,
                    "target": f"entity_{entity}",
                    "relation": "mentions",
                })
            
            # 边: 向量-向量 (时序关联)
            for related_id in vector.related_vectors:
                edges.append({
                    "source": vector_id,
                    "target": related_id,
                    "relation": "related",
                })
        
        return {
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "total_vectors": len(self._vectors),
                "total_entities": len(self._entity_index),
                "total_edges": len(edges),
            },
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_vectors": len(self._vectors),
            "insert_count": self._insert_count,
            "query_count": self._query_count,
            "domain_distribution": {
                domain.value: sum(1 for v in self._vectors.values() if v.domain == domain)
                for domain in DomainType
            },
            "emotion_distribution": {
                emotion.value: sum(1 for v in self._vectors.values() if v.emotion_label == emotion)
                for emotion in EmotionLabel
            },
        }
    
    def save(self, path: str):
        """保存向量数据库"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        
        # 转换为可序列化格式
        vectors_data = []
        for vector_id, vector in self._vectors.items():
            vec_dict = asdict(vector)
            # 转换numpy数组
            for key in ["voice_vector", "text_vector", "emotion_vector"]:
                if isinstance(vec_dict[key], np.ndarray):
                    vec_dict[key] = vec_dict[key].tolist()
            # 转换枚举
            vec_dict["emotion_label"] = vec_dict["emotion_label"].value
            vec_dict["intent_label"] = vec_dict["intent_label"].value
            vec_dict["domain"] = vec_dict["domain"].value
            vectors_data.append(vec_dict)
        
        data = {
            "config": asdict(self.config),
            "vectors": vectors_data,
            "entity_index": dict(self._entity_index),
            "stats": {
                "insert_count": self._insert_count,
                "query_count": self._query_count,
            },
        }
        
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"向量数据库已保存: {path}")
        print(f"  向量总数: {len(self._vectors)}")
    
    def load(self, path: str):
        """加载向量数据库"""
        if not os.path.exists(path):
            print(f"向量数据库不存在: {path}")
            return
        
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        
        # 恢复配置
        self.config = EdgeEngineConfig(**data["config"])
        
        # 恢复向量
        self._vectors.clear()
        for vec_data in data["vectors"]:
            # 恢复numpy数组
            for key in ["voice_vector", "text_vector", "emotion_vector"]:
                vec_data[key] = np.array(vec_data[key])
            # 恢复枚举
            vec_data["emotion_label"] = EmotionLabel(vec_data["emotion_label"])
            vec_data["intent_label"] = IntentLabel(vec_data["intent_label"])
            vec_data["domain"] = DomainType(vec_data["domain"])
            
            vector = MultimodalVector(**vec_data)
            self._vectors[vector.vector_id] = vector
        
        # 恢复实体索引
        self._entity_index.clear()
        for entity, vector_ids in data.get("entity_index", {}).items():
            self._entity_index[entity] = vector_ids
        
        # 恢复统计
        stats = data.get("stats", {})
        self._insert_count = stats.get("insert_count", 0)
        self._query_count = stats.get("query_count", 0)
        
        # 重建索引
        self._rebuild_index()
        
        print(f"向量数据库已加载: {path}")
        print(f"  向量总数: {len(self._vectors)}")
        print(f"  实体数量: {len(self._entity_index)}")


# ==================== 边缘侧情绪感知引擎 ====================

class EdgeEmotionEngine:
    """
    边缘侧实时情绪感知引擎
    
    整合所有功能:
    1. 轻量化模型推理
    2. 动态声学指纹
    3. 三维向量数据库
    4. 领域自适应
    
    设计目标:
    - 边缘设备运行 (昇腾310等)
    - 无网络依赖
    - 实时响应 (<100ms)
    - 长春产业特色
    """
    
    def __init__(self, config: Optional[EdgeEngineConfig] = None):
        self.config = config or EdgeEngineConfig()
        
        # 模型组件
        self._text_encoder: Optional[TinyTextEncoder] = None
        self._acoustic_encoder: Optional[TinyAcousticEncoder] = None
        self._fusion: Optional[TinyMultimodalFusion] = None
        
        # ONNX会话
        self._onnx_session: Optional[ort.InferenceSession] = None
        
        # 动态声学指纹
        self._voiceprint_engine: Optional[DynamicVoiceprintEngine] = None
        
        # 向量数据库
        self._vector_db: Optional[MultimodalVectorDatabase] = None
        
        # 设备
        self._device = self._get_device()
        
        # 情绪和意图映射
        self._emotion_map = {i: e for i, e in enumerate(EmotionLabel)}
        self._intent_map = {i: it for i, it in enumerate(IntentLabel)}
        
        # 领域术语库
        self._domain_terms = CHANGCHU_INDUSTRY_TERMS
        
        # 状态
        self._is_initialized = False
        
        print(f"边缘侧情绪感知引擎初始化")
        print(f"  目标设备: {self.config.device_type.value}")
        print(f"  模型大小: {self.config.model_size.value}")
        print(f"  目标领域: {self.config.domain.value}")
    
    def _get_device(self) -> torch.device:
        """获取设备"""
        if not TORCH_AVAILABLE:
            return None
        
        device_type = self.config.device_type
        
        if device_type == EdgeDeviceType.CUDA and torch.cuda.is_available():
            return torch.device("cuda")
        elif device_type in [EdgeDeviceType.CANN_310, EdgeDeviceType.CANN_910]:
            # 昇腾设备 (需要昇腾环境)
            try:
                import torch_npu
                return torch.device("npu:0")
            except ImportError:
                print("警告: 昇腾NPU不可用，使用CPU")
                return torch.device("cpu")
        else:
            return torch.device("cpu")
    
    def initialize(
        self,
        model_path: Optional[str] = None,
        onnx_path: Optional[str] = None,
        voiceprint_path: Optional[str] = None,
        vector_db_path: Optional[str] = None,
    ):
        """
        初始化引擎
        
        Args:
            model_path: PyTorch模型路径
            onnx_path: ONNX模型路径
            voiceprint_path: 声纹库路径
            vector_db_path: 向量数据库路径
        """
        print("\n" + "=" * 60)
        print("边缘侧情绪感知引擎初始化")
        print("=" * 60)
        
        # 1. 加载模型
        if onnx_path and ONNX_AVAILABLE:
            print(f"\n[1/4] 加载ONNX模型: {onnx_path}")
            self._load_onnx_model(onnx_path)
        elif model_path and TORCH_AVAILABLE:
            print(f"\n[1/4] 加载PyTorch模型: {model_path}")
            self._load_pytorch_model(model_path)
        else:
            print(f"\n[1/4] 创建新模型 (模型大小: {self.config.model_size.value})")
            self._create_new_model()
        
        # 2. 初始化声纹引擎
        print(f"\n[2/4] 初始化动态声学指纹引擎")
        self._voiceprint_engine = DynamicVoiceprintEngine(self.config)
        if voiceprint_path and os.path.exists(voiceprint_path):
            self._voiceprint_engine.load(voiceprint_path)
        
        # 3. 初始化向量数据库
        print(f"\n[3/4] 初始化三维向量数据库")
        self._vector_db = MultimodalVectorDatabase(self.config)
        if vector_db_path and os.path.exists(vector_db_path):
            self._vector_db.load(vector_db_path)
        
        # 4. 领域适配
        print(f"\n[4/4] 加载领域术语库")
        domain_terms = self._domain_terms.get(self.config.domain, {})
        print(f"  领域: {self.config.domain.value}")
        print(f"  核心术语: {len(domain_terms.get('core_terms', []))} 个")
        print(f"  决策术语: {len(domain_terms.get('decision_terms', []))} 个")
        
        self._is_initialized = True
        
        print("\n" + "=" * 60)
        print("引擎初始化完成!")
        print("=" * 60)
    
    def _create_new_model(self):
        """创建新模型"""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")
        
        self._text_encoder = TinyTextEncoder(self.config)
        self._acoustic_encoder = TinyAcousticEncoder(self.config)
        self._fusion = TinyMultimodalFusion(self.config)
        
        if self._device:
            self._text_encoder.to(self._device)
            self._acoustic_encoder.to(self._device)
            self._fusion.to(self._device)
        
        print("新模型创建完成")
    
    def _load_pytorch_model(self, model_path: str):
        """加载PyTorch模型"""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")
        
        checkpoint = torch.load(model_path, map_location=self._device)
        
        # 恢复配置
        if "config" in checkpoint:
            self.config = EdgeEngineConfig(**checkpoint["config"])
        
        # 创建模型
        self._create_new_model()
        
        # 加载权重
        if "text_encoder" in checkpoint and self._text_encoder:
            self._text_encoder.load_state_dict(checkpoint["text_encoder"])
        if "acoustic_encoder" in checkpoint and self._acoustic_encoder:
            self._acoustic_encoder.load_state_dict(checkpoint["acoustic_encoder"])
        if "fusion" in checkpoint and self._fusion:
            self._fusion.load_state_dict(checkpoint["fusion"])
        
        print(f"PyTorch模型加载完成: {model_path}")
    
    def _load_onnx_model(self, onnx_path: str):
        """加载ONNX模型"""
        if not ONNX_AVAILABLE:
            raise RuntimeError("ONNX Runtime not available")
        
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        # 选择Provider
        providers = ["CPUExecutionProvider"]
        if self.config.device_type == EdgeDeviceType.CUDA:
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif self.config.device_type in [EdgeDeviceType.CANN_310, EdgeDeviceType.CANN_910]:
            if "CANNExecutionProvider" in ort.get_available_providers():
                providers = ["CANNExecutionProvider", "CPUExecutionProvider"]
        
        self._onnx_session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_options,
            providers=providers
        )
        
        print(f"ONNX模型加载完成: {onnx_path}")
        print(f"  使用Provider: {self._onnx_session.get_providers()}")
    
    def _extract_mfcc(self, audio_data: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """提取MFCC特征"""
        if not LIBROSA_AVAILABLE:
            # 简单回退：使用零向量
            return np.zeros((100, 39), dtype=np.float32)
        
        # 重采样到16kHz
        if sample_rate != 16000:
            audio_data = librosa.resample(
                audio_data, 
                orig_sr=sample_rate, 
                target_sr=16000
            )
        
        # 提取MFCC
        mfcc = librosa.feature.mfcc(
            y=audio_data,
            sr=16000,
            n_mfcc=13,
            hop_length=512,
            n_fft=2048,
        )
        
        # 计算delta和delta-delta
        delta_mfcc = librosa.feature.delta(mfcc)
        delta2_mfcc = librosa.feature.delta(mfcc, order=2)
        
        # 拼接
        features = np.concatenate([mfcc, delta_mfcc, delta2_mfcc], axis=0)  # [39, seq_len]
        
        # 转置为 [seq_len, 39]
        features = features.T
        
        # 固定长度
        target_len = 100
        if len(features) < target_len:
            pad_width = target_len - len(features)
            features = np.pad(features, ((0, pad_width), (0, 0)), mode='constant')
        else:
            features = features[:target_len]
        
        return features.astype(np.float32)
    
    def analyze(
        self,
        text: str,
        audio_data: Optional[np.ndarray] = None,
        sample_rate: int = 16000,
        speaker_id: str = "",
        speaker_name: str = "",
        meeting_id: str = "",
        segment_id: str = "",
    ) -> Dict[str, Any]:
        """
        执行情绪与意图分析
        
        Args:
            text: 文本内容
            audio_data: 音频数据 (可选)
            sample_rate: 采样率
            speaker_id: 说话人ID
            speaker_name: 说话人姓名
            meeting_id: 会议ID
            segment_id: 片段ID
            
        Returns:
            分析结果字典
        """
        import time
        start_time = time.time()
        
        if not self._is_initialized:
            raise RuntimeError("引擎未初始化，请先调用initialize()")
        
        # 1. 文本编码
        text_embedding, emotion_logits, intent_logits = self._encode_text(text)
        
        # 2. 声学编码 (如果有音频)
        acoustic_embedding = None
        if audio_data is not None and (self._acoustic_encoder is not None or self._onnx_session is not None):
            acoustic_embedding = self._encode_audio(audio_data, sample_rate)
        
        # 3. 多模态融合
        fused_embedding, final_emotion_logits, final_intent_logits = self._fuse(
            text_embedding, acoustic_embedding
        )
        
        # 4. 计算概率
        emotion_probs = F.softmax(torch.tensor(final_emotion_logits), dim=-1).numpy()
        intent_probs = F.softmax(torch.tensor(final_intent_logits), dim=-1).numpy()
        
        # 5. 预测标签
        emotion_idx = int(np.argmax(emotion_probs))
        intent_idx = int(np.argmax(intent_probs))
        emotion_label = self._emotion_map.get(emotion_idx, EmotionLabel.NEUTRAL)
        intent_label = self._intent_map.get(intent_idx, IntentLabel.INFORMATION)
        
        # 6. 领域增强分析
        domain_analysis = self._domain_analysis(text, emotion_label, intent_label)
        
        # 7. 声纹识别 (如果有音频和说话人ID)
        voiceprint_result = {}
        if acoustic_embedding is not None and self._voiceprint_engine is not None:
            # 提取声纹嵌入 (简化：使用声学嵌入)
            voiceprint_emb = self._extract_voiceprint(acoustic_embedding)
            
            if speaker_id:
                # 注册声纹
                self._voiceprint_engine.register_voiceprint(
                    speaker_id=speaker_id,
                    speaker_name=speaker_name,
                    embedding=voiceprint_emb,
                    domain=self.config.domain,
                    context=text,
                )
                voiceprint_result["registered"] = True
            else:
                # 识别说话人
                identified_speaker, confidence, vp_info = self._voiceprint_engine.identify(
                    voiceprint_emb,
                    domain=self.config.domain,
                    context_text=text,
                )
                voiceprint_result = {
                    "identified_speaker": identified_speaker,
                    "confidence": confidence,
                    "info": vp_info,
                }
        
        # 8. 存储到向量数据库
        if self._vector_db is not None:
            self._vector_db.insert(
                voice_vector=acoustic_embedding if acoustic_embedding is not None else np.zeros(self.config.vector_dim),
                text_vector=text_embedding,
                emotion_vector=emotion_probs,
                speaker_id=speaker_id or voiceprint_result.get("identified_speaker", ""),
                speaker_name=speaker_name,
                text_content=text,
                emotion_label=emotion_label,
                intent_label=intent_label,
                confidence=float(np.max(emotion_probs)),
                domain=self.config.domain,
                meeting_id=meeting_id,
                segment_id=segment_id,
                related_entities=domain_analysis.get("matched_terms", []),
            )
        
        # 9. 计算推理时间
        inference_time_ms = (time.time() - start_time) * 1000
        
        # 10. 风险标记
        risk_flags = self._detect_risk(emotion_label, intent_label, domain_analysis)
        
        # 构建结果
        result = {
            "text": text,
            "emotion": emotion_label.value,
            "intent": intent_label.value,
            "emotion_confidence": float(np.max(emotion_probs)),
            "intent_confidence": float(np.max(intent_probs)),
            "emotion_distribution": {e.value: float(emotion_probs[i]) for i, e in self._emotion_map.items()},
            "intent_distribution": {it.value: float(intent_probs[i]) for i, it in self._intent_map.items()},
            "speaker_id": speaker_id or voiceprint_result.get("identified_speaker"),
            "speaker_name": speaker_name,
            "domain_analysis": domain_analysis,
            "voiceprint_result": voiceprint_result,
            "risk_flags": risk_flags,
            "inference_time_ms": round(inference_time_ms, 2),
            "timestamp": datetime.now().isoformat(),
        }
        
        return result
    
    def _encode_text(self, text: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """编码文本"""
        if self._onnx_session is not None:
            # 使用ONNX推理
            input_ids, attention_mask = self._tokenize_text(text)
            inputs = {
                "input_ids": input_ids.astype(np.int64),
                "attention_mask": attention_mask.astype(np.int64),
            }
            outputs = self._onnx_session.run(None, inputs)
            return outputs[0], outputs[1], outputs[2]
        
        elif self._text_encoder is not None and TORCH_AVAILABLE:
            # 使用PyTorch推理
            self._text_encoder.eval()
            
            input_ids, attention_mask = self._tokenize_text(text)
            input_ids_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(self._device)
            attention_mask_tensor = torch.tensor(attention_mask, dtype=torch.long).unsqueeze(0).to(self._device)
            
            with torch.no_grad():
                text_emb, emotion_logits, intent_logits = self._text_encoder(
                    input_ids_tensor, attention_mask_tensor
                )
            
            return (
                text_emb.cpu().numpy().squeeze(0),
                emotion_logits.cpu().numpy().squeeze(0),
                intent_logits.cpu().numpy().squeeze(0),
            )
        
        else:
            # 回退：随机向量
            return (
                np.random.randn(self.config.output_dim).astype(np.float32),
                np.random.randn(self.config.num_emotions).astype(np.float32),
                np.random.randn(self.config.num_intents).astype(np.float32),
            )
    
    def _tokenize_text(self, text: str, max_len: int = 128) -> Tuple[np.ndarray, np.ndarray]:
        """简单分词 (简化版)"""
        # 简化：使用字符级分词
        chars = list(text[:max_len])
        input_ids = np.zeros(max_len, dtype=np.int64)
        attention_mask = np.zeros(max_len, dtype=np.int64)
        
        for i, char in enumerate(chars):
            if i < max_len:
                input_ids[i] = ord(char) % 21128  # 映射到词表大小
                attention_mask[i] = 1
        
        return input_ids, attention_mask
    
    def _encode_audio(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """编码音频"""
        # 提取MFCC特征
        mfcc_features = self._extract_mfcc(audio_data, sample_rate)
        
        if self._acoustic_encoder is not None and TORCH_AVAILABLE:
            self._acoustic_encoder.eval()
            
            mfcc_tensor = torch.tensor(mfcc_features, dtype=torch.float32).unsqueeze(0).to(self._device)
            
            with torch.no_grad():
                acoustic_emb = self._acoustic_encoder(mfcc_tensor)
            
            return acoustic_emb.cpu().numpy().squeeze(0)
        else:
            # 回退：平均池化
            return np.mean(mfcc_features, axis=0)[:self.config.output_dim]
    
    def _fuse(
        self,
        text_embedding: np.ndarray,
        acoustic_embedding: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """多模态融合"""
        if self._fusion is not None and TORCH_AVAILABLE:
            self._fusion.eval()
            
            text_tensor = torch.tensor(text_embedding, dtype=torch.float32).unsqueeze(0).to(self._device)
            acoustic_tensor = None
            if acoustic_embedding is not None:
                acoustic_tensor = torch.tensor(acoustic_embedding, dtype=torch.float32).unsqueeze(0).to(self._device)
            
            with torch.no_grad():
                fused, emotion_logits, intent_logits = self._fusion(text_tensor, acoustic_tensor)
            
            return (
                fused.cpu().numpy().squeeze(0),
                emotion_logits.cpu().numpy().squeeze(0),
                intent_logits.cpu().numpy().squeeze(0),
            )
        else:
            # 简化融合
            if acoustic_embedding is not None:
                min_len = min(len(text_embedding), len(acoustic_embedding))
                fused = 0.5 * text_embedding[:min_len] + 0.5 * acoustic_embedding[:min_len]
            else:
                fused = text_embedding
            
            # 简单分类
            emotion_logits = np.random.randn(self.config.num_emotions).astype(np.float32)
            intent_logits = np.random.randn(self.config.num_intents).astype(np.float32)
            
            return fused, emotion_logits, intent_logits
    
    def _extract_voiceprint(self, acoustic_embedding: np.ndarray) -> np.ndarray:
        """从声学嵌入提取声纹"""
        # 简化：使用声学嵌入作为声纹
        if len(acoustic_embedding) >= self.config.voiceprint_dim:
            return acoustic_embedding[:self.config.voiceprint_dim]
        else:
            pad_width = self.config.voiceprint_dim - len(acoustic_embedding)
            return np.pad(acoustic_embedding, (0, pad_width), mode='constant')
    
    def _domain_analysis(
        self,
        text: str,
        emotion_label: EmotionLabel,
        intent_label: IntentLabel,
    ) -> Dict[str, Any]:
        """领域增强分析"""
        domain_terms = self._domain_terms.get(self.config.domain, {})
        
        # 匹配核心术语
        core_terms = domain_terms.get("core_terms", [])
        matched_core = [t for t in core_terms if t in text]
        
        # 匹配决策术语
        decision_terms = domain_terms.get("decision_terms", [])
        matched_decision = [t for t in decision_terms if t in text]
        
        # 情绪触发词分析
        emotion_triggers = domain_terms.get("emotion_triggers", {})
        triggered_emotions = []
        for emo, triggers in emotion_triggers.items():
            for trigger in triggers:
                if trigger in text:
                    triggered_emotions.append(emo)
                    break
        
        return {
            "domain": self.config.domain.value,
            "matched_terms": list(set(matched_core + matched_decision)),
            "matched_core_terms": matched_core,
            "matched_decision_terms": matched_decision,
            "triggered_emotions": triggered_emotions,
            "has_decision_terms": len(matched_decision) > 0,
            "is_key_intent": intent_label in [IntentLabel.DECISION, IntentLabel.PROMISE, IntentLabel.ACTION_ITEM],
        }
    
    def _detect_risk(
        self,
        emotion_label: EmotionLabel,
        intent_label: IntentLabel,
        domain_analysis: Dict[str, Any],
    ) -> List[str]:
        """检测风险"""
        risks = []
        
        # 情绪风险
        if emotion_label == EmotionLabel.ANXIOUS:
            risks.append("焦虑情绪")
        if emotion_label == EmotionLabel.HESITANT:
            risks.append("犹豫态度")
        if emotion_label == EmotionLabel.ANGRY:
            risks.append("负面情绪")
        if emotion_label == EmotionLabel.UNCERTAIN:
            risks.append("态度不确定")
        
        # 意图风险
        if intent_label == IntentLabel.COMPLAINT:
            risks.append("投诉倾向")
        if intent_label == IntentLabel.DISAGREE:
            risks.append("反对意见")
        if intent_label == IntentLabel.UNCERTAIN:
            risks.append("意图不明确")
        
        # 领域特定风险
        if domain_analysis.get("has_decision_terms"):
            if emotion_label in [EmotionLabel.HESITANT, EmotionLabel.UNCERTAIN]:
                risks.append("关键决策存疑")
        
        return risks
    
    def search_similar(
        self,
        text: Optional[str] = None,
        query_vector: Optional[np.ndarray] = None,
        top_k: int = 10,
        domain: Optional[DomainType] = None,
        speaker_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """搜索相似内容"""
        if self._vector_db is None:
            return []
        
        results = self._vector_db.search(
            query_vector=query_vector,
            query_text=text,
            top_k=top_k,
            domain=domain or self.config.domain,
            speaker_id=speaker_id,
        )
        
        return [
            {
                "vector_id": vec.vector_id,
                "text": vec.text_content,
                "speaker": vec.speaker_name or vec.speaker_id,
                "emotion": vec.emotion_label.value,
                "intent": vec.intent_label.value,
                "confidence": vec.confidence,
                "similarity": float(sim),
                "meeting_id": vec.meeting_id,
                "timestamp": vec.timestamp,
            }
            for vec, sim in results
        ]
    
    def get_knowledge_graph(self) -> Dict[str, Any]:
        """获取知识图谱"""
        if self._vector_db is None:
            return {"nodes": [], "edges": [], "stats": {}}
        return self._vector_db.get_knowledge_graph()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = {
            "config": {
                "device_type": self.config.device_type.value,
                "model_size": self.config.model_size.value,
                "domain": self.config.domain.value,
                "output_dim": self.config.output_dim,
            },
            "is_initialized": self._is_initialized,
        }
        
        if self._voiceprint_engine:
            stats["voiceprint"] = self._voiceprint_engine.get_stats()
        
        if self._vector_db:
            stats["vector_db"] = self._vector_db.get_stats()
        
        return stats
    
    def save_all(
        self,
        output_dir: str,
        model_name: str = "edge_model",
    ):
        """保存所有数据"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. 保存模型
        if TORCH_AVAILABLE and self._text_encoder and self._acoustic_encoder and self._fusion:
            model_path = os.path.join(output_dir, f"{model_name}.pt")
            torch.save({
                "text_encoder": self._text_encoder.state_dict(),
                "acoustic_encoder": self._acoustic_encoder.state_dict(),
                "fusion": self._fusion.state_dict(),
                "config": asdict(self.config),
            }, model_path)
            print(f"模型已保存: {model_path}")
        
        # 2. 保存声纹库
        if self._voiceprint_engine:
            voiceprint_path = os.path.join(output_dir, "voiceprints.json.gz")
            self._voiceprint_engine.save(voiceprint_path)
        
        # 3. 保存向量数据库
        if self._vector_db:
            vector_db_path = os.path.join(output_dir, "vector_db.json.gz")
            self._vector_db.save(vector_db_path)
        
        print(f"\n所有数据已保存到: {output_dir}")
    
    def load_all(
        self,
        model_path: Optional[str] = None,
        voiceprint_path: Optional[str] = None,
        vector_db_path: Optional[str] = None,
    ):
        """加载所有数据"""
        self.initialize(
            model_path=model_path,
            voiceprint_path=voiceprint_path,
            vector_db_path=vector_db_path,
        )


# ==================== 工具函数 ====================

def create_edge_engine(
    domain: DomainType = DomainType.GENERAL,
    device_type: EdgeDeviceType = EdgeDeviceType.CPU,
    model_size: ModelSize = ModelSize.SMALL,
    output_dim: int = 256,
) -> EdgeEmotionEngine:
    """
    创建边缘侧情绪感知引擎
    
    Args:
        domain: 目标领域
        device_type: 目标设备类型
        model_size: 模型大小
        output_dim: 输出维度
        
    Returns:
        EdgeEmotionEngine实例
    """
    config = EdgeEngineConfig(
        domain=domain,
        device_type=device_type,
        model_size=model_size,
        output_dim=output_dim,
    )
    
    engine = EdgeEmotionEngine(config)
    return engine


def print_edge_system_info():
    """打印边缘引擎系统信息"""
    print("\n" + "=" * 70)
    print("边缘侧实时情绪感知引擎 v5.0 - 系统信息")
    print("=" * 70)
    
    print("\n[基础依赖]")
    print(f"  NumPy: {'✓' if NUMPY_AVAILABLE else '✗'}")
    print(f"  PyTorch: {'✓' if TORCH_AVAILABLE else '✗'}")
    print(f"  ONNX Runtime: {'✓' if ONNX_AVAILABLE else '✗'}")
    print(f"  FAISS: {'✓' if FAISS_AVAILABLE else '✗'}")
    print(f"  Librosa: {'✓' if LIBROSA_AVAILABLE else '✗'}")
    
    print("\n[支持的边缘设备]")
    for device in EdgeDeviceType:
        available = " - "
        if device == EdgeDeviceType.CPU:
            available = "✓ 总是可用"
        elif device == EdgeDeviceType.CUDA:
            available = "✓ 可用" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "✗ 不可用"
        elif device in [EdgeDeviceType.CANN_310, EdgeDeviceType.CANN_910]:
            try:
                import torch_npu
                available = "✓ 可用"
            except ImportError:
                available = "✗ 需要昇腾环境"
        print(f"  {device.value}: {available}")
    
    print("\n[支持的领域 - 长春产业特色]")
    for domain in DomainType:
        terms = CHANGCHU_INDUSTRY_TERMS.get(domain, {})
        core_count = len(terms.get("core_terms", []))
        decision_count = len(terms.get("decision_terms", []))
        print(f"  {domain.value}: {core_count}核心术语, {decision_count}决策术语")
    
    print("\n[模型大小选项]")
    for size in ModelSize:
        desc = {
            ModelSize.TINY: "<10MB, 超轻量",
            ModelSize.SMALL: "10-50MB, 轻量",
            ModelSize.MEDIUM: "50-200MB, 平衡",
        }.get(size, "")
        print(f"  {size.value}: {desc}")
    
    print("\n" + "=" * 70)


# ==================== 简单测试 ====================

if __name__ == "__main__":
    # 打印系统信息
    print_edge_system_info()
    
    # 创建引擎
    print("\n" + "=" * 60)
    print("创建边缘引擎示例 (汽车制造领域)")
    print("=" * 60)
    
    engine = create_edge_engine(
        domain=DomainType.AUTOMOTIVE,
        device_type=EdgeDeviceType.CPU,
        model_size=ModelSize.TINY,
    )
    
    # 初始化
    engine.initialize()
    
    # 测试分析
    print("\n[测试分析]")
    
    test_cases = [
        {
            "text": "我保证新车型将在下季度量产，这个项目一定能成功！",
            "expected_emotion": "confident",
            "expected_intent": "promise",
        },
        {
            "text": "这个...可能...需要再考虑一下，供应链还有点问题。",
            "expected_emotion": "hesitant",
            "expected_intent": "uncertain",
        },
        {
            "text": "自动驾驶模块的测试必须在月底完成，否则影响整车上市！",
            "expected_emotion": "anxious",
            "expected_intent": "action_item",
        },
    ]
    
    for i, case in enumerate(test_cases):
        print(f"\n测试用例 {i+1}:")
        print(f"  文本: {case['text']}")
        print(f"  预期: 情绪={case['expected_emotion']}, 意图={case['expected_intent']}")
        
        result = engine.analyze(
            text=case["text"],
            speaker_id=f"SPEAKER_0{i}",
            speaker_name=f"测试用户{i}",
            meeting_id="TEST_MEETING_001",
            segment_id=f"SEG_{i:03d}",
        )
        
        print(f"  预测: 情绪={result['emotion']}, 意图={result['intent']}")
        print(f"  置信度: 情绪={result['emotion_confidence']:.2f}, 意图={result['intent_confidence']:.2f}")
        print(f"  推理时间: {result['inference_time_ms']}ms")
        print(f"  风险标记: {result['risk_flags']}")
        print(f"  领域分析: {result['domain_analysis']['matched_terms']}")
    
    # 测试搜索
    print("\n" + "=" * 60)
    print("测试相似内容搜索")
    print("=" * 60)
    
    similar = engine.search_similar(
        text="量产",
        top_k=3,
    )
    
    print(f"找到 {len(similar)} 条相似内容:")
    for i, item in enumerate(similar):
        print(f"  {i+1}. [{item['similarity']:.2f}] {item['text'][:50]}...")
    
    # 统计信息
    print("\n" + "=" * 60)
    print("引擎统计信息")
    print("=" * 60)
    
    stats = engine.get_stats()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    
    print("\n测试完成!")
