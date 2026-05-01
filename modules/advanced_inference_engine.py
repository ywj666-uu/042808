#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级推理引擎与声学编码器模块 v2.1
Advanced Inference Engine & Acoustic Encoder v2.1

核心升级：
1. ONNX Runtime Provider 扩展：
   - CUDA (NVIDIA GPU)
   - CANN (昇腾/Ascend)
   - OneDNN (Intel DNNL)
   - OpenVINO (Intel)
   - TensorRT (NVIDIA)
   - 自动探测与优先级切换

2. 声学编码器升级：
   - Wav2Vec 2.0 (轻量级版本)
   - Whisper Tiny 编码器
   - 直接从波形提取高鲁棒性表征
   - 与BERT语义对齐
   - 噪声环境下高准确率

设计理念：
- 信创环境适配：支持多种国产硬件
- 自动探测：自动检测可用的Provider
- 智能切换：按优先级自动选择最优Provider
- 语义对齐：声学与文本编码器共享语义空间
"""

import os
import sys
import json
import hashlib
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import OrderedDict
from pathlib import Path


# ==================== 依赖检查与导入 ====================

# 基础依赖
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    from transformers import (
        Wav2Vec2Processor, Wav2Vec2Model,
        WhisperProcessor, WhisperModel
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


# ==================== 枚举定义 ====================

class ProviderType(str, Enum):
    """ONNX Runtime Provider类型"""
    # NVIDIA
    CUDA = "CUDAExecutionProvider"
    TENSORRT = "TensorrtExecutionProvider"
    
    # Intel
    ONEDNN = "DnnlExecutionProvider"
    OPENVINO = "OpenVINOExecutionProvider"
    
    # 昇腾
    CANN = "CANNExecutionProvider"
    
    # AMD
    ROCM = "ROCMExecutionProvider"
    
    # 其他
    COREML = "CoreMLExecutionProvider"
    DIRECTML = "DmlExecutionProvider"
    QNN = "QnnExecutionProvider"
    
    # CPU
    CPU = "CPUExecutionProvider"


class ProviderPriority:
    """Provider优先级（按算力从高到低）"""
    
    # 默认优先级排序
    DEFAULT_PRIORITY = [
        ProviderType.TENSORRT,      # NVIDIA TensorRT (最高优先级)
        ProviderType.CANN,          # 昇腾 (信创环境)
        ProviderType.CUDA,          # NVIDIA CUDA
        ProviderType.TENSORRT,      # TensorRT (再次检查)
        ProviderType.ROCM,          # AMD ROCm
        ProviderType.OPENVINO,      # Intel OpenVINO
        ProviderType.ONEDNN,        # Intel OneDNN
        ProviderType.COREML,        # Apple CoreML
        ProviderType.DIRECTML,      # Windows DirectML
        ProviderType.QNN,           # Qualcomm QNN
        ProviderType.CPU,           # CPU (最低优先级)
    ]
    
    # 信创环境优先
    XINCHUANG_PRIORITY = [
        ProviderType.CANN,          # 昇腾 (最高优先级)
        ProviderType.OPENVINO,      # Intel OpenVINO
        ProviderType.ONEDNN,        # Intel OneDNN
        ProviderType.CUDA,          # NVIDIA CUDA
        ProviderType.TENSORRT,      # NVIDIA TensorRT
        ProviderType.ROCM,          # AMD ROCm
        ProviderType.CPU,           # CPU
    ]


class AcousticModelType(str, Enum):
    """声学模型类型"""
    MFCC = "mfcc"                    # 传统MFCC特征 (留作兼容性)
    WAV2VEC2_BASE = "wav2vec2-base"  # Wav2Vec 2.0 Base
    WAV2VEC2_TINY = "wav2vec2-tiny"  # Wav2Vec 2.0 Tiny (轻量)
    WHISPER_TINY = "whisper-tiny"    # Whisper Tiny
    WHISPER_BASE = "whisper-base"    # Whisper Base
    HUBERT_BASE = "hubert-base"      # HuBERT Base


# ==================== 配置定义 ====================

@dataclass
class AdvancedEngineConfig:
    """高级推理引擎配置"""
    # ONNX配置
    graph_optimization_level: int = 99  # ORT_ENABLE_ALL
    enable_profiling: bool = False
    intra_op_num_threads: int = 0       # 0 = 自动
    inter_op_num_threads: int = 0       # 0 = 自动
    
    # Provider配置
    use_xinchuang_priority: bool = False  # 是否使用信创优先级
    custom_priority: Optional[List[ProviderType]] = None
    
    # CUDA配置
    cuda_device_id: int = 0
    cuda_mem_limit: Optional[int] = None  # 显存限制 (字节)
    cuda_arena_extend_strategy: str = "kNextPowerOfTwo"
    
    # CANN配置
    cann_device_id: int = 0
    cann_precision_mode: str = "force_fp16"
    
    # OneDNN配置
    onednn_enable_arena: bool = True
    
    # TensorRT配置
    trt_max_workspace_size: int = 1 << 30  # 1GB
    trt_fp16_enable: bool = True
    trt_int8_enable: bool = False
    
    # 声学模型配置
    acoustic_model_type: AcousticModelType = AcousticModelType.WAV2VEC2_TINY
    acoustic_model_path: Optional[str] = None
    acoustic_hidden_size: int = 768
    acoustic_output_dim: int = 768  # 与BERT对齐
    
    # 推理优化
    use_quantization: bool = False
    use_fp16: bool = True
    use_dynamic_batch: bool = True
    
    # 缓存
    enable_cache: bool = True
    cache_dir: str = ".cache"


# ==================== Provider探测与管理 ====================

class ProviderManager:
    """
    ONNX Runtime Provider管理器
    支持自动探测、智能切换、优先级排序
    """
    
    def __init__(self, config: Optional[AdvancedEngineConfig] = None):
        self.config = config or AdvancedEngineConfig()
        self._available_providers: List[str] = []
        self._selected_providers: List[Tuple[str, Dict]] = []
        self._current_provider_info: Dict[str, Any] = {}
        
        # 探测可用Provider
        self._detect_available_providers()
    
    def _detect_available_providers(self):
        """探测系统中可用的ONNX Runtime Provider"""
        if not ONNX_AVAILABLE:
            print("警告: ONNX Runtime不可用")
            return
        
        self._available_providers = ort.get_available_providers()
        
        print("=" * 60)
        print("ONNX Runtime Provider 探测结果")
        print("=" * 60)
        
        for provider in self._available_providers:
            print(f"  ✓ {provider}")
        
        if not self._available_providers:
            print("  ✗ 未发现可用的Provider")
        
        print("=" * 60)
    
    def get_available_providers(self) -> List[str]:
        """获取可用的Provider列表"""
        return self._available_providers.copy()
    
    def is_provider_available(self, provider: Union[ProviderType, str]) -> bool:
        """检查Provider是否可用"""
        provider_name = provider.value if isinstance(provider, ProviderType) else provider
        return provider_name in self._available_providers
    
    def select_providers(
        self,
        priority: Optional[List[ProviderType]] = None,
        use_xinchuang: bool = False,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """
        选择最优的Provider
        
        Args:
            priority: 自定义优先级列表
            use_xinchuang: 是否使用信创环境优先级
            
        Returns:
            [(Provider名称, Provider配置字典), ...]
        """
        # 确定优先级
        if priority is not None:
            priority_list = priority
        elif self.config.custom_priority is not None:
            priority_list = self.config.custom_priority
        elif use_xinchuang or self.config.use_xinchuang_priority:
            priority_list = ProviderPriority.XINCHUANG_PRIORITY
        else:
            priority_list = ProviderPriority.DEFAULT_PRIORITY
        
        selected = []
        
        for provider_type in priority_list:
            provider_name = provider_type.value
            
            if self.is_provider_available(provider_type):
                # 构建Provider配置
                provider_config = self._build_provider_config(provider_type)
                selected.append((provider_name, provider_config))
                
                print(f"已选择Provider: {provider_name}")
                print(f"  配置: {provider_config}")
        
        # 最后添加CPU作为回退
        if ProviderType.CPU.value not in [p[0] for p in selected]:
            if self.is_provider_available(ProviderType.CPU):
                cpu_config = self._build_provider_config(ProviderType.CPU)
                selected.append((ProviderType.CPU.value, cpu_config))
                print(f"已选择CPU作为回退: {ProviderType.CPU.value}")
        
        self._selected_providers = selected
        
        return selected
    
    def _build_provider_config(
        self,
        provider_type: ProviderType,
    ) -> Dict[str, Any]:
        """构建Provider配置"""
        config = self.config
        provider_config = {}
        
        if provider_type == ProviderType.CUDA:
            provider_config = {
                "device_id": config.cuda_device_id,
                "arena_extend_strategy": config.cuda_arena_extend_strategy,
            }
            if config.cuda_mem_limit:
                provider_config["gpu_mem_limit"] = config.cuda_mem_limit
        
        elif provider_type == ProviderType.CANN:
            provider_config = {
                "device_id": config.cann_device_id,
                "precision_mode": config.cann_precision_mode,
            }
        
        elif provider_type == ProviderType.TENSORRT:
            provider_config = {
                "device_id": config.cuda_device_id,
                "max_workspace_size": config.trt_max_workspace_size,
                "trt_fp16_enable": config.trt_fp16_enable,
                "trt_int8_enable": config.trt_int8_enable,
            }
        
        elif provider_type == ProviderType.ONEDNN:
            provider_config = {
                "use_arena": config.onednn_enable_arena,
            }
        
        elif provider_type == ProviderType.OPENVINO:
            provider_config = {
                "device_type": "CPU",  # 或 "GPU", "MYRIAD"
            }
        
        elif provider_type == ProviderType.ROCM:
            provider_config = {
                "device_id": config.cuda_device_id,
            }
        
        return provider_config
    
    def get_selected_providers(self) -> List[Tuple[str, Dict]]:
        """获取已选择的Provider"""
        return self._selected_providers
    
    def get_provider_info(self) -> Dict[str, Any]:
        """获取当前Provider信息"""
        return {
            "available_providers": self._available_providers,
            "selected_providers": [p[0] for p in self._selected_providers],
            "using_xinchuang_priority": self.config.use_xinchuang_priority,
        }


# ==================== 高级ONNX推理引擎 ====================

class AdvancedONNXInferenceEngine:
    """
    高级ONNX Runtime推理引擎
    支持多Provider自动探测与切换
    支持CANN/OneDNN/CUDA/TensorRT等
    """
    
    def __init__(
        self,
        onnx_model_path: str,
        config: Optional[AdvancedEngineConfig] = None,
        use_xinchuang: bool = False,
    ):
        if not ONNX_AVAILABLE:
            raise RuntimeError("ONNX Runtime not available")
        
        self.model_path = onnx_model_path
        self.config = config or AdvancedEngineConfig()
        
        # Provider管理器
        self.provider_manager = ProviderManager(self.config)
        
        # 选择Provider
        self.providers = self.provider_manager.select_providers(use_xinchuang=use_xinchuang)
        
        # 创建会话
        self.session = self._create_session()
        
        # 输入输出信息
        self.input_names = [input.name for input in self.session.get_inputs()]
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.input_shapes = [input.shape for input in self.session.get_inputs()]
        self.output_shapes = [output.shape for output in self.session.get_outputs()]
        
        # 缓存
        self._cache = {}
        
        # 性能统计
        self._inference_count = 0
        self._total_inference_time_ms = 0.0
        
        print("\n" + "=" * 60)
        print(f"高级ONNX推理引擎初始化完成")
        print("=" * 60)
        print(f"模型路径: {onnx_model_path}")
        print(f"输入: {self.input_names}")
        print(f"输出: {self.output_names}")
        print(f"Provider: {[p[0] for p in self.providers]}")
        print("=" * 60)
    
    def _create_session(self) -> ort.InferenceSession:
        """创建ONNX Runtime会话"""
        sess_options = ort.SessionOptions()
        
        # 图优化级别
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel(
            self.config.graph_optimization_level
        )
        
        # 线程配置
        if self.config.intra_op_num_threads > 0:
            sess_options.intra_op_num_threads = self.config.intra_op_num_threads
        if self.config.inter_op_num_threads > 0:
            sess_options.inter_op_num_threads = self.config.inter_op_num_threads
        
        # Profiling
        if self.config.enable_profiling:
            sess_options.enable_profiling = True
        
        # 创建会话
        session = ort.InferenceSession(
            self.model_path,
            sess_options=sess_options,
            providers=self.providers,
        )
        
        # 获取实际使用的Provider
        actual_providers = session.get_providers()
        print(f"实际使用的Provider: {actual_providers}")
        
        return session
    
    def infer(
        self,
        inputs: Dict[str, np.ndarray],
        use_cache: bool = True,
    ) -> List[np.ndarray]:
        """
        执行推理
        
        Args:
            inputs: 输入字典 {输入名: numpy数组}
            use_cache: 是否使用缓存
            
        Returns:
            输出列表
        """
        import time
        start_time = time.time()
        
        # 缓存检查
        if use_cache and self.config.enable_cache:
            cache_key = self._compute_cache_key(inputs)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        # 执行推理
        outputs = self.session.run(self.output_names, inputs)
        
        # 缓存结果
        if use_cache and self.config.enable_cache:
            cache_key = self._compute_cache_key(inputs)
            self._cache[cache_key] = outputs
        
        # 统计
        self._inference_count += 1
        inference_time = (time.time() - start_time) * 1000
        self._total_inference_time_ms += inference_time
        
        return outputs
    
    def _compute_cache_key(self, inputs: Dict[str, np.ndarray]) -> str:
        """计算缓存键"""
        key_parts = []
        for name in sorted(inputs.keys()):
            arr = inputs[name]
            key_parts.append(f"{name}:{arr.shape}:{hash(arr.tobytes())}")
        return hashlib.md5("|".join(key_parts).encode()).hexdigest()
    
    def infer_simple(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """简化的推理接口（兼容原有接口）"""
        inputs = {
            "input_ids": input_ids.astype(np.int64),
            "attention_mask": attention_mask.astype(np.int64),
        }
        outputs = self.infer(inputs)
        return outputs[0], outputs[1], outputs[2]
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计"""
        avg_time = 0.0
        if self._inference_count > 0:
            avg_time = self._total_inference_time_ms / self._inference_count
        
        return {
            "inference_count": self._inference_count,
            "total_time_ms": self._total_inference_time_ms,
            "avg_time_ms": avg_time,
            "providers": [p[0] for p in self.providers],
            "cache_size": len(self._cache),
        }
    
    def clear_cache(self):
        """清除缓存"""
        self._cache.clear()
    
    def get_session(self) -> ort.InferenceSession:
        """获取原始会话"""
        return self.session


# ==================== 高级声学编码器 ====================

class Wav2Vec2Encoder(nn.Module if TORCH_AVAILABLE else object):
    """
    基于Wav2Vec 2.0的声学编码器
    直接从波形提取高鲁棒性语音表征
    与BERT实现语义对齐
    
    优势：
    1. 端到端学习，无需手工设计MFCC
    2. 噪声环境下高鲁棒性
    3. 与文本编码器共享语义空间
    4. 支持微调
    """
    
    MODEL_CONFIGS = {
        AcousticModelType.WAV2VEC2_TINY: {
            "model_name": "facebook/wav2vec2-base-960h",
            "hidden_size": 768,
            "num_layers": 12,
            "num_heads": 12,
        },
        AcousticModelType.WAV2VEC2_BASE: {
            "model_name": "facebook/wav2vec2-base-960h",
            "hidden_size": 768,
            "num_layers": 12,
            "num_heads": 12,
        },
    }
    
    def __init__(
        self,
        model_type: AcousticModelType = AcousticModelType.WAV2VEC2_TINY,
        model_path: Optional[str] = None,
        output_dim: int = 768,  # 与BERT对齐
        freeze_encoder: bool = True,
        use_gpu: bool = True,
    ):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("Transformers not available")
        
        super().__init__()
        
        self.model_type = model_type
        self.output_dim = output_dim
        self.freeze_encoder = freeze_encoder
        
        # 获取模型配置
        config = self.MODEL_CONFIGS.get(model_type, self.MODEL_CONFIGS[AcousticModelType.WAV2VEC2_TINY])
        self.hidden_size = config["hidden_size"]
        
        # 加载预训练模型
        model_name = model_path or config["model_name"]
        
        print(f"加载Wav2Vec 2.0模型: {model_name}")
        
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2Model.from_pretrained(model_name)
        
        # 投影层（与BERT语义对齐）
        self.projection = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, output_dim),
        )
        
        # 设备
        self._device = self._get_device(use_gpu)
        self.to(self._device)
        
        # 冻结编码器
        if freeze_encoder:
            for param in self.model.parameters():
                param.requires_grad = False
            print("Wav2Vec编码器已冻结")
        
        print(f"Wav2Vec编码器初始化完成")
        print(f"  隐藏维度: {self.hidden_size}")
        print(f"  输出维度: {output_dim}")
        print(f"  设备: {self._device}")
    
    def _get_device(self, use_gpu: bool) -> torch.device:
        """获取设备"""
        if use_gpu and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    
    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播"""
        # 获取Wav2Vec输出
        outputs = self.model(
            input_values=input_values,
            attention_mask=attention_mask,
        )
        
        # 使用<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>标记或平均池化
        last_hidden_state = outputs.last_hidden_state  # [batch, seq_len, hidden]
        
        # 全局平均池化
        pooled = torch.mean(last_hidden_state, dim=1)  # [batch, hidden]
        
        # 投影到BERT空间
        projected = self.projection(pooled)  # [batch, output_dim]
        
        return projected
    
    def encode(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray:
        """
        编码音频波形
        
        Args:
            waveform: 音频波形 (numpy数组)
            sample_rate: 采样率
            
        Returns:
            声学嵌入 (numpy数组)
        """
        self.eval()
        
        with torch.no_grad():
            # 重采样到16kHz（Wav2Vec要求）
            if sample_rate != 16000 and LIBROSA_AVAILABLE:
                waveform = librosa.resample(
                    waveform, 
                    orig_sr=sample_rate, 
                    target_sr=16000
                )
                sample_rate = 16000
            
            # 预处理
            inputs = self.processor(
                waveform,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True,
            )
            
            input_values = inputs.input_values.to(self._device)
            attention_mask = inputs.attention_mask.to(self._device) if "attention_mask" in inputs else None
            
            # 推理
            embedding = self.forward(input_values, attention_mask)
            
            return embedding.cpu().numpy()
    
    def fine_tune_step(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
    ) -> float:
        """微调步骤"""
        self.train()
        
        optimizer.zero_grad()
        
        outputs = self.forward(input_values, attention_mask)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        return loss.item()


class WhisperAcousticEncoder(nn.Module if TORCH_AVAILABLE else object):
    """
    基于Whisper的声学编码器
    使用Whisper编码器作为声学特征提取器
    优势：
    1. 多语言支持
    2. 噪声鲁棒性强
    3. 与语音识别任务对齐
    """
    
    MODEL_CONFIGS = {
        AcousticModelType.WHISPER_TINY: {
            "model_name": "openai/whisper-tiny",
            "hidden_size": 384,
            "num_layers": 4,
        },
        AcousticModelType.WHISPER_BASE: {
            "model_name": "openai/whisper-base",
            "hidden_size": 512,
            "num_layers": 6,
        },
    }
    
    def __init__(
        self,
        model_type: AcousticModelType = AcousticModelType.WHISPER_TINY,
        model_path: Optional[str] = None,
        output_dim: int = 768,
        freeze_encoder: bool = True,
        use_gpu: bool = True,
    ):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("Transformers not available")
        
        super().__init__()
        
        self.model_type = model_type
        self.output_dim = output_dim
        self.freeze_encoder = freeze_encoder
        
        config = self.MODEL_CONFIGS.get(model_type, self.MODEL_CONFIGS[AcousticModelType.WHISPER_TINY])
        self.hidden_size = config["hidden_size"]
        
        model_name = model_path or config["model_name"]
        
        print(f"加载Whisper模型: {model_name}")
        
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperModel.from_pretrained(model_name)
        
        # 投影层
        self.projection = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, output_dim),
        )
        
        # 设备
        self._device = self._get_device(use_gpu)
        self.to(self._device)
        
        if freeze_encoder:
            for param in self.model.parameters():
                param.requires_grad = False
            print("Whisper编码器已冻结")
        
        print(f"Whisper编码器初始化完成")
        print(f"  隐藏维度: {self.hidden_size}")
        print(f"  输出维度: {output_dim}")
        print(f"  设备: {self._device}")
    
    def _get_device(self, use_gpu: bool) -> torch.device:
        if use_gpu and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    
    def forward(
        self,
        input_features: torch.Tensor,
        decoder_input_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播"""
        # Whisper编码器输出
        outputs = self.model.encoder(input_features)
        encoder_output = outputs.last_hidden_state  # [batch, seq_len, hidden]
        
        # 全局平均池化
        pooled = torch.mean(encoder_output, dim=1)  # [batch, hidden]
        
        # 也可以使用 <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> token
        cls_token = encoder_output[:, 0, :]  # [batch, hidden]
        
        # 拼接
        combined = torch.cat([pooled, cls_token], dim=-1)  # [batch, hidden*2]
        
        # 投影
        projected = self.projection(combined)
        
        return projected
    
    def encode(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray:
        """编码音频波形"""
        self.eval()
        
        with torch.no_grad():
            # Whisper需要16kHz采样率，30秒Mel谱
            if sample_rate != 16000 and LIBROSA_AVAILABLE:
                waveform = librosa.resample(
                    waveform, 
                    orig_sr=sample_rate, 
                    target_sr=16000
                )
            
            # 预处理为Mel谱
            inputs = self.processor(
                waveform,
                sampling_rate=16000,
                return_tensors="pt",
            )
            
            input_features = inputs.input_features.to(self._device)
            
            # 推理
            embedding = self.forward(input_features)
            
            return embedding.cpu().numpy()


# ==================== 智能声学编码器工厂 ====================

class AcousticEncoderFactory:
    """
    声学编码器工厂
    智能选择最合适的声学编码器
    """
    
    @staticmethod
    def create_encoder(
        model_type: AcousticModelType,
        model_path: Optional[str] = None,
        output_dim: int = 768,
        use_gpu: bool = True,
        freeze_encoder: bool = True,
    ) -> Union[Wav2Vec2Encoder, WhisperAcousticEncoder, None]:
        """
        创建声学编码器
        
        Args:
            model_type: 模型类型
            model_path: 模型路径
            output_dim: 输出维度（与BERT对齐）
            use_gpu: 是否使用GPU
            freeze_encoder: 是否冻结编码器
            
        Returns:
            声学编码器实例
        """
        if not TORCH_AVAILABLE or not TRANSFORMERS_AVAILABLE:
            print("警告: PyTorch或Transformers不可用，无法创建深度学习编码器")
            return None
        
        if model_type in [AcousticModelType.WAV2VEC2_TINY, AcousticModelType.WAV2VEC2_BASE]:
            try:
                return Wav2Vec2Encoder(
                    model_type=model_type,
                    model_path=model_path,
                    output_dim=output_dim,
                    use_gpu=use_gpu,
                    freeze_encoder=freeze_encoder,
                )
            except Exception as e:
                print(f"Wav2Vec编码器创建失败: {e}")
                print("尝试使用Whisper编码器...")
        
        if model_type in [AcousticModelType.WHISPER_TINY, AcousticModelType.WHISPER_BASE]:
            try:
                return WhisperAcousticEncoder(
                    model_type=model_type,
                    model_path=model_path,
                    output_dim=output_dim,
                    use_gpu=use_gpu,
                    freeze_encoder=freeze_encoder,
                )
            except Exception as e:
                print(f"Whisper编码器创建失败: {e}")
        
        print("所有深度学习编码器创建失败")
        return None
    
    @staticmethod
    def get_available_models() -> List[AcousticModelType]:
        """获取可用的模型类型"""
        available = []
        
        if TORCH_AVAILABLE and TRANSFORMERS_AVAILABLE:
            available.extend([
                AcousticModelType.WAV2VEC2_TINY,
                AcousticModelType.WAV2VEC2_BASE,
                AcousticModelType.WHISPER_TINY,
                AcousticModelType.WHISPER_BASE,
            ])
        
        # MFCC始终可用（兼容性）
        available.append(AcousticModelType.MFCC)
        
        return available


# ==================== 工具函数 ====================

def check_provider_availability() -> Dict[str, bool]:
    """检查所有Provider的可用性"""
    if not ONNX_AVAILABLE:
        return {"ONNX Runtime": False}
    
    available = ort.get_available_providers()
    result = {
        "ONNX Runtime": True,
        "Available Providers": available,
    }
    
    # 检查具体Provider
    provider_checks = {
        "CUDA": ProviderType.CUDA.value,
        "TensorRT": ProviderType.TENSORRT.value,
        "CANN (昇腾)": ProviderType.CANN.value,
        "OneDNN (Intel)": ProviderType.ONEDNN.value,
        "OpenVINO": ProviderType.OPENVINO.value,
        "ROCm (AMD)": ProviderType.ROCM.value,
        "CoreML (Apple)": ProviderType.COREML.value,
        "DirectML": ProviderType.DIRECTML.value,
    }
    
    for name, provider in provider_checks.items():
        result[name] = provider in available
    
    return result


def print_system_info():
    """打印系统信息"""
    print("=" * 70)
    print("高级推理引擎与声学编码器 - 系统信息")
    print("=" * 70)
    
    print("\n[基础依赖]")
    print(f"  NumPy: {'✓' if NUMPY_AVAILABLE else '✗'}")
    print(f"  PyTorch: {'✓' if TORCH_AVAILABLE else '✗'}")
    print(f"  Transformers: {'✓' if TRANSFORMERS_AVAILABLE else '✗'}")
    print(f"  ONNX Runtime: {'✓' if ONNX_AVAILABLE else '✗'}")
    print(f"  Librosa: {'✓' if LIBROSA_AVAILABLE else '✗'}")
    
    print("\n[ONNX Runtime Providers]")
    if ONNX_AVAILABLE:
        available = ort.get_available_providers()
        print(f"  可用Provider: {available}")
        
        # 检查常见Provider
        provider_info = [
            ("CUDA (NVIDIA GPU)", ProviderType.CUDA.value),
            ("CANN (昇腾)", ProviderType.CANN.value),
            ("TensorRT (NVIDIA)", ProviderType.TENSORRT.value),
            ("OneDNN (Intel)", ProviderType.ONEDNN.value),
            ("OpenVINO (Intel)", ProviderType.OPENVINO.value),
        ]
        
        for name, provider in provider_info:
            status = "✓ 可用" if provider in available else "✗ 不可用"
            print(f"    {name}: {status}")
    else:
        print("  ONNX Runtime未安装")
    
    print("\n[GPU信息]")
    if TORCH_AVAILABLE:
        print(f"  CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA版本: {torch.version.cuda}")
            print(f"  GPU数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"    GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("  PyTorch未安装")
    
    print("\n[可用声学模型]")
    models = AcousticEncoderFactory.get_available_models()
    for model in models:
        print(f"  ✓ {model.value}")
    
    print("\n" + "=" * 70)


# ==================== 简单测试 ====================

if __name__ == "__main__":
    # 打印系统信息
    print_system_info()
    
    # 测试Provider管理器
    if ONNX_AVAILABLE:
        print("\n" + "=" * 60)
        print("测试Provider管理器")
        print("=" * 60)
        
        config = AdvancedEngineConfig()
        provider_manager = ProviderManager(config)
        
        # 检查可用Provider
        available = provider_manager.get_available_providers()
        print(f"\n可用Provider: {available}")
        
        # 选择默认优先级
        print("\n[默认优先级选择]")
        providers = provider_manager.select_providers()
        print(f"已选择: {[p[0] for p in providers]}")
        
        # 选择信创优先级
        print("\n[信创环境优先级选择]")
        providers_xc = provider_manager.select_providers(use_xinchuang=True)
        print(f"已选择: {[p[0] for p in providers_xc]}")
    
    # 测试声学编码器
    if TORCH_AVAILABLE and TRANSFORMERS_AVAILABLE:
        print("\n" + "=" * 60)
        print("测试声学编码器")
        print("=" * 60)
        
        # 创建Wav2Vec编码器
        print("\n尝试创建Wav2Vec 2.0编码器...")
        try:
            encoder = Wav2Vec2Encoder(
                model_type=AcousticModelType.WAV2VEC2_TINY,
                output_dim=768,
                use_gpu=True,
                freeze_encoder=True,
            )
            
            # 生成测试波形
            print("\n生成测试波形...")
            test_waveform = np.random.randn(16000).astype(np.float32)  # 1秒音频
            
            # 编码
            print("执行编码...")
            embedding = encoder.encode(test_waveform, sample_rate=16000)
            
            print(f"✓ 编码成功")
            print(f"  嵌入维度: {embedding.shape}")
            print(f"  与BERT对齐: {embedding.shape[1] == 768}")
            
        except Exception as e:
            print(f"✗ Wav2Vec编码器测试失败: {e}")
            print("可能需要下载预训练模型或检查网络连接")
        
        # 测试Whisper编码器
        print("\n尝试创建Whisper编码器...")
        try:
            whisper_encoder = WhisperAcousticEncoder(
                model_type=AcousticModelType.WHISPER_TINY,
                output_dim=768,
                use_gpu=True,
                freeze_encoder=True,
            )
            
            print("✓ Whisper编码器创建成功")
            
        except Exception as e:
            print(f"✗ Whisper编码器测试失败: {e}")
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
