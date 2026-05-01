#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
动态知识图谱关联模块

核心功能：
1. 实体提取：从会议文本中提取关键实体
2. 关系建立：实体之间的关系网络
3. 知识库关联：与企业内部知识库（项目文档、代码库）关联
4. 智能推送：根据上下文推送相关的历史背景资料或技术文档

实体类型：
- 人名（Person）
- 项目名（Project）
- 技术术语（Technology）
- 部门/组织（Organization）
- 产品/服务（Product）
- 时间/日期（Time）
- 地点（Location）
- 文档/文件（Document）
- 代码仓库（Repository）

关系类型：
- 负责（owns）
- 参与（participates）
- 依赖（depends_on）
- 引用（references）
- 相关（related_to）
- 包含（contains）
"""

import os
import sys
import re
import json
import uuid
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple, Set
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import defaultdict, deque
from pathlib import Path


# ==================== 枚举定义 ====================

class EntityType(str, Enum):
    """实体类型"""
    PERSON = "person"                    # 人名
    PROJECT = "project"                  # 项目名
    TECHNOLOGY = "technology"            # 技术术语
    ORGANIZATION = "organization"        # 部门/组织
    PRODUCT = "product"                  # 产品/服务
    TIME = "time"                        # 时间/日期
    LOCATION = "location"                # 地点
    DOCUMENT = "document"                # 文档/文件
    REPOSITORY = "repository"            # 代码仓库
    CONCEPT = "concept"                  # 概念/主题
    METRIC = "metric"                    # 指标/数值


class RelationType(str, Enum):
    """关系类型"""
    OWNS = "owns"                        # 拥有/负责
    PARTICIPATES = "participates"        # 参与
    DEPENDS_ON = "depends_on"            # 依赖
    REFERENCES = "references"            # 引用
    RELATED_TO = "related_to"            # 相关
    CONTAINS = "contains"                # 包含
    MENTIONED = "mentioned"              # 被提及
    ASSIGNED_TO = "assigned_to"          # 分配给
    SCHEDULED_FOR = "scheduled_for"      # 计划于
    LOCATED_IN = "located_in"            # 位于


class KnowledgeSource(str, Enum):
    """知识来源"""
    MEETING_TRANSCRIPT = "meeting_transcript"    # 会议转录
    PROJECT_DOCUMENT = "project_document"          # 项目文档
    CODE_REPOSITORY = "code_repository"            # 代码仓库
    WIKI_PAGE = "wiki_page"                        # Wiki页面
    EMAIL_THREAD = "email_thread"                  # 邮件线程
    INTERNAL_DATABASE = "internal_database"        # 内部数据库


class RecommendationType(str, Enum):
    """推荐类型"""
    BACKGROUND_INFO = "background_info"            # 背景信息
    TECHNICAL_DOC = "technical_doc"                # 技术文档
    RELATED_PROJECT = "related_project"            # 相关项目
    PREVIOUS_MEETING = "previous_meeting"          # 历史会议
    CODE_REFERENCE = "code_reference"              # 代码引用
    PERSON_INFO = "person_info"                    # 人员信息


# ==================== 数据结构 ====================

@dataclass
class Entity:
    """知识图谱实体"""
    entity_id: str                       # 实体ID
    name: str                            # 实体名称
    entity_type: EntityType              # 实体类型
    
    # 别名
    aliases: List[str] = field(default_factory=list)
    
    # 描述
    description: str = ""
    
    # 元数据
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # 来源
    source: KnowledgeSource = KnowledgeSource.MEETING_TRANSCRIPT
    source_id: str = ""
    
    # 时间戳
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    # 出现统计
    mention_count: int = 0
    first_mentioned_at: Optional[float] = None  # 会议中的时间点
    last_mentioned_at: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "entity_type": self.entity_type.value,
            "aliases": self.aliases,
            "description": self.description,
            "metadata": self.metadata,
            "source": self.source.value,
            "source_id": self.source_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "mention_count": self.mention_count,
            "first_mentioned_at": self.first_mentioned_at,
            "last_mentioned_at": self.last_mentioned_at,
        }


@dataclass
class Relation:
    """实体关系"""
    relation_id: str                     # 关系ID
    source_entity_id: str                # 源实体ID
    target_entity_id: str                # 目标实体ID
    relation_type: RelationType          # 关系类型
    
    # 置信度
    confidence: float = 1.0
    
    # 元数据
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # 时间戳
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "relation_id": self.relation_id,
            "source_entity_id": self.source_entity_id,
            "target_entity_id": self.target_entity_id,
            "relation_type": self.relation_type.value,
            "confidence": self.confidence,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
        }


@dataclass
class KnowledgeDocument:
    """知识文档（用于关联）"""
    doc_id: str                          # 文档ID
    title: str                           # 标题
    doc_type: str                        # 文档类型
    content: str                         # 内容摘要
    
    # 关联实体
    related_entities: List[str] = field(default_factory=list)  # 实体ID列表
    
    # 元数据
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # 路径/URL
    file_path: str = ""
    url: str = ""
    
    # 时间戳
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    # 重要性评分
    importance_score: float = 0.5


@dataclass
class Recommendation:
    """智能推荐"""
    recommendation_id: str               # 推荐ID
    recommendation_type: RecommendationType  # 推荐类型
    
    # 内容
    title: str                           # 推荐标题
    description: str                     # 推荐描述
    content: str = ""                    # 详细内容
    
    # 关联
    related_entity_id: Optional[str] = None  # 触发的实体
    related_document: Optional[KnowledgeDocument] = None
    
    # 评分
    relevance_score: float = 0.0         # 相关度评分
    confidence: float = 0.0              # 置信度
    
    # 操作
    action_url: str = ""                 # 操作链接
    action_text: str = "查看详情"        # 操作文字


@dataclass
class KnowledgeGraph:
    """知识图谱"""
    graph_id: str                        # 图谱ID
    name: str                            # 图谱名称
    
    # 实体和关系
    entities: Dict[str, Entity] = field(default_factory=dict)
    relations: List[Relation] = field(default_factory=list)
    
    # 索引：实体名到实体ID的映射
    _entity_name_index: Dict[str, str] = field(default_factory=dict)
    
    # 索引：实体类型到实体ID列表
    _entity_type_index: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    
    # 文档库
    documents: Dict[str, KnowledgeDocument] = field(default_factory=dict)
    
    # 时间戳
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class EntityExtractionResult:
    """实体提取结果"""
    entities: List[Entity] = field(default_factory=list)
    relations: List[Relation] = field(default_factory=list)
    
    # 上下文信息
    context_text: str = ""
    segment_id: str = ""
    speaker: str = ""
    timestamp: float = 0.0
    
    # 推荐
    recommendations: List[Recommendation] = field(default_factory=list)


# ==================== 实体提取规则 ====================

# 中文人名模式
CHINESE_NAME_PATTERNS = [
    r"([李王张刘陈杨赵黄周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭廖邹熊金陆郝孔白崔康毛邱秦江史顾侯邵孟龙万段雷钱汤尹黎易常武乔贺赖龚文][a-zA-Z\u4e00-\u9fa5]{1,2})",  # 单字姓 + 1-2字名
    r"([欧阳太史端木上官司马东方独孤南宫万俟闻人夏侯诸葛尉迟公羊赫连澹台皇甫宗政濮阳公冶太叔申屠公孙仲孙轩辕令狐钟离宇文长孙慕容鲜于闾丘司徒司空亓官司寇仉督子车颛孙端木巫马公西漆雕乐正壤驷公良拓跋夹谷宰父谷梁晋楚闫法汝鄢涂钦段干百里东郭南门呼延归海羊舌微生岳帅缑亢况後有琴梁丘左丘东门西门商牟佘佴伯赏南宫墨哈谯笪年爱阳佟第五言福][a-zA-Z\u4e00-\u9fa5]{1,2})",  # 复姓
]

# 项目名模式
PROJECT_PATTERNS = [
    r"([\"'‘“]?[\u4e00-\u9fa5A-Za-z0-9_-]{2,20}项目[\"'’”]?)",
    r"([\"'‘“]?[\u4e00-\u9fa5A-Za-z0-9_-]{2,20}系统[\"'’”]?)",
    r"([\"'‘“]?[\u4e00-\u9fa5A-Za-z0-9_-]{2,20}平台[\"'’”]?)",
    r"([\"'‘“]?[\u4e00-\u9fa5A-Za-z0-9_-]{2,20}产品[\"'’”]?)",
]

# 技术术语模式
TECHNOLOGY_PATTERNS = [
    r"(Python|Java|JavaScript|TypeScript|Go|Rust|C\+\+|C#|PHP|Ruby|Swift|Kotlin)",
    r"(React|Vue|Angular|Next\.js|Nuxt\.js|Svelte)",
    r"(Django|Flask|FastAPI|Spring|Express|NestJS)",
    r"(MySQL|PostgreSQL|MongoDB|Redis|Elasticsearch|Oracle)",
    r"(Docker|Kubernetes|K8s|AWS|Azure|GCP)",
    r"(Git|GitHub|GitLab|SVN)",
    r"(API|REST|GraphQL|gRPC|WebSocket)",
    r"(AI|人工智能|机器学习|深度学习|NLP|CV|大模型|LLM)",
    r"(微服务|分布式|高并发|缓存|消息队列)",
]

# 时间模式
TIME_PATTERNS = [
    r"(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日?)",
    r"(\d{1,2}\s*月\s*\d{1,2}\s*日?)",
    r"(下周|本周|上周|下周一|下周二|下周三|下周四|下周五|下周六|下周日)",
    r"(明天|后天|昨天|前天|今天)",
    r"(上午|下午|晚上|中午|凌晨|傍晚)",
    r"(\d{1,2}\s*[点:：]\s*\d{1,2})",
    r"(Q1|Q2|Q3|Q4|第一季度|第二季度|第三季度|第四季度)",
    r"(\d{4}\s*年)",
]

# 部门/组织模式
ORGANIZATION_PATTERNS = [
    r"([\u4e00-\u9fa5]{2,10}部)",
    r"([\u4e00-\u9fa5]{2,10}组)",
    r"([\u4e00-\u9fa5]{2,10}室)",
    r"([\u4e00-\u9fa5]{2,10}中心)",
    r"([\u4e00-\u9fa5]{2,10}院)",
    r"([\u4e00-\u9fa5]{2,10}所)",
    r"([\u4e00-\u9fa5]{2,10}公司)",
    r"([\u4e00-\u9fa5]{2,10}团队)",
]

# 数值/指标模式
METRIC_PATTERNS = [
    r"(\d+(?:\.\d+)?\s*[万万亿亿]?\s*[元块美欧元]?)",
    r"(\d+(?:\.\d+)?\s*%)",
    r"(\d+(?:\.\d+)?\s*[KkMmGgTt][Bb]?)",
    r"(增长|下降|提升|降低|增加|减少)\s*(\d+(?:\.\d+)?\s*%)",
]

# 文档模式
DOCUMENT_PATTERNS = [
    r"([\"'‘“][^\"'”’]{5,50}[\.pdf|\.doc|\.docx|\.ppt|\.pptx|\.xls|\.xlsx][\"'’”])",
    r"([^\"'”’\s]{5,50}[\.pdf|\.doc|\.docx|\.ppt|\.pptx|\.xls|\.xlsx])",
]


# ==================== 知识图谱关联器 ====================

class KnowledgeGraphLinker:
    """
    动态知识图谱关联器
    
    核心功能：
    1. 实时实体提取
    2. 关系建立
    3. 知识库查询
    4. 智能推荐
    """
    
    def __init__(
        self,
        graph_id: Optional[str] = None,
        storage_path: Optional[str] = None,
    ):
        self._graph = KnowledgeGraph(
            graph_id=graph_id or str(uuid.uuid4())[:8],
            name=f"KnowledgeGraph_{datetime.now().strftime('%Y%m%d')}",
        )
        
        self._storage_path = storage_path
        
        # 停用词
        self._stop_words = self._load_stop_words()
        
        # 实体提取规则
        self._extraction_rules = self._build_extraction_rules()
        
        # 常见人名（预加载）
        self._known_persons: Set[str] = set()
        
        # 常见项目名
        self._known_projects: Set[str] = set()
        
        # 技术术语词典
        self._tech_terms: Dict[str, EntityType] = {}
        self._init_tech_terms()
    
    def _init_tech_terms(self):
        """初始化技术术语"""
        tech_terms = [
            "Python", "Java", "JavaScript", "TypeScript", "Go", "Rust", "C++", "C#",
            "React", "Vue", "Angular", "Next.js", "Django", "Flask", "FastAPI", "Spring",
            "MySQL", "PostgreSQL", "MongoDB", "Redis", "Elasticsearch",
            "Docker", "Kubernetes", "K8s", "AWS", "Azure", "GCP",
            "Git", "GitHub", "GitLab", "API", "REST", "GraphQL",
            "AI", "人工智能", "机器学习", "深度学习", "NLP", "大模型", "LLM",
            "微服务", "分布式", "高并发", "缓存", "消息队列",
        ]
        
        for term in tech_terms:
            self._tech_terms[term] = EntityType.TECHNOLOGY
            self._tech_terms[term.lower()] = EntityType.TECHNOLOGY
    
    def _load_stop_words(self) -> Set[str]:
        """加载停用词"""
        return {
            "的", "了", "是", "在", "我", "有", "和", "就",
            "不", "人", "都", "一", "一个", "上", "也", "很",
            "到", "说", "要", "去", "你", "会", "着", "没有",
            "看", "好", "自己", "这", "那", "他", "她", "它",
            "们", "这个", "那个", "什么", "怎么", "为什么", "哪",
            "谁", "多少", "几", "啊", "吧", "呢", "吗", "呀",
            "哦", "嗯", "哈", "哎", "唉", "喔", "咦",
            "我们", "你们", "他们", "它们", "咱们",
            "这是", "那是", "不是", "就是", "只是",
            "可以", "可能", "应该", "必须", "一定",
        }
    
    def _build_extraction_rules(self) -> List[Tuple[EntityType, List[str]]]:
        """构建实体提取规则"""
        return [
            (EntityType.TECHNOLOGY, TECHNOLOGY_PATTERNS),
            (EntityType.TIME, TIME_PATTERNS),
            (EntityType.ORGANIZATION, ORGANIZATION_PATTERNS),
            (EntityType.METRIC, METRIC_PATTERNS),
            (EntityType.PROJECT, PROJECT_PATTERNS),
        ]
    
    # ==================== 实体提取 ====================
    
    def extract_entities(
        self,
        text: str,
        segment_id: str = "",
        speaker: str = "",
        timestamp: float = 0.0,
    ) -> EntityExtractionResult:
        """
        从文本中提取实体
        
        Args:
            text: 文本内容
            segment_id: 分段ID
            speaker: 说话人
            timestamp: 时间戳
            
        Returns:
            实体提取结果
        """
        result = EntityExtractionResult(
            context_text=text,
            segment_id=segment_id,
            speaker=speaker,
            timestamp=timestamp,
        )
        
        if not text or not text.strip():
            return result
        
        extracted_entities: Dict[str, Tuple[EntityType, str]] = {}
        
        # 1. 使用规则提取
        for entity_type, patterns in self._extraction_rules:
            for pattern in patterns:
                matches = re.findall(pattern, text)
                for match in matches:
                    if isinstance(match, tuple):
                        entity_name = match[0] if match else ""
                    else:
                        entity_name = str(match)
                    
                    entity_name = entity_name.strip()
                    if entity_name and len(entity_name) >= 2:
                        # 检查是否是停用词
                        if entity_name not in self._stop_words:
                            # 标准化
                            normalized = self._normalize_entity_name(entity_name, entity_type)
                            
                            # 检查是否已存在
                            if normalized not in extracted_entities:
                                extracted_entities[normalized] = (entity_type, entity_name)
        
        # 2. 检查技术术语词典
        for term, entity_type in self._tech_terms.items():
            if term in text or term.lower() in text.lower():
                if term not in extracted_entities:
                    extracted_entities[term] = (entity_type, term)
        
        # 3. 检查已知人名
        for person in self._known_persons:
            if person in text:
                if person not in extracted_entities:
                    extracted_entities[person] = (EntityType.PERSON, person)
        
        # 4. 检查已知项目
        for project in self._known_projects:
            if project in text:
                if project not in extracted_entities:
                    extracted_entities[project] = (EntityType.PROJECT, project)
        
        # 5. 创建实体对象
        for normalized_name, (entity_type, original_name) in extracted_entities.items():
            entity = self._get_or_create_entity(
                name=original_name,
                entity_type=entity_type,
                normalized_name=normalized_name,
            )
            
            # 更新提及统计
            entity.mention_count += 1
            if entity.first_mentioned_at is None:
                entity.first_mentioned_at = timestamp
            entity.last_mentioned_at = timestamp
            entity.updated_at = datetime.now()
            
            result.entities.append(entity)
        
        # 6. 推断关系
        result.relations = self._infer_relations(result.entities, speaker, text)
        
        # 7. 生成推荐
        result.recommendations = self._generate_recommendations(result.entities)
        
        return result
    
    def _normalize_entity_name(self, name: str, entity_type: EntityType) -> str:
        """标准化实体名"""
        # 移除引号
        name = re.sub(r"[\"'‘“”’]", "", name)
        
        # 技术术语：统一大小写
        if entity_type == EntityType.TECHNOLOGY:
            return name.lower()
        
        # 时间：标准化
        if entity_type == EntityType.TIME:
            return name.strip()
        
        return name
    
    def _get_or_create_entity(
        self,
        name: str,
        entity_type: EntityType,
        normalized_name: Optional[str] = None,
    ) -> Entity:
        """获取或创建实体"""
        normalized = normalized_name or name.lower()
        
        # 检查索引
        if normalized in self._graph._entity_name_index:
            entity_id = self._graph._entity_name_index[normalized]
            return self._graph.entities[entity_id]
        
        # 创建新实体
        entity_id = str(uuid.uuid4())[:8]
        
        entity = Entity(
            entity_id=entity_id,
            name=name,
            entity_type=entity_type,
        )
        
        # 添加到图谱
        self._graph.entities[entity_id] = entity
        self._graph._entity_name_index[normalized] = entity_id
        self._graph._entity_type_index[entity_type.value].append(entity_id)
        
        return entity
    
    def _infer_relations(
        self,
        entities: List[Entity],
        speaker: str,
        text: str,
    ) -> List[Relation]:
        """推断实体间的关系"""
        relations = []
        
        if len(entities) < 2:
            return relations
        
        # 创建说话人实体
        speaker_entity = None
        if speaker and speaker != "UNKNOWN":
            speaker_entity = self._get_or_create_entity(
                name=speaker,
                entity_type=EntityType.PERSON,
            )
            
            # 说话人提及的实体关系
            for entity in entities:
                if entity.entity_type in [EntityType.PROJECT, EntityType.TECHNOLOGY]:
                    relation = Relation(
                        relation_id=str(uuid.uuid4())[:8],
                        source_entity_id=speaker_entity.entity_id,
                        target_entity_id=entity.entity_id,
                        relation_type=RelationType.MENTIONED,
                        confidence=0.8,
                    )
                    relations.append(relation)
        
        # 实体间的关系推断
        # 简单规则：同一语境中的项目和技术相关
        project_entities = [e for e in entities if e.entity_type == EntityType.PROJECT]
        tech_entities = [e for e in entities if e.entity_type == EntityType.TECHNOLOGY]
        
        for project in project_entities:
            for tech in tech_entities:
                relation = Relation(
                    relation_id=str(uuid.uuid4())[:8],
                    source_entity_id=project.entity_id,
                    target_entity_id=tech.entity_id,
                    relation_type=RelationType.RELATED_TO,
                    confidence=0.6,
                    metadata={"inferred_from": "co_occurrence"},
                )
                relations.append(relation)
        
        # 时间关系
        time_entities = [e for e in entities if e.entity_type == EntityType.TIME]
        for project in project_entities:
            for time_entity in time_entities:
                # 检查是否有"截止"、"完成"等关键词
                time_keywords = ["截止", "完成", "交付", "上线", "开始", "结束"]
                if any(kw in time_entity.name or kw in time_entity.name for kw in time_keywords):
                    relation = Relation(
                        relation_id=str(uuid.uuid4())[:8],
                        source_entity_id=project.entity_id,
                        target_entity_id=time_entity.entity_id,
                        relation_type=RelationType.SCHEDULED_FOR,
                        confidence=0.7,
                    )
                    relations.append(relation)
        
        return relations
    
    # ==================== 知识库管理 ====================
    
    def add_knowledge_document(
        self,
        title: str,
        content: str,
        doc_type: str = "document",
        related_entities: Optional[List[str]] = None,
        file_path: str = "",
        url: str = "",
        importance_score: float = 0.5,
    ) -> KnowledgeDocument:
        """
        添加知识文档
        
        Args:
            title: 文档标题
            content: 内容摘要
            doc_type: 文档类型
            related_entities: 关联实体名称列表
            file_path: 文件路径
            url: 访问URL
            importance_score: 重要性评分
            
        Returns:
            知识文档
        """
        doc_id = str(uuid.uuid4())[:8]
        
        # 解析关联实体
        related_entity_ids = []
        if related_entities:
            for entity_name in related_entities:
                normalized = entity_name.lower()
                if normalized in self._graph._entity_name_index:
                    entity_id = self._graph._entity_name_index[normalized]
                    related_entity_ids.append(entity_id)
        
        doc = KnowledgeDocument(
            doc_id=doc_id,
            title=title,
            doc_type=doc_type,
            content=content[:500] if len(content) > 500 else content,
            related_entities=related_entity_ids,
            file_path=file_path,
            url=url,
            importance_score=importance_score,
        )
        
        self._graph.documents[doc_id] = doc
        
        return doc
    
    def register_person(self, name: str, **kwargs):
        """注册已知人名"""
        self._known_persons.add(name)
        
        # 同时创建实体
        self._get_or_create_entity(
            name=name,
            entity_type=EntityType.PERSON,
        )
    
    def register_project(self, name: str, **kwargs):
        """注册已知项目"""
        self._known_projects.add(name)
        
        # 同时创建实体
        self._get_or_create_entity(
            name=name,
            entity_type=EntityType.PROJECT,
        )
    
    def register_tech_term(self, term: str):
        """注册技术术语"""
        self._tech_terms[term] = EntityType.TECHNOLOGY
        self._tech_terms[term.lower()] = EntityType.TECHNOLOGY
    
    # ==================== 智能推荐 ====================
    
    def _generate_recommendations(
        self,
        entities: List[Entity],
    ) -> List[Recommendation]:
        """
        生成智能推荐
        
        基于提取的实体，从知识库中查找相关文档
        """
        recommendations = []
        
        if not entities:
            return recommendations
        
        # 按实体类型查找相关文档
        for entity in entities:
            # 查找关联该实体的文档
            related_docs = []
            for doc_id, doc in self._graph.documents.items():
                if entity.entity_id in doc.related_entities:
                    related_docs.append(doc)
                else:
                    # 检查文档内容是否包含实体名
                    if entity.name in doc.content or entity.name in doc.title:
                        related_docs.append(doc)
            
            # 按重要性排序
            related_docs.sort(key=lambda d: d.importance_score, reverse=True)
            
            # 生成推荐
            for doc in related_docs[:3]:  # 最多推荐3个
                rec_type = self._get_recommendation_type(doc.doc_type, entity.entity_type)
                
                recommendation = Recommendation(
                    recommendation_id=str(uuid.uuid4())[:8],
                    recommendation_type=rec_type,
                    title=doc.title,
                    description=f"与 '{entity.name}' 相关的{doc.doc_type}",
                    content=doc.content,
                    related_entity_id=entity.entity_id,
                    related_document=doc,
                    relevance_score=doc.importance_score,
                    confidence=0.7,
                    action_url=doc.url or doc.file_path,
                    action_text="查看详情",
                )
                
                recommendations.append(recommendation)
        
        # 去重
        seen = set()
        unique_recommendations = []
        for rec in recommendations:
            if rec.title not in seen:
                seen.add(rec.title)
                unique_recommendations.append(rec)
        
        # 按相关度排序
        unique_recommendations.sort(key=lambda r: r.relevance_score, reverse=True)
        
        return unique_recommendations
    
    def _get_recommendation_type(
        self,
        doc_type: str,
        entity_type: EntityType,
    ) -> RecommendationType:
        """确定推荐类型"""
        doc_type = doc_type.lower()
        
        if "code" in doc_type or "repository" in doc_type:
            return RecommendationType.CODE_REFERENCE
        elif "tech" in doc_type or "技术" in doc_type:
            return RecommendationType.TECHNICAL_DOC
        elif "project" in doc_type or "项目" in doc_type:
            return RecommendationType.RELATED_PROJECT
        elif "meeting" in doc_type or "会议" in doc_type:
            return RecommendationType.PREVIOUS_MEETING
        elif "person" in doc_type or "人员" in doc_type:
            return RecommendationType.PERSON_INFO
        else:
            return RecommendationType.BACKGROUND_INFO
    
    # ==================== 图谱查询 ====================
    
    def get_entity_by_name(self, name: str) -> Optional[Entity]:
        """按名称查找实体"""
        normalized = name.lower()
        if normalized in self._graph._entity_name_index:
            return self._graph.entities[self._graph._entity_name_index[normalized]]
        return None
    
    def get_entities_by_type(self, entity_type: EntityType) -> List[Entity]:
        """按类型获取实体"""
        entity_ids = self._graph._entity_type_index.get(entity_type.value, [])
        return [self._graph.entities[eid] for eid in entity_ids if eid in self._graph.entities]
    
    def get_related_entities(self, entity_id: str) -> List[Tuple[Entity, RelationType, float]]:
        """获取相关实体"""
        related = []
        
        for relation in self._graph.relations:
            if relation.source_entity_id == entity_id:
                target_entity = self._graph.entities.get(relation.target_entity_id)
                if target_entity:
                    related.append((target_entity, relation.relation_type, relation.confidence))
            elif relation.target_entity_id == entity_id:
                source_entity = self._graph.entities.get(relation.source_entity_id)
                if source_entity:
                    related.append((source_entity, relation.relation_type, relation.confidence))
        
        return related
    
    def get_graph_summary(self) -> Dict[str, Any]:
        """获取图谱摘要"""
        entity_counts = {}
        for entity_type, entity_ids in self._graph._entity_type_index.items():
            entity_counts[entity_type] = len(entity_ids)
        
        return {
            "graph_id": self._graph.graph_id,
            "name": self._graph.name,
            "total_entities": len(self._graph.entities),
            "total_relations": len(self._graph.relations),
            "total_documents": len(self._graph.documents),
            "entity_distribution": entity_counts,
            "created_at": self._graph.created_at.isoformat(),
        }
    
    # ==================== 持久化 ====================
    
    def save_graph(self, file_path: Optional[str] = None):
        """保存图谱"""
        path = file_path or self._storage_path
        if not path:
            return
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        data = {
            "graph_id": self._graph.graph_id,
            "name": self._graph.name,
            "created_at": self._graph.created_at.isoformat(),
            "entities": [e.to_dict() for e in self._graph.entities.values()],
            "relations": [r.to_dict() for r in self._graph.relations],
            "documents": {
                doc_id: {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "doc_type": doc.doc_type,
                    "content": doc.content,
                    "related_entities": doc.related_entities,
                    "file_path": doc.file_path,
                    "url": doc.url,
                    "importance_score": doc.importance_score,
                }
                for doc_id, doc in self._graph.documents.items()
            },
            "known_persons": list(self._known_persons),
            "known_projects": list(self._known_projects),
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load_graph(self, file_path: str):
        """加载图谱"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 重建图谱
        self._graph = KnowledgeGraph(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:8]),
            name=data.get("name", "LoadedGraph"),
        )
        
        # 加载实体
        for entity_data in data.get("entities", []):
            entity = Entity(
                entity_id=entity_data["entity_id"],
                name=entity_data["name"],
                entity_type=EntityType(entity_data["entity_type"]),
                aliases=entity_data.get("aliases", []),
                description=entity_data.get("description", ""),
                metadata=entity_data.get("metadata", {}),
                source=KnowledgeSource(entity_data.get("source", "meeting_transcript")),
                source_id=entity_data.get("source_id", ""),
                mention_count=entity_data.get("mention_count", 0),
                first_mentioned_at=entity_data.get("first_mentioned_at"),
                last_mentioned_at=entity_data.get("last_mentioned_at"),
            )
            
            if "created_at" in entity_data:
                entity.created_at = datetime.fromisoformat(entity_data["created_at"])
            if "updated_at" in entity_data:
                entity.updated_at = datetime.fromisoformat(entity_data["updated_at"])
            
            self._graph.entities[entity.entity_id] = entity
            
            # 更新索引
            normalized = self._normalize_entity_name(entity.name, entity.entity_type)
            self._graph._entity_name_index[normalized] = entity.entity_id
            self._graph._entity_type_index[entity.entity_type.value].append(entity.entity_id)
        
        # 加载关系
        for rel_data in data.get("relations", []):
            relation = Relation(
                relation_id=rel_data["relation_id"],
                source_entity_id=rel_data["source_entity_id"],
                target_entity_id=rel_data["target_entity_id"],
                relation_type=RelationType(rel_data["relation_type"]),
                confidence=rel_data.get("confidence", 1.0),
                metadata=rel_data.get("metadata", {}),
            )
            
            if "created_at" in rel_data:
                relation.created_at = datetime.fromisoformat(rel_data["created_at"])
            
            self._graph.relations.append(relation)
        
        # 加载已知实体
        self._known_persons = set(data.get("known_persons", []))
        self._known_projects = set(data.get("known_projects", []))


# ==================== 工具函数 ====================

def create_knowledge_linker(
    graph_id: Optional[str] = None,
    storage_path: Optional[str] = None,
) -> KnowledgeGraphLinker:
    """创建知识图谱关联器"""
    return KnowledgeGraphLinker(
        graph_id=graph_id,
        storage_path=storage_path,
    )


# ==================== 简单测试 ====================

if __name__ == "__main__":
    print("=" * 70)
    print("动态知识图谱关联模块 - 测试")
    print("=" * 70)
    
    # 创建关联器
    linker = create_knowledge_linker(graph_id="test_graph")
    
    # 注册已知信息
    print("\n" + "=" * 60)
    print("测试1: 注册已知实体")
    print("=" * 60)
    
    linker.register_person("张三")
    linker.register_person("李四")
    linker.register_project("智能会议系统")
    linker.register_project("数据分析平台")
    
    print("已注册人员:", linker._known_persons)
    print("已注册项目:", linker._known_projects)
    
    # 添加知识文档
    print("\n" + "=" * 60)
    print("测试2: 添加知识文档")
    print("=" * 60)
    
    doc1 = linker.add_knowledge_document(
        title="智能会议系统需求文档",
        content="智能会议系统是一个基于AI的会议记录生成工具，使用Whisper进行语音识别，支持实时转录和说话人分离。",
        doc_type="技术文档",
        related_entities=["智能会议系统", "Whisper", "语音识别"],
        importance_score=0.9,
    )
    
    doc2 = linker.add_knowledge_document(
        title="数据分析平台架构设计",
        content="数据分析平台采用微服务架构，使用Python和Go开发，支持实时数据处理和可视化展示。",
        doc_type="架构文档",
        related_entities=["数据分析平台", "微服务", "Python", "Go"],
        importance_score=0.85,
    )
    
    print(f"已添加 {len(linker._graph.documents)} 个文档")
    
    # 实体提取
    print("\n" + "=" * 60)
    print("测试3: 实体提取与关系推断")
    print("=" * 60)
    
    test_conversations = [
        ("张三说智能会议系统使用Python和React开发，下周完成第一个版本。", "张三", 0.0),
        ("李四提到数据分析平台依赖Kubernetes，需要注意性能问题。", "李四", 30.0),
        ("张三表示他负责前端部分，李四负责后端API。", "张三", 60.0),
    ]
    
    all_entities = []
    for text, speaker, timestamp in test_conversations:
        print(f"\n文本: {text}")
        print(f"说话人: {speaker}")
        
        result = linker.extract_entities(
            text=text,
            speaker=speaker,
            timestamp=timestamp,
        )
        
        print(f"  提取到 {len(result.entities)} 个实体:")
        for entity in result.entities:
            print(f"    - [{entity.entity_type.value}] {entity.name} (提及次数: {entity.mention_count})")
            all_entities.append(entity)
        
        if result.relations:
            print(f"  推断到 {len(result.relations)} 个关系:")
            for rel in result.relations:
                source = linker._graph.entities.get(rel.source_entity_id)
                target = linker._graph.entities.get(rel.target_entity_id)
                if source and target:
                    print(f"    - {source.name} [{rel.relation_type.value}] {target.name} (置信度: {rel.confidence:.2f})")
        
        if result.recommendations:
            print(f"  推荐 {len(result.recommendations)} 个相关文档:")
            for rec in result.recommendations:
                print(f"    - [{rec.recommendation_type.value}] {rec.title} (相关度: {rec.relevance_score:.2f})")
    
    # 图谱摘要
    print("\n" + "=" * 60)
    print("测试4: 知识图谱摘要")
    print("=" * 60)
    
    summary = linker.get_graph_summary()
    print(f"图谱ID: {summary['graph_id']}")
    print(f"总实体数: {summary['total_entities']}")
    print(f"总关系数: {summary['total_relations']}")
    print(f"总文档数: {summary['total_documents']}")
    print(f"实体分布: {summary['entity_distribution']}")
    
    # 实体查询
    print("\n" + "=" * 60)
    print("测试5: 实体查询")
    print("=" * 60)
    
    entity = linker.get_entity_by_name("Python")
    if entity:
        print(f"找到实体: {entity.name} ({entity.entity_type.value})")
        print(f"提及次数: {entity.mention_count}")
        
        related = linker.get_related_entities(entity.entity_id)
        if related:
            print(f"相关实体:")
            for rel_entity, rel_type, confidence in related:
                print(f"  - {rel_entity.name} [{rel_type.value}] (置信度: {confidence:.2f})")
    
    # 按类型查询
    print("\n按类型查询实体:")
    tech_entities = linker.get_entities_by_type(EntityType.TECHNOLOGY)
    print(f"技术实体 ({len(tech_entities)} 个):")
    for entity in tech_entities:
        print(f"  - {entity.name}")
    
    print("\n" + "=" * 70)
    print("测试完成")
    print("=" * 70)
