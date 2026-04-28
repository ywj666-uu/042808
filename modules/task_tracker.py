#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
待办事项智能生命周期追踪模块

核心功能：
1. 自动提取：从会议决议中提取待办事项
2. 任务卡片：创建可执行的任务卡片
3. 工具集成：Jira、飞书、Trello等协作工具
4. 状态追踪：自动追踪任务状态变化
5. 进度预警：在下一次相关会议前生成进度预警报告

任务状态流转：
TODO → IN_PROGRESS → REVIEW → DONE
              ↓
         BLOCKED (需要关注)

预警类型：
- 即将到期预警
- 逾期预警
- 阻塞预警
- 无进展预警
"""

import os
import sys
import re
import json
import uuid
import asyncio
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Tuple, Set, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import defaultdict
from pathlib import Path


# ==================== 枚举定义 ====================

class TaskStatus(str, Enum):
    """任务状态"""
    TODO = "todo"                    # 待办
    IN_PROGRESS = "in_progress"      # 进行中
    REVIEW = "review"                # 待验收
    DONE = "done"                    # 已完成
    BLOCKED = "blocked"              # 阻塞
    CANCELLED = "cancelled"          # 已取消


class TaskPriority(str, Enum):
    """任务优先级"""
    CRITICAL = "critical"            # 紧急
    HIGH = "high"                    # 高
    MEDIUM = "medium"                # 中
    LOW = "low"                      # 低


class AlertType(str, Enum):
    """预警类型"""
    DUE_SOON = "due_soon"            # 即将到期
    OVERDUE = "overdue"              # 逾期
    BLOCKED = "blocked"              # 阻塞
    NO_PROGRESS = "no_progress"      # 无进展
    UPCOMING_MEETING = "upcoming_meeting"  # 会议临近


class IntegrationType(str, Enum):
    """集成类型"""
    JIRA = "jira"                    # Jira
    FEISHU = "feishu"                # 飞书
    TRELLO = "trello"                # Trello
    NOTION = "notion"                # Notion
    GITHUB = "github"                # GitHub Issues
    CUSTOM = "custom"                # 自定义


# ==================== 数据结构 ====================

@dataclass
class TaskCard:
    """任务卡片"""
    task_id: str                      # 任务ID
    title: str                        # 任务标题
    description: str = ""             # 任务描述
    
    # 状态和优先级
    status: TaskStatus = TaskStatus.TODO
    priority: TaskPriority = TaskPriority.MEDIUM
    
    # 时间信息
    created_at: datetime = field(default_factory=datetime.now)
    due_date: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    # 负责人和相关人
    assignee: str = ""                # 负责人
    reporter: str = ""                # 报告人
    watchers: List[str] = field(default_factory=list)  # 关注人
    
    # 关联信息
    meeting_id: str = ""              # 来源会议ID
    meeting_segment_id: str = ""      # 会议分段ID
    parent_task_id: Optional[str] = None  # 父任务ID
    subtask_ids: List[str] = field(default_factory=list)  # 子任务ID列表
    related_entities: List[str] = field(default_factory=list)  # 关联实体
    
    # 标签
    tags: List[str] = field(default_factory=list)
    
    # 进度追踪
    progress: float = 0.0             # 进度百分比 (0-100)
    status_history: List[Dict[str, Any]] = field(default_factory=list)  # 状态历史
    comments: List[Dict[str, Any]] = field(default_factory=list)  # 评论
    
    # 外部集成
    external_ids: Dict[str, str] = field(default_factory=dict)  # 外部系统ID {integration_type: external_id}
    external_urls: Dict[str, str] = field(default_factory=dict)  # 外部链接
    
    # 元数据
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "priority": self.priority.value,
            "created_at": self.created_at.isoformat(),
            "due_date": self.due_date.isoformat() if self.due_date else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "assignee": self.assignee,
            "reporter": self.reporter,
            "watchers": self.watchers,
            "meeting_id": self.meeting_id,
            "meeting_segment_id": self.meeting_segment_id,
            "parent_task_id": self.parent_task_id,
            "subtask_ids": self.subtask_ids,
            "related_entities": self.related_entities,
            "tags": self.tags,
            "progress": self.progress,
            "status_history": self.status_history,
            "comments": self.comments,
            "external_ids": self.external_ids,
            "external_urls": self.external_urls,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TaskCard':
        task = cls(
            task_id=data["task_id"],
            title=data["title"],
            description=data.get("description", ""),
            status=TaskStatus(data.get("status", "todo")),
            priority=TaskPriority(data.get("priority", "medium")),
            assignee=data.get("assignee", ""),
            reporter=data.get("reporter", ""),
            watchers=data.get("watchers", []),
            meeting_id=data.get("meeting_id", ""),
            meeting_segment_id=data.get("meeting_segment_id", ""),
            parent_task_id=data.get("parent_task_id"),
            subtask_ids=data.get("subtask_ids", []),
            related_entities=data.get("related_entities", []),
            tags=data.get("tags", []),
            progress=data.get("progress", 0.0),
            status_history=data.get("status_history", []),
            comments=data.get("comments", []),
            external_ids=data.get("external_ids", {}),
            external_urls=data.get("external_urls", {}),
            metadata=data.get("metadata", {}),
        )
        
        # 解析时间
        if "created_at" in data:
            task.created_at = datetime.fromisoformat(data["created_at"])
        if data.get("due_date"):
            task.due_date = datetime.fromisoformat(data["due_date"])
        if data.get("started_at"):
            task.started_at = datetime.fromisoformat(data["started_at"])
        if data.get("completed_at"):
            task.completed_at = datetime.fromisoformat(data["completed_at"])
        
        return task
    
    def update_status(
        self,
        new_status: TaskStatus,
        comment: str = "",
        actor: str = "system"
    ):
        """更新任务状态"""
        old_status = self.status
        self.status = new_status
        
        # 记录状态历史
        self.status_history.append({
            "old_status": old_status.value,
            "new_status": new_status.value,
            "timestamp": datetime.now().isoformat(),
            "actor": actor,
            "comment": comment,
        })
        
        # 更新时间戳
        if new_status == TaskStatus.IN_PROGRESS and self.started_at is None:
            self.started_at = datetime.now()
        
        if new_status == TaskStatus.DONE:
            self.completed_at = datetime.now()
            self.progress = 100.0


@dataclass
class TaskAlert:
    """任务预警"""
    alert_id: str                     # 预警ID
    alert_type: AlertType             # 预警类型
    task_id: str                      # 关联任务ID
    task_title: str                   # 任务标题
    
    # 预警信息
    message: str                      # 预警消息
    severity: str = "warning"         # 严重程度: info, warning, critical
    
    # 时间
    created_at: datetime = field(default_factory=datetime.now)
    due_date: Optional[datetime] = None  # 相关截止日期
    days_remaining: Optional[int] = None  # 剩余天数
    
    # 处理状态
    is_read: bool = False
    is_handled: bool = False
    handled_by: Optional[str] = None
    handled_at: Optional[datetime] = None


@dataclass
class ProgressReport:
    """进度报告"""
    report_id: str                    # 报告ID
    meeting_id: str                   # 关联会议ID
    generated_at: datetime = field(default_factory=datetime.now)
    
    # 统计
    total_tasks: int = 0
    completed_tasks: int = 0
    in_progress_tasks: int = 0
    blocked_tasks: int = 0
    overdue_tasks: int = 0
    
    # 任务列表
    tasks_by_status: Dict[str, List[TaskCard]] = field(default_factory=dict)
    alerts: List[TaskAlert] = field(default_factory=list)
    
    # 建议
    recommendations: List[str] = field(default_factory=list)
    
    # 下一次会议信息
    next_meeting_date: Optional[datetime] = None
    days_until_next_meeting: Optional[int] = None


@dataclass
class TaskExtractionResult:
    """任务提取结果"""
    tasks: List[TaskCard] = field(default_factory=list)
    source_text: str = ""
    meeting_id: str = ""
    segment_id: str = ""
    
    # 提取统计
    extracted_count: int = 0
    confidence_scores: List[float] = field(default_factory=list)


# ==================== 任务提取规则 ====================

# 待办事项触发模式
TASK_TRIGGER_PATTERNS = [
    # 中文模式
    (r"(我来|我负责|我来负责|交给我|我来做|我来处理).*", "assignee_self"),
    (r"([\u4e00-\u9fa5]{2,4})\s*(负责|来做|处理|跟进|对接|牵头).*", "assignee_other"),
    (r"(需要|要|得|应该|必须).*?(完成|做|处理|跟进|准备|提交|交付|上线|发布)", "action_required"),
    (r"(截止|截止日期|deadline|交付时间|上线时间|发布时间).*?(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日?|\d{1,2}\s*月\s*\d{1,2}\s*日?|下周|明天|后天)", "due_date"),
    (r"(优先级|优先|紧急|重要).*?(高|中|低|critical|high|medium|low)", "priority"),
    
    # 英文模式
    (r"(I will|I'll|Let me|I'll take|I'll handle).*", "assignee_self_en"),
    (r"(\w+)\s*(will|shall|should|needs to|has to).*?(complete|do|handle|follow up|prepare|submit|deliver)", "assignee_other_en"),
    (r"(deadline|due date|due by|by).*?(\d{4}-\d{1,2}-\d{1,2}|\w+\s+\d{1,2})", "due_date_en"),
    (r"(priority|urgent|important).*?(critical|high|medium|low)", "priority_en"),
]

# 负责人提取模式
ASSIGNEE_PATTERNS = [
    r"([李王张刘陈杨赵黄周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭廖邹熊金陆郝孔白崔康毛邱秦江史顾侯邵孟龙万段雷钱汤尹黎易常武乔贺赖龚文][\u4e00-\u9fa5]{1,2})\s*(负责|来做|处理|跟进)",
    r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*(will|shall|should|needs to)",
]

# 截止日期提取模式
DUE_DATE_PATTERNS = [
    (r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?", "full_date"),
    (r"(\d{1,2})\s*月\s*(\d{1,2})\s*日?", "month_day"),
    (r"下周(一|二|三|四|五|六|日|天)?", "next_week"),
    (r"本周(一|二|三|四|五|六|日|天)?", "this_week"),
    (r"(明天|后天|大后天)", "relative_day"),
    (r"(\d+)\s*天(内|后)", "days_later"),
    (r"(\d{4})-(\d{1,2})-(\d{1,2})", "iso_date"),
]

# 优先级关键词
PRIORITY_KEYWORDS = {
    TaskPriority.CRITICAL: ["紧急", "立即", "马上", "critical", "urgent", "asap", "p0"],
    TaskPriority.HIGH: ["高", "重要", "优先", "high", "priority", "p1"],
    TaskPriority.MEDIUM: ["中", "普通", "medium", "normal", "p2"],
    TaskPriority.LOW: ["低", "次要", "low", "minor", "p3"],
}


# ==================== 集成接口 ====================

class BaseIntegration:
    """基础集成类"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.name = "base"
    
    async def create_task(self, task: TaskCard) -> Tuple[bool, str]:
        """
        创建任务
        
        Returns:
            (是否成功, 外部任务ID)
        """
        raise NotImplementedError
    
    async def update_task_status(
        self,
        external_id: str,
        status: TaskStatus
    ) -> bool:
        """更新任务状态"""
        raise NotImplementedError
    
    async def get_task_status(self, external_id: str) -> Optional[TaskStatus]:
        """获取任务状态"""
        raise NotImplementedError
    
    async def sync_task(self, task: TaskCard) -> TaskCard:
        """同步任务状态"""
        return task


class MockIntegration(BaseIntegration):
    """模拟集成（用于测试）"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.name = "mock"
        self._tasks: Dict[str, TaskStatus] = {}
    
    async def create_task(self, task: TaskCard) -> Tuple[bool, str]:
        external_id = f"{self.name}_{uuid.uuid4().hex[:8]}"
        self._tasks[external_id] = task.status
        return True, external_id
    
    async def update_task_status(
        self,
        external_id: str,
        status: TaskStatus
    ) -> bool:
        if external_id in self._tasks:
            self._tasks[external_id] = status
            return True
        return False
    
    async def get_task_status(self, external_id: str) -> Optional[TaskStatus]:
        return self._tasks.get(external_id)


# ==================== 任务追踪器 ====================

class TaskTracker:
    """
    待办事项智能生命周期追踪器
    
    核心功能：
    1. 从会议文本自动提取待办事项
    2. 任务卡片管理
    3. 与外部工具集成
    4. 进度追踪和预警
    5. 生成进度报告
    """
    
    def __init__(
        self,
        storage_path: Optional[str] = None,
        default_due_days: int = 7,
    ):
        self._storage_path = storage_path
        self._default_due_days = default_due_days
        
        # 任务存储
        self._tasks: Dict[str, TaskCard] = {}
        self._tasks_by_meeting: Dict[str, List[str]] = defaultdict(list)
        self._tasks_by_assignee: Dict[str, List[str]] = defaultdict(list)
        
        # 预警
        self._alerts: Dict[str, TaskAlert] = {}
        
        # 外部集成
        self._integrations: Dict[str, BaseIntegration] = {}
        
        # 任务提取配置
        self._extraction_patterns = TASK_TRIGGER_PATTERNS
        
        # 状态流转规则
        self._status_transitions = {
            TaskStatus.TODO: [TaskStatus.IN_PROGRESS, TaskStatus.CANCELLED],
            TaskStatus.IN_PROGRESS: [TaskStatus.REVIEW, TaskStatus.BLOCKED, TaskStatus.DONE, TaskStatus.CANCELLED],
            TaskStatus.BLOCKED: [TaskStatus.IN_PROGRESS, TaskStatus.CANCELLED],
            TaskStatus.REVIEW: [TaskStatus.DONE, TaskStatus.IN_PROGRESS, TaskStatus.CANCELLED],
            TaskStatus.DONE: [],
            TaskStatus.CANCELLED: [],
        }
    
    # ==================== 任务提取 ====================
    
    def extract_tasks(
        self,
        text: str,
        meeting_id: str = "",
        segment_id: str = "",
        default_assignee: str = "",
    ) -> TaskExtractionResult:
        """
        从文本中提取待办事项
        
        Args:
            text: 会议文本
            meeting_id: 会议ID
            segment_id: 分段ID
            default_assignee: 默认负责人
            
        Returns:
            任务提取结果
        """
        result = TaskExtractionResult(
            source_text=text,
            meeting_id=meeting_id,
            segment_id=segment_id,
        )
        
        if not text or not text.strip():
            return result
        
        # 按句子拆分
        sentences = re.split(r'[。！？.!?]+', text)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # 检查是否包含待办事项
            task_info = self._analyze_sentence(sentence, default_assignee)
            
            if task_info:
                task = self._create_task_from_info(
                    task_info,
                    meeting_id,
                    segment_id,
                    sentence,
                )
                
                result.tasks.append(task)
                result.extracted_count += 1
                result.confidence_scores.append(task_info.get("confidence", 0.5))
        
        # 保存任务
        for task in result.tasks:
            self._save_task(task)
        
        return result
    
    def _analyze_sentence(
        self,
        sentence: str,
        default_assignee: str,
    ) -> Optional[Dict[str, Any]]:
        """分析句子，提取任务信息"""
        task_info = {
            "title": "",
            "description": sentence,
            "assignee": default_assignee,
            "due_date": None,
            "priority": TaskPriority.MEDIUM,
            "tags": [],
            "confidence": 0.5,
        }
        
        has_task_indicator = False
        
        # 1. 检查是否有待办触发词
        for pattern, pattern_type in self._extraction_patterns:
            matches = re.findall(pattern, sentence, re.IGNORECASE)
            if matches:
                has_task_indicator = True
                
                # 根据模式类型处理
                if pattern_type in ["assignee_self", "assignee_self_en"]:
                    task_info["assignee"] = "我"  # 需要上下文确定
                    task_info["confidence"] = max(task_info["confidence"], 0.8)
                
                elif pattern_type in ["assignee_other", "assignee_other_en"]:
                    # 提取负责人
                    for assignee_pattern in ASSIGNEE_PATTERNS:
                        assignee_matches = re.findall(assignee_pattern, sentence)
                        if assignee_matches:
                            if isinstance(assignee_matches[0], tuple):
                                task_info["assignee"] = assignee_matches[0][0]
                            else:
                                task_info["assignee"] = assignee_matches[0]
                            task_info["confidence"] = max(task_info["confidence"], 0.9)
                            break
                
                elif pattern_type in ["due_date", "due_date_en"]:
                    # 提取截止日期
                    due_date = self._parse_due_date(sentence)
                    if due_date:
                        task_info["due_date"] = due_date
                        task_info["confidence"] = max(task_info["confidence"], 0.85)
                
                elif pattern_type in ["priority", "priority_en"]:
                    # 提取优先级
                    priority = self._parse_priority(sentence)
                    if priority:
                        task_info["priority"] = priority
                        task_info["confidence"] = max(task_info["confidence"], 0.7)
        
        # 2. 生成任务标题
        if has_task_indicator:
            # 简化句子作为标题
            title = self._generate_task_title(sentence, task_info)
            task_info["title"] = title
            
            return task_info
        
        return None
    
    def _parse_due_date(self, sentence: str) -> Optional[datetime]:
        """解析截止日期"""
        now = datetime.now()
        
        for pattern, pattern_type in DUE_DATE_PATTERNS:
            matches = re.findall(pattern, sentence)
            if matches:
                match = matches[0]
                
                if pattern_type == "full_date":
                    # 完整日期: 2024年1月15日
                    year, month, day = int(match[0]), int(match[1]), int(match[2])
                    return datetime(year, month, day)
                
                elif pattern_type == "month_day":
                    # 月日: 1月15日
                    month, day = int(match[0]), int(match[1])
                    year = now.year
                    if month < now.month or (month == now.month and day < now.day):
                        year += 1
                    return datetime(year, month, day)
                
                elif pattern_type == "next_week":
                    # 下周
                    day_name = match[0] if match else ""
                    days_to_add = 7
                    
                    # 计算到下周几
                    weekday_map = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
                    if day_name in weekday_map:
                        target_weekday = weekday_map[day_name]
                        current_weekday = now.weekday()
                        days_to_add = (7 - current_weekday + target_weekday)
                    
                    return now + timedelta(days=days_to_add)
                
                elif pattern_type == "this_week":
                    # 本周
                    day_name = match[0] if match else ""
                    weekday_map = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
                    
                    if day_name in weekday_map:
                        target_weekday = weekday_map[day_name]
                        current_weekday = now.weekday()
                        days_to_add = target_weekday - current_weekday
                        if days_to_add < 0:
                            days_to_add += 7
                        return now + timedelta(days=days_to_add)
                    
                    return now + timedelta(days=7 - now.weekday())
                
                elif pattern_type == "relative_day":
                    # 明天、后天
                    day_map = {"明天": 1, "后天": 2, "大后天": 3}
                    if match in day_map:
                        return now + timedelta(days=day_map[match])
                
                elif pattern_type == "days_later":
                    # N天内/后
                    days = int(match[0])
                    return now + timedelta(days=days)
                
                elif pattern_type == "iso_date":
                    # ISO格式: 2024-01-15
                    year, month, day = int(match[0]), int(match[1]), int(match[2])
                    return datetime(year, month, day)
        
        # 默认：当前时间 + 默认天数
        return now + timedelta(days=self._default_due_days)
    
    def _parse_priority(self, sentence: str) -> Optional[TaskPriority]:
        """解析优先级"""
        sentence_lower = sentence.lower()
        
        for priority, keywords in PRIORITY_KEYWORDS.items():
            for kw in keywords:
                if kw in sentence or kw.lower() in sentence_lower:
                    return priority
        
        return None
    
    def _generate_task_title(
        self,
        sentence: str,
        task_info: Dict[str, Any],
    ) -> str:
        """生成任务标题"""
        # 移除多余的标点符号
        title = re.sub(r'[^\w\s\u4e00-\u9fa5]', '', sentence)
        
        # 限制长度
        if len(title) > 50:
            title = title[:50] + "..."
        
        # 添加负责人信息
        if task_info["assignee"] and task_info["assignee"] != "我":
            title = f"[{task_info['assignee']}] {title}"
        
        return title
    
    def _create_task_from_info(
        self,
        task_info: Dict[str, Any],
        meeting_id: str,
        segment_id: str,
        source_sentence: str,
    ) -> TaskCard:
        """从信息创建任务卡片"""
        task_id = str(uuid.uuid4())[:8]
        
        task = TaskCard(
            task_id=task_id,
            title=task_info["title"],
            description=task_info["description"],
            priority=task_info["priority"],
            assignee=task_info["assignee"],
            due_date=task_info["due_date"],
            meeting_id=meeting_id,
            meeting_segment_id=segment_id,
            tags=task_info.get("tags", []),
            metadata={
                "source_sentence": source_sentence,
                "extraction_confidence": task_info.get("confidence", 0.5),
            },
        )
        
        # 记录初始状态
        task.status_history.append({
            "old_status": None,
            "new_status": TaskStatus.TODO.value,
            "timestamp": datetime.now().isoformat(),
            "actor": "system",
            "comment": "从会议自动提取",
        })
        
        return task
    
    def _save_task(self, task: TaskCard):
        """保存任务"""
        self._tasks[task.task_id] = task
        
        if task.meeting_id:
            self._tasks_by_meeting[task.meeting_id].append(task.task_id)
        
        if task.assignee:
            self._tasks_by_assignee[task.assignee].append(task.task_id)
    
    # ==================== 任务管理 ====================
    
    def create_task(
        self,
        title: str,
        description: str = "",
        assignee: str = "",
        due_date: Optional[datetime] = None,
        priority: TaskPriority = TaskPriority.MEDIUM,
        meeting_id: str = "",
        **kwargs,
    ) -> TaskCard:
        """手动创建任务"""
        task_id = str(uuid.uuid4())[:8]
        
        task = TaskCard(
            task_id=task_id,
            title=title,
            description=description,
            assignee=assignee,
            due_date=due_date,
            priority=priority,
            meeting_id=meeting_id,
            **kwargs,
        )
        
        task.status_history.append({
            "old_status": None,
            "new_status": TaskStatus.TODO.value,
            "timestamp": datetime.now().isoformat(),
            "actor": "user",
            "comment": "手动创建",
        })
        
        self._save_task(task)
        
        return task
    
    def get_task(self, task_id: str) -> Optional[TaskCard]:
        """获取任务"""
        return self._tasks.get(task_id)
    
    def update_task_status(
        self,
        task_id: str,
        new_status: TaskStatus,
        comment: str = "",
        actor: str = "user",
    ) -> bool:
        """更新任务状态"""
        task = self._tasks.get(task_id)
        if not task:
            return False
        
        # 检查状态流转是否有效
        valid_transitions = self._status_transitions.get(task.status, [])
        if new_status not in valid_transitions and new_status != task.status:
            # 允许直接到DONE或CANCELLED
            if new_status not in [TaskStatus.DONE, TaskStatus.CANCELLED]:
                return False
        
        task.update_status(new_status, comment, actor)
        
        # 同步到外部集成
        for integration_type, external_id in task.external_ids.items():
            if integration_type in self._integrations:
                asyncio.create_task(
                    self._integrations[integration_type].update_task_status(
                        external_id, new_status
                    )
                )
        
        return True
    
    def get_tasks_by_meeting(self, meeting_id: str) -> List[TaskCard]:
        """获取会议相关的任务"""
        task_ids = self._tasks_by_meeting.get(meeting_id, [])
        return [self._tasks[tid] for tid in task_ids if tid in self._tasks]
    
    def get_tasks_by_assignee(self, assignee: str) -> List[TaskCard]:
        """获取负责人的任务"""
        task_ids = self._tasks_by_assignee.get(assignee, [])
        return [self._tasks[tid] for tid in task_ids if tid in self._tasks]
    
    def get_all_tasks(
        self,
        status: Optional[TaskStatus] = None,
        priority: Optional[TaskPriority] = None,
    ) -> List[TaskCard]:
        """获取所有任务"""
        tasks = list(self._tasks.values())
        
        if status:
            tasks = [t for t in tasks if t.status == status]
        
        if priority:
            tasks = [t for t in tasks if t.priority == priority]
        
        return tasks
    
    # ==================== 外部集成 ====================
    
    def register_integration(
        self,
        integration_type: str,
        integration: BaseIntegration,
    ):
        """注册外部集成"""
        self._integrations[integration_type] = integration
    
    async def sync_to_external(
        self,
        task_id: str,
        integration_type: str,
    ) -> bool:
        """同步任务到外部系统"""
        task = self._tasks.get(task_id)
        if not task:
            return False
        
        if integration_type not in self._integrations:
            return False
        
        integration = self._integrations[integration_type]
        
        # 如果还没有创建，先创建
        if integration_type not in task.external_ids:
            success, external_id = await integration.create_task(task)
            if success:
                task.external_ids[integration_type] = external_id
                return True
            return False
        
        # 否则更新状态
        external_id = task.external_ids[integration_type]
        return await integration.update_task_status(external_id, task.status)
    
    # ==================== 预警系统 ====================
    
    def check_alerts(
        self,
        reference_time: Optional[datetime] = None,
        upcoming_meeting_date: Optional[datetime] = None,
    ) -> List[TaskAlert]:
        """
        检查任务预警
        
        Args:
            reference_time: 参考时间（默认当前时间）
            upcoming_meeting_date: 下一次会议日期
            
        Returns:
            预警列表
        """
        now = reference_time or datetime.now()
        alerts = []
        
        for task in self._tasks.values():
            # 跳过已完成或已取消的任务
            if task.status in [TaskStatus.DONE, TaskStatus.CANCELLED]:
                continue
            
            # 1. 检查截止日期
            if task.due_date:
                days_until_due = (task.due_date - now).days
                
                # 逾期
                if days_until_due < 0:
                    alert = self._create_alert(
                        task=task,
                        alert_type=AlertType.OVERDUE,
                        message=f"任务已逾期 {abs(days_until_due)} 天",
                        severity="critical",
                        days_remaining=days_until_due,
                    )
                    alerts.append(alert)
                
                # 即将到期（3天内）
                elif 0 <= days_until_due <= 3:
                    alert = self._create_alert(
                        task=task,
                        alert_type=AlertType.DUE_SOON,
                        message=f"任务将在 {days_until_due} 天后到期",
                        severity="warning",
                        days_remaining=days_until_due,
                    )
                    alerts.append(alert)
            
            # 2. 检查阻塞状态
            if task.status == TaskStatus.BLOCKED:
                alert = self._create_alert(
                    task=task,
                    alert_type=AlertType.BLOCKED,
                    message="任务处于阻塞状态，需要关注",
                    severity="warning",
                )
                alerts.append(alert)
            
            # 3. 检查无进展（超过7天无状态变化）
            if task.status == TaskStatus.IN_PROGRESS and task.status_history:
                last_change = task.status_history[-1]
                last_change_time = datetime.fromisoformat(last_change["timestamp"])
                days_since_change = (now - last_change_time).days
                
                if days_since_change > 7:
                    alert = self._create_alert(
                        task=task,
                        alert_type=AlertType.NO_PROGRESS,
                        message=f"任务已 {days_since_change} 天无进展",
                        severity="info",
                    )
                    alerts.append(alert)
            
            # 4. 检查会议临近
            if upcoming_meeting_date:
                days_until_meeting = (upcoming_meeting_date - now).days
                
                if 0 <= days_until_meeting <= 3:
                    # 未完成的任务需要预警
                    if task.status not in [TaskStatus.DONE, TaskStatus.CANCELLED]:
                        alert = self._create_alert(
                            task=task,
                            alert_type=AlertType.UPCOMING_MEETING,
                            message=f"会议临近（{days_until_meeting}天后），任务尚未完成",
                            severity="warning",
                        )
                        alerts.append(alert)
        
        return alerts
    
    def _create_alert(
        self,
        task: TaskCard,
        alert_type: AlertType,
        message: str,
        severity: str = "warning",
        days_remaining: Optional[int] = None,
    ) -> TaskAlert:
        """创建预警"""
        alert = TaskAlert(
            alert_id=str(uuid.uuid4())[:8],
            alert_type=alert_type,
            task_id=task.task_id,
            task_title=task.title,
            message=message,
            severity=severity,
            due_date=task.due_date,
            days_remaining=days_remaining,
        )
        
        self._alerts[alert.alert_id] = alert
        
        return alert
    
    def get_alerts(
        self,
        alert_type: Optional[AlertType] = None,
        severity: Optional[str] = None,
        include_handled: bool = False,
    ) -> List[TaskAlert]:
        """获取预警"""
        alerts = list(self._alerts.values())
        
        if alert_type:
            alerts = [a for a in alerts if a.alert_type == alert_type]
        
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        
        if not include_handled:
            alerts = [a for a in alerts if not a.is_handled]
        
        return alerts
    
    def handle_alert(
        self,
        alert_id: str,
        handled_by: str = "system",
        comment: str = "",
    ) -> bool:
        """处理预警"""
        alert = self._alerts.get(alert_id)
        if not alert:
            return False
        
        alert.is_handled = True
        alert.handled_by = handled_by
        alert.handled_at = datetime.now()
        
        return True
    
    # ==================== 进度报告 ====================
    
    def generate_progress_report(
        self,
        meeting_id: str = "",
        next_meeting_date: Optional[datetime] = None,
    ) -> ProgressReport:
        """
        生成进度报告
        
        Args:
            meeting_id: 会议ID（可选，筛选特定会议的任务）
            next_meeting_date: 下一次会议日期
            
        Returns:
            进度报告
        """
        report = ProgressReport(
            report_id=str(uuid.uuid4())[:8],
            meeting_id=meeting_id,
            next_meeting_date=next_meeting_date,
        )
        
        # 获取任务
        if meeting_id:
            tasks = self.get_tasks_by_meeting(meeting_id)
        else:
            tasks = self.get_all_tasks()
        
        # 统计
        report.total_tasks = len(tasks)
        report.completed_tasks = sum(1 for t in tasks if t.status == TaskStatus.DONE)
        report.in_progress_tasks = sum(1 for t in tasks if t.status == TaskStatus.IN_PROGRESS)
        report.blocked_tasks = sum(1 for t in tasks if t.status == TaskStatus.BLOCKED)
        
        # 逾期任务
        now = datetime.now()
        report.overdue_tasks = sum(
            1 for t in tasks
            if t.due_date and t.due_date < now and t.status != TaskStatus.DONE
        )
        
        # 按状态分组
        report.tasks_by_status = {
            status.value: [t for t in tasks if t.status == status]
            for status in TaskStatus
        }
        
        # 检查预警
        report.alerts = self.check_alerts(
            upcoming_meeting_date=next_meeting_date,
        )
        
        # 计算到下一次会议的天数
        if next_meeting_date:
            report.days_until_next_meeting = (next_meeting_date - now).days
        
        # 生成建议
        report.recommendations = self._generate_recommendations(report, tasks)
        
        return report
    
    def _generate_recommendations(
        self,
        report: ProgressReport,
        tasks: List[TaskCard],
    ) -> List[str]:
        """生成建议"""
        recommendations = []
        
        # 阻塞任务
        if report.blocked_tasks > 0:
            recommendations.append(
                f"有 {report.blocked_tasks} 个任务处于阻塞状态，建议优先处理"
            )
        
        # 逾期任务
        if report.overdue_tasks > 0:
            recommendations.append(
                f"有 {report.overdue_tasks} 个任务已逾期，建议重点跟进"
            )
        
        # 完成率低
        if report.total_tasks > 0:
            completion_rate = report.completed_tasks / report.total_tasks
            if completion_rate < 0.5:
                recommendations.append(
                    f"任务完成率较低（{completion_rate:.0%}），建议协调资源推进"
                )
        
        # 会议临近
        if report.days_until_next_meeting is not None:
            if report.days_until_next_meeting <= 3:
                pending_tasks = report.total_tasks - report.completed_tasks
                if pending_tasks > 0:
                    recommendations.append(
                        f"下一次会议在 {report.days_until_next_meeting} 天后，"
                        f"还有 {pending_tasks} 个任务待完成"
                    )
        
        # 默认建议
        if not recommendations:
            recommendations.append(
                "任务进度整体良好，建议持续跟进并及时更新状态"
            )
        
        return recommendations
    
    # ==================== 持久化 ====================
    
    def save_tasks(self, file_path: Optional[str] = None):
        """保存任务"""
        path = file_path or self._storage_path
        if not path:
            return
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        data = {
            "tasks": {
                task_id: task.to_dict()
                for task_id, task in self._tasks.items()
            },
            "tasks_by_meeting": dict(self._tasks_by_meeting),
            "tasks_by_assignee": dict(self._tasks_by_assignee),
            "alerts": {
                alert_id: {
                    "alert_id": alert.alert_id,
                    "alert_type": alert.alert_type.value,
                    "task_id": alert.task_id,
                    "task_title": alert.task_title,
                    "message": alert.message,
                    "severity": alert.severity,
                    "created_at": alert.created_at.isoformat(),
                    "due_date": alert.due_date.isoformat() if alert.due_date else None,
                    "days_remaining": alert.days_remaining,
                    "is_read": alert.is_read,
                    "is_handled": alert.is_handled,
                    "handled_by": alert.handled_by,
                    "handled_at": alert.handled_at.isoformat() if alert.handled_at else None,
                }
                for alert_id, alert in self._alerts.items()
            },
            "saved_at": datetime.now().isoformat(),
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load_tasks(self, file_path: str):
        """加载任务"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 加载任务
        self._tasks = {}
        for task_id, task_data in data.get("tasks", {}).items():
            self._tasks[task_id] = TaskCard.from_dict(task_data)
        
        # 加载索引
        self._tasks_by_meeting = defaultdict(
            list,
            data.get("tasks_by_meeting", {})
        )
        self._tasks_by_assignee = defaultdict(
            list,
            data.get("tasks_by_assignee", {})
        )
        
        # 加载预警
        self._alerts = {}
        for alert_id, alert_data in data.get("alerts", {}).items():
            alert = TaskAlert(
                alert_id=alert_data["alert_id"],
                alert_type=AlertType(alert_data["alert_type"]),
                task_id=alert_data["task_id"],
                task_title=alert_data["task_title"],
                message=alert_data["message"],
                severity=alert_data.get("severity", "warning"),
                days_remaining=alert_data.get("days_remaining"),
            )
            
            if "created_at" in alert_data:
                alert.created_at = datetime.fromisoformat(alert_data["created_at"])
            if alert_data.get("due_date"):
                alert.due_date = datetime.fromisoformat(alert_data["due_date"])
            if alert_data.get("handled_at"):
                alert.handled_at = datetime.fromisoformat(alert_data["handled_at"])
            
            alert.is_read = alert_data.get("is_read", False)
            alert.is_handled = alert_data.get("is_handled", False)
            alert.handled_by = alert_data.get("handled_by")
            
            self._alerts[alert_id] = alert


# ==================== 工具函数 ====================

def create_task_tracker(
    storage_path: Optional[str] = None,
    default_due_days: int = 7,
) -> TaskTracker:
    """创建任务追踪器"""
    return TaskTracker(
        storage_path=storage_path,
        default_due_days=default_due_days,
    )


# ==================== 简单测试 ====================

if __name__ == "__main__":
    print("=" * 70)
    print("待办事项智能生命周期追踪模块 - 测试")
    print("=" * 70)
    
    # 创建追踪器
    tracker = create_task_tracker(default_due_days=7)
    
    # 测试1: 从文本提取任务
    print("\n" + "=" * 60)
    print("测试1: 从会议文本自动提取任务")
    print("=" * 60)
    
    meeting_text = """
    张三负责完成项目文档，截止到下周五。
    李四来处理后端API开发，优先级高。
    需要在本月底前完成第一版上线。
    王五负责跟进测试进度。
    """
    
    result = tracker.extract_tasks(
        text=meeting_text,
        meeting_id="meeting_2024_001",
        default_assignee="未分配",
    )
    
    print(f"提取到 {result.extracted_count} 个任务:")
    for i, task in enumerate(result.tasks, 1):
        print(f"\n  任务 {i}: {task.title}")
        print(f"    ID: {task.task_id}")
        print(f"    状态: {task.status.value}")
        print(f"    优先级: {task.priority.value}")
        print(f"    负责人: {task.assignee}")
        print(f"    截止日期: {task.due_date}")
        print(f"    提取置信度: {task.metadata.get('extraction_confidence', 0):.2f}")
    
    # 测试2: 手动创建任务
    print("\n" + "=" * 60)
    print("测试2: 手动创建任务")
    print("=" * 60)
    
    task = tracker.create_task(
        title="完成项目验收",
        description="按照验收清单逐一检查功能",
        assignee="赵六",
        priority=TaskPriority.HIGH,
        due_date=datetime.now() + timedelta(days=10),
        meeting_id="meeting_2024_001",
    )
    
    print(f"创建任务: {task.title}")
    print(f"ID: {task.task_id}")
    
    # 更新状态
    tracker.update_task_status(
        task_id=task.task_id,
        new_status=TaskStatus.IN_PROGRESS,
        comment="开始处理",
        actor="赵六",
    )
    
    updated_task = tracker.get_task(task.task_id)
    if updated_task:
        print(f"更新后状态: {updated_task.status.value}")
        print(f"状态历史: {len(updated_task.status_history)} 条记录")
    
    # 测试3: 预警检测
    print("\n" + "=" * 60)
    print("测试3: 预警检测")
    print("=" * 60)
    
    # 创建一个即将到期的任务
    urgent_task = tracker.create_task(
        title="紧急任务",
        description="需要尽快完成",
        assignee="测试员",
        due_date=datetime.now() + timedelta(days=2),  # 2天后到期
        priority=TaskPriority.CRITICAL,
    )
    
    # 创建一个逾期任务
    overdue_task = tracker.create_task(
        title="逾期任务",
        description="已经过期",
        assignee="测试员",
        due_date=datetime.now() - timedelta(days=3),  # 3天前到期
    )
    
    # 创建一个阻塞任务
    blocked_task = tracker.create_task(
        title="阻塞任务",
        description="被阻塞了",
        assignee="测试员",
    )
    tracker.update_task_status(blocked_task.task_id, TaskStatus.BLOCKED)
    
    # 检查预警
    alerts = tracker.check_alerts()
    
    print(f"检测到 {len(alerts)} 个预警:")
    for alert in alerts:
        print(f"\n  类型: {alert.alert_type.value}")
        print(f"  任务: {alert.task_title}")
        print(f"  消息: {alert.message}")
        print(f"  严重程度: {alert.severity}")
    
    # 测试4: 进度报告
    print("\n" + "=" * 60)
    print("测试4: 生成进度报告")
    print("=" * 60)
    
    # 假设下一次会议在3天后
    next_meeting = datetime.now() + timedelta(days=3)
    
    report = tracker.generate_progress_report(
        meeting_id="meeting_2024_001",
        next_meeting_date=next_meeting,
    )
    
    print(f"报告ID: {report.report_id}")
    print(f"\n统计:")
    print(f"  总任务数: {report.total_tasks}")
    print(f"  已完成: {report.completed_tasks}")
    print(f"  进行中: {report.in_progress_tasks}")
    print(f"  阻塞: {report.blocked_tasks}")
    print(f"  逾期: {report.overdue_tasks}")
    
    if report.days_until_next_meeting is not None:
        print(f"\n距离下一次会议: {report.days_until_next_meeting} 天")
    
    print(f"\n建议:")
    for i, rec in enumerate(report.recommendations, 1):
        print(f"  {i}. {rec}")
    
    # 测试5: 任务查询
    print("\n" + "=" * 60)
    print("测试5: 任务查询")
    print("=" * 60)
    
    # 按会议查询
    meeting_tasks = tracker.get_tasks_by_meeting("meeting_2024_001")
    print(f"会议相关任务: {len(meeting_tasks)} 个")
    
    # 按状态查询
    in_progress = tracker.get_all_tasks(status=TaskStatus.IN_PROGRESS)
    print(f"进行中任务: {len(in_progress)} 个")
    
    # 按负责人查询
    zhangsan_tasks = tracker.get_tasks_by_assignee("张三")
    print(f"张三的任务: {len(zhangsan_tasks)} 个")
    
    print("\n" + "=" * 70)
    print("测试完成")
    print("=" * 70)
