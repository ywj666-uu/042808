import os
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class OutputGenerator:
    """输出模块，生成Markdown和JSON格式的会议记录"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.config.ensure_directories()
    
    def generate(
        self,
        meeting_data: Dict[str, Any],
        output_format: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> Dict[str, str]:
        """
        生成会议记录
        
        Args:
            meeting_data: 会议数据字典
            output_format: 输出格式，"markdown" 或 "json" 或 "both"
            output_path: 输出文件路径（不包含扩展名）
            
        Returns:
            生成的文件路径字典
        """
        if output_format is None:
            output_format = self.config.DEFAULT_OUTPUT_FORMAT
        
        # 生成默认输出路径
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"meeting_minutes_{timestamp}"
            output_path = os.path.join(self.config.OUTPUT_DIR, filename)
        
        result = {}
        
        # 生成Markdown
        if output_format in ["markdown", "both"]:
            md_path = f"{output_path}.md"
            self._generate_markdown(meeting_data, md_path)
            result["markdown"] = md_path
            print(f"Markdown会议记录已生成: {md_path}")
        
        # 生成JSON
        if output_format in ["json", "both"]:
            json_path = f"{output_path}.json"
            self._generate_json(meeting_data, json_path)
            result["json"] = json_path
            print(f"JSON会议记录已生成: {json_path}")
        
        return result
    
    def _generate_markdown(self, meeting_data: Dict[str, Any], output_path: str) -> None:
        """生成Markdown格式的会议记录"""
        md_content = self._build_markdown_content(meeting_data)
        
        # 确保目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(md_content)
    
    def _build_markdown_content(self, meeting_data: Dict[str, Any]) -> str:
        """构建Markdown内容"""
        lines = []
        
        # 标题
        lines.append("# 会议记录")
        lines.append("")
        
        # 元数据
        lines.append("## 会议信息")
        lines.append("")
        lines.append(f"- **会议时间**: {meeting_data.get('meeting_time', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}")
        lines.append(f"- **音频文件**: {meeting_data.get('audio_file', '未知')}")
        lines.append(f"- **音频时长**: {self._format_duration(meeting_data.get('audio_duration', 0))}")
        lines.append(f"- **检测语言**: {meeting_data.get('language', '未知')}")
        lines.append(f"- **说话人数量**: {len(set(s.get('speaker', 'UNKNOWN') for s in meeting_data.get('segments', [])))}")
        lines.append("")
        
        # 会议摘要
        if self.config.INCLUDE_SUMMARY and meeting_data.get('summary'):
            lines.append("## 会议摘要")
            lines.append("")
            lines.append(meeting_data['summary'].get('summary', ''))
            lines.append("")
            lines.append(f"> 摘要由 {meeting_data['summary'].get('summary_sentence_count', 0)} 句话组成（原文共 {meeting_data['summary'].get('original_sentence_count', 0)} 句话）")
            lines.append("")
        
        # 关键议题
        if self.config.INCLUDE_KEYWORDS and meeting_data.get('topics'):
            lines.append("## 关键议题")
            lines.append("")
            
            for i, topic in enumerate(meeting_data['topics'], 1):
                lines.append(f"### 议题 {i}: {', '.join(kw['word'] for kw in topic.get('keywords', [])[:3])}")
                lines.append("")
                
                # 关键词
                keywords = topic.get('keywords', [])
                if keywords:
                    lines.append("**关键词**:")
                    lines.append("")
                    for kw in keywords[:5]:
                        lines.append(f"- `{kw['word']}` (权重: {kw['score']:.4f})")
                    lines.append("")
                
                # 相关对话
                related_segs = topic.get('related_segments', [])
                if related_segs:
                    lines.append("**相关对话片段**:")
                    lines.append("")
                    for seg in related_segs[:3]:
                        speaker = seg.get('speaker', 'UNKNOWN')
                        text = seg.get('text', '')
                        time_str = self._format_timestamp(seg.get('start', 0))
                        lines.append(f"- [{time_str}] **{speaker}**: {text}")
                    lines.append("")
        
        # 关键词列表
        if self.config.INCLUDE_KEYWORDS and meeting_data.get('keywords'):
            lines.append("## 关键词统计")
            lines.append("")
            lines.append("| 关键词 | 出现次数 | 权重 |")
            lines.append("|--------|----------|------|")
            
            for kw in meeting_data['keywords']:
                lines.append(f"| {kw['word']} | {kw['count']} | {kw['score']:.4f} |")
            lines.append("")
        
        # 详细对话记录
        lines.append("## 详细对话记录")
        lines.append("")
        
        segments = meeting_data.get('segments', [])
        if not segments:
            lines.append("*暂无对话记录*")
            lines.append("")
        else:
            for seg in segments:
                speaker = seg.get('speaker', 'UNKNOWN')
                text = seg.get('text', '')
                start = seg.get('start', 0)
                end = seg.get('end', 0)
                
                if self.config.INCLUDE_TIMESTAMPS:
                    time_str = f"[{self._format_timestamp(start)} - {self._format_timestamp(end)}]"
                else:
                    time_str = ""
                
                if self.config.INCLUDE_SPEAKERS:
                    lines.append(f"**{speaker}** {time_str}:")
                else:
                    lines.append(f"{time_str}:")
                
                lines.append("")
                lines.append(f"> {text}")
                lines.append("")
        
        # 页脚
        lines.append("---")
        lines.append("")
        lines.append(f"*生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
        lines.append(f"*由智能会议记录生成器生成*")
        
        return "\n".join(lines)
    
    def _generate_json(self, meeting_data: Dict[str, Any], output_path: str) -> None:
        """生成JSON格式的会议记录"""
        # 确保目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 准备JSON数据（确保可序列化）
        json_data = self._prepare_json_data(meeting_data)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2, default=str)
    
    def _prepare_json_data(self, meeting_data: Dict[str, Any]) -> Dict[str, Any]:
        """准备可序列化的JSON数据"""
        import copy
        
        # 深拷贝以避免修改原数据
        data = copy.deepcopy(meeting_data)
        
        # 处理可能不可序列化的类型
        def convert_value(obj):
            if isinstance(obj, (datetime,)):
                return obj.isoformat()
            elif isinstance(obj, set):
                return list(obj)
            elif hasattr(obj, '__dict__'):
                return str(obj)
            return obj
        
        def recursive_convert(d):
            if isinstance(d, dict):
                return {k: recursive_convert(v) for k, v in d.items()}
            elif isinstance(d, list):
                return [recursive_convert(v) for v in d]
            else:
                return convert_value(d)
        
        return recursive_convert(data)
    
    def _format_timestamp(self, seconds: float) -> str:
        """
        格式化时间戳
        
        Args:
            seconds: 秒数
            
        Returns:
            格式化的时间字符串，如 "00:01:30.500"
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds * 1000) % 1000)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
        else:
            return f"{minutes:02d}:{secs:02d}.{millis:03d}"
    
    def _format_duration(self, seconds: float) -> str:
        """
        格式化时长
        
        Args:
            seconds: 秒数
            
        Returns:
            格式化的时长字符串
        """
        if seconds < 60:
            return f"{seconds:.1f} 秒"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f} 分钟"
        else:
            hours = seconds / 3600
            return f"{hours:.2f} 小时"
    
    def generate_html(self, meeting_data: Dict[str, Any], output_path: str) -> str:
        """
        生成HTML格式的会议记录（可选功能）
        
        Args:
            meeting_data: 会议数据
            output_path: 输出路径
            
        Returns:
            生成的文件路径
        """
        # 首先生成Markdown，然后转换为HTML
        # 这里使用简单的HTML模板
        
        md_content = self._build_markdown_content(meeting_data)
        
        # 简单的Markdown到HTML转换
        html_content = self._markdown_to_html(md_content, meeting_data)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"HTML会议记录已生成: {output_path}")
        return output_path
    
    def _markdown_to_html(self, md_content: str, meeting_data: Dict[str, Any]) -> str:
        """
        简单的Markdown到HTML转换
        注意：这不是完整的Markdown解析器，只是处理基本格式
        """
        # HTML模板
        html_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>会议记录 - {meeting_time}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            line-height: 1.6;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }}
        .container {{
            max-width: 900px;
            margin: 0 auto;
            background-color: white;
            padding: 40px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1, h2, h3, h4 {{
            color: #2c3e50;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }}
        h1 {{
            font-size: 2em;
            text-align: center;
            border-bottom: 3px solid #2980b9;
        }}
        h2 {{
            font-size: 1.5em;
            margin-top: 30px;
        }}
        h3 {{
            font-size: 1.2em;
            border-bottom: 1px solid #bdc3c7;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        blockquote {{
            border-left: 4px solid #3498db;
            margin: 10px 0;
            padding: 10px 20px;
            background-color: #f8f9fa;
            border-radius: 0 4px 4px 0;
        }}
        ul, ol {{
            padding-left: 20px;
        }}
        li {{
            margin: 8px 0;
        }}
        .speaker {{
            font-weight: bold;
            color: #2980b9;
        }}
        .timestamp {{
            color: #7f8c8d;
            font-size: 0.9em;
            font-family: monospace;
        }}
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            text-align: center;
            color: #7f8c8d;
            font-size: 0.9em;
        }}
        .meta-info {{
            background-color: #e8f4f8;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
        }}
        .meta-info ul {{
            list-style: none;
            padding: 0;
        }}
        .meta-info li {{
            margin: 5px 0;
        }}
        code {{
            background-color: #f0f0f0;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: monospace;
        }}
        hr {{
            border: none;
            border-top: 1px solid #ddd;
            margin: 30px 0;
        }}
    </style>
</head>
<body>
    <div class="container">
{content}
    </div>
</body>
</html>"""
        
        # 简单替换
        meeting_time = meeting_data.get('meeting_time', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        
        # 将Markdown内容转换为HTML段落
        lines = md_content.split('\n')
        html_lines = []
        
        in_blockquote = False
        in_table = False
        table_lines = []
        
        for line in lines:
            # 标题
            if line.startswith('# '):
                html_lines.append(f"<h1>{line[2:]}</h1>")
            elif line.startswith('## '):
                html_lines.append(f"<h2>{line[3:]}</h2>")
            elif line.startswith('### '):
                html_lines.append(f"<h3>{line[4:]}</h3>")
            
            # 分隔线
            elif line.startswith('---'):
                html_lines.append("<hr>")
            
            # 表格
            elif '|' in line and (line.startswith('|') or line.strip().startswith('|')):
                if not in_table:
                    in_table = True
                    table_lines = []
                table_lines.append(line)
            
            # 引用块
            elif line.startswith('> '):
                if not in_blockquote:
                    in_blockquote = True
                    html_lines.append("<blockquote>")
                text = line[2:]
                html_lines.append(f"<p>{text}</p>")
            
            # 列表项
            elif line.startswith('- ') or line.startswith('* '):
                text = line[2:]
                # 格式化说话人标签
                text = text.replace('**', '<span class="speaker">', 1)
                text = text.replace('**', '</span>', 1) if '<span class="speaker">' in text else text
                html_lines.append(f"<li>{text}</li>")
            
            # 空行
            elif not line.strip():
                if in_blockquote:
                    in_blockquote = False
                    html_lines.append("</blockquote>")
                if in_table and table_lines:
                    # 处理表格
                    table_html = self._process_table(table_lines)
                    html_lines.append(table_html)
                    table_lines = []
                    in_table = False
                html_lines.append("")
            
            # 普通文本
            else:
                if line.strip():
                    html_lines.append(f"<p>{line}</p>")
        
        # 处理剩余的引用块或表格
        if in_blockquote:
            html_lines.append("</blockquote>")
        if in_table and table_lines:
            table_html = self._process_table(table_lines)
            html_lines.append(table_html)
        
        content = '\n'.join(html_lines)
        
        return html_template.format(meeting_time=meeting_time, content=content)
    
    def _process_table(self, lines: List[str]) -> str:
        """处理表格行，转换为HTML"""
        if not lines:
            return ""
        
        # 过滤空行
        lines = [line.strip() for line in lines if line.strip()]
        if len(lines) < 2:
            return ""
        
        html_parts = ['<table>']
        
        # 第一行是表头
        header_cells = self._parse_table_row(lines[0])
        html_parts.append('<thead><tr>')
        for cell in header_cells:
            html_parts.append(f'<th>{cell.strip()}</th>')
        html_parts.append('</tr></thead>')
        
        # 第二行是分隔线，跳过
        # 后续行是数据
        html_parts.append('<tbody>')
        for line in lines[2:]:
            cells = self._parse_table_row(line)
            html_parts.append('<tr>')
            for cell in cells:
                html_parts.append(f'<td>{cell.strip()}</td>')
            html_parts.append('</tr>')
        html_parts.append('</tbody>')
        
        html_parts.append('</table>')
        
        return '\n'.join(html_parts)
    
    def _parse_table_row(self, line: str) -> List[str]:
        """解析表格行"""
        # 移除首尾的|，然后分割
        if line.startswith('|'):
            line = line[1:]
        if line.endswith('|'):
            line = line[:-1]
        
        return line.split('|')
