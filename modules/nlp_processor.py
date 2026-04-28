import os
from typing import Optional, List, Dict, Any, Tuple
from collections import Counter, defaultdict
import math
import re

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class NLPProcessor:
    """NLP处理模块，使用spaCy进行关键词提取和摘要生成"""
    
    # 停用词（中文+英文）
    STOP_WORDS = set([
        # 中文停用词
        "的", "了", "是", "在", "有", "和", "就", "不", "人", "都",
        "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你",
        "我", "他", "她", "它", "我们", "你们", "他们", "这个", "那个",
        "这", "那", "什么", "怎么", "为什么", "哪", "谁", "多少", "几",
        "与", "或", "及", "如果", "因为", "所以", "但是", "然而", "不过",
        "还是", "或者", "而且", "并且", "然后", "接着", "首先", "其次",
        "最后", "总之", "其实", "实际上", "当然", "的确", "真的", "非常",
        "很", "太", "更", "最", "比较", "相当", "稍微", "几乎", "已经",
        "正在", "将要", "曾经", "一直", "总是", "从不", "没有", "没",
        "不是", "别", "不要", "可以", "能", "会", "应该", "必须", "得",
        "把", "被", "让", "给", "向", "对", "跟", "和", "与", "同",
        "为", "为了", "关于", "对于", "至于", "由于", "根据", "按照",
        "通过", "以", "把", "被", "让", "给", "叫", "请", "使", "令",
        
        # 英文停用词
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "must", "shall", "can", "need", "dare",
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
        "us", "them", "my", "your", "his", "its", "our", "their", "mine",
        "this", "that", "these", "those", "what", "which", "who", "whom",
        "whose", "where", "when", "why", "how", "all", "each", "every",
        "both", "few", "more", "most", "other", "some", "such", "no", "nor",
        "not", "only", "own", "same", "so", "than", "too", "very", "just",
        "and", "but", "if", "or", "because", "as", "until", "while", "of",
        "at", "by", "for", "with", "about", "against", "between", "into",
        "through", "during", "before", "after", "above", "below", "to",
        "from", "up", "down", "in", "out", "on", "off", "over", "under",
        "again", "further", "then", "once", "here", "there", "when", "where",
        "why", "how", "first", "second", "third", "next", "then", "last",
        "also", "besides", "furthermore", "however", "moreover", "nevertheless",
        "therefore", "thus", "consequently", "meanwhile", "afterwards",
        "beforehand", "similarly", "likewise", "nevertheless", "nonetheless",
        "regardless", "despite", "although", "though", "even", "yet", "still"
    ])
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.nlp = None
        self._load_spacy()
    
    def _load_spacy(self):
        """加载spaCy模型"""
        try:
            import spacy
            print(f"正在加载spaCy模型: {self.config.SPACY_MODEL}...")
            
            # 尝试加载指定模型
            try:
                self.nlp = spacy.load(self.config.SPACY_MODEL)
                print("spaCy模型加载完成!")
            except OSError:
                print(f"警告: 模型 {self.config.SPACY_MODEL} 未找到")
                print("正在尝试下载模型...")
                try:
                    os.system(f"python -m spacy download {self.config.SPACY_MODEL}")
                    self.nlp = spacy.load(self.config.SPACY_MODEL)
                    print("spaCy模型加载完成!")
                except Exception as e:
                    print(f"警告: 无法加载spaCy模型: {e}")
                    print("将使用基础NLP处理...")
                    self.nlp = None
                    
        except ImportError:
            print("警告: spaCy未安装，将使用基础NLP处理")
            print("安装命令: pip install spacy")
            print("下载中文模型: python -m spacy download zh_core_web_sm")
            self.nlp = None
    
    def extract_keywords(
        self,
        text: str,
        top_n: Optional[int] = None,
        method: str = "tfidf"
    ) -> List[Dict[str, Any]]:
        """
        提取关键词
        
        Args:
            text: 输入文本
            top_n: 返回前N个关键词
            method: 提取方法，支持 "tfidf", "textrank", "frequency"
            
        Returns:
            关键词列表，每个元素包含:
            - word: 关键词
            - score: 权重分数
            - count: 出现次数
        """
        if top_n is None:
            top_n = self.config.KEYWORD_TOP_N
        
        # 预处理文本
        words = self._tokenize(text)
        
        if not words:
            return []
        
        # 根据方法提取关键词
        if method == "textrank" and self.nlp:
            keywords = self._textrank_keywords(text, top_n)
        elif method == "tfidf":
            keywords = self._tfidf_keywords(words, top_n)
        else:
            keywords = self._frequency_keywords(words, top_n)
        
        return keywords
    
    def _tokenize(self, text: str) -> List[str]:
        """
        分词处理
        
        Args:
            text: 输入文本
            
        Returns:
            词列表
        """
        if not text:
            return []
        
        words = []
        
        if self.nlp:
            # 使用spaCy分词
            doc = self.nlp(text)
            for token in doc:
                # 过滤停用词和标点
                if (not token.is_stop and 
                    not token.is_punct and 
                    not token.is_space and
                    len(token.text.strip()) >= self.config.KEYWORD_MIN_LENGTH):
                    words.append(token.text.lower())
        else:
            # 基础分词
            # 检查是否包含中文字符
            has_chinese = any('\u4e00' <= c <= '\u9fff' for c in text)
            
            if has_chinese:
                # 简单的中文分词（按字符）
                # 实际应该使用jieba，但为了减少依赖，这里用简单方法
                for char in text:
                    if ('\u4e00' <= char <= '\u9fff' and 
                        char not in self.STOP_WORDS):
                        words.append(char)
            else:
                # 英文分词
                # 移除标点并按空格分割
                text_clean = re.sub(r'[^\w\s]', ' ', text.lower())
                for word in text_clean.split():
                    if (word not in self.STOP_WORDS and 
                        len(word) >= self.config.KEYWORD_MIN_LENGTH):
                        words.append(word)
        
        return words
    
    def _tfidf_keywords(self, words: List[str], top_n: int) -> List[Dict[str, Any]]:
        """
        使用TF-IDF提取关键词（简化版）
        这里使用简化的TF-IDF，因为只有单个文档
        """
        if not words:
            return []
        
        # 计算词频
        word_counts = Counter(words)
        total_words = len(words)
        
        # 计算IDF（简化：假设所有词在文档集合中的出现概率）
        # 这里使用平滑的逆文档频率
        keywords = []
        for word, count in word_counts.items():
            tf = count / total_words
            # 简化的IDF：使用词长度作为惩罚因子
            idf = 1 + math.log(len(word) / 2)
            score = tf * idf
            
            keywords.append({
                "word": word,
                "score": score,
                "count": count
            })
        
        # 按分数排序
        keywords.sort(key=lambda x: x["score"], reverse=True)
        
        return keywords[:top_n]
    
    def _frequency_keywords(self, words: List[str], top_n: int) -> List[Dict[str, Any]]:
        """基于词频的关键词提取"""
        if not words:
            return []
        
        word_counts = Counter(words)
        total_words = len(words)
        
        keywords = []
        for word, count in word_counts.most_common(top_n):
            keywords.append({
                "word": word,
                "score": count / total_words,
                "count": count
            })
        
        return keywords
    
    def _textrank_keywords(self, text: str, top_n: int) -> List[Dict[str, Any]]:
        """使用TextRank提取关键词（基于spaCy）"""
        if not self.nlp:
            return self._tfidf_keywords(self._tokenize(text), top_n)
        
        doc = self.nlp(text)
        
        # 提取名词短语和重要词汇
        candidates = []
        for chunk in doc.noun_chunks:
            if not self._is_stopword(chunk.text):
                candidates.append(chunk.text)
        
        for token in doc:
            if (token.pos_ in ["NOUN", "PROPN", "VERB", "ADJ"] and
                not token.is_stop and
                not token.is_punct and
                len(token.text) >= self.config.KEYWORD_MIN_LENGTH):
                candidates.append(token.text)
        
        if not candidates:
            return self._tfidf_keywords(self._tokenize(text), top_n)
        
        # 统计词频
        word_counts = Counter(candidates)
        total = len(candidates)
        
        keywords = []
        for word, count in word_counts.most_common(top_n):
            keywords.append({
                "word": word,
                "score": count / total,
                "count": count
            })
        
        return keywords
    
    def _is_stopword(self, text: str) -> bool:
        """检查是否是停用词"""
        text_lower = text.lower().strip()
        return text_lower in self.STOP_WORDS or len(text_lower) < self.config.KEYWORD_MIN_LENGTH
    
    def generate_summary(
        self,
        text: str,
        max_sentences: Optional[int] = None,
        method: str = "textrank"
    ) -> Dict[str, Any]:
        """
        生成文本摘要
        
        Args:
            text: 输入文本
            max_sentences: 最大句子数
            method: 摘要方法，支持 "textrank", "lsa", "lead"
            
        Returns:
            摘要结果，包含:
            - summary: 摘要文本
            - sentences: 选中的句子列表
            - original_sentence_count: 原始句子数
            - summary_sentence_count: 摘要句子数
        """
        if max_sentences is None:
            max_sentences = self.config.SUMMARY_MAX_SENTENCES
        
        # 分句
        sentences = self._split_sentences(text)
        
        if not sentences:
            return {
                "summary": "",
                "sentences": [],
                "original_sentence_count": 0,
                "summary_sentence_count": 0
            }
        
        if len(sentences) <= max_sentences:
            return {
                "summary": text,
                "sentences": sentences,
                "original_sentence_count": len(sentences),
                "summary_sentence_count": len(sentences)
            }
        
        # 选择摘要方法
        if method == "textrank" and self.nlp:
            selected_indices = self._textrank_summary(sentences, max_sentences)
        elif method == "lsa":
            selected_indices = self._lsa_summary(sentences, max_sentences)
        else:
            # Lead方法：选择前N句
            selected_indices = list(range(min(max_sentences, len(sentences))))
        
        # 按原始顺序排序
        selected_indices.sort()
        
        selected_sentences = [sentences[i] for i in selected_indices]
        summary = " ".join(selected_sentences)
        
        return {
            "summary": summary,
            "sentences": selected_sentences,
            "original_sentence_count": len(sentences),
            "summary_sentence_count": len(selected_sentences)
        }
    
    def _split_sentences(self, text: str) -> List[str]:
        """
        分句
        
        Args:
            text: 输入文本
            
        Returns:
            句子列表
        """
        if not text:
            return []
        
        if self.nlp:
            # 使用spaCy分句
            doc = self.nlp(text)
            sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            return sentences
        else:
            # 基础分句
            # 中文：按。！？；分句
            # 英文：按.!?;分句
            pattern = r'([。！？；.!?;])'
            parts = re.split(pattern, text)
            
            sentences = []
            for i in range(0, len(parts) - 1, 2):
                sentence = parts[i] + parts[i + 1]
                if sentence.strip():
                    sentences.append(sentence.strip())
            
            # 处理最后一部分（如果没有结束标点）
            if len(parts) % 2 == 1 and parts[-1].strip():
                sentences.append(parts[-1].strip())
            
            return sentences
    
    def _textrank_summary(self, sentences: List[str], max_sentences: int) -> List[int]:
        """
        使用TextRank进行摘要
        基于句子相似度的PageRank算法
        """
        n = len(sentences)
        
        # 构建相似度矩阵
        similarity_matrix = [[0.0] * n for _ in range(n)]
        
        for i in range(n):
            for j in range(i + 1, n):
                sim = self._sentence_similarity(sentences[i], sentences[j])
                similarity_matrix[i][j] = sim
                similarity_matrix[j][i] = sim
        
        # PageRank算法
        scores = [1.0] * n
        damping = 0.85
        iterations = 20
        
        for _ in range(iterations):
            new_scores = [0.0] * n
            for i in range(n):
                sum_score = 0.0
                for j in range(n):
                    if i != j and sum(similarity_matrix[j]) > 0:
                        sum_score += similarity_matrix[j][i] / sum(similarity_matrix[j]) * scores[j]
                new_scores[i] = (1 - damping) + damping * sum_score
            scores = new_scores
        
        # 选择分数最高的句子
        scored_indices = list(range(n))
        scored_indices.sort(key=lambda i: scores[i], reverse=True)
        
        return scored_indices[:max_sentences]
    
    def _sentence_similarity(self, sent1: str, sent2: str) -> float:
        """计算两个句子的相似度（基于词重叠）"""
        words1 = set(self._tokenize(sent1))
        words2 = set(self._tokenize(sent2))
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1 & words2
        union = words1 | words2
        
        return len(intersection) / len(union)
    
    def _lsa_summary(self, sentences: List[str], max_sentences: int) -> List[int]:
        """
        基于LSA（潜在语义分析）的摘要
        简化实现：选择包含最多关键词的句子
        """
        # 提取所有词
        all_words = []
        for sent in sentences:
            all_words.extend(self._tokenize(sent))
        
        # 计算关键词
        keywords = self._tfidf_keywords(all_words, top_n=50)
        keyword_set = set(kw["word"] for kw in keywords)
        
        # 计算每个句子的关键词得分
        scores = []
        for i, sent in enumerate(sentences):
            words = self._tokenize(sent)
            keyword_count = sum(1 for w in words if w in keyword_set)
            scores.append((i, keyword_count))
        
        # 按得分排序
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return [i for i, _ in scores[:max_sentences]]
    
    def extract_key_topics(
        self,
        segments: List[Dict[str, Any]],
        num_topics: int = 5
    ) -> List[Dict[str, Any]]:
        """
        从对话分段中提取关键议题
        
        Args:
            segments: 对话分段列表
            num_topics: 主题数量
            
        Returns:
            关键议题列表
        """
        if not segments:
            return []
        
        # 收集所有文本
        all_text = " ".join(seg.get("text", "") for seg in segments)
        
        # 提取关键词
        keywords = self.extract_keywords(all_text, top_n=num_topics * 3)
        
        # 简单的主题聚类（基于关键词共现）
        # 这里实现简化版：将关键词分组为主题
        topics = []
        
        # 计算每个关键词的上下文
        keyword_contexts = defaultdict(list)
        for i, seg in enumerate(segments):
            text = seg.get("text", "")
            words = self._tokenize(text)
            for kw in keywords:
                if kw["word"] in words:
                    # 记录这个关键词出现在哪些分段中
                    keyword_contexts[kw["word"]].append(i)
        
        # 简单的聚类：将共享上下文的关键词归为一组
        used_keywords = set()
        topic_id = 0
        
        for kw in keywords:
            if kw["word"] in used_keywords:
                continue
            
            # 找到与这个关键词共享上下文的其他关键词
            topic_keywords = [kw]
            used_keywords.add(kw["word"])
            
            for other_kw in keywords:
                if other_kw["word"] in used_keywords:
                    continue
                
                # 检查是否共享上下文
                kw_contexts = set(keyword_contexts.get(kw["word"], []))
                other_contexts = set(keyword_contexts.get(other_kw["word"], []))
                
                if kw_contexts & other_contexts:
                    topic_keywords.append(other_kw)
                    used_keywords.add(other_kw["word"])
            
            if topic_keywords:
                # 找到包含这些关键词的分段
                related_segments = []
                for i, seg in enumerate(segments):
                    text = seg.get("text", "")
                    for tk in topic_keywords:
                        if tk["word"] in text:
                            related_segments.append({
                                "segment_index": i,
                                "speaker": seg.get("speaker"),
                                "text": text,
                                "start": seg.get("start"),
                                "end": seg.get("end")
                            })
                            break
                
                topics.append({
                    "topic_id": topic_id,
                    "keywords": [{"word": tk["word"], "score": tk["score"]} for tk in topic_keywords],
                    "related_segments": related_segments[:5],  # 只显示前5个相关分段
                    "segment_count": len(related_segments)
                })
                topic_id += 1
            
            if topic_id >= num_topics:
                break
        
        return topics
