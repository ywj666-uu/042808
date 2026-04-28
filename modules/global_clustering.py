import os
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass
from enum import Enum
from collections import defaultdict

import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class ClusteringAlgorithm(Enum):
    """聚类算法枚举"""
    KMEANS = "kmeans"
    AGGLOMERATIVE = "agglomerative"
    DBSCAN = "dbscan"
    SPECTRAL = "spectral"


class ClusterMethod(Enum):
    """聚类方法（用于自动确定说话人数量）"""
    ELBOW = "elbow"
    SILHOUETTE = "silhouette"
    GAP_STATISTIC = "gap_statistic"


@dataclass
class ClusterResult:
    """聚类结果数据结构"""
    labels: np.ndarray  # 每个样本的聚类标签
    centers: np.ndarray  # 聚类中心
    num_clusters: int  # 聚类数量
    algorithm: str  # 使用的算法
    metrics: Dict[str, float] = None  # 评估指标
    speaker_mapping: Dict[int, str] = None  # 聚类标签到说话人名称的映射


class GlobalSpeakerClustering:
    """
    全局说话人聚类引擎
    
    核心功能：
    1. 多种聚类算法支持（K-Means、层次聚类、DBSCAN、谱聚类）
    2. 自动确定说话人数量（Elbow方法、轮廓系数、Gap统计量）
    3. 上下文关联平滑（相邻时间的说话人应该更可能相同）
    4. 支持增量聚类（流式处理场景）
    """
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        
        # 聚类配置
        self.default_algorithm = ClusteringAlgorithm.AGGLOMERATIVE
        self.default_cluster_method = ClusterMethod.SILHOUETTE
        
        # 上下文平滑配置
        self.enable_context_smoothing = True
        self.context_weight = 0.3  # 上下文权重（0-1）
        self.temporal_distance_factor = 0.1  # 时间距离因子
        
        # 说话人数量范围
        self.min_speakers = getattr(self.config, 'MIN_SPEAKERS', 2)
        self.max_speakers = getattr(self.config, 'MAX_SPEAKERS', 10)
        self.fixed_num_speakers = getattr(self.config, 'NUM_SPEAKERS', None)
    
    def cluster(
        self,
        embeddings: List[np.ndarray],
        timestamps: Optional[List[Tuple[float, float]]] = None,
        num_speakers: Optional[int] = None,
        algorithm: Optional[ClusteringAlgorithm] = None,
        auto_detect: bool = True
    ) -> ClusterResult:
        """
        执行全局说话人聚类
        
        Args:
            embeddings: 嵌入向量列表
            timestamps: 每个嵌入对应的时间戳列表 [(start, end), ...]
            num_speakers: 指定说话人数量，None则自动检测
            algorithm: 聚类算法
            auto_detect: 是否自动检测说话人数量
            
        Returns:
            ClusterResult对象
        """
        if not embeddings:
            raise ValueError("嵌入列表为空")
        
        # 转换为numpy数组
        X = np.array(embeddings)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        n_samples = X.shape[0]
        
        # 确定聚类数量
        if num_speakers is None:
            if self.fixed_num_speakers is not None:
                num_speakers = self.fixed_num_speakers
            elif auto_detect and n_samples > 1:
                num_speakers = self._detect_num_clusters(X, timestamps)
            else:
                # 默认值
                num_speakers = min(2, n_samples)
        
        # 限制范围
        num_speakers = max(1, min(num_speakers, n_samples))
        
        # 确定算法
        if algorithm is None:
            algorithm = self.default_algorithm
        
        # 应用上下文平滑（如果启用且有时间戳）
        if self.enable_context_smoothing and timestamps is not None and len(timestamps) == n_samples:
            X = self._apply_context_smoothing(X, timestamps)
        
        # 执行聚类
        if algorithm == ClusteringAlgorithm.KMEANS:
            labels, centers = self._kmeans_clustering(X, num_speakers)
        elif algorithm == ClusteringAlgorithm.AGGLOMERATIVE:
            labels, centers = self._agglomerative_clustering(X, num_speakers)
        elif algorithm == ClusteringAlgorithm.DBSCAN:
            labels, centers = self._dbscan_clustering(X)
            # DBSCAN自动确定簇数量
            num_speakers = len(np.unique(labels[labels >= 0]))
        elif algorithm == ClusteringAlgorithm.SPECTRAL:
            labels, centers = self._spectral_clustering(X, num_speakers)
        else:
            # 默认使用层次聚类
            labels, centers = self._agglomerative_clustering(X, num_speakers)
        
        # 后处理：时间平滑
        if timestamps is not None and len(timestamps) == len(labels):
            labels = self._temporal_smoothing(labels, timestamps)
        
        # 计算评估指标
        metrics = {}
        if n_samples > num_speakers > 1:
            try:
                metrics["silhouette_score"] = self._silhouette_score(X, labels)
            except:
                metrics["silhouette_score"] = 0.0
        
        # 构建说话人映射
        speaker_mapping = {
            label: f"SPEAKER_{label:02d}"
            for label in np.unique(labels)
            if label >= 0  # 排除DBSCAN的噪声点（-1）
        }
        
        # 处理噪声点（DBSCAN中的-1）
        if -1 in labels:
            # 将噪声点分配给最近的簇
            if centers is not None and len(centers) > 0:
                noise_mask = labels == -1
                noise_indices = np.where(noise_mask)[0]
                
                for idx in noise_indices:
                    distances = np.linalg.norm(X[idx] - centers, axis=1)
                    nearest_cluster = np.argmin(distances)
                    labels[idx] = nearest_cluster
        
        return ClusterResult(
            labels=labels,
            centers=centers,
            num_clusters=num_speakers,
            algorithm=algorithm.value,
            metrics=metrics,
            speaker_mapping=speaker_mapping
        )
    
    def _detect_num_clusters(
        self,
        X: np.ndarray,
        timestamps: Optional[List[Tuple[float, float]]] = None,
        method: Optional[ClusterMethod] = None
    ) -> int:
        """
        自动检测聚类数量
        
        Args:
            X: 特征矩阵
            timestamps: 时间戳
            method: 检测方法
            
        Returns:
            检测到的聚类数量
        """
        n_samples = X.shape[0]
        
        # 样本太少，只能是1个簇
        if n_samples <= 2:
            return 1
        
        # 确定检测范围
        min_k = max(1, self.min_speakers)
        max_k = min(n_samples - 1, self.max_speakers)
        
        if min_k >= max_k:
            return min_k
        
        if method is None:
            method = self.default_cluster_method
        
        try:
            if method == ClusterMethod.SILHOUETTE:
                return self._silhouette_method(X, min_k, max_k)
            elif method == ClusterMethod.ELBOW:
                return self._elbow_method(X, min_k, max_k)
            elif method == ClusterMethod.GAP_STATISTIC:
                return self._gap_statistic_method(X, min_k, max_k)
            else:
                return self._silhouette_method(X, min_k, max_k)
        except Exception as e:
            print(f"自动检测聚类数量失败: {e}，使用默认值")
            return min(max(2, min_k), max_k)
    
    def _silhouette_method(self, X: np.ndarray, min_k: int, max_k: int) -> int:
        """
        使用轮廓系数法确定最佳聚类数量
        
        轮廓系数范围：[-1, 1]
        - 接近1：样本聚类效果好
        - 接近0：样本在两个簇边界
        - 接近-1：样本可能被错误聚类
        """
        best_k = min_k
        best_score = -1
        
        for k in range(min_k, max_k + 1):
            try:
                # 使用K-Means进行聚类
                labels, _ = self._kmeans_clustering(X, k)
                
                # 计算轮廓系数
                score = self._silhouette_score(X, labels)
                
                if score > best_score:
                    best_score = score
                    best_k = k
            except:
                continue
        
        print(f"轮廓系数法检测到最佳说话人数量: {best_k} (分数: {best_score:.4f})")
        return best_k
    
    def _silhouette_score(self, X: np.ndarray, labels: np.ndarray) -> float:
        """
        计算轮廓系数
        
        简化实现，避免依赖sklearn
        """
        n_samples = X.shape[0]
        unique_labels = np.unique(labels)
        
        if len(unique_labels) <= 1 or len(unique_labels) >= n_samples:
            return 0.0
        
        scores = []
        
        for i in range(n_samples):
            # 当前样本的簇
            current_label = labels[i]
            
            # 同一簇内的所有样本
            same_cluster_mask = labels == current_label
            same_cluster_indices = np.where(same_cluster_mask)[0]
            
            if len(same_cluster_indices) <= 1:
                # 簇内只有自己，轮廓系数为0
                scores.append(0.0)
                continue
            
            # a: 到同簇其他样本的平均距离
            a = np.mean([
                np.linalg.norm(X[i] - X[j])
                for j in same_cluster_indices
                if j != i
            ])
            
            # b: 到最近其他簇的平均距离的最小值
            min_b = float('inf')
            for other_label in unique_labels:
                if other_label == current_label:
                    continue
                
                other_cluster_mask = labels == other_label
                other_cluster_indices = np.where(other_cluster_mask)[0]
                
                if len(other_cluster_indices) == 0:
                    continue
                
                b = np.mean([
                    np.linalg.norm(X[i] - X[j])
                    for j in other_cluster_indices
                ])
                
                if b < min_b:
                    min_b = b
            
            if min_b == float('inf'):
                scores.append(0.0)
                continue
            
            # 轮廓系数
            s = (min_b - a) / max(a, min_b)
            scores.append(s)
        
        return np.mean(scores) if scores else 0.0
    
    def _elbow_method(self, X: np.ndarray, min_k: int, max_k: int) -> int:
        """
        使用肘部法则确定最佳聚类数量
        
        通过观察inertia（簇内平方和）的下降曲线，
        找到"肘部"位置作为最佳聚类数
        """
        inertias = []
        ks = list(range(min_k, max_k + 1))
        
        for k in ks:
            try:
                _, centers = self._kmeans_clustering(X, k)
                
                # 计算inertia
                inertia = 0.0
                for sample in X:
                    distances = np.linalg.norm(sample - centers, axis=1)
                    inertia += np.min(distances) ** 2
                
                inertias.append(inertia)
            except:
                inertias.append(float('inf'))
        
        # 找到肘部：寻找inertia下降速度变化最大的点
        if len(inertias) < 3:
            return min_k
        
        # 计算二阶差分
        deltas = np.diff(inertias)
        second_deltas = np.diff(deltas)
        
        if len(second_deltas) == 0:
            return min_k
        
        # 二阶差分最大的位置就是肘部
        elbow_index = np.argmax(second_deltas) + 2  # +2因为两次差分
        
        best_k = ks[elbow_index] if elbow_index < len(ks) else min_k
        
        print(f"肘部法则检测到最佳说话人数量: {best_k}")
        return best_k
    
    def _gap_statistic_method(self, X: np.ndarray, min_k: int, max_k: int) -> int:
        """
        使用Gap统计量确定最佳聚类数量
        
        Gap统计量比较实际数据的inertia与参考分布（均匀分布）的inertia
        """
        n_samples, n_features = X.shape
        
        # 参考分布数量
        n_refs = 3
        
        gaps = []
        sks = []
        ks = list(range(min_k, max_k + 1))
        
        for k in ks:
            # 实际数据的log(inertia)
            try:
                _, centers = self._kmeans_clustering(X, k)
                inertia_actual = self._compute_inertia(X, centers)
                log_inertia_actual = np.log(inertia_actual + 1e-10)
            except:
                gaps.append(0.0)
                sks.append(0.0)
                continue
            
            # 参考分布的log(inertia)
            log_inertia_refs = []
            
            for _ in range(n_refs):
                # 生成均匀分布的参考数据
                X_ref = np.random.uniform(
                    low=np.min(X, axis=0),
                    high=np.max(X, axis=0),
                    size=(n_samples, n_features)
                )
                
                try:
                    _, centers_ref = self._kmeans_clustering(X_ref, k)
                    inertia_ref = self._compute_inertia(X_ref, centers_ref)
                    log_inertia_refs.append(np.log(inertia_ref + 1e-10))
                except:
                    continue
            
            if len(log_inertia_refs) == 0:
                gaps.append(0.0)
                sks.append(0.0)
                continue
            
            # 计算Gap统计量
            mean_log_ref = np.mean(log_inertia_refs)
            gap = mean_log_ref - log_inertia_actual
            
            # 计算标准误差
            std_log_ref = np.std(log_inertia_refs)
            sk = std_log_ref * np.sqrt(1 + 1 / n_refs)
            
            gaps.append(gap)
            sks.append(sk)
        
        # 找到第一个满足 Gap(k) >= Gap(k+1) - s_{k+1} 的k
        for i in range(len(gaps) - 1):
            if gaps[i] >= gaps[i + 1] - sks[i + 1]:
                best_k = ks[i]
                print(f"Gap统计量检测到最佳说话人数量: {best_k}")
                return best_k
        
        # 如果没有找到，返回最小k
        best_k = ks[0]
        print(f"Gap统计量检测到最佳说话人数量: {best_k}")
        return best_k
    
    def _compute_inertia(self, X: np.ndarray, centers: np.ndarray) -> float:
        """计算inertia（簇内平方和）"""
        inertia = 0.0
        for sample in X:
            distances = np.linalg.norm(sample - centers, axis=1)
            inertia += np.min(distances) ** 2
        return inertia
    
    def _kmeans_clustering(self, X: np.ndarray, n_clusters: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        K-Means聚类（简化实现）
        
        Args:
            X: 特征矩阵 (n_samples, n_features)
            n_clusters: 聚类数量
            
        Returns:
            (labels, centers): 标签和聚类中心
        """
        n_samples, n_features = X.shape
        
        # 1. 初始化中心（K-Means++风格）
        centers = np.zeros((n_clusters, n_features))
        
        # 随机选择第一个中心
        first_idx = np.random.choice(n_samples)
        centers[0] = X[first_idx]
        
        # 选择剩余中心
        for c in range(1, n_clusters):
            # 计算每个样本到最近中心的距离
            distances = np.min([
                np.linalg.norm(X - center, axis=1)
                for center in centers[:c]
            ], axis=0)
            
            # 按距离平方概率选择
            distances_sq = distances ** 2
            if np.sum(distances_sq) > 0:
                probabilities = distances_sq / np.sum(distances_sq)
            else:
                probabilities = np.ones(n_samples) / n_samples
            
            next_idx = np.random.choice(n_samples, p=probabilities)
            centers[c] = X[next_idx]
        
        # 2. 迭代优化
        max_iter = 100
        tol = 1e-4
        
        for _ in range(max_iter):
            # E步：分配样本到最近中心
            distances = np.array([
                np.linalg.norm(X - center, axis=1)
                for center in centers
            ]).T  # (n_samples, n_clusters)
            
            labels = np.argmin(distances, axis=1)
            
            # M步：更新中心
            new_centers = np.zeros_like(centers)
            for c in range(n_clusters):
                cluster_mask = labels == c
                if np.sum(cluster_mask) > 0:
                    new_centers[c] = np.mean(X[cluster_mask], axis=0)
                else:
                    # 如果簇为空，随机重新初始化
                    new_centers[c] = X[np.random.choice(n_samples)]
            
            # 检查收敛
            center_shift = np.linalg.norm(new_centers - centers)
            centers = new_centers
            
            if center_shift < tol:
                break
        
        return labels, centers
    
    def _agglomerative_clustering(self, X: np.ndarray, n_clusters: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        层次聚类（凝聚式）
        
        使用平均链接法（average linkage）
        """
        n_samples = X.shape[0]
        
        # 如果只有一个样本
        if n_samples == 1:
            return np.array([0]), X
        
        # 初始化：每个样本自己一个簇
        clusters = {i: [i] for i in range(n_samples)}
        labels = np.arange(n_samples)
        
        # 计算距离矩阵
        distance_matrix = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(i + 1, n_samples):
                dist = np.linalg.norm(X[i] - X[j])
                distance_matrix[i, j] = dist
                distance_matrix[j, i] = dist
        
        # 合并簇直到达到目标数量
        while len(clusters) > n_clusters:
            # 找到最近的两个簇
            min_dist = float('inf')
            merge_pair = (0, 1)
            
            cluster_ids = list(clusters.keys())
            
            for i in range(len(cluster_ids)):
                for j in range(i + 1, len(cluster_ids)):
                    c1, c2 = cluster_ids[i], cluster_ids[j]
                    
                    # 计算两个簇之间的平均距离
                    dist_sum = 0.0
                    count = 0
                    
                    for idx1 in clusters[c1]:
                        for idx2 in clusters[c2]:
                            dist_sum += distance_matrix[idx1, idx2]
                            count += 1
                    
                    if count > 0:
                        avg_dist = dist_sum / count
                        if avg_dist < min_dist:
                            min_dist = avg_dist
                            merge_pair = (c1, c2)
            
            # 合并两个簇
            c1, c2 = merge_pair
            clusters[c1].extend(clusters[c2])
            del clusters[c2]
        
        # 分配标签
        labels = np.zeros(n_samples, dtype=int)
        for cluster_idx, (_, sample_indices) in enumerate(clusters.items()):
            for idx in sample_indices:
                labels[idx] = cluster_idx
        
        # 计算中心
        centers = np.zeros((n_clusters, X.shape[1]))
        for cluster_idx, (_, sample_indices) in enumerate(clusters.items()):
            centers[cluster_idx] = np.mean(X[sample_indices], axis=0)
        
        return labels, centers
    
    def _dbscan_clustering(self, X: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        DBSCAN聚类（简化实现）
        
        优点：
        - 不需要预先指定聚类数量
        - 可以发现任意形状的簇
        - 可以检测噪声点
        
        Returns:
            (labels, centers): 标签（-1表示噪声）和聚类中心
        """
        n_samples = X.shape[0]
        
        # 参数
        eps = 0.5  # 邻域半径（需要根据数据调整）
        min_samples = 2  # 核心点所需的最小样本数
        
        # 计算距离矩阵
        distance_matrix = np.array([
            np.linalg.norm(X - X[i], axis=1)
            for i in range(n_samples)
        ])
        
        # 找出核心点
        core_samples = np.where(
            np.sum(distance_matrix <= eps, axis=1) >= min_samples
        )[0]
        core_set = set(core_samples)
        
        # 初始化标签（-1表示未访问/噪声）
        labels = -np.ones(n_samples, dtype=int)
        current_cluster = 0
        
        # 访问过的样本
        visited = set()
        
        def get_neighbors(i: int) -> np.ndarray:
            """获取邻域内的样本"""
            return np.where(distance_matrix[i] <= eps)[0]
        
        for i in range(n_samples):
            if i in visited:
                continue
            
            visited.add(i)
            
            # 如果不是核心点，暂时标记为噪声
            if i not in core_set:
                continue
            
            # 开始一个新簇
            cluster_members = set()
            queue = [i]
            
            while queue:
                current = queue.pop(0)
                
                if current in cluster_members:
                    continue
                
                cluster_members.add(current)
                labels[current] = current_cluster
                
                # 如果是核心点，扩展邻域
                if current in core_set:
                    neighbors = get_neighbors(current)
                    for neighbor in neighbors:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            if neighbor in core_set:
                                queue.append(neighbor)
                            # 边界点也加入簇
                            if neighbor not in cluster_members:
                                cluster_members.add(neighbor)
                                labels[neighbor] = current_cluster
            
            current_cluster += 1
        
        # 计算聚类中心（忽略噪声点）
        centers = None
        unique_labels = np.unique(labels[labels >= 0])
        if len(unique_labels) > 0:
            centers = np.zeros((len(unique_labels), X.shape[1]))
            for idx, label in enumerate(unique_labels):
                cluster_mask = labels == label
                if np.sum(cluster_mask) > 0:
                    centers[idx] = np.mean(X[cluster_mask], axis=0)
        
        return labels, centers
    
    def _spectral_clustering(self, X: np.ndarray, n_clusters: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        谱聚类（简化实现）
        
        适合非球形簇的数据
        """
        n_samples = X.shape[0]
        
        # 1. 构建相似度矩阵（使用高斯核）
        sigma = np.mean([
            np.linalg.norm(X[i] - X[j])
            for i in range(n_samples)
            for j in range(i + 1, n_samples)
        ]) if n_samples > 1 else 1.0
        
        similarity = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                dist = np.linalg.norm(X[i] - X[j])
                similarity[i, j] = np.exp(-dist ** 2 / (2 * sigma ** 2))
        
        # 2. 构建拉普拉斯矩阵
        degree = np.diag(np.sum(similarity, axis=1))
        laplacian = degree - similarity
        
        # 归一化拉普拉斯
        degree_inv_sqrt = np.diag(1.0 / np.sqrt(np.sum(similarity, axis=1) + 1e-10))
        normalized_laplacian = degree_inv_sqrt @ laplacian @ degree_inv_sqrt
        
        # 3. 特征值分解
        eigenvalues, eigenvectors = np.linalg.eigh(normalized_laplacian)
        
        # 取前k个最小的非零特征值对应的特征向量
        indices = np.argsort(eigenvalues)[:n_clusters]
        U = eigenvectors[:, indices]
        
        # 4. 对特征向量进行K-Means聚类
        # 归一化行
        U_normalized = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-10)
        
        labels, centers = self._kmeans_clustering(U_normalized, n_clusters)
        
        # 计算原始空间的中心
        original_centers = np.zeros((n_clusters, X.shape[1]))
        for c in range(n_clusters):
            cluster_mask = labels == c
            if np.sum(cluster_mask) > 0:
                original_centers[c] = np.mean(X[cluster_mask], axis=0)
        
        return labels, original_centers
    
    def _apply_context_smoothing(
        self,
        X: np.ndarray,
        timestamps: List[Tuple[float, float]]
    ) -> np.ndarray:
        """
        应用上下文平滑
        
        原理：相邻时间的语音片段更可能来自同一个说话人
        通过加权平均相邻的嵌入向量来实现平滑
        
        Args:
            X: 特征矩阵
            timestamps: 时间戳列表
            
        Returns:
            平滑后的特征矩阵
        """
        n_samples = X.shape[0]
        if n_samples <= 1:
            return X
        
        X_smoothed = X.copy()
        
        # 计算每个样本的中心点时间
        center_times = np.array([
            (start + end) / 2 for start, end in timestamps
        ])
        
        # 对每个样本，考虑时间上接近的邻居
        for i in range(n_samples):
            # 计算时间距离
            time_distances = np.abs(center_times - center_times[i])
            
            # 选择时间上最近的K个邻居
            k = min(5, n_samples - 1)
            neighbor_indices = np.argsort(time_distances)[1:k+1]  # 排除自己
            
            # 计算权重（时间越近权重越大）
            weights = np.exp(-time_distances[neighbor_indices] * self.temporal_distance_factor)
            weights = weights / np.sum(weights)  # 归一化
            
            # 加权平均
            weighted_sum = np.zeros(X.shape[1])
            for j, idx in enumerate(neighbor_indices):
                weighted_sum += weights[j] * X[idx]
            
            # 融合原始特征和平滑特征
            X_smoothed[i] = (1 - self.context_weight) * X[i] + self.context_weight * weighted_sum
        
        return X_smoothed
    
    def _temporal_smoothing(
        self,
        labels: np.ndarray,
        timestamps: List[Tuple[float, float]]
    ) -> np.ndarray:
        """
        时间平滑：修正孤立的错误标签
        
        原理：同一个说话人通常会连续发言
        如果某个标签与前后都不同，可能是错误的
        
        Args:
            labels: 原始标签
            timestamps: 时间戳
            
        Returns:
            平滑后的标签
        """
        n_samples = len(labels)
        if n_samples <= 2:
            return labels
        
        smoothed_labels = labels.copy()
        
        # 使用多数投票的窗口平滑
        window_size = 3  # 考虑前后各1个
        
        for i in range(n_samples):
            # 确定窗口范围
            start = max(0, i - window_size // 2)
            end = min(n_samples, i + window_size // 2 + 1)
            
            # 统计窗口内的标签
            window_labels = labels[start:end]
            
            # 找到出现次数最多的标签
            unique_labels, counts = np.unique(window_labels, return_counts=True)
            majority_label = unique_labels[np.argmax(counts)]
            
            # 如果当前标签与多数标签不同，且当前标签在窗口内只出现一次
            if labels[i] != majority_label and np.sum(window_labels == labels[i]) == 1:
                smoothed_labels[i] = majority_label
        
        return smoothed_labels
    
    def incremental_cluster(
        self,
        existing_result: ClusterResult,
        new_embeddings: List[np.ndarray],
        new_timestamps: Optional[List[Tuple[float, float]]] = None
    ) -> ClusterResult:
        """
        增量聚类（用于流式处理场景）
        
        Args:
            existing_result: 已有聚类结果
            new_embeddings: 新的嵌入向量
            new_timestamps: 新的时间戳
            
        Returns:
            更新后的聚类结果
        """
        if existing_result.centers is None:
            # 没有现有结果，执行普通聚类
            return self.cluster(new_embeddings, new_timestamps)
        
        X_new = np.array(new_embeddings)
        
        # 将新样本分配给最近的簇
        distances = np.array([
            np.linalg.norm(X_new - center, axis=1)
            for center in existing_result.centers
        ]).T
        
        new_labels = np.argmin(distances, axis=1)
        
        # 检查是否需要创建新簇
        # 如果新样本与所有现有中心的距离都很大，可能是新说话人
        min_distances = np.min(distances, axis=1)
        distance_threshold = np.mean([
            np.linalg.norm(existing_result.centers[i] - existing_result.centers[j])
            for i in range(len(existing_result.centers))
            for j in range(i + 1, len(existing_result.centers))
        ]) if len(existing_result.centers) > 1 else 1.0
        
        # 发现潜在的新簇
        potential_new_cluster = min_distances > distance_threshold * 1.5
        
        if np.any(potential_new_cluster):
            # 对距离远的样本执行单独聚类
            far_indices = np.where(potential_new_cluster)[0]
            far_embeddings = [new_embeddings[i] for i in far_indices]
            
            if len(far_embeddings) >= 2:
                # 尝试聚类这些远距离样本
                far_result = self.cluster(far_embeddings, auto_detect=True)
                
                # 更新标签
                for i, far_idx in enumerate(far_indices):
                    if far_result.labels[i] >= 0:
                        # 新簇标签 = 现有簇数量 + 新簇索引
                        new_labels[far_idx] = len(existing_result.centers) + far_result.labels[i]
        
        # 合并现有标签和新标签
        all_labels = np.concatenate([existing_result.labels, new_labels])
        
        # 重新计算中心
        unique_labels = np.unique(all_labels)
        new_centers = np.zeros((len(unique_labels), existing_result.centers.shape[1]))
        
        all_embeddings = np.concatenate([
            # 注意：这里需要保存原始embeddings，简化实现中可能需要额外处理
            # 为了简单，这里只使用现有中心和新样本
        ])
        
        # 简化：只更新标签，中心使用现有中心
        return ClusterResult(
            labels=all_labels,
            centers=existing_result.centers,
            num_clusters=len(unique_labels),
            algorithm=existing_result.algorithm,
            metrics=existing_result.metrics,
            speaker_mapping={
                label: f"SPEAKER_{label:02d}"
                for label in unique_labels
            }
        )
    
    def align_with_segments(
        self,
        cluster_result: ClusterResult,
        segments: List[Dict[str, Any]],
        chunk_indices: Optional[List[int]] = None
    ) -> List[Dict[str, Any]]:
        """
        将聚类结果与语音识别分段对齐
        
        Args:
            cluster_result: 聚类结果
            segments: 语音识别分段列表
            chunk_indices: 每个分段对应的块索引（用于映射）
            
        Returns:
            带有说话人标签的分段列表
        """
        aligned_segments = []
        
        # 构建映射：如果有chunk_indices
        if chunk_indices is not None and len(chunk_indices) == len(cluster_result.labels):
            # 需要处理更复杂的映射
            # 简化实现：假设一对一映射
            for i, seg in enumerate(segments):
                if i < len(cluster_result.labels):
                    label = cluster_result.labels[i]
                    speaker = cluster_result.speaker_mapping.get(label, f"SPEAKER_{label:02d}")
                else:
                    speaker = "UNKNOWN"
                
                aligned_seg = seg.copy()
                aligned_seg["speaker"] = speaker
                aligned_seg["speaker_label"] = int(label) if i < len(cluster_result.labels) else -1
                aligned_segments.append(aligned_seg)
        else:
            # 简化：每个聚类结果对应一个分段
            # 实际场景中可能需要更复杂的时间对齐
            for i, seg in enumerate(segments):
                # 使用时间戳进行匹配
                seg_start = seg.get("start", 0)
                seg_end = seg.get("end", 0)
                seg_mid = (seg_start + seg_end) / 2
                
                # 找到时间最接近的聚类标签
                # 这里简化处理，实际应该根据嵌入对应的时间戳
                if i < len(cluster_result.labels):
                    label = cluster_result.labels[i]
                else:
                    label = -1
                
                speaker = cluster_result.speaker_mapping.get(label, f"SPEAKER_{label:02d}") if label >= 0 else "UNKNOWN"
                
                aligned_seg = seg.copy()
                aligned_seg["speaker"] = speaker
                aligned_seg["speaker_label"] = int(label)
                aligned_segments.append(aligned_seg)
        
        return aligned_segments
