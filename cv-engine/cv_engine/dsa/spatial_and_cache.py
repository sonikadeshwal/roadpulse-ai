"""Data Structures & Algorithms (DSA) for the RoadPulse CV Inference Engine.

Implements:
1. LRUCache: O(1) get/put using a custom Doubly Linked List + Hash Map.
2. SeverityMaxHeap: Binary Max-Heap for O(log N) priority ranking of road distresses.
3. SpatialQuadTree: 2D QuadTree for spatial indexing and regional damage queries.
4. custom_nms: Vectorized Non-Maximum Suppression (NMS) from scratch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Generic, List, Optional, Tuple, TypeVar
import numpy as np

from cv_engine.domain.models import BoundingBox, Detection

K = TypeVar("K")
V = TypeVar("V")


class _DLLNode(Generic[K, V]):
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: K, value: V) -> None:
        self.key: K = key
        self.value: V = value
        self.prev: Optional[_DLLNode[K, V]] = None
        self.next: Optional[_DLLNode[K, V]] = None


class LRUCache(Generic[K, V]):
    """O(1) Least Recently Used (LRU) Cache backed by a Doubly Linked List + HashMap."""

    def __init__(self, capacity: int = 128) -> None:
        if capacity <= 0:
            raise ValueError("LRUCache capacity must be positive")
        self.capacity = capacity
        self._map: Dict[K, _DLLNode[K, V]] = {}
        # Sentinel head (most recent) and tail (least recent)
        self._head: _DLLNode[K, V] = _DLLNode(None, None)  # type: ignore[arg-type]
        self._tail: _DLLNode[K, V] = _DLLNode(None, None)  # type: ignore[arg-type]
        self._head.next = self._tail
        self._tail.prev = self._head

    def _remove(self, node: _DLLNode[K, V]) -> None:
        prev_node = node.prev
        next_node = node.next
        if prev_node is not None:
            prev_node.next = next_node
        if next_node is not None:
            next_node.prev = prev_node

    def _insert_front(self, node: _DLLNode[K, V]) -> None:
        first = self._head.next
        node.prev = self._head
        node.next = first
        self._head.next = node
        if first is not None:
            first.prev = node

    def get(self, key: K) -> Optional[V]:
        node = self._map.get(key)
        if node is None:
            return None
        self._remove(node)
        self._insert_front(node)
        return node.value

    def put(self, key: K, value: V) -> None:
        if key in self._map:
            node = self._map[key]
            node.value = value
            self._remove(node)
            self._insert_front(node)
            return

        if len(self._map) >= self.capacity:
            lru = self._tail.prev
            if lru is not None and lru is not self._head:
                self._remove(lru)
                del self._map[lru.key]

        new_node = _DLLNode(key, value)
        self._map[key] = new_node
        self._insert_front(new_node)

    def __len__(self) -> int:
        return len(self._map)


class SeverityMaxHeap:
    """Binary Max-Heap for O(log N) insertion and O(1) peek of highest-priority distress."""

    def __init__(self) -> None:
        self._heap: List[Tuple[float, int, Detection]] = []
        self._counter = 0

    def push(self, detection: Detection) -> None:
        item = (detection.priority_score, self._counter, detection)
        self._counter += 1
        self._heap.append(item)
        self._sift_up(len(self._heap) - 1)

    def pop(self) -> Optional[Detection]:
        if not self._heap:
            return None
        top = self._heap[0][2]
        last = self._heap.pop()
        if self._heap:
            self._heap[0] = last
            self._sift_down(0)
        return top

    def peek(self) -> Optional[Detection]:
        return self._heap[0][2] if self._heap else None

    def top_k(self, k: int) -> List[Detection]:
        """Return top-k detections without mutating the heap."""
        clone = SeverityMaxHeap()
        clone._heap = list(self._heap)
        clone._counter = self._counter
        res: List[Detection] = []
        for _ in range(min(k, len(clone._heap))):
            item = clone.pop()
            if item is not None:
                res.append(item)
        return res

    def _sift_up(self, idx: int) -> None:
        while idx > 0:
            parent = (idx - 1) // 2
            if self._heap[idx][0] > self._heap[parent][0]:
                self._heap[idx], self._heap[parent] = self._heap[parent], self._heap[idx]
                idx = parent
            else:
                break

    def _sift_down(self, idx: int) -> None:
        n = len(self._heap)
        while True:
            largest = idx
            left = 2 * idx + 1
            right = 2 * idx + 2
            if left < n and self._heap[left][0] > self._heap[largest][0]:
                largest = left
            if right < n and self._heap[right][0] > self._heap[largest][0]:
                largest = right
            if largest != idx:
                self._heap[idx], self._heap[largest] = self._heap[largest], self._heap[idx]
                idx = largest
            else:
                break

    def __len__(self) -> int:
        return len(self._heap)


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h

    def intersects(self, other: Rect) -> bool:
        return not (
            other.x > self.x + self.w
            or other.x + other.w < self.x
            or other.y > self.y + self.h
            or other.y + other.h < self.y
        )


class SpatialQuadTree:
    """2D QuadTree for spatial indexing and hotspot querying of road damage detections."""

    def __init__(self, boundary: Rect, capacity: int = 4, max_depth: int = 8, depth: int = 0) -> None:
        self.boundary = boundary
        self.capacity = capacity
        self.max_depth = max_depth
        self.depth = depth
        self.points: List[Tuple[float, float, Detection]] = []
        self.divided = False
        self.nw: Optional[SpatialQuadTree] = None
        self.ne: Optional[SpatialQuadTree] = None
        self.sw: Optional[SpatialQuadTree] = None
        self.se: Optional[SpatialQuadTree] = None

    def _subdivide(self) -> None:
        x, y, w, h = self.boundary.x, self.boundary.y, self.boundary.w / 2.0, self.boundary.h / 2.0
        next_depth = self.depth + 1
        self.nw = SpatialQuadTree(Rect(x, y, w, h), self.capacity, self.max_depth, next_depth)
        self.ne = SpatialQuadTree(Rect(x + w, y, w, h), self.capacity, self.max_depth, next_depth)
        self.sw = SpatialQuadTree(Rect(x, y + h, w, h), self.capacity, self.max_depth, next_depth)
        self.se = SpatialQuadTree(Rect(x + w, y + h, w, h), self.capacity, self.max_depth, next_depth)
        self.divided = True

    def insert(self, detection: Detection) -> bool:
        cx, cy = detection.bbox.center
        if not self.boundary.contains(cx, cy):
            return False

        if len(self.points) < self.capacity or self.depth >= self.max_depth:
            self.points.append((cx, cy, detection))
            return True

        if not self.divided:
            self._subdivide()

        return (
            (self.nw is not None and self.nw.insert(detection))
            or (self.ne is not None and self.ne.insert(detection))
            or (self.sw is not None and self.sw.insert(detection))
            or (self.se is not None and self.se.insert(detection))
        )

    def query_range(self, range_rect: Rect) -> List[Detection]:
        found: List[Detection] = []
        if not self.boundary.intersects(range_rect):
            return found

        for cx, cy, det in self.points:
            if range_rect.contains(cx, cy):
                found.append(det)

        if self.divided:
            for child in (self.nw, self.ne, self.sw, self.se):
                if child is not None:
                    found.extend(child.query_range(range_rect))
        return found

    def count_populated_leaves(self) -> int:
        if not self.divided:
            return 1 if self.points else 0
        return sum(
            child.count_populated_leaves()
            for child in (self.nw, self.ne, self.sw, self.se)
            if child is not None
        )


def custom_nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> List[int]:
    """Non-Maximum Suppression (NMS) implemented from scratch in NumPy.

    Args:
        boxes: (N, 4) array of [x1, y1, x2, y2].
        scores: (N,) confidence scores.
        iou_threshold: IoU suppression threshold.

    Returns:
        Indices of kept bounding boxes sorted by descending score.
    """
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = scores.argsort()[::-1]
    keep: List[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h

        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep
