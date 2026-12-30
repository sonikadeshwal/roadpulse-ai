import numpy as np
from cv_engine.domain.models import BoundingBox, Detection, SeverityLevel
from cv_engine.dsa.spatial_and_cache import (
    LRUCache,
    Rect,
    SeverityMaxHeap,
    SpatialQuadTree,
    custom_nms,
)


def _det(x1: float, y1: float, x2: float, y2: float, prio: float, cid: int = 3) -> Detection:
    return Detection(
        class_id=cid,
        class_name="Pothole",
        confidence=0.9,
        bbox=BoundingBox(x1, y1, x2, y2),
        severity=SeverityLevel.HIGH,
        priority_score=prio,
    )


def test_lru_cache_eviction_and_promotion():
    cache = LRUCache[str, int](capacity=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # promotes "a", "b" is LRU
    cache.put("c", 3)           # evicts "b"
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3


def test_severity_max_heap_ordering():
    heap = SeverityMaxHeap()
    heap.push(_det(0, 0, 10, 10, 0.25))
    heap.push(_det(0, 0, 10, 10, 0.92))
    heap.push(_det(0, 0, 10, 10, 0.61))

    assert heap.peek().priority_score == 0.92
    top2 = heap.top_k(2)
    assert [d.priority_score for d in top2] == [0.92, 0.61]
    assert heap.pop().priority_score == 0.92
    assert heap.pop().priority_score == 0.61
    assert heap.pop().priority_score == 0.25
    assert heap.pop() is None


def test_spatial_quadtree_query():
    qtree = SpatialQuadTree(Rect(0, 0, 640, 640), capacity=2)
    d1 = _det(10, 10, 50, 50, 0.8)    # center (30, 30)
    d2 = _det(20, 20, 60, 60, 0.7)    # center (40, 40)
    d3 = _det(500, 500, 540, 540, 0.9)  # center (520, 520)

    assert qtree.insert(d1)
    assert qtree.insert(d2)
    assert qtree.insert(d3)

    top_left = qtree.query_range(Rect(0, 0, 100, 100))
    assert len(top_left) == 2
    bottom_right = qtree.query_range(Rect(450, 450, 190, 190))
    assert len(bottom_right) == 1


def test_custom_nms_suppresses_overlapping_boxes():
    boxes = np.array([
        [10.0, 10.0, 50.0, 50.0],
        [12.0, 12.0, 48.0, 48.0],  # high IoU with box 0
        [200.0, 200.0, 260.0, 260.0],
    ])
    scores = np.array([0.95, 0.80, 0.88])
    keep = custom_nms(boxes, scores, iou_threshold=0.45)
    assert keep == [0, 2]
