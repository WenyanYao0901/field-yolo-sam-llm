# -*- coding: utf-8 -*-
"""
田间图像 YOLO 实时检测模块。

角色定位（论文方案）:
    - 主模型：负责输出每个目标的位置、类别、置信度
    - SAM / LLM 不参与本模块线上推理
    - 验收指标（mAP 等）也以 YOLO 检测结果为准
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from src.utils.common import (
    ensure_dir,
    list_images,
    pick_device,
    relative_image_path,
    save_json,
    validate_inference_params,
)


def load_detector(weights: str = "yolo26s.pt", device: str = "") -> YOLO:
    """
    加载 YOLO 检测模型。

    参数:
        weights: 权重文件
            - yolo26s.pt：当前默认的官方预训练起点（首次自动下载）
            - 自训 best.pt：田间三类业务权重
            - 自训 best.pt：田间微调后的业务权重
        device: 设备字符串，空则自动选择
    """
    model = YOLO(weights)
    model.to(pick_device(device))
    return model


def detect_image(
    model: YOLO,
    image_path: str | Path,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
) -> list[dict[str, Any]]:
    """
    对单张田间图像做目标检测。

    参数:
        model: 已加载的 YOLO 模型
        image_path: 图像路径
        conf: 置信度阈值，低于此值的框会被过滤
        iou: NMS IoU 阈值，用于抑制重复框
        imgsz: 推理输入边长（方形缩放）

    返回:
        检测列表，每项包含：
            class_id / class_name / confidence / bbox_xyxy
    """
    return detect_images(model, [image_path], conf=conf, iou=iou, imgsz=imgsz)[0]


def _parse_result(result: Any, names: dict[int, str] | list[str]) -> list[dict[str, Any]]:
    """将单张 Ultralytics Result 转换为项目的结构化检测列表。"""
    detections: list[dict[str, Any]] = []
    if result.boxes is None:
        return detections
    for box in result.boxes:
        cls_id = int(box.cls.item())
        if isinstance(names, dict):
            class_name = names.get(cls_id, str(cls_id))
        else:
            class_name = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)
        detections.append(
            {
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": float(box.conf.item()),
                "bbox_xyxy": [float(x) for x in box.xyxy[0].tolist()],
            }
        )
    return detections


def detect_images(
    model: YOLO,
    image_paths: list[str | Path],
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
) -> list[list[dict[str, Any]]]:
    """Stream a batch through one predictor invocation while preserving order.

    ``stream=True`` keeps memory bounded for large field datasets, while a
    single call avoids rebuilding Ultralytics predictor state for every image.
    """
    if not image_paths:
        return []
    results = model.predict(
        source=[str(path) for path in image_paths],
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        stream=True,
        verbose=False,
    )
    names = model.names
    parsed = [_parse_result(result, names) for result in results]
    if len(parsed) != len(image_paths):
        raise RuntimeError(
            f"YOLO 返回结果数与输入不一致: {len(parsed)} != {len(image_paths)}"
        )
    return parsed


def draw_detections(
    image_path: str | Path,
    detections: list[dict[str, Any]],
    save_path: str | Path,
    *,
    image_bgr: np.ndarray | None = None,
) -> None:
    """
    将检测框与类别文字绘制到图像并保存。

    颜色约定:
        - 绿色：YOLO 原始框（refined_by=yolo）
        - 橙色：经 SAM 精炼后的框（refined_by=sam）
    """
    # Reuse decoded input without drawing into the caller's SAM image.
    img = image_bgr.copy() if image_bgr is not None else cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
        tag = det.get("refined_by", "yolo")
        label = f"{det['class_name']} {det['confidence']:.2f} [{tag}]"
        # BGR：绿=YOLO，橙=SAM
        color = (40, 180, 80) if tag == "yolo" else (40, 140, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img,
            label,
            (x1, max(20, y1 - 8)),  # 避免文字画出上边界
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    ensure_dir(Path(save_path).parent)
    if not cv2.imwrite(str(save_path), img):
        raise OSError(f"无法保存可视化图像: {save_path}")


def run_detect(
    source: str,
    weights: str = "yolo26s.pt",
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    device: str = "",
    save_dir: str = "runs/detect",
) -> list[dict[str, Any]]:
    """
    批量检测田间图像，并落盘可视化与 JSON。

    输出结构:
        save_dir/
          vis/               # 画框图像
          predictions.json   # 结构化检测结果
    """
    validate_inference_params(conf, iou, imgsz)
    images = list_images(source)
    if not images:
        raise FileNotFoundError(f"未找到图像: {source}")

    # Validate input before loading a potentially large model.
    model = load_detector(weights=weights, device=device)
    out_dir = ensure_dir(save_dir)
    vis_dir = ensure_dir(out_dir / "vis")
    all_results: list[dict[str, Any]] = []

    batch_results = detect_images(model, images, conf=conf, iou=iou, imgsz=imgsz)
    for img_path, dets in zip(images, batch_results, strict=True):
        rel_path = relative_image_path(img_path, source)
        draw_detections(img_path, dets, vis_dir / rel_path)
        all_results.append(
            {"image": str(img_path), "count": len(dets), "detections": dets}
        )
        print(f"[检测] {img_path.name}: {len(dets)} 个目标")

    save_json(all_results, out_dir / "predictions.json")
    print(f"结果已保存: {out_dir}")
    return all_results
