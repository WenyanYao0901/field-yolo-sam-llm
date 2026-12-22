from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from src.assist.sam_annotate import _mask_to_yolo_bbox, yolo_bbox_to_xyxy
from src.detect.infer import detect_images, draw_detections
from src.pipeline.run import run_pipeline
from src.utils.common import list_images, save_json, validate_inference_params


class RegressionTests(unittest.TestCase):
    def test_batch_detection_uses_one_streaming_predict_call(self):
        box = SimpleNamespace(
            cls=np.array([1]),
            conf=np.array([0.75]),
            xyxy=np.array([[1.0, 2.0, 10.0, 12.0]]),
        )

        class FakeModel:
            names = ["maize", "weed"]

            def __init__(self):
                self.calls = []

            def predict(self, **kwargs):
                self.calls.append(kwargs)
                return iter(
                    [SimpleNamespace(boxes=[box]), SimpleNamespace(boxes=None)]
                )

        model = FakeModel()
        results = detect_images(model, ["a.jpg", "b.jpg"], imgsz=320)
        self.assertEqual(len(model.calls), 1)
        self.assertTrue(model.calls[0]["stream"])
        self.assertEqual(model.calls[0]["source"], ["a.jpg", "b.jpg"])
        self.assertEqual(results[0][0]["class_name"], "weed")
        self.assertEqual(results[1], [])

    def test_batch_detection_rejects_result_count_mismatch(self):
        model = SimpleNamespace(
            names={},
            predict=lambda **_: iter([SimpleNamespace(boxes=None)]),
        )
        with self.assertRaisesRegex(RuntimeError, "结果数与输入不一致"):
            detect_images(model, ["a.jpg", "b.jpg"])

    def test_mask_bounds_cover_pixel_edges(self):
        for bounds in [(0, 0, 10, 8), (2, 3, 8, 7), (0, 0, 2, 2)]:
            with self.subTest(bounds=bounds):
                x1, y1, x2, y2 = bounds
                mask = np.zeros((8, 10), dtype=np.uint8)
                mask[y1:y2, x1:x2] = 1
                box = _mask_to_yolo_bbox(mask, 10, 8)
                np.testing.assert_allclose(yolo_bbox_to_xyxy(box, 10, 8), bounds)

    def test_empty_and_tiny_masks_are_ignored(self):
        mask = np.zeros((8, 10), dtype=np.uint8)
        self.assertIsNone(_mask_to_yolo_bbox(mask, 10, 8))
        mask[0, 0] = 1
        self.assertIsNone(_mask_to_yolo_bbox(mask, 10, 8))
        with self.assertRaises(ValueError):
            _mask_to_yolo_bbox(mask, 20, 8)

    def test_json_failure_preserves_previous_result_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.json'
            save_json({'valid': '中文'}, path)
            for invalid in [{'unsupported': object()}, {'score': float('nan')}]:
                with self.assertRaises((TypeError, ValueError)):
                    save_json(invalid, path)
                self.assertEqual(json.loads(path.read_text()), {'valid': '中文'})
                self.assertEqual(list(Path(tmp).iterdir()), [path])
            save_json({'updated': True}, path)
            self.assertEqual(json.loads(path.read_text()), {'updated': True})

    def test_image_named_directory_is_not_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'not_an_image.jpg').mkdir()
            image = Path(tmp) / 'real.PNG'
            image.touch()
            self.assertEqual(list_images(tmp), [image])

    def test_invalid_numeric_parameters_fail_early(self):
        for size in [True, 1.5, float('nan'), float('inf'), 0]:
            with self.assertRaises(ValueError):
                validate_inference_params(0.25, 0.45, size)
        for threshold in [float('nan'), float('inf'), -1]:
            with self.assertRaises(ValueError):
                validate_inference_params(0.25, 0.45, 640, hard_score_thresh=threshold)

    def test_draw_reuses_pixels_without_mutating_input(self):
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        det = {'class_name': 'crop', 'confidence': 0.9, 'bbox_xyxy': [2, 2, 20, 20]}
        with tempfile.TemporaryDirectory() as tmp, patch('src.detect.infer.cv2.imread') as read:
            output = Path(tmp) / 'vis.png'
            draw_detections('unused.png', [det], output, image_bgr=image)
            read.assert_not_called()
            self.assertTrue(output.is_file())
            self.assertFalse(image.any())
        with tempfile.TemporaryDirectory() as tmp, patch('src.detect.infer.cv2.imwrite', return_value=False):
            with self.assertRaisesRegex(OSError, '无法保存'):
                draw_detections('unused.png', [], Path(tmp) / 'vis.png', image_bgr=image)

    def test_pipeline_reuses_image_and_preserves_nested_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'images'
            image_path = source / 'plot_a' / 'frame.png'
            image_path.parent.mkdir(parents=True)
            cv2.imwrite(str(image_path), np.zeros((40, 40, 3), dtype=np.uint8))
            output = Path(tmp) / 'results'
            det = {'class_id': 0, 'class_name': 'crop', 'confidence': 0.9,
                   'bbox_xyxy': [2, 2, 20, 20]}
            with patch('src.pipeline.run.load_detector'), \
                 patch('src.pipeline.run.detect_images', return_value=[[det]]) as batch, \
                 patch('src.pipeline.run.load_sam') as sam, \
                 patch('src.pipeline.run.review_with_llm') as llm, \
                 patch('src.pipeline.run.cv2.imread', wraps=cv2.imread) as read:
                summary = run_pipeline(str(source), save_dir=str(output), skip_sam=True, skip_llm=True)
            self.assertEqual(read.call_count, 1)
            batch.assert_called_once()
            sam.assert_not_called()
            llm.assert_not_called()
            self.assertEqual(summary['total_detections'], 1)
            self.assertTrue((output / 'vis/plot_a/frame.png').is_file())
            final = json.loads((output / 'final_results.json').read_text())
            self.assertEqual(final[0]['detections'][0]['bbox_xyxy'], det['bbox_xyxy'])


    def test_sam_refinement_encodes_once_and_detects_mask_write_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / 'frame.png'
            image = np.zeros((40, 40, 3), dtype=np.uint8)
            cv2.imwrite(str(image_path), image)
            det = {'class_id': 0, 'class_name': 'crop', 'confidence': 0.4,
                   'bbox_xyxy': [2, 2, 20, 20]}
            refined = {'bbox_xyxy': [3, 3, 19, 19], 'yolo_bbox': [0.275, 0.275, 0.4, 0.4],
                       'sam_score': 0.9, 'mask': np.ones((40, 40), dtype=np.uint8)}
            with patch('src.pipeline.run.load_detector'), \
                 patch('src.pipeline.run.detect_images', return_value=[[det, det]]), \
                 patch('src.pipeline.run.load_sam'), \
                 patch('src.pipeline.run.set_sam_image', return_value=(40, 40)) as encode, \
                 patch('src.pipeline.run.predict_box_prompt', return_value=refined) as predict:
                output = Path(tmp) / 'results'
                summary = run_pipeline(str(image_path), save_dir=str(output), skip_llm=True)
                encode.assert_called_once()
                self.assertEqual(predict.call_count, 2)
                self.assertEqual(summary['sam_refined_boxes'], 2)
                self.assertEqual(len((output / 'labels_sam/frame.txt').read_text().splitlines()), 2)
                final = json.loads((output / 'final_results.json').read_text())
                self.assertEqual(final[0]['detections'][0]['confidence'], 0.4)
                self.assertEqual(final[0]['detections'][0]['bbox_xyxy'], refined['bbox_xyxy'])
                with patch('src.pipeline.run.cv2.imwrite', return_value=False):
                    with self.assertRaisesRegex(OSError, '无法保存 SAM 掩膜'):
                        run_pipeline(str(image_path), save_dir=str(Path(tmp) / 'failed'), skip_llm=True)


if __name__ == '__main__':
    unittest.main()
