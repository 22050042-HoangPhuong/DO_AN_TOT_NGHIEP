import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "helmet_app"))

from core.traffic_signal import (  # noqa: E402
    TrafficSignalAnalyzer,
    crossed_stop_line,
    detect_red_signal,
    validate_traffic_config,
)
from core.rider_detector import detect_road_vehicles  # noqa: E402


CALIBRATION = {
    "signals": {
        "straight": [0.0, 0.0, 0.2, 0.2],
        "left_turn": [0.2, 0.0, 0.4, 0.2],
    },
    "direction_boundary": [[1.0, 0.0], [1.0, 1.0]],
    "lanes": [
        {
            "id": "straight_lane_1",
            "zone": [[0.0, 0.4], [0.24, 0.4], [0.24, 0.9], [0.0, 0.9]],
            "stop_line": [[0.0, 0.5], [0.24, 0.5]],
            "approach_point": [0.12, 0.8],
        },
        {
            "id": "straight_lane_2",
            "zone": [[0.25, 0.4], [0.49, 0.4], [0.49, 0.9], [0.25, 0.9]],
            "stop_line": [[0.25, 0.5], [0.49, 0.5]],
            "approach_point": [0.37, 0.8],
        },
        {
            "id": "motorcycle_lane",
            "zone": [[0.5, 0.4], [0.74, 0.4], [0.74, 0.9], [0.5, 0.9]],
            "stop_line": [[0.5, 0.5], [0.74, 0.5]],
            "approach_point": [0.62, 0.8],
        },
        {
            "id": "left_turn_lane",
            "zone": [[0.75, 0.4], [1.0, 0.4], [1.0, 0.9], [0.75, 0.9]],
            "stop_line": [[0.75, 0.5], [1.0, 0.5]],
            "approach_point": [0.87, 0.8],
        },
    ],
    "exit_zones": {
        "straight": [[0.0, 0.1], [0.7, 0.1], [0.7, 0.3], [0.0, 0.3]],
        "left_turn": [[0.71, 0.1], [1.0, 0.1], [1.0, 0.3], [0.71, 0.3]],
    },
}


def signal_frame(red_movement):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    if red_movement == "straight":
        frame[2:18, 2:18] = (0, 0, 255)
        frame[2:18, 22:38] = (0, 255, 0)
    else:
        frame[2:18, 2:18] = (0, 255, 0)
        frame[2:18, 22:38] = (0, 0, 255)
    return frame


class TrafficSignalTests(unittest.TestCase):
    def test_two_signal_rois_are_checked_independently(self):
        red_straight = signal_frame("straight")
        straight_roi = CALIBRATION["signals"]["straight"]
        left_roi = CALIBRATION["signals"]["left_turn"]

        self.assertTrue(detect_red_signal(red_straight, straight_roi)[0])
        self.assertFalse(detect_red_signal(red_straight, left_roi)[0])

    def test_calibration_requires_all_four_correctly_assigned_lanes(self):
        calibration = validate_traffic_config(CALIBRATION)
        self.assertEqual(len(calibration["lanes"]), 4)

        invalid = dict(CALIBRATION)
        invalid["lanes"] = CALIBRATION["lanes"][:-1]
        with self.assertRaisesRegex(ValueError, "left_turn_lane"):
            validate_traffic_config(invalid)

    def test_direction_boundary_rejects_lanes_on_opposite_sides(self):
        calibration = dict(CALIBRATION)
        calibration["direction_boundary"] = [[0.5, 0.0], [0.5, 1.0]]

        with self.assertRaisesRegex(ValueError, "same side"):
            validate_traffic_config(calibration)

    def test_stop_line_crossing_requires_movement_from_approach_side(self):
        calibration = validate_traffic_config(CALIBRATION)
        lane = calibration["lanes"][0]

        self.assertTrue(crossed_stop_line((0.12, 0.7), (0.12, 0.4), lane))
        self.assertFalse(crossed_stop_line((0.12, 0.4), (0.12, 0.7), lane))
        self.assertFalse(crossed_stop_line((0.4, 0.7), (0.4, 0.3), lane))

    def test_large_vehicle_crossing_uses_a_pixel_tolerance(self):
        lane = validate_traffic_config(CALIBRATION)["lanes"][0]

        self.assertFalse(crossed_stop_line(
            (0.12, 0.55), (0.12, 0.49), lane,
            frame_width=100, frame_height=100, margin_px=24,
        ))
        self.assertTrue(crossed_stop_line(
            (0.12, 0.55), (0.12, 0.25), lane,
            frame_width=100, frame_height=100, margin_px=24,
        ))

    def test_motorcycles_in_both_car_lanes_are_reported_immediately(self):
        frame = signal_frame("straight")
        for lane_id, x_center in (("straight_lane_1", 10), ("straight_lane_2", 37)):
            detections = [{"box": [x_center - 4, 50, x_center + 4, 70],
                           "name": "motorcycle", "conf": 0.9}]

            def fake_vehicle_detector(_frame):
                return detections

            with tempfile.TemporaryDirectory() as evidence_dir:
                analyzer = TrafficSignalAnalyzer(
                    "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                    vehicle_detector=fake_vehicle_detector,
                )
                analyzer.process(frame, 0, 0.0)
                self.assertEqual(len(analyzer.lane_events), 1)
                self.assertEqual(
                    analyzer.lane_events[0]["violation_type"],
                    "motorcycle_in_car_lane",
                )
                self.assertEqual(analyzer.lane_events[0]["lane_id"], lane_id)

    def test_car_in_motorcycle_lane_is_reported(self):
        frame = signal_frame("straight")

        def fake_vehicle_detector(_frame):
            return [{"box": [58, 50, 66, 70], "name": "car", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)
            self.assertEqual(len(analyzer.lane_events), 1)
            self.assertEqual(
                analyzer.lane_events[0]["violation_type"],
                "motor_vehicle_in_motorcycle_lane",
            )

    def test_partial_motorcycle_intrusion_into_car_lane_is_reported(self):
        frame = signal_frame("straight")

        def fake_vehicle_detector(_frame):
            return [{"box": [47, 60, 53, 70], "name": "motorcycle", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)

        self.assertEqual(len(analyzer.lane_events), 1)
        self.assertEqual(
            analyzer.lane_events[0]["violation_type"], "motorcycle_in_car_lane"
        )
        self.assertEqual(analyzer.lane_events[0]["lane_id"], "straight_lane_2")

    def test_car_near_motorcycle_lane_boundary_is_not_reported_from_box_overlap(self):
        frame = signal_frame("straight")

        def fake_vehicle_detector(_frame):
            return [{"box": [49, 60, 55, 70], "name": "car", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)

        self.assertEqual(analyzer.lane_events, [])

    def test_car_in_motorcycle_lane_is_reported_when_road_anchor_is_inside(self):
        frame = signal_frame("straight")

        def fake_vehicle_detector(_frame):
            return [{"box": [57, 60, 67, 70], "name": "car", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)

        self.assertEqual(len(analyzer.lane_events), 1)
        self.assertEqual(
            analyzer.lane_events[0]["violation_type"],
            "motor_vehicle_in_motorcycle_lane",
        )
        self.assertEqual(analyzer.lane_events[0]["lane_id"], "motorcycle_lane")

    def test_car_touching_left_turn_lane_is_not_assigned_to_it(self):
        frame = signal_frame("straight")

        def fake_vehicle_detector(_frame):
            return [{"box": [68, 60, 78, 70], "name": "car", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)

        track = analyzer.tracks[1]
        self.assertIsNone(track["source_lane_id"])
        self.assertEqual(analyzer.lane_events, [])

    def test_motorcycle_staying_in_its_designated_lane_is_not_reported(self):
        frame = signal_frame("straight")

        def fake_vehicle_detector(_frame):
            return [{"box": [58, 50, 66, 70], "name": "motorcycle", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)

        self.assertEqual(analyzer.lane_events, [])

    def test_motorcycles_in_left_turn_lane_are_also_reported(self):
        frame = signal_frame("straight")
        calibration = {
            **CALIBRATION,
            "lanes": [dict(lane) for lane in CALIBRATION["lanes"]],
        }
        left_turn_lane = next(
            lane for lane in calibration["lanes"]
            if lane["id"] == "left_turn_lane"
        )
        left_turn_lane["zone"] = [
            [0.76, 0.4], [0.99, 0.4], [0.99, 0.9], [0.76, 0.9]
        ]

        def fake_vehicle_detector(_frame):
            return [{"box": [80, 60, 90, 70], "name": "motorcycle", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", calibration, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)

        self.assertEqual(len(analyzer.lane_events), 1)
        self.assertEqual(
            analyzer.lane_events[0]["violation_type"], "motorcycle_in_car_lane"
        )
        self.assertEqual(analyzer.lane_events[0]["lane_id"], "left_turn_lane")

    def test_truck_in_adjacent_car_lane_is_not_reported_from_box_width(self):
        frame = signal_frame("straight")

        def fake_vehicle_detector(_frame):
            return [{"box": [26, 60, 62, 70], "name": "truck", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)

        self.assertEqual(analyzer.lane_events, [])

    def test_truck_with_road_anchor_in_motorcycle_lane_is_reported(self):
        frame = signal_frame("straight")

        def fake_vehicle_detector(_frame):
            return [{"box": [58, 50, 66, 70], "name": "truck", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)

        self.assertEqual(len(analyzer.lane_events), 1)
        self.assertEqual(
            analyzer.lane_events[0]["violation_type"],
            "motor_vehicle_in_motorcycle_lane",
        )

    def test_large_box_width_does_not_match_a_distant_vehicle(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=lambda _frame: [],
            )
            analyzer.tracks[1] = {
                "box": [0, 0, 400, 100],
                "center": (200, 50),
                "vehicle": "truck",
                "source_lane_id": None,
                "crossed_stop_line": False,
            }

            match = analyzer._match_track(
                [350, 0, 750, 100], (550, 50), {1}, "truck",
                (550, 100), 1000, 800, 1.0,
            )

        self.assertIsNone(match)

    def test_fast_small_motorcycle_remains_on_the_same_track(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=lambda _frame: [],
            )
            analyzer.tracks[1] = {
                "box": [50, 60, 58, 80],
                "center": (54, 70),
                "vehicle": "motorcycle",
                "source_lane_id": None,
                "crossed_stop_line": False,
            }

            match = analyzer._match_track(
                [50, 20, 58, 40], (54, 30), {1}, "motorcycle",
                (54, 40), 100, 100, 0.16,
            )

        self.assertEqual(match, 1)

    def test_tracker_does_not_merge_nearby_different_vehicle_classes(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=lambda _frame: [],
            )
            analyzer.tracks[1] = {
                "box": [0, 0, 20, 20],
                "center": (10, 10),
                "vehicle": "truck",
                "source_lane_id": None,
                "crossed_stop_line": False,
            }

            match = analyzer._match_track(
                [15, 0, 35, 20], (25, 10), {1}, "car",
                (25, 20), 100, 100, 1.0,
            )

        self.assertIsNone(match)

    def test_configured_confidence_is_passed_to_vehicle_detector(self):
        received_confidences = []

        def fake_vehicle_detector(_frame, conf, motorcycle_conf, imgsz):
            received_confidences.append((conf, motorcycle_conf, imgsz))
            return []

        with patch(
            "core.traffic_signal.detect_road_vehicles",
            side_effect=fake_vehicle_detector,
        ):
            with tempfile.TemporaryDirectory() as evidence_dir:
                analyzer = TrafficSignalAnalyzer(
                    "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                    confidence=0.3, motorcycle_confidence=0.15,
                    image_size=960,
                )
                analyzer.process(signal_frame("straight"), 0, 0.0)

        self.assertEqual(received_confidences, [(0.3, 0.15, 960)])

    def test_detector_uses_lower_motorcycle_threshold_at_higher_resolution(self):
        boxes = [
            SimpleNamespace(cls=[2], conf=[0.2], xyxy=[[1, 2, 3, 4]]),
            SimpleNamespace(cls=[3], conf=[0.2], xyxy=[[5, 6, 7, 8]]),
            SimpleNamespace(cls=[3], conf=[0.1], xyxy=[[9, 10, 11, 12]]),
        ]
        model = Mock()
        model.predict.return_value = [SimpleNamespace(boxes=boxes)]

        with patch("core.rider_detector.get_traffic_model", return_value=model):
            detections = detect_road_vehicles(
                np.zeros((100, 100, 3), dtype=np.uint8),
                conf=0.3,
                motorcycle_conf=0.15,
                imgsz=960,
            )

        self.assertEqual(detections, [{
            "box": [5.0, 6.0, 7.0, 8.0],
            "name": "motorcycle",
            "conf": 0.2,
        }])
        self.assertEqual(model.predict.call_args.kwargs["conf"], 0.15)
        self.assertEqual(model.predict.call_args.kwargs["imgsz"], 960)

    def test_annotation_keeps_violator_red_and_normal_vehicle_green(self):
        frame = signal_frame("straight")

        def fake_vehicle_detector(_frame):
            return [
                {"box": [30, 60, 40, 70], "name": "motorcycle", "conf": 0.95},
                {"box": [10, 60, 20, 70], "name": "car", "conf": 0.9},
            ]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)
            annotated = analyzer.annotate(frame)

        self.assertEqual(annotated[60, 30].tolist(), [0, 0, 255])
        self.assertEqual(annotated[60, 10].tolist(), [0, 180, 0])

    def test_opposing_direction_vehicle_is_ignored(self):
        frame = signal_frame("straight")

        def fake_vehicle_detector(_frame):
            return [{"box": [101, 50, 109, 70], "name": "car", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)

        self.assertEqual(analyzer.last_vehicles, [])
        self.assertEqual(analyzer.events, [])

    def test_tracked_vehicle_is_ignored_after_crossing_direction_boundary(self):
        calibration = dict(CALIBRATION)
        calibration["direction_boundary"] = [[0.0, 0.35], [1.0, 0.35]]
        boxes = [
            [5, 40, 15, 70],
            [5, 15, 15, 45],
            [5, -10, 15, 20],
        ]

        def fake_vehicle_detector(_frame):
            return [{"box": boxes.pop(0), "name": "motorcycle", "conf": 0.9}]

        frame = signal_frame("straight")
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", calibration, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            for frame_index in range(3):
                analyzer.process(frame, frame_index * 4, frame_index * 0.16)

        self.assertEqual(analyzer.events, [])
        self.assertEqual(analyzer.last_vehicles, [])

    def test_left_turn_lane_vehicle_exiting_straight_is_reported(self):
        boxes = [
            [75, 50, 95, 70],
            [75, 25, 95, 45],
            [60, 15, 80, 35],
            [40, 5, 60, 25],
        ]

        def fake_vehicle_detector(_frame):
            return [{"box": boxes.pop(0), "name": "car", "conf": 0.9}]

        frame = signal_frame("straight")
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            for frame_index in range(4):
                analyzer.process(frame, frame_index, frame_index / 25)
            self.assertEqual(len(analyzer.lane_events), 1)
            event = analyzer.lane_events[0]
            self.assertEqual(event["violation_type"], "straight_from_left_turn_lane")
            self.assertEqual(event["actual_movement"], "straight")

    def test_straight_lane_vehicle_exiting_left_is_reported(self):
        boxes = [
            [0, 50, 20, 70],
            [0, 25, 20, 45],
            [20, 15, 40, 35],
            [45, 5, 65, 25],
            [70, 5, 90, 25],
        ]

        def fake_vehicle_detector(_frame):
            return [{"box": boxes.pop(0), "name": "car", "conf": 0.9}]

        frame = signal_frame("straight")
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            for frame_index in range(5):
                analyzer.process(frame, frame_index, frame_index / 25)
            self.assertEqual(len(analyzer.lane_events), 1)
            event = analyzer.lane_events[0]
            self.assertEqual(event["violation_type"], "left_turn_from_straight_lane")
            self.assertEqual(event["actual_movement"], "left_turn")

    def _run_crossing(self, lane_id, red_movement):
        lane = next(lane for lane in CALIBRATION["lanes"] if lane["id"] == lane_id)
        x_center = {"straight_lane_1": 10, "left_turn_lane": 85}[lane_id]
        detections = [
            [{"box": [x_center - 5, 40, x_center + 5, 70],
              "name": "motorcycle", "conf": 0.9}],
            [{"box": [x_center - 5, 15, x_center + 5, 45],
              "name": "motorcycle", "conf": 0.88}],
            [{"box": [x_center - 5, -10, x_center + 5, 20],
              "name": "motorcycle", "conf": 0.87}],
        ]

        def fake_vehicle_detector(_frame):
            return detections.pop(0)

        frame = signal_frame(red_movement)
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis",
                CALIBRATION,
                evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            for frame_index in range(len(detections)):
                events = analyzer.process(frame, frame_index * 4,
                                          frame_index * 0.16)
            evidence_exists = (Path(evidence_dir) / "traffic_event_001.jpg").is_file()
            return events, evidence_exists

    def test_straight_lane_uses_straight_light(self):
        events, evidence_exists = self._run_crossing("straight_lane_1", "straight")

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["violation_type"], "red_light_running")
        self.assertEqual(events[0]["lane_id"], "straight_lane_1")
        self.assertEqual(events[0]["movement"], "straight")
        self.assertEqual(events[0]["movement_name"], "Đi thẳng")
        self.assertTrue(evidence_exists)


    def test_left_turn_lane_uses_left_turn_light(self):
        events, _ = self._run_crossing("left_turn_lane", "left_turn")

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["lane_id"], "left_turn_lane")
        self.assertEqual(events[0]["movement"], "left_turn")
        self.assertEqual(events[0]["movement_name"], "Rẽ trái")

    def test_stopping_just_after_the_line_is_not_classified_as_running(self):
        lane = CALIBRATION["lanes"][0]
        x_center = 10
        boxes = [
            [x_center - 5, 40, x_center + 5, 70],
            [x_center - 5, 15, x_center + 5, 45],
        ] + [
            [x_center - 5, 15, x_center + 5, 45] for _ in range(7)
        ]

        def fake_vehicle_detector(_frame):
            return [{"box": boxes.pop(0), "name": "motorcycle", "conf": 0.9}]

        frame = signal_frame("straight")
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            events = []
            for frame_index in range(9):
                events = analyzer.process(frame, frame_index * 4,
                                          frame_index * 0.16)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["violation_type"], "stop_beyond_line")
        self.assertEqual(events[0]["violation_label"], "Dừng quá vạch khi đèn đỏ")

    def test_truck_stopping_close_to_line_is_not_reported(self):
        boxes = [[5, 15, 15, 55]] + [[5, 9, 15, 49] for _ in range(8)]

        def fake_vehicle_detector(_frame):
            return [{"box": boxes.pop(0), "name": "truck", "conf": 0.9}]

        frame = signal_frame("straight")
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            for frame_index in range(9):
                analyzer.process(frame, frame_index * 4, frame_index * 0.16)

        self.assertEqual(analyzer.events, [])

    def test_bus_box_jitter_near_line_is_not_reported(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[20:100, 20:100] = (0, 0, 255)
        box_bottoms = [382, 380, 358, 342] + [342] * 7
        boxes = [
            [120, bottom - 168, 160, bottom]
            for bottom in box_bottoms
        ]

        def fake_vehicle_detector(_frame):
            return [{"box": boxes.pop(0), "name": "bus", "conf": 0.9}]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            for frame_index in range(len(box_bottoms)):
                analyzer.process(frame, frame_index * 4, frame_index * 0.16)

        self.assertEqual(analyzer.events, [])

    def test_truck_continuing_across_line_is_still_reported(self):
        boxes = [
            [5, 40, 15, 70],
            [5, 15, 15, 45],
            [5, 0, 15, 30],
            [5, -10, 15, 20],
        ]

        def fake_vehicle_detector(_frame):
            return [{"box": boxes.pop(0), "name": "truck", "conf": 0.9}]

        frame = signal_frame("straight")
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            for frame_index in range(4):
                analyzer.process(frame, frame_index * 4, frame_index * 0.16)

        self.assertEqual(len(analyzer.events), 1)
        self.assertEqual(
            analyzer.events[0]["violation_type"], "red_light_running"
        )

    def test_motorcycle_that_resumes_on_red_after_detection_gap_is_running(self):
        boxes = [
            [5, 40, 15, 70],
            [5, 15, 15, 45],
            *[[5, 15, 15, 45] for _ in range(5)],
            *[None for _ in range(4)],
            [5, 15, 15, 45],
            [5, 5, 15, 25],
        ]

        def fake_vehicle_detector(_frame):
            box = boxes.pop(0)
            if box is None:
                return []
            return [{"box": box, "name": "motorcycle", "conf": 0.9}]

        frame = signal_frame("straight")
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            for frame_index in range(13):
                analyzer.process(
                    frame, frame_index * 4, frame_index * 0.16
                )

        self.assertEqual(len(analyzer.events), 1)
        self.assertEqual(
            analyzer.events[0]["violation_type"], "red_light_running"
        )

    def test_red_straight_light_does_not_trigger_left_turn_lane(self):
        events, _ = self._run_crossing("left_turn_lane", "straight")
        self.assertEqual(events, [])

    def test_stop_line_crossing_stays_with_the_track_source_lane(self):
        boxes = [
            [0, 35, 40, 75],
            [10, 5, 50, 45],
        ]

        def fake_vehicle_detector(_frame):
            return [{"box": boxes.pop(0), "name": "car", "conf": 0.9}]

        frame = signal_frame("straight")
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.process(frame, 0, 0.0)
            analyzer.process(frame, 4, 0.16)

        self.assertEqual(analyzer.tracks[1]["source_lane_id"], "straight_lane_1")
        self.assertFalse(analyzer.tracks[1]["crossed_stop_line"])
        self.assertEqual(analyzer.events, [])

    def test_track_is_not_matched_to_a_vehicle_moving_away_from_its_lane_line(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=lambda _frame: [],
            )
            analyzer.tracks[1] = {
                "box": [7, 40, 17, 70],
                "center": (12, 55),
                "vehicle": "car",
                "source_lane_id": "straight_lane_1",
                "crossed_stop_line": False,
                "road_anchor": (12, 70),
                "motion_history": [(0.0, (12, 70))],
            }

            match = analyzer._match_track(
                [7, 65, 17, 95], (12, 80), {1}, "car",
                (12, 95), 100, 100, 0.5,
            )

        self.assertIsNone(match)

    def test_track_without_source_lane_is_classified_by_its_stop_line_crossing(self):
        boxes = [None, [7, 15, 17, 35], [7, -5, 17, 15]]

        def fake_vehicle_detector(_frame):
            box = boxes.pop(0)
            return [] if box is None else [{
                "box": box, "name": "motorcycle", "conf": 0.9,
            }]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.tracks[1] = {
                "box": [7, 40, 17, 70],
                "center": (12, 55),
                "road_anchor": (12, 70),
                "motion_history": [(0.0, (12, 70))],
                "missed": 0,
                "crossed_stop_line": False,
                "red_crossing": None,
                "reported_lane_rules": set(),
                "reported_movement": False,
                "has_violation": False,
                "source_lane_id": None,
                "vehicle": "motorcycle",
                "confidence": 0.9,
            }

            frame = signal_frame("straight")
            for frame_index in range(3):
                analyzer.process(frame, frame_index * 4, frame_index * 0.16)

        self.assertEqual(len(analyzer.events), 1)
        self.assertEqual(analyzer.events[0]["lane_id"], "straight_lane_1")
        self.assertEqual(analyzer.tracks[1]["source_lane_id"], "straight_lane_1")

    def test_track_without_source_lane_moving_away_does_not_cross_a_stop_line(self):
        boxes = [None, [7, 50, 17, 70]]

        def fake_vehicle_detector(_frame):
            box = boxes.pop(0)
            return [] if box is None else [{
                "box": box, "name": "motorcycle", "conf": 0.9,
            }]

        with tempfile.TemporaryDirectory() as evidence_dir:
            analyzer = TrafficSignalAnalyzer(
                "test-analysis", CALIBRATION, evidence_dir=evidence_dir,
                vehicle_detector=fake_vehicle_detector,
            )
            analyzer.tracks[1] = {
                "box": [7, 15, 17, 35],
                "center": (12, 25),
                "road_anchor": (12, 35),
                "motion_history": [(0.0, (12, 35))],
                "missed": 0,
                "crossed_stop_line": False,
                "red_crossing": None,
                "reported_lane_rules": set(),
                "reported_movement": False,
                "has_violation": False,
                "source_lane_id": None,
                "vehicle": "motorcycle",
                "confidence": 0.9,
            }

            frame = signal_frame("straight")
            for frame_index in range(2):
                analyzer.process(frame, frame_index * 4, frame_index * 0.16)

        self.assertEqual(analyzer.events, [])


if __name__ == "__main__":
    unittest.main()
