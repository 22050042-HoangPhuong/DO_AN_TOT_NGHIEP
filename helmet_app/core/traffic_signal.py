"""Fixed-camera, lane-aware traffic violation detection."""
from collections import deque
from functools import partial
import math
from pathlib import Path

import cv2
import numpy as np

import config
from core.rider_detector import detect_road_vehicles


MOVEMENTS = {
    "straight": "Đi thẳng",
    "left_turn": "Rẽ trái",
}

LANE_DEFINITIONS = (
    {"id": "straight_lane_1", "name": "Làn thẳng 1",
     "movement": "straight", "lane_type": "general"},
    {"id": "straight_lane_2", "name": "Làn thẳng 2",
     "movement": "straight", "lane_type": "general"},
    {"id": "motorcycle_lane", "name": "Làn xe máy đi thẳng",
     "movement": "straight", "lane_type": "motorcycle_only"},
    {"id": "left_turn_lane", "name": "Làn rẽ trái",
     "movement": "left_turn", "lane_type": "general"},
)

LANE_VIOLATION_LABELS = {
    "motorcycle_in_car_lane": "Xe máy đi trong làn ô tô",
    "motor_vehicle_in_motorcycle_lane": "Xe cơ giới đi trong làn xe máy",
    "straight_from_left_turn_lane": "Xe đi thẳng từ làn rẽ trái",
    "left_turn_from_straight_lane": "Xe rẽ trái từ làn đi thẳng",
}

RED_EVENT_LABELS = {
    "stop_beyond_line": "Dừng quá vạch khi đèn đỏ",
    "red_light_running": "Vượt đèn đỏ",
}


def _point(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain two normalized coordinates.")
    point = [float(value[0]), float(value[1])]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in point):
        raise ValueError(f"{name} coordinates must be between 0 and 1.")
    return point


def _signal_roi(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"Mark the {name} traffic-light region.")
    roi = [float(v) for v in value]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in roi):
        raise ValueError("Traffic-light region coordinates must be between 0 and 1.")
    x1, y1, x2, y2 = roi
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Traffic-light region must have positive width and height.")
    return roi


def _polygon(value, name):
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"Mark at least three points around {name}.")
    points = [_point(point, name) for point in value]
    area = abs(sum(
        points[i][0] * points[(i + 1) % len(points)][1]
        - points[(i + 1) % len(points)][0] * points[i][1]
        for i in range(len(points))
    )) / 2
    if area < 1e-5:
        raise ValueError(f"The marked region for {name} must have area.")
    return points


def _cross_product(start, end, point):
    return ((end[0] - start[0]) * (point[1] - start[1])
            - (end[1] - start[1]) * (point[0] - start[0]))


def validate_traffic_config(raw):
    if not isinstance(raw, dict):
        raise ValueError("Traffic calibration must be an object.")

    raw_signals = raw.get("signals")
    if not isinstance(raw_signals, dict):
        raise ValueError("Mark both the straight and left-turn traffic lights.")
    signals = {
        movement: _signal_roi(raw_signals.get(movement), MOVEMENTS[movement])
        for movement in MOVEMENTS
    }

    raw_lanes = raw.get("lanes")
    if not isinstance(raw_lanes, list):
        raise ValueError("Mark the area, stop line and approach side for all four lanes.")
    lanes_by_id = {lane.get("id"): lane for lane in raw_lanes if isinstance(lane, dict)}
    if len(lanes_by_id) != len(raw_lanes):
        raise ValueError("Each lane must have a unique lane id.")

    lanes = []
    for definition in LANE_DEFINITIONS:
        lane = lanes_by_id.get(definition["id"])
        if lane is None:
            raise ValueError(
                f"Missing calibration for lane {definition['id']} ({definition['name']})."
            )
        zone = _polygon(lane.get("zone"), definition["name"])
        line = lane.get("stop_line")
        if not isinstance(line, (list, tuple)) or len(line) != 2:
            raise ValueError(f"Mark both ends of the stop line for {definition['name']}.")
        start = _point(line[0], f"{definition['name']} stop-line start")
        end = _point(line[1], f"{definition['name']} stop-line end")
        if start == end:
            raise ValueError(f"{definition['name']} stop-line endpoints must differ.")

        approach = _point(lane.get("approach_point"),
                          f"{definition['name']} approach point")
        if abs(_cross_product(start, end, approach)) < 1e-5:
            raise ValueError(
                f"Approach point for {definition['name']} must be on one side of its line."
            )
        lanes.append({
            **definition,
            "zone": zone,
            "stop_line": [start, end],
            "approach_point": approach,
        })

    if len(lanes_by_id) != len(LANE_DEFINITIONS):
        raise ValueError("Only the three straight lanes and one left-turn lane are supported.")

    raw_boundary = raw.get("direction_boundary")
    if not isinstance(raw_boundary, (list, tuple)) or len(raw_boundary) != 2:
        raise ValueError("Mark the boundary between the monitored and opposing directions.")
    boundary = [
        _point(point, "direction boundary") for point in raw_boundary
    ]
    if boundary[0] == boundary[1]:
        raise ValueError("Direction boundary endpoints must differ.")
    lane_centers = [
        (
            sum(point[0] for point in lane["zone"]) / len(lane["zone"]),
            sum(point[1] for point in lane["zone"]) / len(lane["zone"]),
        )
        for lane in lanes
    ]
    lane_sides = [_cross_product(boundary[0], boundary[1], center)
                  for center in lane_centers]
    if any(abs(side) < 1e-5 for side in lane_sides):
        raise ValueError("Each monitored lane must lie clearly on one side of the direction boundary.")
    monitored_side = 1 if lane_sides[0] > 0 else -1
    if any(side * monitored_side < 0 for side in lane_sides):
        raise ValueError("All four monitored lanes must be on the same side of the direction boundary.")
    if any(
        _cross_product(boundary[0], boundary[1], point) * monitored_side < -1e-5
        for lane in lanes for point in lane["zone"]
    ):
        raise ValueError("A monitored lane area crosses into the opposing direction.")

    raw_exits = raw.get("exit_zones")
    if not isinstance(raw_exits, dict):
        raise ValueError("Mark both the straight and left-turn exit zones.")
    exit_zones = {
        movement: _polygon(raw_exits.get(movement), f"{MOVEMENTS[movement]} exit")
        for movement in MOVEMENTS
    }
    return {
        "signals": signals,
        "lanes": lanes,
        "exit_zones": exit_zones,
        "direction_boundary": boundary,
        "monitored_side": monitored_side,
    }


def _point_in_polygon(point, polygon):
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = previous
        x2, y2 = current
        cross = _cross_product(previous, current, point)
        if (abs(cross) < 1e-10
                and min(x1, x2) <= x <= max(x1, x2)
                and min(y1, y2) <= y <= max(y1, y2)):
            return True
        if (y1 > y) != (y2 > y):
            boundary_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < boundary_x:
                inside = not inside
        previous = current
    return inside


def detect_red_signal(frame, roi):
    height, width = frame.shape[:2]
    x1 = max(0, min(width, int(round(roi[0] * width))))
    y1 = max(0, min(height, int(round(roi[1] * height))))
    x2 = max(0, min(width, int(round(roi[2] * width))))
    y2 = max(0, min(height, int(round(roi[3] * height))))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False, 0.0

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red_low = cv2.inRange(hsv, np.array([0, 90, 100]), np.array([12, 255, 255]))
    red_high = cv2.inRange(hsv, np.array([168, 90, 100]), np.array([180, 255, 255]))
    red_pixels = cv2.countNonZero(cv2.bitwise_or(red_low, red_high))
    pixel_count = crop.shape[0] * crop.shape[1]
    ratio = red_pixels / pixel_count
    return red_pixels >= max(3, math.ceil(pixel_count * 0.015)), ratio


def crossed_stop_line(previous_point, current_point, lane, frame_width=1,
                      frame_height=1, margin_px=0):
    start, end = lane["stop_line"]
    approach = lane["approach_point"]
    approach_side = 1 if _cross_product(start, end, approach) > 0 else -1

    if margin_px > 0:
        previous_side = _signed_stop_line_distance(
            (previous_point[0] * frame_width, previous_point[1] * frame_height),
            lane, frame_width, frame_height,
        )
        current_side = _signed_stop_line_distance(
            (current_point[0] * frame_width, current_point[1] * frame_height),
            lane, frame_width, frame_height,
        )
        crossing_threshold = -margin_px
        if previous_side <= crossing_threshold or current_side > crossing_threshold:
            return False
        crossing_fraction = (
            (previous_side - crossing_threshold)
            / (previous_side - current_side)
        )
    else:
        previous_side = _cross_product(start, end, previous_point) * approach_side
        current_side = _cross_product(start, end, current_point) * approach_side
        if previous_side <= 0 or current_side > 0:
            return False
        crossing_fraction = previous_side / (previous_side - current_side)

    crossing_point = (
        previous_point[0] + crossing_fraction * (current_point[0] - previous_point[0]),
        previous_point[1] + crossing_fraction * (current_point[1] - previous_point[1]),
    )
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    projection = (((crossing_point[0] - start[0]) * dx
                   + (crossing_point[1] - start[1]) * dy) / length_squared)
    return 0 <= projection <= 1


def _signed_stop_line_distance(point, lane, frame_width, frame_height):
    start = (
        lane["stop_line"][0][0] * frame_width,
        lane["stop_line"][0][1] * frame_height,
    )
    end = (
        lane["stop_line"][1][0] * frame_width,
        lane["stop_line"][1][1] * frame_height,
    )
    approach = (
        lane["approach_point"][0] * frame_width,
        lane["approach_point"][1] * frame_height,
    )
    line_length = math.dist(start, end)
    approach_side = 1 if _cross_product(start, end, approach) > 0 else -1
    return _cross_product(start, end, point) * approach_side / line_length


def _short_overrun_distance(lane, frame_width, frame_height):
    lane_depth = max(
        abs(_signed_stop_line_distance(
            (point[0] * frame_width, point[1] * frame_height),
            lane, frame_width, frame_height,
        ))
        for point in lane["zone"]
    )
    return max(12.0, min(80.0, lane_depth * 0.12))


def _box_center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _box_road_anchor(box):
    return (box[0] + box[2]) / 2, box[3]


def _stop_line_margin_px(detection):
    if detection["name"] not in {"bus", "truck"}:
        return 0.0
    box_height = max(0.0, detection["box"][3] - detection["box"][1])
    return max(24.0, min(40.0, box_height * 0.1))


def _lane_overlap_ratio(box, lane, frame_width, frame_height):
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inside = 0
    sample_count = 0
    for y_fraction in (0.65, 0.8, 0.95):
        y = (y1 + (y2 - y1) * y_fraction) / frame_height
        for x_fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
            x = (x1 + (x2 - x1) * x_fraction) / frame_width
            inside += _point_in_polygon((x, y), lane["zone"])
            sample_count += 1
    return inside / sample_count


def _box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


class TrafficSignalAnalyzer:
    def __init__(self, analysis_id, calibration, evidence_dir=None,
                 vehicle_detector=None,
                 confidence=config.TRAFFIC_DEFAULT_CONFIDENCE,
                 motorcycle_confidence=config.TRAFFIC_DEFAULT_MOTORCYCLE_CONFIDENCE,
                 image_size=config.TRAFFIC_IMAGE_SIZE):
        self.analysis_id = analysis_id
        self.calibration = validate_traffic_config(calibration)
        self.evidence_dir = Path(evidence_dir or (config.EVIDENCE_DIR / analysis_id))
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.vehicle_detector = vehicle_detector or partial(
            detect_road_vehicles,
            conf=confidence,
            motorcycle_conf=motorcycle_confidence,
            imgsz=image_size,
        )
        self.tracks = {}
        self.next_track_id = 1
        self.red_history = {movement: deque(maxlen=3) for movement in MOVEMENTS}
        self.signal_states = {movement: False for movement in MOVEMENTS}
        self.signal_ratios = {movement: 0.0 for movement in MOVEMENTS}
        self.last_vehicles = []
        self.events = []
        self.lane_events = []
        self.current_event_track_id = None
        self.current_event_lane_id = None
        self.current_event_label = None

    def process(self, frame, frame_index, time_sec):
        self.current_event_track_id = None
        self.current_event_lane_id = None
        self.current_event_label = None
        for movement, roi in self.calibration["signals"].items():
            raw_red, ratio = detect_red_signal(frame, roi)
            history = self.red_history[movement]
            history.append(raw_red)
            self.signal_ratios[movement] = ratio
            self.signal_states[movement] = (
                len(history) >= 2 and sum(history) >= 2
            )

        detections = self.vehicle_detector(frame)
        unmatched = set(self.tracks)
        accepted_detections = []
        self.last_vehicles = accepted_detections
        frame_height, frame_width = frame.shape[:2]

        for detection in sorted(detections, key=lambda item: item["conf"], reverse=True):
            box = detection["box"]
            center = _box_center(box)
            road_anchor = _box_road_anchor(box)
            track_id = self._match_track(
                box, center, unmatched, detection["name"], road_anchor,
                frame_width, frame_height, time_sec,
            )
            current_normalized = (
                road_anchor[0] / frame_width,
                road_anchor[1] / frame_height,
            )
            if not self._is_monitored_direction(current_normalized):
                continue
            accepted_detections.append(detection)
            detection["track_id"] = track_id

            if track_id is None:
                track_id = self.next_track_id
                self.next_track_id += 1
                detection["track_id"] = track_id
                track = {
                    "box": box,
                    "center": center,
                    "road_anchor": road_anchor,
                    "motion_history": [(time_sec, road_anchor)],
                    "missed": 0,
                    "crossed_stop_line": False,
                    "red_crossing": None,
                    "reported_lane_rules": set(),
                    "reported_movement": False,
                    "has_violation": False,
                    "source_lane_id": None,
                    "vehicle": detection["name"],
                    "confidence": detection["conf"],
                }
                self.tracks[track_id] = track
                initial_lane = self._lane_at_point(
                    current_normalized, frame_width, frame_height, box,
                )
                if initial_lane:
                    track["source_lane_id"] = initial_lane["id"]
                self._check_lane_occupancy(
                    frame, track_id, detection, track, frame_index, time_sec,
                )
                continue

            track = self.tracks[track_id]
            unmatched.discard(track_id)
            previous_anchor = track["road_anchor"]
            previous_normalized = (
                previous_anchor[0] / frame_width,
                previous_anchor[1] / frame_height,
            )

            current_lane = self._lane_at_point(
                current_normalized, frame_width, frame_height, box,
            )
            if track["source_lane_id"] is None and current_lane:
                track["source_lane_id"] = current_lane["id"]
            track["motion_history"].append((time_sec, road_anchor))
            track["motion_history"] = [
                sample for sample in track["motion_history"]
                if sample[0] >= time_sec - 1.5
            ]
            self._check_lane_occupancy(
                frame, track_id, detection, track, frame_index, time_sec,
            )

            source_lane = next(
                (lane for lane in self.calibration["lanes"]
                 if lane["id"] == track["source_lane_id"]),
                None,
            )
            if not track["crossed_stop_line"]:
                line_margin_px = _stop_line_margin_px(detection)
                lanes_to_check = (
                    [source_lane] if source_lane else self.calibration["lanes"]
                )
                crossed_lanes = [
                    lane for lane in lanes_to_check
                    if crossed_stop_line(
                        previous_normalized, current_normalized, lane,
                        frame_width, frame_height, line_margin_px,
                    )
                ]
                if len(crossed_lanes) == 1:
                    source_lane = crossed_lanes[0]
                    track["source_lane_id"] = source_lane["id"]
                    track["crossed_stop_line"] = True
                    movement = source_lane["movement"]
                    if self.signal_states[movement]:
                        track["red_crossing"] = {
                            "lane_id": source_lane["id"],
                            "crossing_time_sec": time_sec,
                            "max_depth_px": 0.0,
                            "line_margin_px": line_margin_px,
                        }

            self._resolve_red_crossing(
                frame, track_id, detection, track, current_normalized,
                frame_index, time_sec, frame_width, frame_height,
            )
            self._check_movement_exit(
                frame, track_id, detection, track, current_normalized,
                frame_index, time_sec,
            )
            track.update({
                "box": box,
                "center": center,
                "road_anchor": road_anchor,
                "missed": 0,
                "vehicle": detection["name"],
                "confidence": detection["conf"],
            })

        for track_id in unmatched:
            self.tracks[track_id]["missed"] += 1
        self.tracks = {
            track_id: track for track_id, track in self.tracks.items()
            if track["missed"] <= config.TRAFFIC_TRACK_MAX_MISSED
        }
        return self.events

    def _is_monitored_direction(self, point):
        boundary = self.calibration["direction_boundary"]
        side = _cross_product(boundary[0], boundary[1], point)
        return side * self.calibration["monitored_side"] >= -1e-8

    def _is_stationary_after_crossing(self, track, crossing_time, time_sec,
                                      frame_height):
        if time_sec - crossing_time < 0.8:
            return False
        samples = [
            point for sample_time, point in track["motion_history"]
            if sample_time >= max(crossing_time, time_sec - 0.8)
        ]
        if len(samples) < 2:
            return False
        tolerance = max(8.0, frame_height * 0.015)
        return all(math.dist(samples[-1], point) <= tolerance for point in samples)

    def _resolve_red_crossing(self, frame, track_id, detection, track, point,
                              frame_index, time_sec, frame_width, frame_height):
        crossing = track["red_crossing"]
        if crossing is None:
            return
        lane = next(
            lane for lane in self.calibration["lanes"]
            if lane["id"] == crossing["lane_id"]
        )
        if crossing.get("event") and not self.signal_states[lane["movement"]]:
            track["red_crossing"] = None
            return
        anchor_px = (point[0] * frame_width, point[1] * frame_height)
        signed_distance = _signed_stop_line_distance(
            anchor_px, lane, frame_width, frame_height
        )
        depth_px = max(0.0, -signed_distance)
        crossing["max_depth_px"] = max(crossing["max_depth_px"], depth_px)

        has_reached_exit = any(
            _point_in_polygon(point, zone)
            for zone in self.calibration["exit_zones"].values()
        )
        stop_distance = _short_overrun_distance(
            lane, frame_width, frame_height
        )
        stop_distance = max(
            stop_distance, crossing.get("line_margin_px", 0.0) * 1.5
        )
        stationary = self._is_stationary_after_crossing(
            track, crossing["crossing_time_sec"], time_sec, frame_height
        )
        violation_type = None
        if has_reached_exit:
            violation_type = "red_light_running"
        elif stationary:
            if crossing["max_depth_px"] <= stop_distance:
                if crossing.get("event") is None:
                    violation_type = "stop_beyond_line"
                else:
                    return
            else:
                violation_type = "red_light_running"
        elif (time_sec - crossing["crossing_time_sec"] >= 0.4
              and crossing["max_depth_px"] > stop_distance):
            recent = [
                position for sample_time, position in track["motion_history"]
                if sample_time >= max(
                    crossing["crossing_time_sec"], time_sec - 0.5
                )
            ]
            if len(recent) >= 2 and math.dist(recent[0], recent[-1]) > max(
                16.0, frame_height * 0.03
            ):
                violation_type = "red_light_running"

        if violation_type is None:
            return
        self.current_event_track_id = track_id
        self.current_event_lane_id = lane["id"]
        self.current_event_label = RED_EVENT_LABELS[violation_type]
        if violation_type == "stop_beyond_line":
            crossing["event"] = self._record_red_event(
                frame, track_id, detection, lane, frame_index, time_sec,
                violation_type, crossing["crossing_time_sec"],
            )
            return
        if crossing.get("event") is not None:
            self._upgrade_red_event(
                frame, track_id, detection, lane, frame_index, time_sec,
                crossing["event"],
            )
        else:
            self._record_red_event(
                frame, track_id, detection, lane, frame_index, time_sec,
                violation_type, crossing["crossing_time_sec"],
            )
        track["red_crossing"] = None

    def _lane_at_point(self, point, frame_width, frame_height, box):
        x, y = point[0] * frame_width, point[1] * frame_height
        box_width = max(0.0, box[2] - box[0])
        box_height = max(0.0, box[3] - box[1])
        margin_px = max(4.0, min(20.0, max(box_width, box_height) * 0.08))
        candidates = []
        for lane in self.calibration["lanes"]:
            polygon = np.asarray([
                (vertex[0] * frame_width, vertex[1] * frame_height)
                for vertex in lane["zone"]
            ], dtype=np.float32)
            distance = cv2.pointPolygonTest(
                polygon, (float(x), float(y)), True,
            )
            if distance >= margin_px:
                candidates.append(lane)
        if len(candidates) != 1:
            return None
        return candidates[0]

    def _check_lane_occupancy(self, frame, track_id, detection, track,
                              frame_index, time_sec):
        name = detection["name"]
        if name == "motorcycle":
            rule = "motorcycle_in_car_lane"
            incompatible_lanes = [
                lane for lane in self.calibration["lanes"]
                if lane["lane_type"] == "general"
            ]
        elif name in {"car", "bus", "truck"}:
            rule = "motor_vehicle_in_motorcycle_lane"
            incompatible_lanes = [
                lane for lane in self.calibration["lanes"]
                if lane["lane_type"] == "motorcycle_only"
            ]
        else:
            return

        frame_height, frame_width = frame.shape[:2]
        if name == "motorcycle":
            lane_occupancies = [
                (
                    _lane_overlap_ratio(
                        detection["box"], lane, frame_width, frame_height
                    ),
                    lane,
                )
                for lane in incompatible_lanes
            ]
            overlap, lane = max(lane_occupancies, key=lambda item: item[0])
            if overlap < 0.2:
                return
        else:
            anchor_x, anchor_y = _box_road_anchor(detection["box"])
            road_anchor = (anchor_x / frame_width, anchor_y / frame_height)
            lane = self._lane_at_point(
                road_anchor, frame_width, frame_height, detection["box"],
            )
            incompatible_lane_ids = {
                candidate["id"] for candidate in incompatible_lanes
            }
            if lane is None or lane["id"] not in incompatible_lane_ids:
                return
        if rule in track["reported_lane_rules"]:
            return

        self.current_event_track_id = track_id
        self.current_event_lane_id = lane["id"]
        self.current_event_label = LANE_VIOLATION_LABELS[rule]
        event = self._record_lane_event(
            frame, track_id, detection, lane, rule, frame_index, time_sec
        )
        self.lane_events.append(event)
        track["reported_lane_rules"].add(rule)

    def _check_movement_exit(self, frame, track_id, detection, track, point,
                             frame_index, time_sec):
        source_id = track["source_lane_id"]
        if not source_id or track["reported_movement"]:
            return
        actual_movement = next(
            (movement for movement, zone in self.calibration["exit_zones"].items()
             if _point_in_polygon(point, zone)),
            None,
        )
        if actual_movement is None:
            return
        source_lane = next(
            lane for lane in self.calibration["lanes"] if lane["id"] == source_id
        )
        if source_lane["movement"] == actual_movement:
            return
        rule = (
            "straight_from_left_turn_lane"
            if source_lane["movement"] == "left_turn"
            else "left_turn_from_straight_lane"
        )
        self.current_event_track_id = track_id
        self.current_event_lane_id = source_id
        self.current_event_label = LANE_VIOLATION_LABELS[rule]
        event = self._record_lane_event(
            frame, track_id, detection, source_lane, rule, frame_index, time_sec,
            actual_movement=actual_movement,
        )
        self.lane_events.append(event)
        track["reported_movement"] = True

    def _match_track(self, box, center, unmatched, vehicle_type, road_anchor,
                     frame_width, frame_height, time_sec):
        best_id, best_score = None, -1.0
        for track_id in unmatched:
            track = self.tracks[track_id]
            old_box = track["box"]
            distance = math.dist(center, track["center"])
            iou = _box_iou(box, old_box)
            if track["vehicle"] != vehicle_type and iou < 0.25:
                continue
            scale = max(
                old_box[3] - old_box[1],
                box[3] - box[1],
                1.0,
            )
            max_motion = max(48.0, scale * 0.75)
            if distance > max_motion * 1.5:
                continue
            if iou < 0.05 and distance > max_motion:
                continue

            source_lane = next(
                (lane for lane in self.calibration["lanes"]
                 if lane["id"] == track.get("source_lane_id")),
                None,
            )
            if source_lane and not track["crossed_stop_line"]:
                history = track["motion_history"]
                recent_start = next(
                    (sample for sample in history
                     if sample[0] >= time_sec - 0.5),
                    history[-1],
                )
                if time_sec - recent_start[0] >= 0.2:
                    old_distance = _signed_stop_line_distance(
                        recent_start[1], source_lane, frame_width, frame_height,
                    )
                    new_distance = _signed_stop_line_distance(
                        road_anchor, source_lane, frame_width, frame_height,
                    )
                    direction_tolerance = max(24.0, frame_height * 0.04)
                    if new_distance > old_distance + direction_tolerance:
                        continue

            score = iou - distance / (4 * scale)
            if score > best_score:
                best_id, best_score = track_id, score
        return best_id

    def _record_red_event(self, frame, track_id, detection, lane, frame_index,
                          time_sec, violation_type, crossing_time_sec):
        track = self.tracks.get(track_id)
        if track is not None:
            track["has_violation"] = True
        index = len(self.events) + 1
        label = RED_EVENT_LABELS[violation_type]
        annotated = self.annotate(frame, event_track_id=track_id,
                                  event_lane_id=lane["id"],
                                  event_label=label)
        filename = f"traffic_event_{index:03d}.jpg"
        image_path = self.evidence_dir / filename
        if not cv2.imwrite(str(image_path), annotated):
            raise RuntimeError(f"Could not save traffic evidence image: {image_path}")
        event = {
            "index": index,
            "event_type": violation_type,
            "violation_type": violation_type,
            "violation_label": label,
            "track_id": track_id,
            "lane_id": lane["id"],
            "lane_name": lane["name"],
            "movement": lane["movement"],
            "movement_name": MOVEMENTS[lane["movement"]],
            "vehicle_type": detection["name"],
            "confidence": round(float(detection["conf"]), 3),
            "time_sec": round(float(time_sec), 2),
            "crossing_time_sec": round(float(crossing_time_sec), 2),
            "frame": int(frame_index),
            "signal_state": "red",
            "red_ratio": round(float(self.signal_ratios[lane["movement"]]), 4),
            "image": f"evidence/{self.analysis_id}/{filename}",
        }
        self.events.append(event)
        return event

    def _upgrade_red_event(self, frame, track_id, detection, lane, frame_index,
                           time_sec, event):
        label = RED_EVENT_LABELS["red_light_running"]
        annotated = self.annotate(
            frame, event_track_id=track_id,
            event_lane_id=lane["id"], event_label=label,
        )
        filename = f"traffic_event_{event['index']:03d}.jpg"
        image_path = self.evidence_dir / filename
        if not cv2.imwrite(str(image_path), annotated):
            raise RuntimeError(f"Could not update traffic evidence image: {image_path}")
        event.update({
            "event_type": "red_light_running",
            "violation_type": "red_light_running",
            "violation_label": label,
            "vehicle_type": detection["name"],
            "confidence": round(float(detection["conf"]), 3),
            "time_sec": round(float(time_sec), 2),
            "frame": int(frame_index),
            "signal_state": "red",
            "red_ratio": round(float(self.signal_ratios[lane["movement"]]), 4),
        })

    def _record_lane_event(self, frame, track_id, detection, lane, rule,
                           frame_index, time_sec, actual_movement=None):
        track = self.tracks.get(track_id)
        if track is not None:
            track["has_violation"] = True
        index = len(self.lane_events) + 1
        label = LANE_VIOLATION_LABELS[rule]
        annotated = self.annotate(frame, event_track_id=track_id,
                                  event_lane_id=lane["id"], event_label=label)
        filename = f"wrong_lane_event_{index:03d}.jpg"
        image_path = self.evidence_dir / filename
        if not cv2.imwrite(str(image_path), annotated):
            raise RuntimeError(f"Could not save lane evidence image: {image_path}")
        return {
            "index": index,
            "event_type": "wrong_lane",
            "violation_type": rule,
            "violation_label": label,
            "track_id": track_id,
            "lane_id": lane["id"],
            "lane_name": lane["name"],
            "movement": lane["movement"],
            "movement_name": MOVEMENTS[lane["movement"]],
            "actual_movement": actual_movement,
            "actual_movement_name": MOVEMENTS.get(actual_movement),
            "vehicle_type": detection["name"],
            "confidence": round(float(detection["conf"]), 3),
            "time_sec": round(float(time_sec), 2),
            "frame": int(frame_index),
            "image": f"evidence/{self.analysis_id}/{filename}",
        }

    def annotate(self, frame, event_track_id=None, event_lane_id=None,
                 event_label=None):
        if event_track_id is None:
            event_track_id = self.current_event_track_id
        if event_lane_id is None:
            event_lane_id = self.current_event_lane_id
        if event_label is None:
            event_label = self.current_event_label
        output = frame.copy()
        height, width = output.shape[:2]

        for lane in self.calibration["lanes"]:
            movement = lane["movement"]
            color = (0, 0, 255) if self.signal_states[movement] else (0, 180, 0)
            polygon = np.asarray([
                (int(point[0] * width), int(point[1] * height))
                for point in lane["zone"]
            ], dtype=np.int32)
            cv2.polylines(output, [polygon], True, color, 2)
            start, end = lane["stop_line"]
            line_start = (int(start[0] * width), int(start[1] * height))
            line_end = (int(end[0] * width), int(end[1] * height))
            cv2.line(output, line_start, line_end, color, 3)
            cv2.putText(output, lane["name"], line_start,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

        for movement, roi in self.calibration["signals"].items():
            color = (0, 0, 255) if self.signal_states[movement] else (0, 180, 0)
            roi_start = (int(roi[0] * width), int(roi[1] * height))
            roi_end = (int(roi[2] * width), int(roi[3] * height))
            cv2.rectangle(output, roi_start, roi_end, color, 2)
            state = "RED" if self.signal_states[movement] else "NOT RED"
            cv2.putText(output, f"{MOVEMENTS[movement]}: {state} "
                                f"({self.signal_ratios[movement]:.3f})",
                        (20, 32 if movement == "straight" else 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        for movement, polygon_points in self.calibration["exit_zones"].items():
            polygon = np.asarray([
                (int(point[0] * width), int(point[1] * height))
                for point in polygon_points
            ], dtype=np.int32)
            cv2.polylines(output, [polygon], True, (255, 0, 255), 2)
            x, y = polygon[0]
            cv2.putText(output, f"Exit {MOVEMENTS[movement]}",
                        (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 0, 255), 2)

        boundary_start, boundary_end = self.calibration["direction_boundary"]
        boundary_start_px = (
            int(boundary_start[0] * width), int(boundary_start[1] * height)
        )
        boundary_end_px = (
            int(boundary_end[0] * width), int(boundary_end[1] * height)
        )
        cv2.line(output, boundary_start_px, boundary_end_px, (255, 255, 255), 3)
        cv2.putText(output, "Direction boundary", boundary_start_px,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        for detection in self.last_vehicles:
            x1, y1, x2, y2 = map(int, detection["box"])
            track_id = detection.get("track_id")
            track = self.tracks.get(track_id)
            is_violation = (
                track_id == event_track_id
                or (track is not None and track["has_violation"])
            )
            color = (0, 0, 255) if is_violation else (0, 180, 0)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            label = f"{detection['name']} {detection['conf']:.2f}"
            cv2.putText(output, label, (x1, max(16, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if event_track_id is not None and event_label:
            cv2.putText(output, event_label, (20, 92),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return output
