"""Recognize collaborative intent with geometric and temporal rules."""

import math
from typing import Any

import numpy as np

from ..contract import PersonPose
from ..registry import BaseIntentModel, register_intent_model
from ..schema import DEFAULT_CLASS_ACTIONS, PLANNER_ACTIONS, IntentPrediction

# Standard COCO-17 keypoint indices
NOSE = 0
L_SHOULDER = 5
R_SHOULDER = 6
L_ELBOW = 7
R_ELBOW = 8
L_WRIST = 9
R_WRIST = 10
L_HIP = 11
R_HIP = 12

# Safety-first priority when multiple persons or intents are present
_WITHDRAW_PRIORITY = 2
_INTENT_RULES = {
    "stop_signal": ("stop", ("stop_signal", "stop_gesture"), 5),
    "approaching_workspace": ("approach", ("approaching_workspace", "reach_shared_zone"), 4),
    "handover_reach": ("reach", ("handover_reach", "offer_object"), 3),
    "idle": ("idle", ("idle",), 1),
}
_MAX_APPROACH_INTERVAL_NS = 5_000_000_000


@register_intent_model("rule_based")
class RuleBasedIntentModel(BaseIntentModel):
    """Reference geometric + temporal rule-based intent recognizer for HRC.

    Supports both:
      - O-39 camera keypoints: camera_color_optical_frame, y-down, pixels.
      - Body mocap keypoints: mocap_world, base_link, or map, y-up, meters.
    """

    model_name = "rule_based"
    model_version = "1.0.0"

    def __init__(self, params: dict[str, Any] | None = None):
        """Initialize the processor configuration and state."""
        super().__init__(params)
        p = self.params
        self.kpt_conf_threshold = float(p.get("kpt_conf_threshold", 0.30))
        self.raise_margin_ratio = float(p.get("raise_margin_ratio", 0.15))
        self.reach_horiz_ratio = float(p.get("reach_horiz_ratio", 0.90))
        self.reach_vert_ratio = float(p.get("reach_vert_ratio", 0.65))
        self.close_height_ratio = float(p.get("close_height_ratio", 0.80))
        self.mocap_yield_distance_m = float(p.get("mocap_yield_distance_m", 1.10))
        self.approach_growth_ratio = float(p.get("approach_growth_ratio", 0.18))
        self.min_valid_keypoints = int(p.get("min_valid_keypoints", 5))
        self.class_actions = p.get("class_actions", DEFAULT_CLASS_ACTIONS)
        self.class_roles = p.get("class_roles", {})
        if not isinstance(self.class_roles, dict) or any(
            name not in self.classes for name in self.class_roles.values()
        ):
            raise ValueError("class_roles must be a dictionary mapping roles to configured classes")
        self.low_conf_action = str(p.get("low_conf_action", "pause"))
        if self.low_conf_action not in PLANNER_ACTIONS:
            raise ValueError("low_conf_action must be a supported planner action")
        self.workspace = p.get("workspace")
        self.image_width = float(p["image_width"]) if "image_width" in p else None
        self.image_height = float(p["image_height"]) if "image_height" in p else None
        for dim in (self.image_width, self.image_height):
            if dim is not None and (not math.isfinite(dim) or dim <= 0):
                raise ValueError("image_width and image_height must be finite and positive")
        self.reset()

    def reset(self) -> None:
        """Clear temporal state before processing a new sequence."""
        self._prev_scales: dict[int, float] = {}
        self._prev_stamp_ns: int | None = None
        self._prev_camera_geometry = None

    def _resolve_role_class(self, role: str, aliases: tuple[str, ...]) -> str | None:
        mapped = self.class_roles.get(role)
        if mapped in self.classes:
            return mapped
        return next((name for name in aliases if name in self.classes), None)

    def _valid(self, person: PersonPose, idx: int) -> bool:
        return bool(person.keypoints_conf[idx] >= self.kpt_conf_threshold)

    def _body_scale(self, person: PersonPose) -> float:
        scales = []
        if self._valid(person, L_SHOULDER) and self._valid(person, R_SHOULDER):
            scales.append(
                float(
                    np.linalg.norm(
                        person.keypoints_xy[L_SHOULDER] - person.keypoints_xy[R_SHOULDER]
                    )
                )
            )
        for sh, hip in ((L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP)):
            if self._valid(person, sh) and self._valid(person, hip):
                scales.append(
                    float(np.linalg.norm(person.keypoints_xy[sh] - person.keypoints_xy[hip])) * 0.65
                )
        bbox_h = float(max(0.0, person.bbox_xyxy[3] - person.bbox_xyxy[1]))
        if bbox_h > 0.0 and person.bbox_xyxy[2] > person.bbox_xyxy[0]:
            scales.append(bbox_h * 0.25)
        return max(scales) if scales else 1.0

    def _evaluate_person(
        self,
        person: PersonPose,
        *,
        y_up: bool,
        image_height: float | None,
        robot_xy: tuple[float, float] | None,
        scale_growth: float,
        workspace: dict | None = None,
        use_workspace: bool = False,
    ) -> tuple[str, float, str]:
        scale = max(self._body_scale(person), 1e-4)
        kxy = person.keypoints_xy
        kcf = person.keypoints_conf

        def up_delta(pt_y: float, ref_y: float) -> float:
            """Handle up delta."""
            return (pt_y - ref_y) if y_up else (ref_y - pt_y)

        # 1. Stop signal: either wrist raised distinctly above its shoulder (or above nose)
        raise_scores = []
        for side, sh, wr in (("L", L_SHOULDER, L_WRIST), ("R", R_SHOULDER, R_WRIST)):
            if self._valid(person, sh) and self._valid(person, wr):
                up_sh = up_delta(float(kxy[wr, 1]), float(kxy[sh, 1])) / scale
                above_nose = (
                    self._valid(person, NOSE)
                    and up_delta(float(kxy[wr, 1]), float(kxy[NOSE, 1])) > 0
                )
                if up_sh >= self.raise_margin_ratio or (up_sh > 0 and above_nose):
                    joint_conf = float(min(kcf[sh], kcf[wr]))
                    score = float(
                        np.clip(0.55 + 0.30 * min(up_sh, 1.0) + 0.15 * joint_conf, 0.0, 0.99)
                    )
                    raise_scores.append(
                        (score, f"{side}_wrist_raised(up_ratio={up_sh:.2f},conf={joint_conf:.2f})")
                    )
        if raise_scores:
            best_score, reason = max(raise_scores, key=lambda item: item[0])
            conf = float(np.clip(best_score * min(1.0, person.person_conf + 0.15), 0.0, 0.99))
            return "stop_signal", conf, reason

        # 2. Approaching / workspace proximity invasion -> yield
        bbox_h = float(max(0.0, person.bbox_xyxy[3] - person.bbox_xyxy[1]))
        if not y_up and image_height and image_height > 0:
            x0, y0, x1, y1 = map(float, person.bbox_xyxy)
            height_ratio = bbox_h / image_height if x1 > x0 and y1 > y0 else 0.0
            if (
                height_ratio >= self.close_height_ratio
                or scale_growth >= self.approach_growth_ratio
            ):
                proximity_strength = max(
                    (height_ratio - self.close_height_ratio)
                    / max(1e-3, 1.0 - self.close_height_ratio),
                    scale_growth / max(1e-3, self.approach_growth_ratio) * 0.5,
                )
                conf = float(
                    np.clip(0.65 + 0.25 * np.clip(proximity_strength, 0.0, 1.0), 0.0, 0.98)
                )
                conf = float(np.clip(conf * person.person_conf / 0.85, 0.0, 0.98))
                return (
                    "approaching_workspace",
                    conf,
                    f"close_proximity(h_ratio={height_ratio:.2f},growth={scale_growth:.2f})",
                )
        elif y_up:
            # In mocap_world, compare the torso position in meters with robot_xy.
            torso_pts = [
                kxy[i] for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP) if self._valid(person, i)
            ]
            if torso_pts:
                torso_xy = np.mean(torso_pts, axis=0)
                if robot_xy is not None and not use_workspace:
                    dist_m = float(
                        np.linalg.norm(torso_xy - np.asarray(robot_xy, dtype=np.float32))
                    )
                    in_workspace = dist_m <= self.mocap_yield_distance_m
                else:
                    box = workspace or self.workspace
                    points = torso_pts + [
                        kxy[i] for i in (L_WRIST, R_WRIST) if self._valid(person, i)
                    ]
                    in_workspace = bool(
                        box
                        and any(
                            box["x_min"] <= point[0] <= box["x_max"]
                            and box["y_min"] <= point[1] <= box["y_max"]
                            for point in points
                        )
                    )
                    dist_m = 0.0
                if in_workspace:
                    margin = (self.mocap_yield_distance_m - dist_m) / max(
                        self.mocap_yield_distance_m, 1e-3
                    )
                    conf = float(
                        np.clip(
                            (0.70 + 0.25 * margin) * min(1.0, person.person_conf + 0.1), 0.0, 0.98
                        )
                    )
                    return "approaching_workspace", conf, f"mocap_proximity(dist_m={dist_m:.2f})"

        # 3. Handover: wrist extends horizontally from the shoulder near shoulder level.
        reach_scores = []
        for side, sh, el, wr in (
            ("L", L_SHOULDER, L_ELBOW, L_WRIST),
            ("R", R_SHOULDER, R_ELBOW, R_WRIST),
        ):
            if self._valid(person, sh) and self._valid(person, wr):
                dx = abs(float(kxy[wr, 0] - kxy[sh, 0])) / scale
                dy = abs(float(kxy[wr, 1] - kxy[sh, 1])) / scale
                elbow_extended = True
                if self._valid(person, el):
                    v1 = kxy[el] - kxy[sh]
                    v2 = kxy[wr] - kxy[el]
                    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                    if n1 > 1e-4 and n2 > 1e-4:
                        cos_angle = float(np.dot(v1, v2) / (n1 * n2))
                        elbow_extended = cos_angle >= -0.1
                if dx >= self.reach_horiz_ratio and dy <= self.reach_vert_ratio and elbow_extended:
                    joint_conf = float(min(kcf[sh], kcf[wr]))
                    score = float(
                        np.clip(
                            0.58
                            + 0.22 * min(dx / self.reach_horiz_ratio - 0.5, 1.0)
                            + 0.18 * joint_conf,
                            0.0,
                            0.98,
                        )
                    )
                    reach_scores.append(
                        (score, f"{side}_arm_reach(dx_ratio={dx:.2f},dy_ratio={dy:.2f})")
                    )
        if reach_scores:
            best_score, reason = max(reach_scores, key=lambda item: item[0])
            conf = float(np.clip(best_score * min(1.0, person.person_conf + 0.12), 0.0, 0.98))
            return "handover_reach", conf, reason

        # 4. Idle / standing observer
        kpt_ratio = min(1.0, person.valid_keypoint_count / max(self.min_valid_keypoints, 1))
        idle_conf = float(
            np.clip(
                person.person_conf * (0.45 + 0.55 * person.mean_keypoint_conf) * kpt_ratio,
                0.0,
                0.97,
            )
        )
        return "idle", idle_conf, f"standing_idle(valid_kpts={person.valid_keypoint_count}/17)"

    def predict(
        self,
        persons: list[PersonPose],
        context: dict[str, Any] | None = None,
    ) -> IntentPrediction:
        """Predict collaborative intent from the supplied person poses."""
        ctx = context or {}
        if not persons:
            self.reset()
            return IntentPrediction(
                intent_class="none",
                confidence=0.0,
                planner_action="continue",
                model_name=self.model_name,
                model_version=self.model_version,
                scores=tuple(0.0 for _ in self.classes),
                window_start_ns=int(ctx.get("window_start_ns", ctx.get("stamp_ns", 0)) or 0),
                primary_person_index=-1,
                evidence="no_person_keypoints",
            )

        frame_id = str(ctx.get("frame_id", "camera_color_optical_frame"))
        y_up = bool(ctx.get("y_up", frame_id in ("mocap_world", "base_link", "map")))
        image_height = ctx.get("image_height")
        image_height = self.image_height if image_height is None else float(image_height)
        image_width = ctx.get("image_width")
        image_width = self.image_width if image_width is None else float(image_width)
        if image_height is not None and (not math.isfinite(image_height) or image_height <= 0):
            image_height = None
        if image_width is not None and (not math.isfinite(image_width) or image_width <= 0):
            image_height = None
        robot_xy = ctx.get("robot_xy")

        stamp = ctx.get("stamp_ns")
        stamp = (
            stamp if isinstance(stamp, int) and not isinstance(stamp, bool) and stamp > 0 else None
        )
        geometry = (frame_id, image_width, image_height)
        ordered = stamp is not None and (self._prev_stamp_ns is None or stamp > self._prev_stamp_ns)
        comparable = (
            ordered
            and self._prev_stamp_ns is not None
            and stamp - self._prev_stamp_ns <= _MAX_APPROACH_INTERVAL_NS
            and self._prev_camera_geometry == geometry
        )
        # O-39 indices are per-frame, so growth needs one visible person.
        scales = {}
        if not y_up and image_height is not None and ordered and len(persons) == 1:
            person = persons[0]
            x0, y0, x1, y1 = map(float, person.bbox_xyxy)
            if x1 > x0 and y1 > y0:
                scales[person.person_index] = self._body_scale(person)

        # Evaluate each person and pick highest safety-priority intent (tie-break by confidence)
        candidates: list[tuple[int, float, int, str, str]] = []
        for person in persons:
            scale_growth = 0.0
            if comparable and person.person_index in scales:
                prev_scale = self._prev_scales.get(person.person_index, 0.0)
                if prev_scale > 1e-4:
                    scale_growth = scales[person.person_index] / prev_scale - 1.0
            intent, conf, evidence = self._evaluate_person(
                person,
                y_up=y_up,
                image_height=image_height,
                robot_xy=robot_xy,
                scale_growth=scale_growth,
                workspace=ctx.get("workspace"),
                use_workspace=bool(ctx.get("use_workspace", False)),
            )
            role, aliases, priority = _INTENT_RULES[intent]
            if (
                priority < _WITHDRAW_PRIORITY
                and scale_growth <= -self.approach_growth_ratio
                and self._resolve_role_class("withdraw", ("withdraw",)) is not None
            ):
                withdraw_strength = (-scale_growth) / max(1e-3, self.approach_growth_ratio) * 0.5
                withdraw_conf = float(
                    np.clip(0.65 + 0.25 * np.clip(withdraw_strength, 0.0, 1.0), 0.0, 0.98)
                )
                conf = float(np.clip(withdraw_conf * person.person_conf / 0.85, 0.0, 0.98))
                evidence = f"scale_withdraw(growth={scale_growth:.2f},shrink={-scale_growth:.2f})"
                role, aliases, priority = "withdraw", ("withdraw",), _WITHDRAW_PRIORITY
            mapped = self._resolve_role_class(role, aliases)
            if mapped is None:
                mapped = "unknown"
                conf = 0.0
                evidence = (
                    f"unmapped_intent_role(role={role},raw_intent={intent},detail={evidence})"
                )
            candidates.append((priority, conf, person.person_index, mapped, evidence))

        self._prev_scales = scales
        self._prev_stamp_ns = stamp if ordered else None
        self._prev_camera_geometry = geometry
        _, best_conf, best_idx, best_intent, best_evidence = max(
            candidates, key=lambda item: (item[0], item[1])
        )
        class_scores = [0.0] * len(self.classes)
        if best_intent in self.classes:
            class_scores[self.classes.index(best_intent)] = round(best_conf, 4)
        return IntentPrediction(
            intent_class=best_intent,
            confidence=round(best_conf, 4),
            planner_action=self.low_conf_action
            if best_intent == "unknown"
            else self.class_actions.get(
                best_intent, DEFAULT_CLASS_ACTIONS.get(best_intent, "pause")
            ),
            model_name=self.model_name,
            model_version=self.model_version,
            scores=tuple(class_scores),
            window_start_ns=int(ctx.get("window_start_ns", ctx.get("stamp_ns", 0)) or 0),
            primary_person_index=best_idx,
            evidence=best_evidence,
        )
