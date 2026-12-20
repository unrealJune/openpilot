"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import raylib_nb as rl
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.selfdrive.ui.sunnypilot.onroad.developer_ui import get_bottom_dev_ui_offset
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached

# The vision lead is drawn RADAR_TO_CAMERA closer, the frame radard compares it with radar tracks in, so the link shows
# the gap radard actually matched across.
VISION_LEAD_MIN_PROB = 0.5

Projector = Callable[[float, float], tuple[float, float] | None]

LEAD_COLOR = rl.Color(93, 202, 165, 255)
LEAD_OUTLINE_COLOR = rl.Color(4, 52, 44, 255)
TRACK_COLOR = rl.Color(190, 190, 190, 230)
COASTING_COLOR = rl.Color(239, 159, 39, 255)
VISION_COLOR = rl.Color(175, 169, 236, 255)
LABEL_BG_COLOR = rl.Color(0, 0, 0, 170)
LEAD_TEXT_COLOR = rl.Color(159, 225, 203, 255)
TRACK_TEXT_COLOR = rl.Color(215, 215, 215, 255)
COASTING_TEXT_COLOR = rl.Color(250, 199, 117, 255)
STATUS_TEXT_COLOR = rl.Color(239, 239, 239, 255)

LABEL_FONT_SIZE = 32
LEAD_LABEL_FONT_SIZE = 38
STATUS_FONT_SIZE = 36
LABEL_PAD_X = 12
LABEL_PAD_Y = 5
SCREEN_MARGIN = 20
STATUS_LEFT = 340  # clears the driver monitoring icon in the bottom left corner


class RadarOverlayOptions:
  OFF = 0
  POINTS = 1
  MATCHING = 2


@dataclass
class OverlayPoint:
  track_id: int
  d_rel: float
  y_rel: float
  v_rel: float
  measured: bool
  lead: int = 0  # 1: radarState.leadOne uses this track, 2: leadTwo, 0: neither
  screen: tuple[float, float] | None = None


@dataclass
class OverlayScene:
  points: list[OverlayPoint] = field(default_factory=list)
  lead_point: OverlayPoint | None = None  # the track radard matched for leadOne
  lead_present: bool = False
  vision: tuple[float, float] | None = None  # vision lead (dRel, yRel) in the radar's frame
  vision_screen: tuple[float, float] | None = None
  gap: float | None = None  # m between the matched track and the vision lead


def _lead_track_id(lead) -> int | None:
  if lead is not None and lead.present and lead.radar:
    return int(lead.radarTrackId)
  return None


def build_scene(points, radar_state, model, project: Projector) -> OverlayScene:
  """Sort the radar's points into lead / other and locate the vision lead. No drawing."""
  scene = OverlayScene()

  lead_one = radar_state.leadOne if radar_state is not None else None
  lead_two = radar_state.leadTwo if radar_state is not None else None
  lead_one_id = _lead_track_id(lead_one)
  lead_two_id = _lead_track_id(lead_two)
  scene.lead_present = bool(lead_one is not None and lead_one.present)

  for pt in points:
    track_id = int(pt.trackId)
    lead = 1 if track_id == lead_one_id else 2 if track_id == lead_two_id else 0
    point = OverlayPoint(track_id, float(pt.dRel), float(pt.yRel), float(pt.vRel), bool(pt.deprecated.measured), lead,
                         project(float(pt.dRel), float(pt.yRel)))
    scene.points.append(point)
    if lead == 1:
      scene.lead_point = point

  leads = model.leadsV3 if model is not None else []
  if len(leads) > 0 and leads[0].prob > VISION_LEAD_MIN_PROB and len(leads[0].x) > 0 and len(leads[0].y) > 0:
    scene.vision = (float(leads[0].x[0]) - RADAR_TO_CAMERA, -float(leads[0].y[0]))
    scene.vision_screen = project(*scene.vision)

  if scene.lead_point is not None and scene.vision is not None:
    scene.gap = math.hypot(scene.lead_point.d_rel - scene.vision[0], scene.lead_point.y_rel - scene.vision[1])

  return scene


def point_label(point: OverlayPoint) -> str:
  text = f"{point.track_id} | {point.d_rel:.0f} m"
  if point.lead:
    text += f" | {point.v_rel:+.1f} m/s"
  if not point.measured:
    text += " | coasting"
  return text


def status_text(scene: OverlayScene) -> str:
  count = len(scene.points)
  text = f"{count} track{'' if count == 1 else 's'}"
  if scene.lead_point is not None:
    text += f" | lead {scene.lead_point.track_id} matched"
    if scene.gap is not None:
      text += f" | gap {scene.gap:.1f} m"
  elif scene.lead_present:
    text += " | lead vision only"
  else:
    text += " | no lead"
  return text


def point_radius(d_rel: float, lead: bool) -> float:
  radius = min(max(24.0 - d_rel * 0.15, 9.0), 22.0)
  return radius * 1.35 if lead else radius


class RadarOverlay:
  def __init__(self):
    self._font = gui_app.font(FontWeight.SEMI_BOLD)

  def draw(self, renderer, sm, rect: rl.Rectangle):
    mode = ui_state.radar_overlay
    if mode == RadarOverlayOptions.OFF or not ui_state.received_since_started("radarTracks") or not sm.alive["radarTracks"]:
      return

    def project(d_rel: float, y_rel: float) -> tuple[float, float] | None:
      # same placement as the lead chevron: on the model's path surface at that distance
      path = renderer._path.raw_points
      z = 0.0
      if len(path):
        idx = renderer._get_path_length_idx(path[:, 0], d_rel)
        z = path[idx, 2]
      return renderer._map_to_screen(d_rel, -y_rel + renderer._camera_offset, z + renderer._path_offset_z)

    radar_state = sm["radarState"] if sm.valid["radarState"] else None
    scene = build_scene(sm["radarTracks"].points, radar_state, sm["modelV2"], project)

    # far to near so the closest points end up on top
    for point in sorted(scene.points, key=lambda p: -p.d_rel):
      if point.screen is not None and self._on_screen(point.screen, rect):
        self._draw_point(point, rect)

    if mode == RadarOverlayOptions.MATCHING:
      self._draw_matching(scene, rect)

    if ui_state.radar_overlay_status:
      self._draw_status(scene, rect)

  @staticmethod
  def _on_screen(pos: tuple[float, float], rect: rl.Rectangle) -> bool:
    return rect.x <= pos[0] <= rect.x + rect.width and rect.y <= pos[1] <= rect.y + rect.height

  def _draw_point(self, point: OverlayPoint, rect: rl.Rectangle):
    x, y = point.screen
    radius = point_radius(point.d_rel, point.lead == 1)
    center = rl.Vector2(x, y)

    if not point.measured:
      rl.draw_ring(center, radius - 5, radius, 0, 360, 36, COASTING_COLOR)
      text_color = COASTING_TEXT_COLOR
    elif point.lead:
      rl.draw_circle_v(center, radius + 3, LEAD_OUTLINE_COLOR)
      rl.draw_circle_v(center, radius, LEAD_COLOR)
      text_color = LEAD_TEXT_COLOR
    else:
      rl.draw_circle_v(center, radius, TRACK_COLOR)
      text_color = TRACK_TEXT_COLOR
    if point.lead and not point.measured:
      rl.draw_ring(center, radius + 3, radius + 7, 0, 360, 36, LEAD_COLOR)
      text_color = LEAD_TEXT_COLOR

    font_size = LEAD_LABEL_FONT_SIZE if point.lead else LABEL_FONT_SIZE
    self._draw_label(point_label(point), x, y - radius - 12, font_size, text_color, rect)

  def _draw_matching(self, scene: OverlayScene, rect: rl.Rectangle):
    if scene.vision_screen is None or not self._on_screen(scene.vision_screen, rect):
      return

    x, y = scene.vision_screen
    lead = scene.lead_point
    if lead is not None and lead.screen is not None:
      rl.draw_line_ex(rl.Vector2(*lead.screen), rl.Vector2(x, y), 5, VISION_COLOR)

    size = point_radius(scene.vision[0], True)
    corners = [rl.Vector2(x, y - size), rl.Vector2(x + size, y), rl.Vector2(x, y + size), rl.Vector2(x - size, y)]
    for i, corner in enumerate(corners):
      rl.draw_line_ex(corner, corners[(i + 1) % 4], 5, VISION_COLOR)

  def _draw_label(self, text: str, center_x: float, bottom_y: float, font_size: int, color: rl.Color, rect: rl.Rectangle):
    size = measure_text_cached(self._font, text, font_size, 0)
    width = size.x + 2 * LABEL_PAD_X
    height = font_size + 2 * LABEL_PAD_Y
    x = min(max(center_x - width / 2, rect.x + SCREEN_MARGIN), rect.x + rect.width - width - SCREEN_MARGIN)
    y = min(max(bottom_y - height, rect.y + SCREEN_MARGIN), rect.y + rect.height - height - SCREEN_MARGIN)
    rl.draw_rectangle_rounded(rl.Rectangle(x, y, width, height), 0.3, 8, LABEL_BG_COLOR)
    rl.draw_text_ex(self._font, text, rl.Vector2(x + LABEL_PAD_X, y + LABEL_PAD_Y), font_size, 0, color)

  def _draw_status(self, scene: OverlayScene, rect: rl.Rectangle):
    text = status_text(scene)
    size = measure_text_cached(self._font, text, STATUS_FONT_SIZE, 0)
    width = size.x + 2 * LABEL_PAD_X
    height = STATUS_FONT_SIZE + 2 * LABEL_PAD_Y
    x = rect.x + STATUS_LEFT
    y = rect.y + rect.height - height - SCREEN_MARGIN * 2 - get_bottom_dev_ui_offset()
    rl.draw_rectangle_rounded(rl.Rectangle(x, y, width, height), 0.3, 8, LABEL_BG_COLOR)
    rl.draw_text_ex(self._font, text, rl.Vector2(x + LABEL_PAD_X, y + LABEL_PAD_Y), STATUS_FONT_SIZE, 0, STATUS_TEXT_COLOR)
