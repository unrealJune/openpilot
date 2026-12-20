"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from types import SimpleNamespace
from unittest import mock

import pytest
import raylib_nb as rl

from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.selfdrive.ui.sunnypilot.onroad import radar_overlay
from openpilot.selfdrive.ui.sunnypilot.onroad.radar_overlay import RadarOverlay, RadarOverlayOptions, build_scene, point_label, status_text
from openpilot.selfdrive.ui.ui_state import ui_state

RECT = rl.Rectangle(0, 0, 2160, 1080)


def radar_point(track_id, d_rel, y_rel=0.0, v_rel=0.0, measured=True):
  return SimpleNamespace(trackId=track_id, dRel=d_rel, yRel=y_rel, vRel=v_rel, deprecated=SimpleNamespace(measured=measured))


def lead(present=False, radar=False, track_id=-1):
  return SimpleNamespace(present=present, radar=radar, radarTrackId=track_id)


def radar_state(lead_one=None, lead_two=None):
  return SimpleNamespace(leadOne=lead_one or lead(), leadTwo=lead_two or lead())


def model(x=None, y=0.0, prob=0.9):
  if x is None:
    return SimpleNamespace(leadsV3=[])
  return SimpleNamespace(leadsV3=[SimpleNamespace(prob=prob, x=[x], y=[y])])


def project(d_rel, y_rel):
  return (1080 - y_rel * 100, 900 - d_rel * 5)


class FakeSubMaster(dict):
  def __init__(self, data):
    super().__init__(data)
    self.alive = dict.fromkeys(data, True)
    self.valid = dict.fromkeys(data, True)


POINTS = [radar_point(412, 22.0, 0.2, -1.4), radar_point(418, 30.0, 3.6), radar_point(431, 40.0, -3.8, measured=False)]


class TestBuildScene:
  def test_marks_the_tracks_radard_matched(self):
    scene = build_scene(POINTS, radar_state(lead(True, True, 412), lead(True, True, 431)), model(), project)
    assert [p.lead for p in scene.points] == [1, 0, 2]
    assert scene.lead_point.track_id == 412
    assert [p.measured for p in scene.points] == [True, True, False]
    assert scene.points[1].screen == project(30.0, 3.6)

  def test_vision_only_lead_matches_no_track(self):
    scene = build_scene(POINTS, radar_state(lead(True, False, -1)), model(25.0), project)
    assert all(p.lead == 0 for p in scene.points)
    assert scene.lead_point is None and scene.lead_present and scene.gap is None

  def test_vision_lead_is_in_the_radar_frame(self):
    scene = build_scene(POINTS, radar_state(lead(True, True, 412)), model(22.0 + RADAR_TO_CAMERA + 1.5, -0.2), project)
    assert scene.vision == pytest.approx((23.5, 0.2))
    assert scene.gap == pytest.approx(1.5)
    assert scene.vision_screen == pytest.approx(project(23.5, 0.2))

  def test_unlikely_vision_lead_is_ignored(self):
    scene = build_scene(POINTS, radar_state(lead(True, True, 412)), model(24.0, prob=0.3), project)
    assert scene.vision is None and scene.gap is None

  def test_works_without_radar_state(self):
    scene = build_scene(POINTS, None, model(), project)
    assert len(scene.points) == 3 and scene.lead_point is None and not scene.lead_present


class TestText:
  def test_labels(self):
    scene = build_scene(POINTS, radar_state(lead(True, True, 412)), model(), project)
    assert [point_label(p) for p in scene.points] == ["412 | 22 m | -1.4 m/s", "418 | 30 m", "431 | 40 m | coasting"]

  def test_status(self):
    matched = radar_state(lead(True, True, 412))
    assert status_text(build_scene(POINTS, matched, model(25.02), project)) == "3 tracks | lead 412 matched | gap 1.5 m"
    assert status_text(build_scene(POINTS, matched, model(), project)) == "3 tracks | lead 412 matched"
    assert status_text(build_scene(POINTS[:1], radar_state(lead(True)), model(), project)) == "1 track | lead vision only"
    assert status_text(build_scene([], radar_state(), model(), project)) == "0 tracks | no lead"


class TestDraw:
  def setup_method(self):
    self.calls = []

    def record(name):
      return lambda *args: self.calls.append((name, args))

    self.rl = SimpleNamespace(Vector2=rl.Vector2, Rectangle=rl.Rectangle, Color=rl.Color,
                              **{name: record(name) for name in ("draw_circle_v", "draw_ring", "draw_line_ex",
                                                                 "draw_rectangle_rounded", "draw_text_ex")})
    self.overlay = object.__new__(RadarOverlay)
    self.overlay._font = None
    self.renderer = SimpleNamespace(
      _path=SimpleNamespace(raw_points=[]), _camera_offset=0.0, _path_offset_z=1.2,
      _map_to_screen=lambda x, y, z: (1080 + y * 100, 900 - x * 5),
    )
    self.sm = FakeSubMaster({"radarTracks": SimpleNamespace(points=POINTS), "radarState": radar_state(lead(True, True, 412)),
                             "modelV2": model(25.0)})

  def _draw(self, mode, status=False, received=True):
    self.calls.clear()
    with mock.patch.object(radar_overlay, "rl", self.rl), \
         mock.patch.object(radar_overlay, "measure_text_cached", lambda font, text, size, spacing: rl.Vector2(len(text) * 16, size)), \
         mock.patch.object(radar_overlay, "get_bottom_dev_ui_offset", lambda: 0), \
         mock.patch.object(ui_state, "radar_overlay", mode), \
         mock.patch.object(ui_state, "radar_overlay_status", status), \
         mock.patch.object(ui_state, "received_since_started", lambda service: received):
      self.overlay.draw(self.renderer, self.sm, RECT)
    return self.calls

  def _texts(self):
    return [args[1] for name, args in self.calls if name == "draw_text_ex"]

  def test_off_draws_nothing(self):
    assert self._draw(RadarOverlayOptions.OFF, status=True) == []

  def test_nothing_before_radar_tracks_arrive(self):
    assert self._draw(RadarOverlayOptions.MATCHING, status=True, received=False) == []
    self.sm.alive["radarTracks"] = False
    assert self._draw(RadarOverlayOptions.MATCHING, status=True) == []

  def test_points_only(self):
    calls = self._draw(RadarOverlayOptions.POINTS)
    assert sorted(self._texts()) == ["412 | 22 m | -1.4 m/s", "418 | 30 m", "431 | 40 m | coasting"]
    assert sum(name == "draw_ring" for name, _ in calls) == 1  # the unmeasured point
    assert not any(name == "draw_line_ex" for name, _ in calls)

  def test_matching_links_lead_track_to_vision_lead(self):
    calls = self._draw(RadarOverlayOptions.MATCHING)
    lines = [args for name, args in calls if name == "draw_line_ex"]
    assert len(lines) == 5  # link + four diamond edges
    link_start, link_end = lines[0][0], lines[0][1]
    assert (link_start.x, link_start.y) == pytest.approx((1080 - 0.2 * 100, 900 - 22.0 * 5))
    assert (link_end.x, link_end.y) == pytest.approx((1080, 900 - (25.0 - RADAR_TO_CAMERA) * 5))

  def test_status_strip_is_its_own_setting(self):
    self._draw(RadarOverlayOptions.POINTS, status=False)
    assert not any("tracks" in text for text in self._texts())
    self._draw(RadarOverlayOptions.POINTS, status=True)
    assert self._texts()[-1] == "3 tracks | lead 412 matched | gap 1.5 m"

  def test_points_off_screen_are_skipped(self):
    self.renderer._map_to_screen = lambda x, y, z: (5000, 5000)
    assert self._draw(RadarOverlayOptions.MATCHING) == []
