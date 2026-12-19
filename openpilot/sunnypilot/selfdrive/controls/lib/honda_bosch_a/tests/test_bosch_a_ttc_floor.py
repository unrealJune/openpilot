"""TTC-gated brake floor (honda_bosch_a_long.ttc_floor_target and its wiring in lead()): pure python, replay-only behavior."""
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a import honda_bosch_a_long as hb


def lead(d, v_rel, a=0.0, present=True):
  return SimpleNamespace(present=present, radar=True, radarTrackId=1, dRel=d, vRel=v_rel, aLeadK=a)


def at_ttc(ttc, closing=5.0):
  return lead(ttc * closing, -closing)


def floor(ttc, target):
  return hb.ttc_floor_target((at_ttc(ttc), None), target)


def make(monkeypatch, enabled=True):
  monkeypatch.setattr(hb, 'active_for', lambda CP: True)
  monkeypatch.setattr(hb, 'TTC_FLOOR_ENABLED', enabled)
  monkeypatch.setattr(hb, 'NEED_FLOOR_ENABLED', False)
  return hb.HondaBoschALongEnhancement(SimpleNamespace(radarUnavailable=False), 0.05)


def call(p, ld, target, **kw):
  d = {'lead_one': ld, 'lead_two': None, 'target': target, 'v_ego': 25.0, 'stopping': False, 'standstill': False,
       'reset_state': False, 'fcw': False}
  d.update(kw)
  return p.lead(**d)


@pytest.mark.parametrize('ttc', [3.0, 3.5, 6.5, 7.0, 12.0])
def test_no_effect_outside_window(ttc):
  assert floor(ttc, -1.0) == -1.0


@pytest.mark.parametrize('target', [-0.5, -0.4, 0.0, 0.7])
def test_no_effect_when_not_braking(target):
  assert floor(5.0, target) == target


def test_deepens_toward_floor():
  assert floor(5.0, -1.2) == pytest.approx(-1.5)


def test_deepening_capped():
  assert floor(5.0, -0.7) == pytest.approx(-1.05)


def test_never_lifts():
  assert floor(5.0, -2.2) == -2.2
  assert floor(5.0, -1.5) == -1.5


def test_continuity_at_window_edges():
  eps = 1e-4
  assert abs(floor(3.5 + eps, -1.0) - floor(3.5 - eps, -1.0)) < 1e-3
  assert abs(floor(6.5 - eps, -1.0) - floor(6.5 + eps, -1.0)) < 1e-3
  assert floor(4.0, -1.0) == pytest.approx(-1.35)  # edge of the plateau: floor -1.5 capped by max deepen
  assert floor(3.75, -1.0) == -1.0  # floor -0.75 is shallower than the candidate


def test_ramp_values():
  assert floor(3.75, -0.6) == pytest.approx(-0.75)  # floor -0.75, deepening 0.15 is under the cap
  assert floor(3.9, -0.6) == pytest.approx(-0.95)   # floor -1.2 would add 0.6: capped at 0.35


def test_no_lead_or_opening_lead():
  assert hb.ttc_floor_target((None, None), -1.0) == -1.0
  assert hb.ttc_floor_target((lead(25.0, 2.0), None), -1.0) == -1.0
  assert hb.ttc_floor_target((lead(25.0, -0.2), None), -1.0) == -1.0
  assert hb.ttc_floor_target((lead(25.0, -5.0, present=False), None), -1.0) == -1.0


def test_wired_in_lead_and_state_not_fed_back(monkeypatch):
  p = make(monkeypatch)
  ld = at_ttc(5.0)
  out = call(p, ld, -1.2)
  assert out == pytest.approx(-1.5)
  assert p.lead_prev == pytest.approx(-1.2)  # the law's state is the pre-floor value


def test_flag_off_is_baseline(monkeypatch):
  p = make(monkeypatch, enabled=False)
  assert call(p, at_ttc(5.0), -1.2) == pytest.approx(-1.2)


@pytest.mark.parametrize('kw', [{'driver_override': True}, {'stopping': True}, {'fcw': True}, {'ttc_floor': False}])
def test_inactive_with_pedal_stopping_fcw_nofloor(monkeypatch, kw):
  p = make(monkeypatch)
  assert call(p, at_ttc(5.0), -1.2, **kw) == pytest.approx(-1.2)


def test_inactive_in_emergency(monkeypatch):
  p = make(monkeypatch)
  ld = lead(30.0, -6.0, a=-2.5)  # TTC 5 s, lead braking hard: emergency latch
  assert call(p, ld, -1.2) == pytest.approx(-1.2)
  assert p.emergency


def test_inactive_without_lead_or_when_reset(monkeypatch):
  p = make(monkeypatch)
  assert call(p, None, -1.2) == pytest.approx(-1.2)
  assert call(p, at_ttc(5.0), -1.2, reset_state=True) == pytest.approx(-1.2)


def test_applies_with_need_floor_off(monkeypatch):
  # upstream planner call shape: floor=False (no need floor) must still get the TTC floor
  p = make(monkeypatch)
  assert call(p, at_ttc(5.0), -1.2, floor=False, ttc_floor=True) == pytest.approx(-1.5)
  assert call(p, at_ttc(5.0), -1.2, floor=False) == pytest.approx(-1.5)  # ttc_floor defaults on


def test_driver_override_blocks_with_need_floor_off(monkeypatch):
  p = make(monkeypatch)
  assert call(p, at_ttc(5.0), -1.2, floor=False, driver_override=True) == pytest.approx(-1.2)
