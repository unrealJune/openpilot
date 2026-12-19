from types import SimpleNamespace

import pytest

from opendbc.car.honda.values import CAR, HondaFlags
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP
from openpilot.sunnypilot.selfdrive.car.honda_xcp import gate as radar_gate
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a import gate
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a.bosch_a_toggles import long_tuning_active, vehicle_supported


class FakeParams:
  def __init__(self, **on):
    self.on = on

  def get_bool(self, key):
    return bool(self.on.get(key, False))


def cp(fingerprint=CAR.ACURA_TLX_2G, long=True, brand='honda'):
  return SimpleNamespace(brand=brand, carFingerprint=str(fingerprint), openpilotLongitudinalControl=long, radarUnavailable=True,
                         flags=int(HondaFlags.BOSCH), notCar=False, passive=False, dashcamOnly=False, longitudinalActuatorDelay=0.5)


TRACKS = SimpleNamespace(flags=int(HondaFlagsSP.BOSCH_RADAR_TRACKS))
NO_TRACKS = SimpleNamespace(flags=0)
ALL = {gate.LONG_TUNING_KEY: True, radar_gate.TRACKS_KEY: True, radar_gate.LEAD_POLICY_KEY: True}


def test_off_by_default():
  assert gate.tuning_car(FakeParams(), cp(), TRACKS) is None
  assert gate.tuning_car(FakeParams(**{radar_gate.TRACKS_KEY: True, radar_gate.LEAD_POLICY_KEY: True}), cp(), TRACKS) is None


@pytest.mark.parametrize("CP", [cp(CAR.HONDA_CIVIC_2022), cp(long=False), cp(brand='toyota'), None])
def test_unsupported_cars_get_nothing(CP):
  assert gate.tuning_car(FakeParams(**ALL), CP, TRACKS) is None


def test_the_setting_alone_is_the_vision_only_tuning():
  car = gate.tuning_car(FakeParams(**{gate.LONG_TUNING_KEY: True}), cp(), TRACKS)
  assert vehicle_supported(car) and not long_tuning_active(car)
  assert car.longitudinalActuatorDelay == 0.5  # everything else reads through to CarParams


def test_the_radar_tuning_needs_tracks_on_this_drive_and_the_lead_policy():
  assert long_tuning_active(gate.tuning_car(FakeParams(**ALL), cp(), TRACKS))
  assert not long_tuning_active(gate.tuning_car(FakeParams(**ALL), cp(), NO_TRACKS))
  assert not long_tuning_active(gate.tuning_car(FakeParams(**{**ALL, radar_gate.LEAD_POLICY_KEY: False}), cp(), TRACKS))


def test_a_params_failure_fails_closed():
  class Broken:
    def get_bool(self, key):
      raise RuntimeError
  assert gate.tuning_car(Broken(), cp(), TRACKS) is None
