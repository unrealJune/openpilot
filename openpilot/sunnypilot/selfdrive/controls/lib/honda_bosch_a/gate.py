"""Setting and car gate for the Honda Bosch-A longitudinal tuning ported from Biscuit-Labs/openpilot.

HondaBoschLongTuning (off by default, read once per drive by plannerd). Biscuit Labs has no setting: their tuning is
always on for these cars. Here it is one switch.

Their modules decide what runs from two fields of CarParams (bosch_a_toggles.py):
- vehicle_supported(CP): a verified Bosch-A Honda with openpilot longitudinal. Runs HumanFollowing, HumanAcceleration,
  the brake release smoothing and the shorter plan read-ahead, with or without the radar.
- long_tuning_active(CP): the above and CP.radarUnavailable False. Runs Stock Brake Feel, the brake onset ramp, coast
  first, the need floor, the newborn-lead and implausible-drop bounds, and the stop gap.

On this fork CarParams.radarUnavailable stays True for these cars: the radar tracks are a setting (HondaBoschRadarTracks)
and so is the lead policy those radar parts were tuned against (HondaBoschLeadPolicy). tuning_car() therefore hands their
modules a view of CarParams whose radarUnavailable is False only when both are on for this drive.
"""
from openpilot.sunnypilot.selfdrive.car.honda_xcp import gate as radar_gate
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a.bosch_a_toggles import vehicle_supported

LONG_TUNING_KEY = "HondaBoschLongTuning"


class TuningCar:
  """CarParams as the ported modules read it: everything from CP, except radarUnavailable."""
  def __init__(self, CP, radar: bool):
    self._CP = CP
    self.radarUnavailable = not radar

  def __getattr__(self, name):
    return getattr(self._CP, name)


def tuning_car(params, CP, CP_SP):
  """The CarParams view to build the ported modules with, or None when the tuning is off or the car is not supported."""
  try:
    if not bool(params.get_bool(LONG_TUNING_KEY)) or not vehicle_supported(CP):
      return None
    return TuningCar(CP, radar=radar_gate.lead_policy_enabled(params, CP, CP_SP))
  except Exception:
    return None
