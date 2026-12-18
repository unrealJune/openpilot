"""Stand-ins that let the lead policy tests from Biscuit-Labs/openpilot run against this fork's radard and car interface."""
from types import SimpleNamespace

from opendbc.car import gen_empty_fingerprint
from opendbc.car.honda.interface import CarInterface as HondaInterface
from opendbc.car.honda.values import CAR as HondaCAR
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP
from openpilot.selfdrive.controls import radard
from openpilot.sunnypilot.selfdrive.car.honda_xcp.lead_policy import BoschALeadPolicy

CP_STUB = SimpleNamespace(brand="honda", flags=0)
CP_SP_STUB = SimpleNamespace(flags=0)
# CarParamsSP with the object bank decoder on (the HondaBoschRadarTracks setting)
CP_SP_TRACKS = SimpleNamespace(flags=int(HondaFlagsSP.BOSCH_RADAR_TRACKS))


def RadarD(delay: float = 0.0, *, honda_bosch_a_radar: bool = False, honda_bosch_a_xcp_assist: bool = False):
  """radard.RadarD as Biscuit Labs' tests construct it: the lead policy on or off, XCP assist on or off."""
  policy = BoschALeadPolicy(xcp_assist=honda_bosch_a_xcp_assist) if honda_bosch_a_radar else None
  return radard.RadarD(CP_STUB, CP_SP_STUB, delay, honda_bosch_a=policy)


def honda_cp(candidate=HondaCAR.HONDA_CIVIC_BOSCH, *, radar_unavailable: bool = False):
  """CarParams as on a drive with the object bank decoder on (radarUnavailable False), unless told otherwise."""
  cp = HondaInterface.get_params(candidate, gen_empty_fingerprint(), [], True, False, False)
  cp.radarUnavailable = radar_unavailable
  return cp


def require_value(value):
  assert value is not None
  return value
