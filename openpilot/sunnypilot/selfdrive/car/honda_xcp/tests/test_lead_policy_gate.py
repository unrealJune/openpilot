"""Settings gate for the Bosch-A lead policy and how radard is built from the settings."""
from pathlib import Path
from types import SimpleNamespace

from opendbc.car.honda.values import HondaFlags
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP
from openpilot.selfdrive.controls import radard
from openpilot.sunnypilot.selfdrive.car.honda_xcp import gate, lead_policy
from openpilot.sunnypilot.selfdrive.car.honda_xcp.track_refiner import XcpTrackRefiner

TRACKS = SimpleNamespace(flags=int(HondaFlagsSP.BOSCH_RADAR_TRACKS))
NO_TRACKS = SimpleNamespace(flags=0)


class _P:
  def __init__(self, *on):
    self.on = set(on)

  def get_bool(self, key):
    return key in self.on


def _cp(flags=int(HondaFlags.BOSCH), brand="honda"):
  return SimpleNamespace(brand=brand, flags=flags, notCar=False, passive=False, dashcamOnly=False, radarDelay=0.1)


def test_lead_policy_gate():
  cp = _cp()
  assert gate.lead_policy_enabled(_P(), cp, TRACKS) is False
  assert gate.lead_policy_enabled(_P("HondaBoschLeadPolicy"), cp, TRACKS) is True
  assert gate.lead_policy_enabled(_P("HondaBoschLeadPolicy"), cp, NO_TRACKS) is False   # no object bank tracks this drive
  assert gate.lead_policy_enabled(_P("HondaBoschLeadPolicy"), cp, None) is False
  assert gate.lead_policy_enabled(_P("HondaBoschLeadPolicy"), _cp(flags=int(HondaFlags.BOSCH | HondaFlags.BOSCH_RADARLESS)), TRACKS) is False
  assert gate.lead_policy_enabled(_P("HondaBoschLeadPolicy"), _cp(brand="toyota"), TRACKS) is False


def test_xcp_lead_rules_gate_needs_policy_and_refine():
  cp = _cp()
  everything = ("HondaBoschLeadPolicy", "HondaXcpRadar", "HondaXcpRadarRefine", "HondaXcpLeadRules")
  assert gate.xcp_lead_rules_enabled(_P(*everything), cp, TRACKS) is True
  for missing in everything:
    assert gate.xcp_lead_rules_enabled(_P(*(k for k in everything if k != missing)), cp, TRACKS) is False, missing
  assert gate.xcp_lead_rules_enabled(_P(*everything), cp, NO_TRACKS) is False


def test_radard_is_stock_with_everything_off(monkeypatch):
  monkeypatch.setattr(lead_policy, "XCP_LEAD_POLICY", False)
  for params, cp_sp in ((_P(), TRACKS), (_P("HondaBoschLeadPolicy", "HondaXcpRadar", "HondaXcpRadarRefine"), NO_TRACKS)):
    rd = radard.honda_radard(params, _cp(), cp_sp)
    assert rd.honda_bosch_a is None and rd.xcp_refiner is None and rd.optional_services == []
  rd = radard.honda_radard(_P("HondaBoschLeadPolicy"), _cp(brand="toyota", flags=0), TRACKS)
  assert rd.honda_bosch_a is None and rd.xcp_refiner is None and rd.optional_services == []


def test_radard_refine_without_policy_uses_the_track_refiner(monkeypatch):
  monkeypatch.setattr(lead_policy, "XCP_LEAD_POLICY", False)
  rd = radard.honda_radard(_P("HondaXcpRadar", "HondaXcpRadarRefine"), _cp(), TRACKS)
  assert rd.honda_bosch_a is None and isinstance(rd.xcp_refiner, XcpTrackRefiner)
  assert rd.optional_services == ["xcpRadar"]


def test_radard_policy_owns_xcp_and_arms_the_rules_only_when_set(monkeypatch):
  monkeypatch.setattr(lead_policy, "XCP_LEAD_POLICY", False)
  rd = radard.honda_radard(_P("HondaBoschLeadPolicy"), _cp(), TRACKS)
  assert isinstance(rd.honda_bosch_a, lead_policy.BoschALeadPolicy) and rd.honda_bosch_a.xcp_assist is False
  assert rd.xcp_refiner is None and rd.optional_services == ["hondaRadarPointStatus"]
  assert lead_policy.XCP_LEAD_POLICY is False

  rd = radard.honda_radard(_P("HondaBoschLeadPolicy", "HondaXcpRadar", "HondaXcpRadarRefine"), _cp(), TRACKS)
  assert rd.honda_bosch_a.xcp_assist is True and rd.xcp_refiner is None   # never both: the policy does the XCP speed work
  assert rd.honda_bosch_a._xcp_path is None                               # XCP only from the xcpRadar message
  assert rd.optional_services == ["xcpRadar", "hondaRadarPointStatus"]
  assert lead_policy.XCP_LEAD_POLICY is False

  radard.honda_radard(_P("HondaBoschLeadPolicy", "HondaXcpRadar", "HondaXcpRadarRefine", "HondaXcpLeadRules"), _cp(), TRACKS)
  assert lead_policy.XCP_LEAD_POLICY is True
  # and it is disarmed again by a start without the setting
  radard.honda_radard(_P("HondaBoschLeadPolicy", "HondaXcpRadar", "HondaXcpRadarRefine"), _cp(), TRACKS)
  assert lead_policy.XCP_LEAD_POLICY is False


def test_every_setting_is_a_listed_param_and_off_by_default():
  keys_h = (Path(__file__).resolve().parents[5] / 'common' / 'params_keys.h').read_text()
  for key in (gate.TRACKS_KEY, gate.KEY, gate.REFINE_KEY, gate.LEAD_POLICY_KEY, gate.XCP_LEAD_RULES_KEY):
    assert '{"' + key + '", {PERSISTENT | BACKUP, BOOL, "0"}}' in keys_h, key


def test_anchor_only_gate_needs_the_xcp_lead_rules():
  cp = _cp()
  everything = ("HondaBoschLeadPolicy", "HondaXcpRadar", "HondaXcpRadarRefine", "HondaXcpLeadRules", "HondaXcpAnchorOnly")
  assert gate.xcp_anchor_only_enabled(_P(*everything), cp, TRACKS) is True
  for missing in everything:
    assert gate.xcp_anchor_only_enabled(_P(*(k for k in everything if k != missing)), cp, TRACKS) is False, missing
  assert gate.xcp_anchor_only_enabled(_P(*everything), cp, NO_TRACKS) is False
