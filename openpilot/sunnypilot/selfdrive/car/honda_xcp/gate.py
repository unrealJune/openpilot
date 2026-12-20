"""Settings and vehicle gate for the Honda Bosch read-only XCP radar reader (xcpd) and the track refiner.

Three settings, all off by default and all read once per drive:

- HondaBoschRadarTracks: decode the Bosch-A object bank on CAN into radar tracks for radard
  (opendbc/car/honda/bosch_a_radar.py). No XCP involved.
- HondaXcpRadar: run xcpd. It reads the radar's own track table ("Array B") over read-only XCP and publishes
  it as the xcpRadar message. Nothing else changes.
- HondaXcpRadarRefine: let radard replace the speed of those radar tracks with the radar's own Doppler speed
  from XCP (track_refiner.py). Needs both settings above. XCP never creates a track or a lead.

Two more, for radard's lead selection (ported from Biscuit-Labs/openpilot):

- HondaBoschLeadPolicy: replace stock radard's lead selection with the Bosch-A lead policy (lead_policy.py).
  Needs HondaBoschRadarTracks. With HondaXcpRadarRefine also on, the policy does the XCP speed work itself
  (filtered and step limited) and track_refiner.py is not used.
- HondaXcpLeadRules: the extra alpha XCP lead rules on top of the policy (xcp_lead_rules.py). Needs
  HondaBoschLeadPolicy and HondaXcpRadarRefine.

One more for the lead selection, with no toggle in the UI:

- HondaXcpAnchorOnly: the object bank track only says WHICH car is the lead. A bank track is published as the lead
  only while an XCP target is paired to it (range and speed then come from XCP); an unpaired bank track is never
  published, the camera lead is used instead, as on a car with no radar. Needs HondaXcpLeadRules.
  Set it with: echo -n 1 > /data/params/d/HondaXcpAnchorOnly

One debug setting, with no toggle in the UI:

- HondaXcpAebProbe: xcpd also reads the radar's AEB and accel request state (the struct it packs 0x1DF from) and
  adds it to the 20 Hz log event. Read only, nothing uses it for control. Needs HondaXcpRadar and a radar
  firmware whose address is known. Set it with: echo -n 1 > /data/params/d/HondaXcpAebProbe

One setting that makes xcpd write to the radar, with no toggle in the UI:

- HondaXcpRadarListen: openpilot longitudinal silences the radar (UDS 28 83 03), which on this firmware also stops
  its CAN receive, so it never hears the engine start or the car's speed again: no targets if the engine was off
  at that moment, and moving leads labelled stationary. With this on, xcpd turns the radar's receive group back on
  with one byte written to RAM over XCP; transmit stays off, and an ignition cycle undoes it. Needs HondaXcpRadar,
  a radar firmware whose addresses are known (36802-TGV-A060), and a panda safety build that lets the two write
  frames through. Set it with: echo -n 1 > /data/params/d/HondaXcpRadarListen

The radar only answers XCP after its enable flag has been set once, parked, with enable_bosch_a_xcp.py.
"""
from opendbc.car.honda.values import HondaFlags
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP

TRACKS_KEY = "HondaBoschRadarTracks"
KEY = "HondaXcpRadar"
REFINE_KEY = "HondaXcpRadarRefine"
LEAD_POLICY_KEY = "HondaBoschLeadPolicy"
XCP_LEAD_RULES_KEY = "HondaXcpLeadRules"
ANCHOR_ONLY_KEY = "HondaXcpAnchorOnly"
AEB_PROBE_KEY = "HondaXcpAebProbe"
RX_LISTEN_KEY = "HondaXcpRadarListen"


def supported(CP) -> bool:
  """Honda/Acura Bosch cars that have a radar: not radarless, not CAN FD. Fails closed on anything unexpected."""
  try:
    if CP is None or CP.brand != "honda" or CP.notCar or CP.passive or CP.dashcamOnly:
      return False
    flags = int(CP.flags)
    if not flags & int(HondaFlags.BOSCH):
      return False
    return not flags & int(HondaFlags.BOSCH_RADARLESS | HondaFlags.BOSCH_CANFD)
  except (AttributeError, TypeError, ValueError, OverflowError):
    return False


def xcpd_enabled(params, CP) -> bool:
  try:
    return supported(CP) and bool(params.get_bool(KEY))
  except Exception:
    return False


def aeb_probe_wanted(params, CP) -> bool:
  """xcpd's gate for the debug AEB state probe."""
  try:
    return xcpd_enabled(params, CP) and bool(params.get_bool(AEB_PROBE_KEY))
  except Exception:
    return False


def rx_listen_wanted(params, CP) -> bool:
  """xcpd's gate for turning a silenced radar's receive group back on (a one-byte RAM write over XCP)."""
  try:
    return xcpd_enabled(params, CP) and bool(params.get_bool(RX_LISTEN_KEY))
  except Exception:
    return False


def refine_wanted(params, CP) -> bool:
  """Both XCP settings are on for a supported car. Used by xcpd, which does not have CarParamsSP."""
  try:
    return xcpd_enabled(params, CP) and bool(params.get_bool(REFINE_KEY))
  except Exception:
    return False


def refine_enabled(params, CP, CP_SP) -> bool:
  """radard's gate: refine_wanted, and this drive actually has object bank tracks to refine."""
  try:
    return refine_wanted(params, CP) and bool(int(CP_SP.flags) & int(HondaFlagsSP.BOSCH_RADAR_TRACKS))
  except Exception:
    return False


def lead_policy_enabled(params, CP, CP_SP) -> bool:
  """radard's gate for the Bosch-A lead policy: a supported car, object bank tracks on this drive, and the setting."""
  try:
    return (supported(CP) and bool(int(CP_SP.flags) & int(HondaFlagsSP.BOSCH_RADAR_TRACKS)) and
            bool(params.get_bool(LEAD_POLICY_KEY)))
  except Exception:
    return False


def xcp_lead_rules_enabled(params, CP, CP_SP) -> bool:
  """The alpha XCP lead rules: the lead policy and the XCP refine setting both on, and the setting."""
  try:
    return (lead_policy_enabled(params, CP, CP_SP) and refine_enabled(params, CP, CP_SP) and
            bool(params.get_bool(XCP_LEAD_RULES_KEY)))
  except Exception:
    return False


def xcp_anchor_only_enabled(params, CP, CP_SP) -> bool:
  """radard's gate for anchor-only leads: the XCP lead rules are on, and the setting."""
  try:
    return xcp_lead_rules_enabled(params, CP, CP_SP) and bool(params.get_bool(ANCHOR_ONLY_KEY))
  except Exception:
    return False
