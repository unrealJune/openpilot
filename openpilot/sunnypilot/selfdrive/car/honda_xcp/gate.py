"""Settings and vehicle gate for the Honda Bosch read-only XCP radar reader (xcpd) and the track refiner.

Three settings, all off by default and all read once per drive:

- HondaBoschRadarTracks: decode the Bosch-A object bank on CAN into radar tracks for radard
  (opendbc/car/honda/bosch_a_radar.py). No XCP involved.
- HondaXcpRadar: run xcpd. It reads the radar's own track table ("Array B") over read-only XCP and publishes
  it as the xcpRadar message. Nothing else changes.
- HondaXcpRadarRefine: let radard replace the speed of those radar tracks with the radar's own Doppler speed
  from XCP (track_refiner.py). Needs both settings above. XCP never creates a track or a lead.

The radar only answers XCP after its enable flag has been set once, parked, with enable_bosch_a_xcp.py.
"""
from opendbc.car.honda.values import HondaFlags
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP

TRACKS_KEY = "HondaBoschRadarTracks"
KEY = "HondaXcpRadar"
REFINE_KEY = "HondaXcpRadarRefine"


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
