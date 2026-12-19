"""Bosch-A stop-and-go: hold the stop behind a stopped car, and no gas while crawling inside the stop gap.

Owner 2026-10-29, route 46 (00000046--852fb6caa2, 15:30-15:55, a white Audi braking over and over at walking speed):
"comma still got a little too close at times". From the car's own log (rlog seg 15, sendcan ACC_CONTROL):
  15:37.92: stopped 4.1 m behind the stopped Audi (radar vLead <= 0.42). The model's shouldStop dropped for 2 frames and
    the MPC's own stop flag was false, so longcontrol went stopping -> pid -> stopping. Those 0.1 s sent
    STANDSTILL_RELEASE=1, BRAKE_REQUEST=0 and gas 35-38; back in stopping the brake restarted from -0.06 at 0.3 m/s^3.
    The car rolled off at 15:38.40 with no pedal pressed, reached 0.73 m/s and stopped again at 2.98 m.
  15:39 and 15:52: crawling at 0.55-0.82 m/s, 3.6 m behind the Audi rolling at 0.7. The planner's own speed (the MPC
    start state) read 0.07-0.29, so its gap law saw nothing to brake for; the model asked +0.11 at 3.67 m and the car
    closed to 2.86 m.

So, on a Bosch-A Honda, with a radar lead:
  1. Stop hold: once stopped with the lead closer than HOLD_D_M and slower than RELEASE_LEAD_V, shouldStop stays on
     (no standstill release, no gas) until the lead pulls off (vLead >= RELEASE_LEAD_V and at least RELEASE_DV faster
     than us) or the radar loses it. RELEASE_LEAD_V is Dom's breakaway lead speed
     (lead_takeoff.BREAKAWAY_MIN_LEAD_SPEED), so a real departure still releases. After such a departure no new hold
     starts on a different radar track for RELAUNCH_GUARD_S (see the constant).
  2. Crawl cap: under CRAWL_V_MAX the target is capped at NO_GAS_ACCEL inside CRAWL_CLOSE_D_M unless the lead is pulling
     away at least RELEASE_DV faster than us, and from there out to CRAWL_D_M (long_mpc STOP_DISTANCE) only while the
     gap is closing. Applied across the whole 6 m on seg 15 it also cut the gas at 5-6 m while following at matched
     speed (15:26, 15:31, the lead 0.0-0.1 m/s slower), which would only make the crawl jerkier. NO_GAS_ACCEL is just under the Honda Bosch gas
     floor (CarControllerParams.BOSCH_GAS_LOOKUP_BP[0] = -0.2): above it the car sends gas, below it a brake request.
Both only ever add braking. dRel, vLead and the radar points are untouched (D-041/D-042). Static and log evidence only.
"""
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a.bosch_a_toggles import vehicle_supported

HOLD_D_M = 8.0           # stopped this close behind a stopped radar lead: hold (STOP_DISTANCE 6 m + 2 m of margin)
RELEASE_LEAD_V = 0.6     # m/s, lead_takeoff.BREAKAWAY_MIN_LEAD_SPEED; the stopped Audi read up to 0.42
RELEASE_DV = 0.25        # m/s faster than us counts as pulling away (lead_takeoff.departure_floor close case; 0.3 cut
                         # 46 15:48.50, the lead 0.28 faster and accelerating away)
STANDSTILL_V = 0.3       # drive_helpers.should_stop speed
CRAWL_V_MAX = 2.0        # m/s
CRAWL_D_M = 6.0          # long_mpc STOP_DISTANCE: no gas while closing
CLOSING_DV = 0.2         # m/s slower than us counts as closing (46 15:26.95 cut the gas at 0.03)
CRAWL_CLOSE_D_M = 4.5    # no gas unless the lead pulls away (46: stopped at 4.17 m was already close for the owner)
NO_GAS_ACCEL = -0.25     # m/s^2, just under the Bosch gas floor -0.2
# Earlier release (owner-approved road test 2026-11-03, route 0000007c--0ea998a750 16:59 "didn't want to move"): the gap
# opening this far past the hold minimum with the lead at least this fast also releases, and counts as pulling away until
# the gap closes again. Open-loop replay on 7c/72/75/76 + 46 seg 15: release 0/0.25/0.51 s earlier on the 8 launches that
# hold (median 0.25 s); 10 triggers in 23 standstill episodes, all real pull-aways. The stopped Audi on 46 at 15:37.9
# (vLead 0.29-0.32) opened 0.06 m. Replay only; nothing here is road-validated.
RELEASE_GROWTH_M = 0.4
RELEASE_GROWTH_LEAD_V = 0.3
# No second hold right after the lead drove off (route 000000f6--f374eb69f9 29:09, owner bookmark "launch re-brake"):
# held 5.9 m behind a car that pulled away (radar vLead 0.8 -> 1.9, release at 29:08.8, gas on). The radar then dropped
# the track for 0.4 s and a new track came up at 7.8 m reading vLead 0.1-0.6 for 0.4 s (camera lead: 2.8-3.3 m/s, gap
# opening). Still under STANDSTILL_V, that started a new hold: gas cut and a brake request just as the car began to
# roll (0.75 -> 0.40 m/s) until the owner pressed the gas. A car that has just pulled away cannot be stopped again
# inside HOLD_D_M this soon, and a new radar track's first speeds are not evidence that it is. For RELAUNCH_GUARD_S after
# the lead was last seen pulling away out of a hold (radar, or the camera lead once the radar has dropped it) no new hold
# starts on a radar track other than the one that drove off; the crawl cap and the planner's own lead braking are
# untouched. The same track reading slow again is the lead really stopping again and is held at once, as before
# (0000009d 9:17, 000000a0 12:57 and 13:21: the lead crept at 0.6-0.7 m/s and stopped, camera agreeing). The gap-growth
# release alone does not start the guard either. Open-loop replay, 30 drives / 250 engaged min (radar-tracks/work/stops/
# REPORT_sg_replay.md): the only holds this removes are f6 29:09 and 000000ad 7:34 (same pattern: new track reading
# 0.1 m/s under a camera lead at 2.9 m/s, the owner on the gas 0.8 s later). Replay only, not road-validated.
RELAUNCH_GUARD_S = 2.5


def closest_radar_lead(leads):
  radar = [lead for lead in leads if lead is not None and bool(getattr(lead, 'present', False)) and
           bool(getattr(lead, 'radar', False)) and float(lead.dRel) > 0.0]
  return min(radar, key=lambda lead: float(lead.dRel)) if radar else None


def camera_lead_pulling_away(leads, v_ego: float) -> bool:
  return any(lead is not None and bool(getattr(lead, 'present', False)) and not bool(getattr(lead, 'radar', False)) and
             float(lead.dRel) > 0.0 and pulling_away(lead, v_ego) for lead in leads)


def track_id(lead) -> int:
  return int(getattr(lead, 'radarTrackId', -1))


def pulling_away(lead, v_ego: float) -> bool:
  v_lead = float(lead.vLead)
  return v_lead >= RELEASE_LEAD_V and v_lead - v_ego >= RELEASE_DV


class BoschAStopGap:
  def __init__(self, CP, dt: float = DT_MDL):
    # honda_bosch_a_long.active_for's gate (radar on), via the exception-safe vehicle_supported
    self.enabled = vehicle_supported(CP) and not bool(getattr(CP, 'radarUnavailable', True))
    self.dt = dt
    self.hold_d = None  # closest dRel while holding; None while not holding (replay/debug)
    self.released_d = None  # hold minimum of a gap-growth release, latched while the gap stays open
    self.relaunch_t = None  # seconds since the lead drove off out of a hold; None once RELAUNCH_GUARD_S has passed
    self.depart_id = -1     # radar track that drove off
    self.last_id = -1       # radar track of the previous frame's lead

  def reset(self):
    self.hold_d = None
    self.released_d = None
    self.relaunch_t = None
    self.depart_id = -1
    self.last_id = -1

  def guarded(self, lead) -> bool:
    # an unknown id (-1) never counts as the track that drove off
    return self.relaunch_t is not None and (track_id(lead) < 0 or track_id(lead) != self.depart_id)

  def drop_lead(self):
    self.hold_d = None
    self.released_d = None

  def opened(self, lead, base_d) -> bool:
    return base_d is not None and float(lead.dRel) - base_d >= RELEASE_GROWTH_M and \
      float(lead.vLead) >= RELEASE_GROWTH_LEAD_V

  @property
  def holding(self) -> bool:
    return self.hold_d is not None

  def step(self, *, lead_one, lead_two, target: float, should_stop: bool, v_ego: float, standstill: bool,
           reset_state: bool) -> tuple[float, bool]:
    """Last shaper before the final clip. Returns (target, should_stop); both only move toward more braking."""
    if not self.enabled or reset_state:
      self.reset()
      return float(target), bool(should_stop)
    if self.relaunch_t is not None:
      self.relaunch_t += self.dt
      if self.relaunch_t > RELAUNCH_GUARD_S - 1e-6:  # dt sums are not exact
        self.relaunch_t = None
    lead = closest_radar_lead((lead_one, lead_two))
    if lead is None:
      # the radar lost the lead: the hold ends as before. If the camera lead is driving off, that is a departure too.
      if (self.hold_d is not None or self.released_d is not None) and           camera_lead_pulling_away((lead_one, lead_two), v_ego):
        self.relaunch_t, self.depart_id = 0.0, self.last_id
      self.drop_lead()
      return float(target), bool(should_stop)
    d_rel = float(lead.dRel)
    # departure out of a hold (or out of its gap-growth release): the guard runs from the last frame that shows it
    if (self.hold_d is not None or self.released_d is not None) and pulling_away(lead, v_ego):
      self.relaunch_t, self.depart_id = 0.0, track_id(lead)
    self.last_id = track_id(lead)

    if not self.opened(lead, self.released_d):
      self.released_d = None
    if self.hold_d is not None:
      if pulling_away(lead, v_ego):
        self.drop_lead()
      elif self.opened(lead, self.hold_d):
        self.released_d, self.hold_d = self.hold_d, None
      else:
        self.hold_d = min(self.hold_d, d_rel)
    elif (standstill or v_ego < STANDSTILL_V) and d_rel < HOLD_D_M and \
        float(lead.vLead) < RELEASE_LEAD_V and self.released_d is None and not self.guarded(lead):
      self.hold_d = d_rel
    if self.holding:
      return float(min(target, NO_GAS_ACCEL)), True

    if v_ego < CRAWL_V_MAX and ((d_rel < CRAWL_CLOSE_D_M and not pulling_away(lead, v_ego) and
                                 self.released_d is None) or
                                (d_rel < CRAWL_D_M and float(lead.vLead) < v_ego - CLOSING_DV)):
      target = min(target, NO_GAS_ACCEL)
    return float(target), bool(should_stop)
