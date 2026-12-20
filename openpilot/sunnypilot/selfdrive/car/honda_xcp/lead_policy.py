from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import capnp

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.common.simple_kalman import KF1D
from openpilot.sunnypilot.selfdrive.car.honda_xcp import radar_point_status
from openpilot.sunnypilot.selfdrive.car.honda_xcp.radar_camera_slow_bound import CameraSlowBound
from openpilot.sunnypilot.selfdrive.car.honda_xcp.radar_camera_witness import (CAMERA_PROB_MIN, RADAR_TO_CAMERA, TREND_SAMPLES,
                                                               CameraWitness, camera_contradiction, camera_passed_ratio,
                                                               closing_ttc, range_slope, urgent)

if TYPE_CHECKING:
  from openpilot.selfdrive.controls.radard import KalmanParams

_LEAD_ACCEL_TAU = 0.6
# Bosch-A lead-accel extrapolation bounds (2026-10-22). This Track is only built by BoschALeadPolicy, so both are
# Bosch-A only; the generic radard Track is untouched. The MPC extrapolates a radar lead as
# aLeadK * exp(-aLeadTau * t^2 / 2). A hard-braking lead decays aLeadTau toward 0 (update(0.0) below) while the KF
# accel can run past -3 m/s^2 on a rail/rejoin vLead step, so the MPC held a large phantom decel over the whole
# horizon. Evidence (replay only, no road validation): window (a) 206-208.2 s of the investigated route, MPC obstacle
# distance replays with each bound applied in isolation (patch_tau, patch_akc). Neither changes dRel/vRel/vLead, the
# KF state or which track is selected (D-048 arbitration reads dRel/vRel, not aLeadK).
#   BOSCH_A_LEAD_ACCEL_TAU_MIN: the published aLeadTau never decays below this (s^-2 in the MPC exponent).
#   BOSCH_A_LEAD_ACCEL_MIN: the published aLeadK is clamped below at this; the KF itself is not. Cost: a lead that
#     really brakes harder than -3 m/s^2 is extrapolated at -3; its real slowdown still arrives through vLead/dRel.
BOSCH_A_LEAD_ACCEL_TAU_MIN = 0.3
BOSCH_A_LEAD_ACCEL_MIN = -3.0
V_EGO_STATIONARY = 4.0
HONDA_BOSCH_A_LOW_SPEED_MIN_COUNT = 3
HONDA_BOSCH_A_CHALLENGER_STALE_CYCLES = 2
HONDA_BOSCH_A_GROSS_DISTANCE_STALE_CYCLES = 3
HONDA_BOSCH_A_GROSS_DISTANCE_M = 25.0
# In-path radar keep (route 11c8fa231c0499ed/0000009e--9704dd1da2 seg 24, replay of radard at fd3b0ec99d by Job,
# 2026-11-06; level: replay / limited road evidence). Track 39 (dRel 28.1, yRel -0.86, vRel -7.9, cnt 342) was a real
# in-path closing lead; the model lead's x jumped 33 -> 50.6 m and the relaxed match in match_vision_to_track failed
# on the gap alone, so the preferred track was dropped and aLeadK flipped -3.0 -> +0.33. Deleting a real radar lead
# is worse than publishing a degraded one (repo rule), so when the relaxed vision match fails, a preferred track
# that is still in lane, still closer than the vision lead, and still closing is kept rather than dropped. Release
# is normal: when the track leaves lane, stops closing, or disappears, the old path runs.
#   KEEP_Y_MAX: in-lane bound in the radar frame (ego-centred). First set to 1.5; Job's camera stills of the census
#   events at |yRel| 1.44-1.5 (2026-11-06) showed two next-lane cars kept (7b i5143 box truck right lane, 71 i16009
#   left lane) and three real in-lane leads, so |yRel| cannot separate them near 1.5. 1.2 drops all five back to the
#   old behavior and still holds the route-9e track for ~1 s (its yRel reached -1.06 at -5.36 s, -1.45 at -5.0 s).
#   KEEP_VREL_MAX: closing bound; 0.0 m/s means the track must be closing, not holding or separating.
#   KEEP_VLEAD_MIN: the kept track must not itself be moving toward us. Job's census of all 46 keep events over
#   pool14 + r99 + r9b (2026-11-06, replay + camera stills): the only two with vEgo+vRel < -1 were cross traffic seen
#   while stopped at an intersection (route 72 i2493 at -6.6 m/s, route 7e i5814 at -9.0 m/s); every other event was
#   >= -0.24. n=46, so this separates the sample, it is not proof it generalizes.
KEEP_Y_MAX = 1.2
KEEP_VREL_MAX = 0.0
KEEP_VLEAD_MIN = -1.0
# Bosch-A urgency on a point with no direct speed reading (b1 seg14 47.7 s, 11c8fa231c0499ed/000000b1--c417f37f1c;
# parser replay on logged CAN, and logged radarState/carControl). Track 4 at 69-59 m was measured closing at 11.7 m/s,
# then for 0.75 s the parser had no direct reading and published its floor estimate, vRel -31 -> -8.4. On that floor
# the reversal/weak-lead bounds took it as urgent (TTC 2.2 s) and dropped their weight at once; leadOne read vRel -21,
# vLead 0, and the plan ramped to -3.5 for about 1 s until Peter pressed the gas. Its own last reading and its range
# slope (-9 to -15) both put TTC above 4 s. So while the parser marks a point unmeasured, the urgency TTC uses the
# last direct reading if it is no older than URGENT_LAST_DIRECT_S, else the published vRel as before. The range slope
# is not used: on b1 its 82 -> 69 m reflector hop read -17 to -22 and kept the lead urgent 47.80-48.45 s (probe), while
# the last reading alone keeps TTC 5.1-5.9 s. Cost (Peter chose it, 2026-11-08): a lead that starts closing faster while
# unmeasured is judged on a reading up to 1 s old. Only the urgency test moves: the published point, its vRel and dRel
# are untouched, and dRel < 30 m stays urgent. One event, one road (limited road evidence).
URGENT_LAST_DIRECT_S = 1.0
# Held-vRel range-slope bound (scratch candidate, 2026-11-11; level: replay only, not road tested). Scorecard episode 26,
# route 00000071--37216af48f seg 9 (t0_ns 763779770390, labeled PHANTOM by the owner): track 58 at 81.6 -> 84.7 m. The
# parser marked the point NOT measured (track.direct False) for ~1.8 s and held vRel at exactly -9.51 while the track's own
# range slope was +1.6..+2.5 m/s (the gap opening); the planner braked to -1.11. Counter-example that must not change:
# REAL episode 292 (000000a4--34c412c0ef seg 16): direct True throughout, range slope -1.5..-5.8 agreeing with vRel.
# So while the parser is holding (not measuring) a far point's vRel and the point's own range is flat or opening while the
# held vRel says it closes fast, the published vRel/vLead/vLeadK are raised to the range slope (capped at 0) less a margin,
# never lowered; dRel, aLeadK and the point are untouched. The radar's own measurement wins the cycle `direct` returns.
# The existing urgency test (urgency_v_rel + witness urgent(): range < 30 m or TTC < 4 s) vetoes it.
#   HELD_VREL_MIN_D: far leads only (m); ep26 was 81-85 m.
#   HELD_VREL_CLOSING: the published vRel must be at or below this (m/s); ep26 -9.51.
#   HELD_VREL_SLOPE_MIN: range slope at or above this = flat or opening (m/s); ep26 +1.6..+2.5, ep292 <= -1.5.
#   HELD_VREL_DISAGREE: slope - vRel must be at least this (m/s); ep26 11-12.
#   HELD_VREL_MIN_S: the condition must hold continuously this long before the bound acts (s).
#   HELD_VREL_MARGIN: the bound is min(slope, 0) - margin (m/s); ep26 gives about -1.0.
# One event, one road; the numbers are shaped on ep26 and ep292 only.
HELD_VREL_SLOPE_BOUND_ENABLED = True
HELD_VREL_MIN_D = 50.0
HELD_VREL_CLOSING = -4.0
HELD_VREL_SLOPE_MIN = -1.0
HELD_VREL_DISAGREE = 8.0
HELD_VREL_MIN_S = 0.3
HELD_VREL_MARGIN = 1.0
# Near-range newborn disagreement bound (C-016; scratch candidate, level: replay only, not road tested; default OFF).
# Route 11c8fa231c0499ed|0000014c--908c27a58d, segments 15-17: the car braked about -2.1 m/s^2 for about 1 s three times (t = 950.0,
# 968.3 and 1041.0 s from route start). Each time radard switched lead0 from the vision lead to a young camera-object-list
# track (Bosch-A 0x280-0x2FF, whose U11 field reports vRel ~ -vEgo, so its published vLead sits near zero):
#   track 13: dRel 15.4 m, published vLead ~ +0.2 m/s;  track 47: 22.2 m, ~ -0.5 m/s;  track 41: 11.0 m, ~ +0.2 m/s.
# The car was moving in all three: the track's own dRel slope plus vEgo gives 2.9-6 m/s, vision gives 5-7 m/s. Nothing stopped it:
# track_matches_vision accepts a 10 m/s speed gap, the C-013 held-vRel bound needs dRel >= 50 m and an unmeasured point, and the
# C-010 camera cap needs dRel >= 50 m. So below 50 m, while the track is newborn and the camera lead stands at the same range, the
# published vRel/vLead/vLeadK may be raised (never lowered) toward min(range-slope speed, vision speed) - NEWBORN_MARGIN, slewed
# in and out (D-042: no step). dRel, aLeadK, yRel and the point are untouched (D-041: publish a bound, never delete). It runs last,
# on the published lead, so it can only remove braking that the earlier stages left, never past the vision lead's read.
#   NEAR_NEWBORN_BOUND: master switch, default True (False gives output byte-identical to before C-016; no Params key, so no artifact rebuild).
#   NEWBORN_T: the track must be at most this old (s), counted in radard cycles since its first point; the three events were
#     young tracks that had just taken over lead0. Older tracks are left to the existing stages.
#   NEWBORN_MAX_D: dRel below this (m); at and above it C-010 / C-013 own the case (their far bound is 50 m).
#   vision lead confidence: the filtered model lead prob must be at least starpilot_toggles.lead_detection_probability, the
#     threshold get_lead already uses for vision leads (0.35).
#   NEWBORN_RANGE_FRAC: |dRel_track - dRel_vision| must be within this fraction of the vision range (same 0.3 as CAP_RANGE_FRAC).
#   NEWBORN_SLOPE_WINDOW_S / NEWBORN_SLOPE_MIN_SAMPLES: the least-squares range slope is over the last 0.6 s, at least 5 samples.
#   NEWBORN_SLOPE_V_MIN: slope + vEgo must be at least this (m/s); a real stopping lead (slope speed ~ 0) is not raised.
#   NEWBORN_GAP_MIN: slope speed minus published vLead must be at least this (m/s); the three events were 2.7-6.5 m/s.
#   NEWBORN_GAP_S: that gap must hold continuously this long (s) before the bound acts.
#   NEWBORN_MARGIN: the target is min(slope speed, vision speed) - this (m/s), so the bound stays under both witnesses.
#   NEWBORN_DV_RATE: slew rate of the correction, in and out (m/s per second); the C-010 CAP_DV_RATE is 8, this is the 10 the
#     spec fixed. The correction only ever moves at this rate, including when the target falls while engaged (D-042), so
#     while it decays it can exceed the current target for at most the decay time. A track switch still resets it to 0.
#   NEWBORN_DECEL_WINDOW_S / NEWBORN_DECEL_MAX: the range-slope speed may not fall faster than NEWBORN_DECEL_MAX (m/s^2) over
#     the last NEWBORN_DECEL_WINDOW_S (s); a slowing lead is never raised. Replay 2026-12-09 on routes 14c/14e found three raises
#     on decelerating leads (one a car stopping at 9.7 m) with the guard absent. Without that much slope history the bound waits.
#   NEWBORN_T was 2.0 s; the Chronos 0000014c track 47 event (~970 s) was 2.2 s old when it braked, so it is 2.5 s.
NEAR_NEWBORN_BOUND: bool = True
NEWBORN_T = 2.5
NEWBORN_MAX_D = 50.0
NEWBORN_RANGE_FRAC = 0.30
NEWBORN_SLOPE_WINDOW_S = 0.6
NEWBORN_SLOPE_MIN_SAMPLES = 5
NEWBORN_SLOPE_V_MIN = 2.0
NEWBORN_GAP_MIN = 2.5
NEWBORN_GAP_S = 0.3
NEWBORN_MARGIN = 0.5
NEWBORN_DV_RATE = 10.0
NEWBORN_DECEL_WINDOW_S = 0.3
NEWBORN_DECEL_MAX = 1.0
POST_STANDSTILL_RADAR_LEAD_PERSISTENCE_FRAMES = 3
POST_STANDSTILL_RADAR_LEAD_URGENT_TTC = 1.5
POST_STANDSTILL_RADAR_LEAD_URGENT_DISTANCE = 1.5
SPEED, ACCEL = (0, 1)
XCP_SHM_PATH = Path("/dev/shm/xcp_radar_assist.json")
XCP_ASSIST_MAX_SNAPSHOT_AGE_NS = 200_000_000
XCP_ASSIST_MAX_FUTURE_SKEW_NS = 60_000_000
XCP_ASSIST_MAX_KIN_AGE_MS = 200.0
XCP_ASSIST_MIN_AGE = 5
XCP_ASSIST_HOLD_FRAMES = 0
XCP_ASSIST_MAX_DY_M = 1.2
XCP_ASSIST_SCALE_ALIAS_MIN_D_M = 28.0
XCP_ASSIST_SCALE_ALIAS_MAX_DY_M = 0.75
XCP_ASSIST_MAX_DV_MPS = 3.0
XCP_ASSIST_LOCKED_CLOSING_MAX_DV_MPS = 8.0
XCP_ASSIST_LOCKED_CLOSING_MAX_DY_M = 1.0
XCP_ASSIST_LOCKED_CLOSING_MAX_ABS_Y_M = 1.5
XCP_ASSIST_LOCKED_CLOSING_MIN_DD_M = 3.0
XCP_ASSIST_LOCKED_CLOSING_DD_RATIO = 0.12
XCP_ASSIST_LOCKED_CLOSING_MIN_VREL_MPS = -1.0
XCP_ASSIST_LOCKED_MIN_VLEAD_MPS = -0.5
# Bank-glitch grace (C-015, replay evidence only): a locked XCP match that has been held >= LOCK_S keeps assisting for HOLD_S after the
# bank first reads MORE closing than XCP by > XCP_ASSIST_MAX_DV_MPS (up to the locked-closing 8 m/s, range gap up to MAX_DD_M), instead of
# being dropped at once and reseeded from the glitching bank KF (that reseed pinned aLeadK at -3.0 for 0.55 s on 0000011f seg 13; it does
# NOT cover 0000011a seg 4, where XCP was lost before the gate). After HOLD_S the plain dv gate resumes, so a bank that persists wins; the
# worst delay on a real lead brake that only the bank sees is HOLD_S. Nothing is deleted or coasted. Needs fresh XCP (kin-age gate above)
# on the same slot; otherwise unchanged.
XCP_ASSIST_GLITCH_LOCK_S = 1.0
XCP_ASSIST_GLITCH_HOLD_S = 0.5
XCP_ASSIST_GLITCH_MAX_DD_M = 8.0
XCP_ASSIST_KF_JERK_Q_OVER_R = 30.0
XCP_ASSIST_KF_MIN_DT_S = 0.02
XCP_ASSIST_KF_MAX_DT_S = 0.20
XCP_ASSIST_MAX_STEP_DV_MPS = 0.15
XCP_ASSIST_MAX_STEP_DECEL_MPS2 = 7.0
XCP_ASSIST_MAX_STEP_DV_CAP_MPS = 0.85
XCP_ASSIST_LATCH_GUARD_ACCEL = -1.95
XCP_TRAILER_OFFSET_M = 434.0 / 128.0
_CLOCK_BOOTTIME = getattr(time, "CLOCK_BOOTTIME", None)


def _boot_minus_mono_ns() -> int:
  if _CLOCK_BOOTTIME is not None:
    try:
      return max(0, time.clock_gettime_ns(_CLOCK_BOOTTIME) - time.monotonic_ns())
    except OSError:
      pass
  return 0


def _snapshot_from_xcp_radar_msg(x: Any, snap_ts_ns: int) -> dict[str, Any]:
  """Convert a Cereal XcpRadar struct into the snapshot dict expected by BoschALeadPolicy."""
  tracks_by_op_id: dict[str, dict[str, Any]] = {}
  shm_targets: list[dict[str, Any]] = []
  for s in getattr(x, "targets", ()) or ():
    if str(s.stage) != "measured" or bool(s.ghost) or int(s.latUpdatedNs) <= 0:
      continue
    # an emptied radar slot (range, speed and accel all exactly zero) is not a target; the logger drops these too
    if float(s.dRelM) == 0.0 and float(s.vRelMps) == 0.0 and float(s.axMps2) == 0.0:
      continue
    op_tid_raw = int(s.opTrackId)
    op_tid = op_tid_raw if op_tid_raw >= 0 else None
    entry = {
      "slot": int(s.slot),
      "rtid": int(s.radarTrackId),
      "age": int(s.age),
      "stage": str(s.stage),
      "ghost": bool(s.ghost),
      "flags": int(s.flags),
      "dRel_m": float(s.dRelM),
      "yRel_m": float(s.yRelM),
      "vRel_mps": float(s.vRelMps),
      "ax_mps2": float(s.axMps2),
      "kin_age_ms": float(s.kinAgeMs),
      "kin_updated_ns": int(s.kinUpdatedNs),
      "kin_changed_ns": int(s.kinChangedNs),
      "kin_value_changes": int(s.kinValueChanges),
      "lat_valid": True,
      "trust_accel": bool(s.trustAccel),
      "op_track_id": op_tid,
    }
    shm_targets.append(entry)
    if op_tid is not None:
      tracks_by_op_id[str(op_tid)] = {k: v for k, v in entry.items() if k != "op_track_id"}
  return {
    "mono_ns": int(snap_ts_ns),
    "tracks_by_op_id": tracks_by_op_id,
    "targets": shm_targets,
  }


# XCP range authority (replay only, not road tested; behind the AlphaHondaXcpRadarAssist toggle, XCP_RANGE_AUTHORITY False = prior behavior).
# The 0x280-0x2FF "radar" tracks are the CAMERA object list; XCP is the only independent radar. Replay of two real routes (xcp_array_b_20hz
# against the logged camera list, median camera-minus-XCP dRel): route A (CR-V) -1.1 m at 20-40 m, -3.1 at 40-60, -4.5 at 60-80; route B (Civic)
# -2.1, -3.2, -13.0, while vision reads about +1 to +2 m long. The camera list under-reads range, growing with range, so a lead matched to
# an XCP target that passes the existing gates now publishes the XCP dRel (vRel was already XCP). yRel, lead identity and the in-lane
# decision stay with the camera list / vision, and the track's range history stays on the camera series (an XCP step in it would feed the
# range-slope witnesses). Nothing is deleted or coasted (D-041/D-042).
#   XCP_RANGE_BLEND_FRAMES: on any change of distance source (camera list / XCP / vision) the published dRel moves from its last value to the new
#     source over this many radard cycles (10 = 0.5 s), tracking the new source every cycle, never frozen. Only dRel is blended.
#   Bridge: the lead's XCP-matched camera track vanishes (or the lead would flip to vision) while the same XCP slot still passes the gates
#     (measured, not ghost, kin age, age, |dy| to the last published yRel, in lane) AND the vision lead's dRel agrees with the XCP dRel within
#     max(XCP_BRIDGE_VISION_ABS_M, XCP_BRIDGE_VISION_FRAC * dRel): keep publishing a radar lead from XCP (yRel from XCP). The XCP Doppler KF
#     state is carried over, never reseeded from the bank (C-015). Without vision agreement nothing new happens; XCP never creates a lead.
XCP_RANGE_AUTHORITY: bool = True
XCP_RANGE_BLEND_FRAMES = 10
XCP_MIN_PUBLISHED_D_M = 0.1  # floor of the published dRel on the XCP-authority path (m); a published lead distance is never negative
#   XCP_BLEND_SKIP_NEARER (replay-only variant, default False = the blend above unchanged): a handoff whose new source reads NEARER than the
#     currently published dRel by more than XCP_BLEND_SKIP_MARGIN_M jumps to the new source at once (the blend would delay the planner seeing
#     the closer lead by up to 0.5 s); farther or near-equal handoffs keep the blend.
XCP_BLEND_SKIP_NEARER: bool = False
XCP_BLEND_SKIP_MARGIN_M = 0.5
#   XCP_LOWSPEED_NEARER (replay only): behind a slow/stopped lead whose dRel is XCP's, publish min(XCP dRel, vision dRel). Replay of route A (CR-V)
#     stopped leads: XCP read 5-10 m FARTHER than vision at 4-11 m (one episode frozen at 10.2 m for 24 s); route B (Civic) XCP reads ~1.4 m nearer.
#     Holds when the lead is XCP-sourced, a vision lead has prob > XCP_LOWSPEED_PROB_MIN, the lead's absolute speed (vision, else XCP) is below
#     XCP_LOWSPEED_VLEAD and min(XCP, vision) dRel < XCP_LOWSPEED_MAX_D. Only dRel changes, and never beyond what the authority alone would publish
#     (a bound, D-041/D-042). Entering/leaving the guard is a source change, so it goes through the same XCP_RANGE_BLEND_FRAMES blend.
XCP_LOWSPEED_NEARER: bool = True
XCP_LOWSPEED_VLEAD = 1.5      # m/s, tunable
XCP_LOWSPEED_MAX_D = 25.0     # m, tunable
XCP_LOWSPEED_PROB_MIN = 0.5
#   Lead-stability combo (replay evidence only, all default True; each independent, False = prior behavior; replay --fix combo turns them all on together
#   with the guard). None of them deletes or coasts a point (D-041/D-042): hysteresis and the dwell only change WHEN a source switch happens,
#   the stop bound is min-only on dRel.
LEAD_STAB_BLEND_RESET: bool = True   # lead absent: reset all blend state (n, start_d, src), not just src, so a new lead starts fresh
LEAD_STAB_VISION_HYST: bool = True   # relaxed vision<->preferred-track lateral gate: a track already published keeps its match to threshold + margin
LEAD_STAB_VISION_HYST_M = 0.5
LEAD_STAB_XCP_HYST: bool = True      # XCP qualify: an already locked target uses the exit thresholds below
LEAD_STAB_XCP_DD_EXIT_ABS_M = 3.5
LEAD_STAB_XCP_DD_EXIT_FRAC = 0.18
LEAD_STAB_XCP_HYST_NEAR_RELEASE_M = 5.0  # no exit hysteresis when the camera point (or the vision lead) is this much nearer than XCP (never hold a farther XCP)
# Replay evidence only. The release must persist this long before it drops the hysteresis: a single-frame >5 m camera-point excursion must not unlock
# (route B t=1607.76: the bank point read 43.9 m vs XCP 52.7 m and vision 55.7-1.52 m, one release flipped xcp->camera; B t=1600-2000 back-and-forth 58 -> 76
# with the instant release). Route B t=1313 (XCP 76.6 m held vs camera 64 m) and route A t=417-424 (XCP 57.6-69 m held vs vision lead 43-64 m, no camera point)
# are the cases the release exists for; both persist for seconds, so 0.3 s keeps them.
LEAD_STAB_XCP_HYST_NEAR_RELEASE_S = 0.3
LEAD_STAB_XCP_DY_EXIT_ADD_M = 0.5
# EB1 (replay only, not road tested; needs LEAD_STAB_XCP_HYST). Route A t=417-424: a locked XCP target is released (vision/camera >5 m nearer than XCP) but
# re-qualifies on the next frames through the normal entry band (max(2.5, 0.12*pd) scale-alias / max(2.5, 0.08*pd)), so the release did nothing and the farther
# XCP range kept publishing. With this flag a released target is refused re-entry while the instantaneous near-release condition still holds for it.
# D-041/D-042: refusing a farther XCP target hands the point to the nearer camera/vision source; it publishes a bound, it never drops the point or coasts.
LEAD_STAB_XCP_RELEASED_NO_REENTRY: bool = True
LEAD_STAB_DWELL: bool = True         # leadOne source change (vision/camera/xcp) takes effect after DWELL_FRAMES consecutive wins ...
LEAD_STAB_DWELL_FRAMES = 3
LEAD_STAB_DWELL_NEARER_M = 2.0  # ... unless the new source's dRel is nearer than the published one by more than this
LEAD_STAB_STOP_BOUND: bool = True    # rule R2: stopped behind a vision-confirmed lead, dRel never farther than stable vision x - RADAR_TO_CAMERA
#   LEAD_STAB_KIN_BLEND (replay prototype, not road tested; R1 replay 242.1-242.2 s): dRel is blended on a lead-source handoff but
#     vRel/vLead/vLeadK/aLeadK were not, so a stale vRel (-3.1) catching up to the new source (-4.5) published one 0.05 s step and aLeadK jumped
#     -1.27 -> -3.00 (the clamp). For LEAD_STAB_KIN_ARM_FRAMES cycles after any source change, a published step larger than LEAD_STAB_KIN_STEP_V
#     (m/s) or LEAD_STAB_KIN_STEP_A (m/s2) starts a linear ramp over LEAD_STAB_KIN_BLEND_FRAMES cycles from the last published value to the
#     source value (tracking it every cycle, never frozen), so a true step is fully published after BLEND_FRAMES * 0.05 s (0.4 s). Only these four
#     kinematic fields change; dRel, yRel, the point and the lead itself are untouched (D-041/D-042: a bound-free smoothing, nothing deleted or coasted).
# Replay evidence only; ON by default on atmv3 (no Params toggle): keep a locked XCP match alive past the dd/dy exit gates while its
# op_track_id link to the camera track was seen
# within LEAD_STAB_XCP_LINK_GRACE_S (OoLogan R1 t=242.3: slot 34 measured, camera point 8-12 m nearer, gates dropped it, vRel fell back to the camera list).
LEAD_STAB_XCP_LINK_KEEP: bool = True
LEAD_STAB_XCP_LINK_GRACE_S = 1.0
LEAD_STAB_XCP_LINK_KIN_AGE_MS = 150.0
LEAD_STAB_XCP_LINK_DD_ABS_M = 12.5
LEAD_STAB_XCP_LINK_DD_FRAC = 0.25
LEAD_STAB_XCP_LINK_DY_M = 2.8
LEAD_STAB_XCP_LINK_NEARER_M = 2.0
# Camera-frame review (OoLogan R1): in-lane, kept XCP ~ vision (keep is good); on adjacent/curve tracks the kept XCP range ran 6-12 m long
# (t=241.78: semi truck yRel~-4.7, vision ~51 m, op track ~55 m, kept XCP ~63 m, closing). A kept link must never look farther than vision, and
# off-path (|yRel| > INPATH_Y_M) it is kept only while vision agrees within max(AGREE_ABS_M, AGREE_FRAC * xcp range).
LEAD_STAB_XCP_LINK_INPATH_Y_M = 1.8
LEAD_STAB_XCP_LINK_AGREE_ABS_M = 3.0
LEAD_STAB_XCP_LINK_AGREE_FRAC = 0.08
LEAD_STAB_KIN_BLEND: bool = True
LEAD_STAB_KIN_BLEND_FRAMES = 8
LEAD_STAB_KIN_ARM_FRAMES = 12
LEAD_STAB_KIN_STEP_V = 0.5
LEAD_STAB_KIN_STEP_A = 0.75
LEAD_STAB_KIN_NEARER_M = 2.0   # a source/lead whose published dRel is nearer than the last by more than this passes at once (never delay a closer lead)
_KIN_KEYS = ('vRel', 'vLead', 'vLeadK', 'aLeadK')
LEAD_STAB_STOP_V_EGO = 1.0
LEAD_STAB_STOP_PROB = 0.8
LEAD_STAB_STOP_DY_M = 1.5
LEAD_STAB_STOP_STABLE_M = 1.0
LEAD_STAB_STOP_MIN_FRAMES = 10
LEAD_STAB_STOP_WINDOW_S = 1.0
LEAD_STAB_STOP_MARGIN_M = 1.0
STOP_BOUND_CAMERA_OFFSET_M = 1.52  # camstop median published-minus-vision-x offset on vision-sourced low-speed frames (== RADAR_TO_CAMERA)
XCP_BRIDGE_VISION_ABS_M = 6.0
XCP_BRIDGE_VISION_FRAC = 0.15
# --- Revised assist prototype rules (offline replay variants; the C2 set below is live, the rest stay off) ---
XCP_R1_FRESH_ONLY = True    # R1: a target dictates speed only while its velocity read is younger than XCP_R1_FRESH_MAX_S
XCP_R2_CLUSTER_GATE = True  # R2: replace the trailer-offset range term with the two-cluster (near/far) range gate
XCP_R2_FAR_CLUSTER = True   # R2: allow the far cluster as well (it also needs the |Vx - v_ref| speed check)
XCP_R3_HOLD = True           # R3: after pairing loss keep the last radar ground speed, then ramp to the fallback
XCP_R4_OFF_FALLBACK = True  # R4: an unpaired track publishes exactly the assist-off value (witness/slow-bound kept warm)
XCP_R1_FRESH_MAX_S = 0.3     # R1: max age of the velocity read a target may dictate speed with (s). 0.3, not 0.2: kin_changed_ns ticks
                             #     ~10 Hz and one missed tick reads 0.21 s, which unpaired the lead (camera range, ~1 s to re-pair). Replay:
                             #     0.25 / 0.3 / 0.4 identical; comma approach dRel p95 3.46 -> 2.43 (common frames 1.64 -> 1.09, OFF 1.17)
XCP_R2_NEAR_LO_M = -6.0      # R2: near cluster lower bound on X - d_cam (m)
XCP_R2_NEAR_HI_M = 3.0       # R2: near cluster upper bound on X - d_cam (m), before the range slope term
XCP_R2_NEAR_SLOPE = 0.03     # R2: near cluster upper bound grows by this * d_cam (m per m)
XCP_R2_FAR_LO_M = 3.0        # R2: far cluster lower bound on X - d_cam (m)
XCP_R2_FAR_HI_M = 9.0        # R2: far cluster upper bound on X - d_cam (m)
XCP_R2_FAR_MAX_DV = 2.0      # R2: far cluster needs |Vx - v_ref| <= this (m/s), v_ref = the camera point vRel
XCP_R3_HOLD_S = 0.5          # R3: seconds the last radar ground speed is kept after pairing loss
XCP_R3_RAMP_S = 0.5          # R3: seconds to move linearly from the held speed to the fallback
XCP_R3_CAP_OFF = True        # R3: during hold/ramp publish min(hold/ramp value, the assist-off value); a
                             #     more-closing off value applies at once (the hold only guards a jump toward less closing)
# --- Lead tweaks 2026-12-12. Evidence: radar-tracks/work/bm1211/replay (events_1211_reg3.txt, regress_reg3.txt, fcw_reg2.txt):
# --- variant C6_D70 on 14 drives, 4.70 engaged h. XCP_LEAD_TWEAKS False = the behavior of b750b3e761.
XCP_LEAD_TWEAKS = True              # master switch for the lead tweaks inside the armed policy
XCP_LOW_SIDE_MAX_DV_MPS = 6.0       # T1: a radar target reading LOWER than the list point passes both speed gates up to this far below
                                    #     (lead braking shown 1.05 s / 1.25 s earlier, 2026-12-11 fd t=864 / fe t=842; 10 m/s broke fd t=1743)
XCP_LOW_SIDE_MODEL_MAX_DV_MPS = 10.0  # T1b: ... up to this far below when the model lead witnesses the camera lag (0 = off). Replay 2026-12-17:
                                    #     camera vRel lagged a -3.5..-4 m/s2 lead by 4-8 m/s for 1.5-2 s, XCP and the model lead agreed
XCP_LOW_SIDE_MODEL_MARGIN_MPS = 1.0   # T1b: the model lead must read at least this much more closing than the camera point
XCP_LOW_SIDE_MODEL_XCP_TOL_MPS = 3.5  # T1b: ... and XCP may not read more closing than the model lead by more than this
XCP_LOW_SIDE_MODEL_D_FRAC = 0.2       # T1b: model lead range (x - RADAR_TO_CAMERA) within max(10 m, this * range) of the XCP target range
XCP_EB1_KEEP_NEARER = True          # EB1: the vision-nearer release does not apply while XCP is no farther than the camera point (it only ever
                                    #     dropped a MORE closing source there; a replayed hard-braking lead lost its pairing 5.4 s before the bookmark)
XCP_LOW_SIDE_MAX_D_M = 70.0         # T1: ... only for list points at or inside this range (slowdowns the list never confirmed: 10 -> 3 episodes)
XCP_LOW_SIDE_MODEL_FAR = True       # T1c: the model-witnessed allowance (T1b) also applies beyond XCP_LOW_SIDE_MAX_D_M; unwitnessed T1 does not.
                                    #     Drive 0000001b t=723.4-725.2 s (road, 2026-12-20): closing at 12 m/s on a lead first listed at 93 m, the
                                    #     newborn list point read -6..-8.6 m/s for 1.8 s while XCP (same range within 3 m, same lane) read -12.3..-10.5
                                    #     and the model lead -10; XCP was refused on speed alone, the lead was published 4-6 m/s too fast and the
                                    #     braking came late (peak -2.25 m/s2). Replay only; not yet driven.
XCP_HIGH_SIDE_NEWBORN = True        # T1d: a list point younger than XCP_HIGH_SIDE_NEWBORN_S that reads MORE closing than a radar target at the same
                                    #     place may still pair, up to XCP_HIGH_SIDE_NEWBORN_MAX_DV_MPS apart. A newborn list point's speed is an
                                    #     estimate that takes 2-3.5 s to settle; the radar's is a Doppler measurement. Drive 0000001b t=446 s (road,
                                    #     2026-12-20): list point born at -7.3 m/s and settled to -1.4 over 3.5 s, XCP at the same range (within 4 m)
                                    #     and lane read -2.5..-0.8 throughout; XCP was refused on speed, the lead was published 4 m/s too slow and the
                                    #     car braked -0.56 m/s2 for a lead it was barely closing on. Not applied when the list point itself is urgent
                                    #     (range < XCP_HIGH_SIDE_URGENT_D_M or TTC < XCP_HIGH_SIDE_URGENT_TTC_S): there the more closing reading wins,
                                    #     as before. Cost: a newborn list point that is right about a closing lead, paired with a radar target that
                                    #     is a different, slower-closing object within the range/lateral gates, is published at the radar's speed
                                    #     for up to XCP_HIGH_SIDE_NEWBORN_S. Replay only; not yet driven.
XCP_HIGH_SIDE_NEWBORN_S = 4.0         # drive 0000001b: list-vs-XCP speed gaps over 3 m/s are seen up to about 4 s after a list point is born
XCP_HIGH_SIDE_NEWBORN_MAX_DV_MPS = 6.0
XCP_HIGH_SIDE_URGENT_D_M = 30.0
XCP_HIGH_SIDE_URGENT_TTC_S = 4.0
XCP_LEAD_SPEED_FLOOR = True         # T2: a paired lead's ground speed is not published below min(0, measured list ground speed)
                                    #     (negative lead speed at the end of stops: 6 of 6 events on 2026-12-11 down to <= 0.6 s below -0.5 m/s)
# --- Bosch hold: keep leadOne for a short time when the vision gate drops a list lead but the same
# --- Bosch-list track is still there, in lane (leadOne only; behind the assist switch and LEAD_HOLD_ENABLED) ---
LEAD_HOLD_ENABLED = True     # the hold acts only with the assist switch on; a module flag so a replay can switch it off
LEAD_HOLD_MAX_S = 2.0        # max hold time since the first cycle without a base lead (s)
LEAD_HOLD_LANE_M = 1.2       # max |track.yRel - model path left at the track dRel| for the track to count as in lane (m)
LEAD_HOLD_RANGE_M = 2.5      # floor of the range gate: the track dRel must be within this of the prediction (m)
LEAD_HOLD_RANGE_FRAC = 0.06  # the range gate grows with the remembered range: max(LEAD_HOLD_RANGE_M, this * dRel)
LEAD_HOLD_MIN_V_EGO = 3.0    # no hold below this ego speed (m/s)
# --- Early confirm: publish the nearest persistent in-lane list track when the base lead is absent,
# --- a vision lead (slot 0/1) tags it, and the track has been the nearest in-lane one for LEAD_EARLY_MIN_S
# --- (leadOne only; behind the assist switch and LEAD_EARLY_ENABLED) ---
LEAD_EARLY_ENABLED = True    # a module flag so a replay can switch the early confirm off
LEAD_EARLY_MIN_S = 0.5       # the track must have been the nearest in-lane one continuously this long (s)
LEAD_EARLY_VISION_PROB = 0.20  # min RAW model-lead prob (unfiltered) for a slot to tag the candidate
LEAD_EARLY_LANE_M = 1.2      # base of the widened lane gate: |yRel - path left| < this + slope * dRel (m)
LEAD_EARLY_LANE_SLOPE = 0.0  # 0 = the same lane gate as the hold, so an early-confirmed lead is not
                             # dropped by the hold's gate one cycle later
LEAD_EARLY_RANGE_M = 5.0     # base of the vision-tag range gate: |lead x - dRel| <= this + frac * dRel (m)
LEAD_EARLY_RANGE_FRAC = 0.15 # the vision-tag range gate grows with the candidate range (fraction of dRel)
LEAD_EARLY_MIN_V_EGO = 3.0   # no early confirm below this ego speed (m/s)
LEAD_EARLY_MIN_RANGE_M = 2.0 # tracks closer than this are not candidates (m)
# --- Lead vote 2026-12-13. A 2-of-3 vote on the list speed MEASUREMENT of an UNPAIRED track, applied
# --- before the measurement enters the filters: the new-track KF seed, the track.update vRel/vLead, the
# --- base_kf update (the camera KF that feeds the published vLead/vLeadK/aLeadK of an unpaired track
# --- through the R4 shadow), and the published camera fallback cam_vrel. Rule in plain words: for a list
# --- track with no XCP match this cycle (after the R1/R6 filters), if BOTH (a) the vision-lead vRel
# --- (prob >= XCP_VOTE_VISION_PROB and |vision x - dRel| <= max(XCP_VOTE_VISION_RANGE_M,
# --- XCP_VOTE_VISION_RANGE_FRAC * dRel)) and (b) the NEAREST measured in-path XCP row (|yRel| <=
# --- XCP_VOTE_INPATH_Y_M) within XCP_VOTE_XCP_RANGE_M of the track dRel exist AND agree with each other
# --- within XCP_VOTE_AGREE_MPS, the measurement is raised to at least min(refA, refB) - XCP_VOTE_MARGIN_MPS.
# --- Never lowers. Also: the aLeadK the R4 shadow publishes for an unpaired track is clamped at
# --- BOSCH_A_LEAD_ACCEL_MIN (the main filter's published clamp; base_kf itself is not clamped), and when
# --- the vote bounds a cycle's measurement of a track younger than XCP_VOTE_RESEED_S, base_kf and the
# --- main kf are re-seeded once per track at the bounded speed with zero acceleration, so the
# --- creation-seed step is not read as a lead deceleration. Evidence: a new unpaired list track whose first
# --- measured speeds stepped the fresh camera filter (vLead 22.5 -> 15.6 m/s, aLeadK -6 .. -9.6) while vision
# --- and the radar row agreed on about -2 m/s; replayed on 16 routes / 6.62 engaged h (REPORT_cl_u4.txt).
# --- XCP_LEAD_VOTE False = bit-identical to 592de84b41.
XCP_LEAD_VOTE = True                # master switch for the lead vote inside the armed policy
XCP_VOTE_MARGIN_MPS = 3.0           # the bound is min(refA, refB) - this (m/s)
XCP_VOTE_AGREE_MPS = 3.0            # refA and refB must agree within this (m/s)
XCP_VOTE_VISION_PROB = 0.9          # min RAW vision-lead prob for reference (a)
XCP_VOTE_VISION_RANGE_M = 10.0      # vision-tag range gate floor (m)
XCP_VOTE_VISION_RANGE_FRAC = 0.2    # ... grows with the track range (fraction of dRel)
XCP_VOTE_XCP_RANGE_M = 3.0          # ref (b) same object: |row - track dRel| <= this + FRAC*dRel (m)
XCP_VOTE_XCP_RANGE_FRAC = 0.10
XCP_VOTE_INPATH_Y_M = 1.2           # in-path gate on the XCP row yRel (m)
XCP_VOTE_RESEED_S = 1.0             # the re-seed window after first_seen_ns (s)
# Our lead policy (R1-R6 speed rules, lead tweaks, Bosch hold, early confirm, lead vote): armed only when radard reads the
# XCP Lead Policy (Alpha) setting on at start-up (arm_lead_policy). False = the upstream XCP assist exactly, whatever the flags above say.
XCP_LEAD_POLICY: bool = False


def arm_lead_policy(on: bool) -> None:
  global XCP_LEAD_POLICY
  XCP_LEAD_POLICY = bool(on)


# Anchor-only leads (HondaXcpAnchorOnly, armed at start-up by arm_anchor_only): the object bank track only says WHICH car is
# the lead. It is published only while an XCP target is paired to it; an unpaired bank track is never the lead and the camera
# lead is used instead. Drive 0000001b: every false "lead braking hard" reading came from an unpaired bank track's own speed.
# Drive 0000001c (snow, radar reported no targets): the unpaired bank track was the lead all drive and braked hard on its jitter.
XCP_ANCHOR_ONLY: bool = False
# Anchor only: seconds a bank track stays the lead on its last radar ground speed after its XCP pairing drops. Most pairing
# gaps are short (drive 0000001b: 41 of 62 under 1 s, 52 of 62 back on the same track), and each one was a radar -> camera ->
# radar flip of the lead.
XCP_ANCHOR_HOLD_S = 1.0
# ... and the hold ends at once when a camera lead reads this much slower (ground speed) than the held radar speed: the
# camera, not the bank track, is what bounds a held speed that may have gone stale on a braking lead.
XCP_ANCHOR_HOLD_CAM_DV_MPS = 1.5


def arm_anchor_only(on: bool) -> None:
  global XCP_ANCHOR_ONLY
  XCP_ANCHOR_ONLY = bool(on)


def _xcp_target_qualifies(t: dict[str, Any], point, v_ego: float, **kw) -> tuple[bool, float]:
  """Policy on: R2/T1 gate first; if it rejects, exactly the policy-off gate (R2 only ever adds pairings, never removes one)."""
  ok = _xcp_qualifies(t, point, v_ego, **kw)
  if ok[0] or not (XCP_LEAD_POLICY and XCP_R2_CLUSTER_GATE):
    return ok
  return _xcp_qualifies(t, point, v_ego, pure_off=True, **kw)


def _xcp_qualifies(
  t: dict[str, Any],
  point,
  v_ego: float,
  *,
  locked_slot_key: tuple[Any, Any] | None = None,
  hyst_release: bool | None = None,
  refuse_key: tuple[Any, Any] | None = None,
  dv_grace: bool = False,
  pure_off: bool = False,
  prev_v: float | None = None,
  model_leads: list[tuple[float, float]] | None = None,
  newborn: bool = False,
) -> tuple[bool, float]:
  """Check XCP Array B assist gates, lateral validity, track ID, and range/velocity consistency."""
  if t.get("stage") != "measured":
    return False, math.inf
  if "lat_valid" in t and not bool(t.get("lat_valid")):
    return False, math.inf
  if "lat_updated_ns" in t and int(t.get("lat_updated_ns") or 0) <= 0:
    return False, math.inf
  if "yRel_m" not in t or t.get("yRel_m") is None:
    return False, math.inf
  try:
    kin_age_ms = float(t.get("kin_age_ms", 9999.0))
    flags = int(t.get("flags", 0))
    age = int(t.get("age", 0))
    xd = float(t["dRel_m"])
    xy = float(t["yRel_m"])
    xv = float(t["vRel_mps"])
  except (KeyError, TypeError, ValueError):
    return False, math.inf
  if not (math.isfinite(kin_age_ms) and math.isfinite(xd) and math.isfinite(xy) and math.isfinite(xv)):
    return False, math.inf
  if "lat_valid" not in t and "lat_updated_ns" not in t and xy == 0.0:
    return False, math.inf
  if kin_age_ms > XCP_ASSIST_MAX_KIN_AGE_MS:
    return False, math.inf
  if bool(t.get("ghost", False)) or (flags & 0x1020) != 0:
    return False, math.inf
  if age < XCP_ASSIST_MIN_AGE:
    return False, math.inf
  slot_key = (t.get("slot"), t.get("rtid", t.get("radar_track_id")))
  if refuse_key is not None and slot_key == refuse_key:  # EB1: released target, near-release condition still holds
    return False, math.inf
  is_locked = locked_slot_key is not None and slot_key == locked_slot_key
  pd = float(point.dRel)
  py = float(point.yRel)
  pv = float(point.vRel)
  tweaks = XCP_LEAD_POLICY and XCP_LEAD_TWEAKS and not pure_off
  low_side_dv = XCP_LOW_SIDE_MAX_DV_MPS if (tweaks and pd <= XCP_LOW_SIDE_MAX_D_M) else 0.0
  # T1c: beyond XCP_LOW_SIDE_MAX_D_M the unwitnessed allowance stays 0; the model-witnessed test below starts from the plain speed gate
  witness_from = low_side_dv if low_side_dv > 0.0 else (XCP_ASSIST_MAX_DV_MPS if (tweaks and XCP_LOW_SIDE_MODEL_FAR) else math.inf)
  if XCP_LOW_SIDE_MODEL_MAX_DV_MPS > witness_from and model_leads and xv < pv - witness_from:
    # T1b: XCP reads far more closing than the list point; allow it only when a confident model lead near the XCP range also reads more
    # closing than the list point and XCP does not read much more closing than that model lead (never adds a pairing that adds less closing)
    tol_d = max(10.0, XCP_LOW_SIDE_MODEL_D_FRAC * xd)
    for md, mv in model_leads:
      if abs(md - xd) <= tol_d and mv <= pv - XCP_LOW_SIDE_MODEL_MARGIN_MPS and xv >= mv - XCP_LOW_SIDE_MODEL_XCP_TOL_MPS:
        low_side_dv = XCP_LOW_SIDE_MODEL_MAX_DV_MPS
        break
  # T1d: a newborn list point reading more closing than the radar target, and not itself urgent
  high_side_dv = 0.0
  if tweaks and XCP_HIGH_SIDE_NEWBORN and newborn and xv > pv:
    urgent = pd < XCP_HIGH_SIDE_URGENT_D_M or (pv < 0.0 and pd < XCP_HIGH_SIDE_URGENT_TTC_S * -pv)
    if not urgent:
      high_side_dv = XCP_HIGH_SIDE_NEWBORN_MAX_DV_MPS
  dy = abs(xy - py)
  # already locked on this target: exit thresholds (hysteresis, entry thresholds unchanged). hyst_release=None: instant camera-point release (>5 m nearer);
  # the caller (RadarD.update_tracks) passes the persistent camera/vision release decision instead
  released = (xd - pd) > LEAD_STAB_XCP_HYST_NEAR_RELEASE_M if hyst_release is None else hyst_release
  # no exit widening without XCP lateral (yRel == 0.0 means lateral invalid): test_xcp_locked_closing_requires_nonzero_yrel_and_inlane_py
  stab_exit = LEAD_STAB_XCP_HYST and is_locked and not released and xy != 0.0
  if dy > XCP_ASSIST_MAX_DY_M + (LEAD_STAB_XCP_DY_EXIT_ADD_M if stab_exit else 0.0):
    return False, math.inf
  op_tid = t.get("op_track_id")
  if op_tid is not None:
    try:
      if int(op_tid) != int(point.trackId):
        return False, math.inf
      op_confirmed = True
    except (TypeError, ValueError):
      op_confirmed = False
  else:
    op_confirmed = False
  dd_raw = abs(xd - pd)
  glitch = False  # upstream glitch grace; the R2 path keeps its replay-validated behavior (no grace)
  # defined in the non-R2 branch below; default False so the post-branch locked-closing DV check
  # (which references them) is well-formed on the R2 path too
  locked_lat_valid = False
  non_stationary_closing = False
  if XCP_LEAD_POLICY and XCP_R2_CLUSTER_GATE and not pure_off:
    # R2: two-cluster range gate (near: X-d_cam in [NEAR_LO, NEAR_HI+slope*d]; far: [FAR_LO, FAR_HI] and
    # |Vx - ref| <= FAR_MAX_DV, ref = prev_v (track's last paired XCP vRel) else camera vRel).
    dd_cam = xd - pd
    near_hi = XCP_R2_NEAR_HI_M + XCP_R2_NEAR_SLOPE * pd
    near_lo = XCP_R2_NEAR_LO_M if xy else max(XCP_R2_NEAR_LO_M, -2.0)  # yRel 0.0 = no real lateral: keep the narrow bound
    near_ok = near_lo <= dd_cam <= near_hi
    far_ok = (
      XCP_R2_FAR_CLUSTER
      and XCP_R2_FAR_LO_M <= dd_cam <= XCP_R2_FAR_HI_M
      and (abs(xv - (pv if prev_v is None else prev_v)) <= XCP_R2_FAR_MAX_DV or (low_side_dv > 0.0 and 0.0 < (pv - xv) <= low_side_dv)
           or (high_side_dv > 0.0 and 0.0 < (xv - pv) <= high_side_dv))
    )
    if not (near_ok or far_ok):
      return False, math.inf
    # score distance to the allowed region (0 inside); a near-cluster match always scores first
    if near_ok:
      dd = max(0.0, near_lo - dd_cam, dd_cam - near_hi)
    else:
      dd = max(0.0, XCP_R2_FAR_LO_M - dd_cam, dd_cam - XCP_R2_FAR_HI_M)
  else:
    allow_scale_alias = xd >= pd and (
      op_confirmed or (pd >= XCP_ASSIST_SCALE_ALIAS_MIN_D_M and dy <= XCP_ASSIST_SCALE_ALIAS_MAX_DY_M and abs(py) <= 1.0)
    )
    non_stationary_closing = v_ego < 3.0 or (v_ego + xv) >= XCP_ASSIST_LOCKED_MIN_VLEAD_MPS
    locked_lat_valid = (
      xy != 0.0
      and dy <= XCP_ASSIST_LOCKED_CLOSING_MAX_DY_M
      and abs(py) <= XCP_ASSIST_LOCKED_CLOSING_MAX_ABS_Y_M
    )
    allow_closing_dd = (
      is_locked
      and xd < pd
      and xv < XCP_ASSIST_LOCKED_CLOSING_MIN_VREL_MPS
      and locked_lat_valid
      and non_stationary_closing
    )
    glitch = (
      dv_grace
      and is_locked
      and locked_lat_valid
      and non_stationary_closing
      and XCP_ASSIST_MAX_DV_MPS < (xv - pv) <= XCP_ASSIST_LOCKED_CLOSING_MAX_DV_MPS
    )
    if allow_scale_alias:
      dd = min(dd_raw, abs((xd - XCP_TRAILER_OFFSET_M) - pd))
      max_dd = max(2.5, 0.12 * pd)
      if stab_exit:
        max_dd = max(max_dd, LEAD_STAB_XCP_DD_EXIT_ABS_M, LEAD_STAB_XCP_DD_EXIT_FRAC * pd)
    elif allow_closing_dd:
      dd = dd_raw
      max_dd = max(XCP_ASSIST_LOCKED_CLOSING_MIN_DD_M, XCP_ASSIST_LOCKED_CLOSING_DD_RATIO * pd)
    else:
      dd = dd_raw
      max_dd = max(2.5, 0.08 * pd)
      if stab_exit:
        max_dd = max(max_dd, LEAD_STAB_XCP_DD_EXIT_ABS_M, LEAD_STAB_XCP_DD_EXIT_FRAC * pd)
    if glitch:
      max_dd = max(max_dd, XCP_ASSIST_GLITCH_MAX_DD_M)
    if dd > max_dd:
      return False, math.inf
  dv = abs(xv - pv)
  if pv <= -11.5 and xv <= pv + 1.0:
    if dv > 25.0:
      return False, math.inf
  elif is_locked and locked_lat_valid and (pv - xv) > 0.0 and non_stationary_closing:
    if (pv - xv) > XCP_ASSIST_LOCKED_CLOSING_MAX_DV_MPS:
      return False, math.inf
  elif glitch:
    pass
  elif dv > (low_side_dv if (low_side_dv > 0.0 and xv < pv) else high_side_dv if (high_side_dv > 0.0 and xv > pv) else XCP_ASSIST_MAX_DV_MPS):
    return False, math.inf
  return True, dd * dd + (2.0 * dy) ** 2 + (0.5 * dv) ** 2


def _xcp_link_keep_ok(t: dict[str, Any], point, vision_ds: list[float] | None = None) -> bool:
  """LEAD_STAB_XCP_LINK_KEEP: may a locked, link-recent XCP target stay matched although the normal exit gates fail (replay only)."""
  if t.get("stage") != "measured":
    return False
  try:
    if float(t.get("kin_age_ms", 9999.0)) >= LEAD_STAB_XCP_LINK_KIN_AGE_MS:
      return False
    if bool(t.get("ghost", False)) or (int(t.get("flags", 0)) & 0x1020) != 0:
      return False
    xd = float(t["dRel_m"])
    xy = float(t["yRel_m"])
    xv = float(t["vRel_mps"])
  except (KeyError, TypeError, ValueError):
    return False
  if not (math.isfinite(xd) and math.isfinite(xy) and math.isfinite(xv)) or xy == 0.0 or bool(t.get("coasting", False)):
    return False
  pd = float(point.dRel)
  tol = max(LEAD_STAB_XCP_LINK_AGREE_ABS_M, LEAD_STAB_XCP_LINK_AGREE_FRAC * xd)
  vd = min(vision_ds, key=lambda d: abs(d - pd)) if vision_ds else None
  same_obj = abs(xd - pd) <= tol or (vd is not None and abs(pd - vd) <= tol)
  if xv - float(point.vRel) > XCP_ASSIST_MAX_DV_MPS and same_obj:
    return False  # XCP reads less closing than a bank point at its range (or vision-confirmed): drop the link, fall back to the more-closing value
  if xd < pd - LEAD_STAB_XCP_LINK_NEARER_M:
    return False
  if abs(xd - pd) > max(LEAD_STAB_XCP_LINK_DD_ABS_M, LEAD_STAB_XCP_LINK_DD_FRAC * xd):
    return False
  if abs(xy - float(point.yRel)) > LEAD_STAB_XCP_LINK_DY_M:
    return False
  if vd is not None and xd - vd > tol:
    return False  # vision says nearer: a kept link never lengthens the range
  if vd is None:
    return abs(float(point.yRel)) <= XCP_ASSIST_LOCKED_CLOSING_MAX_ABS_Y_M  # no vision: the normal 1.5 m in-lane bound
  return abs(float(point.yRel)) <= LEAD_STAB_XCP_LINK_INPATH_Y_M or abs(xd - vd) <= tol


def _xcp_near_release_cond(xd: float, pd: float, vision_ds: list[float]) -> bool:
  """Instantaneous release condition for a locked XCP target at range xd (replay only, LEAD_STAB_XCP_HYST).

  vision_ds: confident vision lead ranges (x - RADAR_TO_CAMERA). The vision lead nearest the camera point pd is the one used.
  Vision >5 m nearer than XCP releases. The camera point >5 m nearer releases unless that vision lead agrees with XCP (within 5 m): then the
  camera point is the outlier (route B t=1607 and t=1739-1772: bank point 6-9 m nearer than both XCP and vision) and holding XCP is right."""
  vd = min(vision_ds, key=lambda d: abs(d - pd)) if vision_ds else None
  if vd is not None and (xd - vd) > LEAD_STAB_XCP_HYST_NEAR_RELEASE_M and not (XCP_EB1_KEEP_NEARER and xd <= pd):
    return True
  if (xd - pd) > LEAD_STAB_XCP_HYST_NEAR_RELEASE_M:
    return vd is None or abs(xd - vd) > LEAD_STAB_XCP_HYST_NEAR_RELEASE_M
  return False


def _xcp_release_persist(tr, cond: bool, now_ns: int) -> bool:
  """True once `cond` has held continuously for LEAD_STAB_XCP_HYST_NEAR_RELEASE_S; any false frame restarts the timer."""
  if not cond:
    tr.xcp_rel_since_ns = 0
    return False
  if tr.xcp_rel_since_ns == 0:
    tr.xcp_rel_since_ns = now_ns
  return now_ns - tr.xcp_rel_since_ns >= LEAD_STAB_XCP_HYST_NEAR_RELEASE_S * 1e9


class _XcpDopplerKF:
  """Variable-dt 2D constant-acceleration Kalman filter tuned for clean Bosch-A XCP Doppler velocity."""

  def __init__(self, v0: float, a0: float = 0.0, q_over_r: float = XCP_ASSIST_KF_JERK_Q_OVER_R):
    self.q = float(q_over_r)
    self.v = float(v0)
    self.a = float(a0)
    self.p00 = 0.3
    self.p01 = 0.5
    self.p11 = 4.0

  def reset(self, v0: float, a0: float = 0.0) -> None:
    self.v = float(v0)
    self.a = float(a0)
    self.p00 = 0.3
    self.p01 = 0.5
    self.p11 = 4.0

  def update(self, v_meas: float, dt: float, *, max_neg_step: float | None = None) -> tuple[float, float]:
    dt_clamped = max(XCP_ASSIST_KF_MIN_DT_S, min(XCP_ASSIST_KF_MAX_DT_S, float(dt)))
    v_pred = self.v + self.a * dt_clamped
    a_pred = self.a
    q = self.q
    p00 = self.p00 + 2.0 * dt_clamped * self.p01 + dt_clamped * dt_clamped * self.p11 + q * (dt_clamped ** 3) / 3.0
    p01 = self.p01 + dt_clamped * self.p11 + q * (dt_clamped ** 2) / 2.0
    p11 = self.p11 + q * dt_clamped
    s = p00 + 1.0
    k0 = p00 / s
    k1 = p01 / s
    meas = float(v_meas)
    if max_neg_step is not None:
      meas = max(meas, self.v - max_neg_step)
    innov = meas - v_pred
    self.v = v_pred + k0 * innov
    self.a = a_pred + k1 * innov
    self.p00 = (1.0 - k0) * p00
    self.p01 = (1.0 - k0) * p01
    self.p11 = max(1e-6, p11 - k1 * p01)
    return self.v, self.a


class Track:
  def __init__(self, identifier: int, v_lead: float, kalman_params: KalmanParams):
    self.identifier = identifier
    self.cnt = 0
    self.objectStatus = 0  # Bosch-A F0 STATUS of the latest point, from card (radar_point_status); 0 = not known
    self.range_history: deque[float] = deque(maxlen=TREND_SAMPLES)  # dRel per radard cycle, for the CameraWitness weak tell
    self.direct = True                 # the parser's measured flag on the latest point (radarTracks, not this cycle's freshness)
    self.last_direct_vrel = math.nan   # vRel of the latest point the parser marked measured
    self.direct_age = 0                # radard cycles since then
    self.held_vrel_cycles = 0          # radard cycles the held-vRel range-slope condition has held continuously
    self.age_cycles = 0                # radard cycles since this track's first point (C-016 newborn test)
    self.aLeadTau = FirstOrderFilter(_LEAD_ACCEL_TAU, 0.45, DT_MDL)
    self.K_A = kalman_params.A
    self.K_C = kalman_params.C
    self.K_K = kalman_params.K
    self.kf = KF1D([[v_lead], [0.0]], self.K_A, self.K_C, self.K_K)
    self.base_kf = KF1D([[v_lead], [0.0]], self.K_A, self.K_C, self.K_K)
    self.base_cnt = 0
    self.xcp_var_kf = _XcpDopplerKF(v_lead, 0.0)
    self.xcp_last_kin_ts_ns: int = 0
    self.xcp_active = False
    self.xcp_hold_frames = 0
    self.last_xcp_match: dict[str, Any] | None = None
    self.xcp_slot_key: tuple[Any, Any] | None = None
    self.xcp_link_ns = 0  # LINK_KEEP: last time the locked target's op_track_id equalled this track id
    self.xcp_released_key: tuple[Any, Any] | None = None  # EB1: slot key of the XCP target released by the near-release logic (None = no mark)
    self.xcp_rel_since_ns = 0  # when the near-release condition began holding continuously (0 = not holding)
    self.xcp_lock_ns = 0       # when the current XCP slot lock began (0 = none)
    self.xcp_dv_onset_ns = 0   # when the bank first read > XCP_ASSIST_MAX_DV_MPS more closing than the locked XCP (0 = not now)
    self.xcp_kin_sig: Any = None
    self.xcp_v_lead: float = float(v_lead)
    self.xcp_hold_vlead: float = float(v_lead)   # R3: the radar ground speed held after pairing loss
    self.xcp_hold_age: float = -1.0              # R3: s since pairing loss; -1 = not in a hold
    self.xcp_hold_d: float = 0.0                 # anchor only: the range carried through the hold (last XCP range, moved by the held speed)
    self.xcp_speed_applied: bool = False         # this cycle the radar dictated the published speed
    self.xcp_publishing_fallback: bool = False   # this cycle the published speed is the camera fallback
    self.cam_vrel: float = 0.0                   # R4: the raw camera point vRel this cycle (the off path's vRel)
    self.vRel: float = 0.0                       # set by update(); 0.0 until the first update
    self.first_seen_ns: int = 0                  # lead vote: mono_ns the track first appeared (set in update_tracks); 0 = unknown
    self.vote_reseeded = False                   # lead vote: the bounded-measurement re-seed has fired for this track

  def update(
    self,
    d_rel: float,
    y_rel: float,
    v_rel: float,
    v_lead: float,
    measured: bool,
    measurement_update: bool | None = None,
    *,
    kf_v_lead: float | None = None,
    xcp_kf_state: tuple[float, float] | None = None,
    hist_d_rel: float | None = None,
    count: bool | None = None,
  ):
    self.dRel = d_rel
    self.range_history.append(float(d_rel if hist_d_rel is None else hist_d_rel))
    self.yRel = y_rel
    self.vRel = v_rel
    self.vLead = v_lead
    self.measured = measured
    if measurement_update is None:
      measurement_update = True
    # cnt gates lead-existence decisions (the low-speed override); it must advance on the same
    # cycles with the assist on as with it off (measured_base), so the assist branches pass
    # count=measured_base independently of their speed (measurement_update) choice.
    if count is None:
      count = measurement_update
    if xcp_kf_state is not None:
      self.kf.set_x([[float(xcp_kf_state[0])], [float(xcp_kf_state[1])]])
    elif measurement_update and self.cnt > 0:
      self.kf.update(self.vLead if kf_v_lead is None else float(kf_v_lead))
    self.vLeadK = float(self.kf.x[SPEED][0])
    self.aLeadK = float(self.kf.x[ACCEL][0])
    if measurement_update:
      if abs(self.aLeadK) < 0.5:
        self.aLeadTau.x = min(max(self.aLeadTau.x, 0.01) * 1.1, _LEAD_ACCEL_TAU)
      else:
        self.aLeadTau.update(0.0)
      self.aLeadTau.x = max(self.aLeadTau.x, BOSCH_A_LEAD_ACCEL_TAU_MIN)
    if count:
      self.cnt += 1
    # Published value only; the KF accel state (and the tau decision above) keep the unclamped estimate.
    self.aLeadK = max(self.aLeadK, BOSCH_A_LEAD_ACCEL_MIN)

  def get_RadarState(self, model_prob: float = 0.0):
    return {
      'dRel': float(self.dRel),
      'yRel': float(self.yRel),
      'vRel': float(self.vRel),
      'vLead': float(self.vLead),
      'vLeadK': float(self.vLeadK),
      'aLeadK': float(self.aLeadK),
      'aLeadTau': float(self.aLeadTau.x),
      'present': True,
      'deprecated': {'fcw': self.is_potential_fcw(model_prob)},
      'modelProb': model_prob,
      'radar': True,
      'radarTrackId': self.identifier,
    }

  def potential_low_speed_lead(self, v_ego: float):
    return abs(self.yRel) < 1.0 and v_ego < V_EGO_STATIONARY and (0.75 < self.dRel < 25)

  def is_potential_fcw(self, model_prob: float):
    return model_prob > 0.9

  def __str__(self):
    ret = f'x: {self.dRel:4.1f}  y: {self.yRel:4.1f}  v: {self.vRel:4.1f}  a: {self.aLeadK:4.1f}'
    return ret


def laplacian_pdf(x: float, mu: float, b: float):
  b = max(b, 0.0001)
  return math.exp(-abs(x - mu) / b)


def vision_track_probability(track: Track, lead: capnp._DynamicStructReader, v_ego: float) -> float:
  offset_vision_dist = lead.x[0] - RADAR_TO_CAMERA
  prob_d = laplacian_pdf(track.dRel, offset_vision_dist, lead.xStd[0])
  prob_y = laplacian_pdf(track.yRel, -lead.y[0], lead.yStd[0])
  prob_v = laplacian_pdf(track.vRel + v_ego, lead.v[0], lead.vStd[0])
  return prob_d * prob_y * prob_v


def honda_bosch_a_low_speed_radar_lead_sane(track: Track, v_ego: float) -> bool:
  return track.cnt >= HONDA_BOSCH_A_LOW_SPEED_MIN_COUNT and track.potential_low_speed_lead(v_ego)


def post_standstill_radar_lead_is_urgent(lead: dict[str, Any]) -> bool:
  d_rel = float(lead.get('dRel', math.inf))
  v_rel = float(lead.get('vRel', 0.0))
  closing_speed = max(-v_rel, 0.0)
  ttc = closing_ttc(d_rel, closing_speed, 0.1)
  return d_rel <= POST_STANDSTILL_RADAR_LEAD_URGENT_DISTANCE or ttc <= POST_STANDSTILL_RADAR_LEAD_URGENT_TTC


def track_matches_vision(
  track: Track, lead: capnp._DynamicStructReader, v_ego: float, *, dist_scale: float, dist_floor: float, vel_limit: float, y_std_scale: float,
  y_floor: float, y_extra: float = 0.0
) -> bool:
  offset_vision_dist = lead.x[0] - RADAR_TO_CAMERA
  dist_sane = abs(track.dRel - offset_vision_dist) < max(abs(offset_vision_dist) * dist_scale, dist_floor)
  vel_sane = abs(track.vRel + v_ego - lead.v[0]) < vel_limit or v_ego + track.vRel > 3
  lat_sane = abs(track.yRel + lead.y[0]) < max(y_floor, y_std_scale * max(float(lead.yStd[0]), 0.2)) + y_extra
  return dist_sane and vel_sane and lat_sane


def urgency_v_rel(track: Track | None) -> float | None:
  """The vRel the bounds' urgency test uses for this track; None keeps the published vRel (see URGENT_LAST_DIRECT_S)."""
  if track is None or track.direct:
    return None
  if track.direct_age * DT_MDL > URGENT_LAST_DIRECT_S or math.isnan(track.last_direct_vrel):
    return None
  return track.last_direct_vrel


def held_vrel_condition(track: Track) -> bool:
  """The held-vRel range-slope condition on one track this cycle (see HELD_VREL_*). Reads the raw track, not a lead."""
  if track.direct or track.xcp_active or track.dRel < HELD_VREL_MIN_D or track.vRel > HELD_VREL_CLOSING:
    return False
  slope = range_slope(track.range_history)
  if math.isnan(slope) or slope < HELD_VREL_SLOPE_MIN or slope - track.vRel < HELD_VREL_DISAGREE:
    return False
  return not urgent({'dRel': track.dRel, 'vRel': track.vRel}, urgency_v_rel(track))


def held_vrel_active(track: Track | None) -> bool:
  return track is not None and track.held_vrel_cycles * DT_MDL >= HELD_VREL_MIN_S - 1e-9


def held_vrel_bound(lead: dict[str, Any], track: Track) -> dict[str, Any]:
  """Raise the published vRel/vLead/vLeadK to min(range slope, 0) - HELD_VREL_MARGIN; never lowers, nothing else moves."""
  v_bound = min(range_slope(track.range_history), 0.0) - HELD_VREL_MARGIN
  delta = v_bound - float(lead['vRel'])
  if not delta > 0.0:
    return lead
  out = dict(lead)
  for key in ('vRel', 'vLead', 'vLeadK'):
    out[key] = float(lead[key]) + delta
  return out


def newborn_slope_speed(track: Track, v_ego: float) -> float:
  """Range-slope lead speed (m/s): least-squares slope of the track's dRel over the last NEWBORN_SLOPE_WINDOW_S plus v_ego.
  NaN with fewer than NEWBORN_SLOPE_MIN_SAMPLES samples."""
  n = round(NEWBORN_SLOPE_WINDOW_S / DT_MDL) + 1
  samples = [float(x) for x in list(track.range_history)[-n:] if not math.isnan(x)]
  if len(samples) < NEWBORN_SLOPE_MIN_SAMPLES:
    return math.nan
  mean_t = (len(samples) - 1) / 2.0 * DT_MDL
  mean_x = sum(samples) / len(samples)
  den = sum((i * DT_MDL - mean_t) ** 2 for i in range(len(samples)))
  return sum((i * DT_MDL - mean_t) * (x - mean_x) for i, x in enumerate(samples)) / den + v_ego


class NearNewbornBound:
  """C-016, see NEWBORN_*. Per lead index; call `apply` once per radard cycle on the final published leads."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.track_ids = [-1, -1]
    self.gap_cycles = [0, 0]
    self.dv = [0.0, 0.0]   # the correction applied last cycle
    self.active = [False, False]  # for replay/debug: the bound moved the lead this cycle
    self.slope_hist: list[list[float]] = [[], []]  # recent range-slope speeds of the current track, per lead index

  def _target(self, index: int, lead: dict[str, Any], track: Track | None, model_lead, lead_prob: float, prob_min: float,
              v_ego: float, model_v_ego: float) -> tuple[bool, float]:
    """(conditions hold this cycle, target correction dv >= 0)."""
    hist = self.slope_hist[index]
    slope_v = newborn_slope_speed(track, v_ego) if track is not None else math.nan
    hist.append(slope_v)
    k = round(NEWBORN_DECEL_WINDOW_S / self.dt)
    del hist[:-(k + 1)]
    if track is None or float(lead_prob) < prob_min or track.age_cycles * self.dt > NEWBORN_T + 1e-9:
      return False, 0.0
    d_rel = float(lead['dRel'])
    if d_rel >= NEWBORN_MAX_D:
      return False, 0.0
    vision_d = float(model_lead.x[0]) - RADAR_TO_CAMERA
    if abs(d_rel - vision_d) > NEWBORN_RANGE_FRAC * max(vision_d, 0.0):
      return False, 0.0
    if len(hist) < k + 1 or math.isnan(hist[0]) or (slope_v - hist[0]) / (k * self.dt) < -NEWBORN_DECEL_MAX:
      return False, 0.0  # slowing lead, or not enough slope history to tell
    if math.isnan(slope_v) or slope_v < NEWBORN_SLOPE_V_MIN or slope_v - float(lead['vLead']) < NEWBORN_GAP_MIN:
      return False, 0.0
    vision_v = v_ego + (float(model_lead.v[0]) - model_v_ego)
    target_v = min(slope_v, vision_v) - NEWBORN_MARGIN
    return True, max(target_v - float(lead['vLead']), 0.0)

  def apply(self, output: list[dict[str, Any]], model_leads, tracks, lead_probs, prob_min: float, v_ego: float,
            model_v_ego: float) -> list[dict[str, Any]]:
    step = NEWBORN_DV_RATE * self.dt
    published = []
    for index, lead in enumerate(output):
      radar_lead = lead.get('present', False) and lead.get('radar', False)
      track_id = int(lead.get('radarTrackId', -1)) if radar_lead else -1
      if track_id != self.track_ids[index]:
        self.gap_cycles[index] = 0
        self.dv[index] = 0.0
        self.slope_hist[index] = []
      self.track_ids[index] = track_id
      track = tracks.get(track_id) if track_id >= 0 else None
      cond, target = self._target(index, lead, track, model_leads[index], float(lead_probs[index]), prob_min, v_ego, model_v_ego) \
        if track is not None else (False, 0.0)
      self.gap_cycles[index] = self.gap_cycles[index] + 1 if cond else 0
      held = cond and self.gap_cycles[index] * self.dt >= NEWBORN_GAP_S - 1e-9
      goal = target if held else 0.0
      dv = min(max(goal, self.dv[index] - step), self.dv[index] + step)  # rate-limited both ways, engaged or not (D-042)
      self.dv[index] = dv
      self.active[index] = dv > 0.0
      if dv > 0.0:
        lead = dict(lead)
        for key in ('vLead', 'vLeadK', 'vRel'):
          lead[key] = float(lead[key]) + dv
      published.append(lead)
    return published


def _xcp_target_by_slot(snapshot: dict[str, Any] | None, slot_key: tuple[Any, Any]) -> dict[str, Any] | None:
  if snapshot is None:
    return None
  for t in snapshot.get("targets") or ():
    if isinstance(t, dict) and (t.get("slot"), t.get("rtid", t.get("radar_track_id"))) == slot_key:
      return t
  return None


def xcp_bridge_target_ok(t: dict[str, Any], y_ref: float) -> bool:
  """The XCP gates for a bridged lead: measured, not ghost, fresh kinematics, old enough, laterally where the lead was, in lane."""
  if t.get("stage") != "measured" or bool(t.get("ghost", False)) or (int(t.get("flags", 0)) & 0x1020) != 0:
    return False
  try:
    kin_age_ms, age = float(t.get("kin_age_ms", 9999.0)), int(t.get("age", 0))
    xd, xy, xv = float(t["dRel_m"]), float(t["yRel_m"]), float(t["vRel_mps"])
  except (KeyError, TypeError, ValueError):
    return False
  if not all(math.isfinite(x) for x in (kin_age_ms, xd, xy, xv)) or (xy == 0.0 and "lat_valid" not in t):
    return False
  return (kin_age_ms <= XCP_ASSIST_MAX_KIN_AGE_MS and age >= XCP_ASSIST_MIN_AGE
          and abs(xy - y_ref) <= XCP_ASSIST_MAX_DY_M and abs(xy) <= KEEP_Y_MAX)


def _fresh_blend_state() -> dict[str, Any]:
  return {'src': 'none', 'n': XCP_RANGE_BLEND_FRAMES, 'start_d': 0.0, 'last_d': 0.0}


class XcpRangeAuthority:
  """XCP_RANGE_* above: bridge a lead over camera-list dropouts from XCP (vision-corroborated) and blend dRel across source changes.
  Per lead index; call `apply` once per radard cycle on the final published leads, only with the XCP assist on."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.mem: list[dict[str, Any] | None] = [None, None]     # last XCP-backed camera-list lead: slot key, id, y, KF state
    self.bridge: list[dict[str, Any] | None] = [None, None]  # the running bridge: KF + last kin signature
    self.active = [False, False]                              # for replay/debug: this cycle's lead is a bridged XCP lead
    self.ended = [None, None]                                 # for replay/debug: why a bridge ended this cycle
    self.src = ['none', 'none']
    self.guard = [False, False]                               # for replay/debug: the low-speed nearer-of guard holds this cycle
    self._v_ego = 0.0
    self.pub = [_fresh_blend_state(), _fresh_blend_state()]  # blend state of the published dRel (with the guard)
    self.ref = [_fresh_blend_state(), _fresh_blend_state()]  # shadow blend state without the guard: the published dRel is never farther than this
    self.last_pub: list[dict[str, Any] | None] = [None, None]  # last published lead (before the stop bound), held during a dwell
    self.pub_src = ['none', 'none']                            # base source (vision/camera/xcp) the published lead currently follows
    self.dwell_cand = [None, None]
    self.dwell_n = [0, 0]
    self.vis_hist: list[deque[tuple[float, float]]] = [deque(), deque()]  # (t, vision x) for the stop bound's stability test
    self._t = 0.0
    self.stop_bound = [False, False]                           # for replay/debug: the stop bound reduced dRel this cycle
    self.dwell_hold = [False, False]                           # for replay/debug: this cycle's lead is held by the dwell
    self.kb: list[dict[str, Any]] = [self._fresh_kin(), self._fresh_kin()]  # LEAD_STAB_KIN_BLEND state
    self.d_src = [0.0, 0.0]
    self.kin_ramp = [False, False]                             # for replay/debug: this cycle's vRel/vLead/vLeadK/aLeadK are mid-ramp

  @staticmethod
  def _fresh_kin() -> dict[str, Any]:
    return {'src': 'none', 'arm': 0, 'n': LEAD_STAB_KIN_BLEND_FRAMES, 'start': None, 'last': None}

  def _kin_blend(self, index: int, lead: dict[str, Any]) -> dict[str, Any]:
    """LEAD_STAB_KIN_BLEND: ramp vRel/vLead/vLeadK/aLeadK across a lead-source handoff (see the constants block)."""
    self.kin_ramp[index] = False
    st = self.kb[index]
    if not LEAD_STAB_KIN_BLEND or not lead.get('present', False):
      self.kb[index] = self._fresh_kin()
      return lead
    src = self.src[index]
    if st['src'] != src and st['src'] != 'none':
      st['arm'] = LEAD_STAB_KIN_ARM_FRAMES
    st['src'] = src
    target = {k: float(lead[k]) for k in _KIN_KEYS}
    last, last_d = st['last'], st.get('last_d')
    st['last_d'] = float(lead['dRel'])
    if last is None or (last_d is not None and self.d_src[index] < last_d - LEAD_STAB_KIN_NEARER_M):
      st['last'], st['n'] = target, LEAD_STAB_KIN_BLEND_FRAMES  # first sight, or clearly nearer: publish the source as is, abandon any ramp
      return lead
    if st['n'] >= LEAD_STAB_KIN_BLEND_FRAMES and st['arm'] > 0 and (
        max(abs(target[k] - last[k]) for k in ('vRel', 'vLead', 'vLeadK')) > LEAD_STAB_KIN_STEP_V
        or abs(target['aLeadK'] - last['aLeadK']) > LEAD_STAB_KIN_STEP_A):
      st['n'], st['start'] = 0, dict(last)
    if st['arm'] > 0:
      st['arm'] -= 1
    if st['n'] >= LEAD_STAB_KIN_BLEND_FRAMES:
      st['last'] = target
      return lead
    st['n'] += 1
    f = st['n'] / LEAD_STAB_KIN_BLEND_FRAMES
    out = {k: st['start'][k] + (target[k] - st['start'][k]) * f for k in _KIN_KEYS}
    st['last'] = out
    self.kin_ramp[index] = True
    lead = dict(lead)
    lead.update(out)
    return lead

  def _end(self, index: int, why: str) -> None:
    if self.bridge[index] is not None:
      self.ended[index] = why
    self.mem[index] = None
    self.bridge[index] = None

  def _bridge_lead(self, index: int, lead: dict[str, Any], tracks: dict[int, Track], snapshot, v_ego: float) -> dict[str, Any]:
    self.active[index] = False
    self.ended[index] = None
    present, radar = bool(lead.get('present', False)), bool(lead.get('radar', False))
    track = tracks.get(int(lead.get('radarTrackId', -1))) if present and radar else None
    if track is not None:
      kf = track.xcp_var_kf
      if self.bridge[index] is not None:
        self.ended[index] = 'camera_returned'
      self.bridge[index] = None
      self.mem[index] = {'slot': track.xcp_slot_key, 'id': int(lead['radarTrackId']), 'y': float(lead['yRel']), 'tau': float(lead['aLeadTau']),
                         'kf': (kf.v, kf.a, kf.p00, kf.p01, kf.p11), 'sig': track.xcp_kin_sig, 'ts': track.xcp_last_kin_ts_ns} \
        if track.xcp_active and track.xcp_slot_key is not None else None
      return lead
    mem = self.mem[index]
    if mem is None:
      return lead
    if not (present and not radar):  # only a lead that would flip to vision; no vision lead, no corroboration, nothing new
      self._end(index, 'no_vision')
      return lead
    t = _xcp_target_by_slot(snapshot, mem['slot'])
    if t is None or not xcp_bridge_target_ok(t, mem['y']):
      self._end(index, 'xcp_lost')
      return lead
    xd, xy, xv = float(t['dRel_m']), float(t['yRel_m']), float(t['vRel_mps'])
    if abs(float(lead['dRel']) - xd) > max(XCP_BRIDGE_VISION_ABS_M, XCP_BRIDGE_VISION_FRAC * xd):
      self._end(index, 'vision_disagrees')
      return lead
    br = self.bridge[index]
    if br is None:  # carry the camera-list lead's XCP KF over; never reseed it from the bank (C-015)
      kf = _XcpDopplerKF(mem['kf'][0], mem['kf'][1])
      kf.p00, kf.p01, kf.p11 = mem['kf'][2:]
      new_br: dict[str, Any] = {'kf': kf, 'sig': mem['sig'], 'ts': int(mem['ts'])}
      br = self.bridge[index] = new_br
    v_lead = xv + v_ego
    kin_chg, kin_poll = _parse_ns_int(t.get('kin_changed_ns')), _parse_ns_int(t.get('kin_updated_ns'))
    sig = (mem['slot'], kin_chg) if kin_chg > 0 else (mem['slot'], t.get('dRel_m'), t.get('vRel_mps'), t.get('ax_mps2'))
    if sig != br['sig']:
      ts = kin_chg if kin_chg > 0 else kin_poll
      dt_real = min(max((ts - br['ts']) * 1e-9, XCP_ASSIST_KF_MIN_DT_S), XCP_ASSIST_KF_MAX_DT_S) if ts > br['ts'] > 0 else self.dt
      max_neg_step = max(XCP_ASSIST_MAX_STEP_DV_MPS, min(XCP_ASSIST_MAX_STEP_DV_CAP_MPS, XCP_ASSIST_MAX_STEP_DECEL_MPS2 * dt_real))
      br['kf'].update(v_lead, dt_real, max_neg_step=max_neg_step)
      br['sig'], br['ts'] = sig, ts
    mem['y'] = xy
    self.active[index] = True
    return {'dRel': xd, 'yRel': xy, 'vRel': xv, 'vLead': v_lead, 'vLeadK': float(br['kf'].v), 'aLeadK': max(float(br['kf'].a), BOSCH_A_LEAD_ACCEL_MIN),
            'aLeadTau': mem['tau'], 'present': True, 'deprecated': {'fcw': False}, 'modelProb': float(lead.get('modelProb', 0.0)),
            'radar': True, 'radarTrackId': mem['id']}

  def _guard_d(self, index: int, lead: dict[str, Any], model_leads, model_v_ego: float | None) -> float | None:
    """XCP_LOWSPEED_NEARER: the dRel to publish for an XCP-sourced lead behind a slow/stopped lead, or None when the guard does not hold."""
    if not XCP_LOWSPEED_NEARER or model_leads is None or model_v_ego is None:
      return None
    m = model_leads[index]
    xcp_d = float(lead['dRel'])
    if float(m.prob) <= XCP_LOWSPEED_PROB_MIN or not math.isfinite(xcp_d):
      return None
    vision_d = float(m.x[0]) - RADAR_TO_CAMERA
    vision_v = self._v_ego + (float(m.v[0]) - float(model_v_ego))
    if not math.isfinite(vision_d):
      return None
    v_abs = vision_v if math.isfinite(vision_v) else float(lead['vLead'])
    if abs(v_abs) >= XCP_LOWSPEED_VLEAD or min(xcp_d, vision_d) >= XCP_LOWSPEED_MAX_D:
      return None
    return min(xcp_d, vision_d)

  @staticmethod
  def _step(st: dict[str, Any], src: str, d_target: float) -> float:
    """One cycle of the source-handoff blend on state `st` (src / n / start_d / last_d); returns the published dRel."""
    if src != st['src'] and st['src'] != 'none':
      st['n'] = 0
      st['start_d'] = st['last_d']
      if XCP_BLEND_SKIP_NEARER and d_target < st['last_d'] - XCP_BLEND_SKIP_MARGIN_M:
        st['n'] = XCP_RANGE_BLEND_FRAMES  # nearer new source: no blend, publish it now
    st['src'] = src
    d = d_target
    if st['n'] < XCP_RANGE_BLEND_FRAMES:
      st['n'] += 1
      d = st['start_d'] + (d_target - st['start_d']) * st['n'] / XCP_RANGE_BLEND_FRAMES
    st['last_d'] = d
    return d

  def _blend(self, index: int, lead: dict[str, Any], tracks: dict[int, Track], model_leads=None, model_v_ego: float | None = None) -> dict[str, Any]:
    pub, ref = self.pub[index], self.ref[index]
    self.guard[index] = False
    self.stop_bound[index] = False
    self.dwell_hold[index] = False
    if not lead.get('present', False):
      pub['src'] = ref['src'] = self.src[index] = 'none'
      if LEAD_STAB_BLEND_RESET:  # a lead that returns later starts fresh, not blended from a stale start_d / n
        self.pub[index], self.ref[index] = _fresh_blend_state(), _fresh_blend_state()
      self.last_pub[index], self.pub_src[index], self.dwell_cand[index], self.dwell_n[index] = None, 'none', None, 0
      return lead
    if not lead.get('radar', False):
      src = 'vision'
    else:
      track = tracks.get(int(lead.get('radarTrackId', -1)))
      src = 'xcp' if self.active[index] or (track is not None and track.xcp_active) else 'camera'
    d_x = float(lead['dRel'])
    self.d_src[index] = d_x  # LEAD_STAB_KIN_BLEND: the source's own range, before the dRel blend
    held_prev = self.last_pub[index]
    if LEAD_STAB_DWELL and index == 0 and held_prev is not None and self.pub_src[index] != 'none' and src != self.pub_src[index]:
      d_prev = float(held_prev['dRel'])
      if d_x < d_prev - LEAD_STAB_DWELL_NEARER_M:  # clearly nearer: switch now
        self.dwell_cand[index], self.dwell_n[index] = None, 0
      else:
        self.dwell_n[index] = self.dwell_n[index] + 1 if self.dwell_cand[index] == src else 1
        self.dwell_cand[index] = src
        if self.dwell_n[index] < LEAD_STAB_DWELL_FRAMES:
          # keep publishing the previous lead (same source) for this cycle, dRel advanced by the new source's vRel
          held = dict(held_prev)
          d_hold = d_prev + float(lead['vRel']) * self.dt
          held['dRel'] = d_hold
          pub['last_d'] = ref['last_d'] = d_hold
          self.last_pub[index] = held
          self.dwell_hold[index] = True
          self.src[index] = self.pub_src[index]
          return self._stop_bound(index, held, model_leads)
    else:
      self.dwell_cand[index], self.dwell_n[index] = None, 0
    self.pub_src[index] = src
    d_g = self._guard_d(index, lead, model_leads, model_v_ego) if src == 'xcp' else None
    self.guard[index] = d_g is not None
    self.src[index] = src
    d_ref = self._step(ref, src, d_x)  # what the authority publishes without the guard
    d = self._step(pub, src + '+guard' if d_g is not None else src, d_x if d_g is None else d_g)
    d = min(d, d_ref)  # a bound: never farther than the authority alone
    pub['last_d'] = d
    if d != d_x:
      lead = dict(lead)
      lead['dRel'] = d
    self.last_pub[index] = lead
    return self._stop_bound(index, lead, model_leads)

  def _stop_bound(self, index: int, lead: dict[str, Any], model_leads) -> dict[str, Any]:
    """LEAD_STAB_STOP_BOUND (rule R2): min-only dRel bound from a stable, high-probability vision lead while stopped."""
    if not LEAD_STAB_STOP_BOUND or model_leads is None or index != 0:
      return lead
    m = model_leads[index]
    hist = self.vis_hist[index]
    vx = float(m.x[0])
    if not (self._v_ego < LEAD_STAB_STOP_V_EGO and float(m.prob) >= LEAD_STAB_STOP_PROB and len(hist) >= LEAD_STAB_STOP_MIN_FRAMES
            and abs(-float(m.y[0]) - float(lead['yRel'])) < LEAD_STAB_STOP_DY_M and math.isfinite(vx)):
      return lead
    xs = [x for _, x in hist]
    if not all(math.isfinite(x) for x in xs) or max(xs) - min(xs) >= LEAD_STAB_STOP_STABLE_M:
      return lead
    bound = vx - STOP_BOUND_CAMERA_OFFSET_M
    if float(lead['dRel']) - bound > LEAD_STAB_STOP_MARGIN_M:
      lead = dict(lead)
      lead['dRel'] = bound
      self.stop_bound[index] = True
    return lead

  def apply(self, output: list[dict[str, Any]], tracks: dict[int, Track], snapshot, v_ego: float, model_leads=None,
            model_v_ego: float | None = None) -> list[dict[str, Any]]:
    self._v_ego = float(v_ego)
    self._t += self.dt
    if LEAD_STAB_STOP_BOUND and model_leads is not None:  # the stop bound's vision-x history grows every cycle, lead present or not
      h = self.vis_hist[0]
      h.append((self._t, float(model_leads[0].x[0])))
      while h and self._t - h[0][0] > LEAD_STAB_STOP_WINDOW_S:
        h.popleft()
    out = [self._kin_blend(index, self._blend(index, self._bridge_lead(index, lead, tracks, snapshot, v_ego), tracks, model_leads, model_v_ego))
           for index, lead in enumerate(output)]
    # Observed (limited road evidence): reversing at 0.5 m/s, xcp_fallback lead, published leadOne dRel -1.4 then -0.6 m, which fired FCW.
    # XCP range authority / the bridge publish the signed XCP dRel_m as is, so a target at or behind the sensor goes negative. Bound it to a
    # small positive range; the lead stays (D-041: publish a bound, never delete). Camera-list and vision leads are not touched by this.
    for i, lead in enumerate(out):
      if lead.get('present', False) and float(lead['dRel']) < XCP_MIN_PUBLISHED_D_M:
        out[i] = {**lead, 'dRel': XCP_MIN_PUBLISHED_D_M}
    return out


def weak_lead_distance_ratio(track: Track, lead: capnp._DynamicStructReader, model_v_ego: float) -> float:
  # the CameraWitness weak-tell distance tell: how far the model lead is past this track, while it calls for no braking
  return camera_passed_ratio(track.dRel, lead.x[0] - RADAR_TO_CAMERA, model_v_ego - lead.v[0], lead.a[0])


def weak_lead_contradiction(track: Track, camera_ranges, lead: capnp._DynamicStructReader, model_v_ego: float) -> float:
  # the CameraWitness weak-tell contradiction tell: how much faster this track closes than the model lead's range does
  return camera_contradiction(track.vRel, range_slope(track.range_history), range_slope(camera_ranges),
                              model_v_ego - lead.v[0], lead.a[0])


def in_path_radar_keep(preferred_track: Track | None, lead: capnp._DynamicStructReader) -> bool:
  # See the KEEP_Y_MAX/KEEP_VREL_MAX evidence block above. Only reached once the relaxed vision match has already
  # failed; keeps a preferred track that is still in lane, still closer than the vision lead, and still closing.
  if preferred_track is None or preferred_track.cnt < 3:
    return False
  if abs(preferred_track.yRel) >= KEEP_Y_MAX:
    return False
  if preferred_track.dRel >= lead.x[0] - RADAR_TO_CAMERA:
    return False
  if preferred_track.vLead <= KEEP_VLEAD_MIN:
    return False
  return preferred_track.vRel < KEEP_VREL_MAX


def vision_braking_priority(track: Track, lead: capnp._DynamicStructReader) -> bool:
  if not lead.a or not all(math.isfinite(value) for value in (lead.a[0], lead.v[0])):
    return True
  return lead.a[0] < min(track.aLeadK, 0.0) or track.vLead - lead.v[0] > 10.0


def match_vision_to_track(
  v_ego: float,
  lead: capnp._DynamicStructReader,
  tracks: dict[int, Track],
  preferred_track_id: int = -1,
  preferred_hyst: bool = False,
):
  if not tracks:
    return None
  track = max(tracks.values(), key=lambda candidate: vision_track_probability(candidate, lead, v_ego))
  if track_matches_vision(track, lead, v_ego, dist_scale=0.25, dist_floor=5.0, vel_limit=10.0, y_std_scale=1.0, y_floor=1.0):
    return track
  preferred_track = tracks.get(preferred_track_id)
  if preferred_track is not None and preferred_track.cnt >= 3:
    if track_matches_vision(preferred_track, lead, v_ego, dist_scale=0.4, dist_floor=8.0, vel_limit=13.0, y_std_scale=2.0, y_floor=1.5,
                           y_extra=LEAD_STAB_VISION_HYST_M if (preferred_hyst and LEAD_STAB_VISION_HYST) else 0.0):
      return preferred_track
    # Keep a moving radar lead through a brief farther vision outlier; the policy bounds this grace.
    # Not when vision puts the lead in our lane (|y| < KEEP_Y_MAX) and the track sits outside it: that is a different car,
    # e.g. the next-lane box truck beside an on-centre vision lead that the 1.5 m floor alone kept (route 7b i5143).
    next_lane = abs(lead.y[0]) < KEEP_Y_MAX <= abs(preferred_track.yRel)
    if (preferred_track.vLead > 3.0 and not next_lane and not vision_braking_priority(preferred_track, lead) and
        lead.x[0] - RADAR_TO_CAMERA > preferred_track.dRel and track_matches_vision(
                preferred_track, lead, v_ego, dist_scale=1.0, dist_floor=8.0, vel_limit=13.0, y_std_scale=3.0, y_floor=1.5)):
      return preferred_track
  if in_path_radar_keep(preferred_track, lead):
    return preferred_track
  return None


def get_RadarState_from_vision(lead_msg: capnp._DynamicStructReader, v_ego: float, model_v_ego: float, model_prob: float, vision_state):
  prev_aLeadK = getattr(vision_state, 'prev_aLeadK', 0.0)
  blended_aLeadK = 0.8 * float(lead_msg.a[0]) + 0.2 * prev_aLeadK
  vision_state.prev_aLeadK = blended_aLeadK
  return {
    'dRel': float(lead_msg.x[0] - RADAR_TO_CAMERA),
    'yRel': float(-lead_msg.y[0]),
    'vRel': float(lead_msg.v[0] - model_v_ego),
    'vLead': float(v_ego + (lead_msg.v[0] - model_v_ego)),
    'vLeadK': float(v_ego + (lead_msg.v[0] - model_v_ego)),
    'aLeadK': blended_aLeadK,
    'aLeadTau': 0.3,
    'deprecated': {'fcw': False},
    'modelProb': float(model_prob),
    'present': True,
    'radar': False,
    'radarTrackId': -1,
  }


def get_lead(
  v_ego: float,
  ready: bool,
  tracks: dict[int, Track],
  lead_msg: capnp._DynamicStructReader,
  model_v_ego: float,
  starpilot_toggles: SimpleNamespace,
  low_speed_override: bool = True,
  lead_prob: float | None = None,
  preferred_track_id: int = -1,
  *,
  vision_state,
  preferred_hyst: bool = False,
) -> dict[str, Any]:
  lead_detection_probability = float(getattr(starpilot_toggles, 'lead_detection_probability', 0.35))
  filtered_lead_prob = float(lead_msg.prob if lead_prob is None else lead_prob)
  if len(tracks) > 0 and ready and (filtered_lead_prob > lead_detection_probability):
    track = match_vision_to_track(v_ego, lead_msg, tracks, preferred_track_id=preferred_track_id, preferred_hyst=preferred_hyst)
  else:
    track = None
  lead_dict = {'present': False}
  if track is not None:
    lead_dict = track.get_RadarState(filtered_lead_prob)
  elif track is None and ready and (filtered_lead_prob > lead_detection_probability):
    lead_dict = get_RadarState_from_vision(lead_msg, v_ego, model_v_ego, filtered_lead_prob, vision_state)
  if low_speed_override:
    low_speed_tracks = [c for c in tracks.values() if honda_bosch_a_low_speed_radar_lead_sane(c, v_ego)]
    model_lead_available = ready and filtered_lead_prob > lead_detection_probability
    preferred_track = tracks.get(preferred_track_id)
    if preferred_track is not None and honda_bosch_a_low_speed_radar_lead_sane(preferred_track, v_ego):
      preferred_matches_model = not model_lead_available or track_matches_vision(
        preferred_track, lead_msg, v_ego, dist_scale=0.25, dist_floor=5.0, vel_limit=10.0, y_std_scale=1.0, y_floor=1.0
      )
      preferred_is_current = (
        not lead_dict.get('present', False)
        or lead_dict.get('radarTrackId', -1) == preferred_track_id
        or (lead_dict.get('present', False) and (not lead_dict.get('radar', False)))
      )
      if preferred_is_current and preferred_matches_model:
        lead_dict = preferred_track.get_RadarState(filtered_lead_prob)

    def candidate_is_established(candidate: Track) -> bool:
      if candidate.cnt < HONDA_BOSCH_A_LOW_SPEED_MIN_COUNT:
        return False
      if not lead_dict.get('present', False):
        return True
      if lead_dict.get('radarTrackId', -1) == candidate.identifier:
        return True
      return model_lead_available and track_matches_vision(
        candidate, lead_msg, v_ego, dist_scale=0.25, dist_floor=5.0, vel_limit=10.0, y_std_scale=1.0, y_floor=1.0
      )

    low_speed_tracks = [c for c in low_speed_tracks if candidate_is_established(c)]
    if len(low_speed_tracks) > 0:
      closest_track = min(low_speed_tracks, key=lambda c: c.dRel)
      if not lead_dict['present'] or closest_track.dRel < lead_dict['dRel']:
        lead_dict = closest_track.get_RadarState()
  return lead_dict


def _parse_ns_int(val: Any) -> int:
  if val is None:
    return 0
  try:
    return int(val)
  except (TypeError, ValueError):
    return 0


from openpilot.sunnypilot.selfdrive.car.honda_xcp import xcp_lead_rules as _lead_policy
from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_lead_rules import LeadPolicyMixin, _xcp_velocity_fresh  # noqa: F401


class BoschALeadPolicy(LeadPolicyMixin):
  def _reset_preferred_stale_evidence(self, lead_index: int, track_id: int = -1) -> None:
    self.preferred_stale_track_ids[lead_index] = track_id
    self.preferred_challenger_stale_counts[lead_index] = 0
    self.preferred_gross_distance_stale_counts[lead_index] = 0

  def _update_honda_bosch_a_preferred_staleness(self, lead_index: int, lead: capnp._DynamicStructReader, lead_prob: float) -> None:
    preferred_id = self.prev_lead_track_ids[lead_index]
    if self.preferred_stale_track_ids[lead_index] != preferred_id:
      self._reset_preferred_stale_evidence(lead_index, preferred_id)
    lead_detection_probability = float(getattr(self.starpilot_toggles, 'lead_detection_probability', 0.35))
    preferred_track = self.tracks.get(preferred_id)
    if preferred_id < 0 or preferred_track is None or (not self.ready) or (lead_prob <= lead_detection_probability):
      self._reset_preferred_stale_evidence(lead_index, preferred_id)
      return
    strict_match = track_matches_vision(preferred_track, lead, self.v_ego, dist_scale=0.25, dist_floor=5.0, vel_limit=10.0, y_std_scale=1.0, y_floor=1.0)
    relaxed_match = track_matches_vision(preferred_track, lead, self.v_ego, dist_scale=0.4, dist_floor=8.0, vel_limit=13.0, y_std_scale=2.0, y_floor=1.5)
    if relaxed_match:
      self.preferred_challenger_stale_counts[lead_index] = 0
    else:
      best_track = max(self.tracks.values(), key=lambda candidate: vision_track_probability(candidate, lead, self.v_ego))
      preferred_score = vision_track_probability(preferred_track, lead, self.v_ego)
      best_score = vision_track_probability(best_track, lead, self.v_ego)
      # A challenger that only scores better (no strict match) must not retire a track the in-path keep holds; a
      # challenger that matches strictly already wins in match_vision_to_track.
      if best_track.identifier != preferred_id and best_score > preferred_score and not in_path_radar_keep(preferred_track, lead):
        self.preferred_challenger_stale_counts[lead_index] += 1
      else:
        self.preferred_challenger_stale_counts[lead_index] = 0
    distance_mismatch = abs(preferred_track.dRel - (lead.x[0] - RADAR_TO_CAMERA))
    if strict_match:
      self.preferred_gross_distance_stale_counts[lead_index] = 0
    elif ((not relaxed_match or preferred_track.vLead <= 3.0 or vision_braking_priority(preferred_track, lead)) and
          (distance_mismatch > HONDA_BOSCH_A_GROSS_DISTANCE_M or
           (not relaxed_match and lead.x[0] - RADAR_TO_CAMERA > preferred_track.dRel)) and
          not in_path_radar_keep(preferred_track, lead)):
      # Gross-distance staleness is exactly "vision disagrees with the track by a lot"; that is the case the
      # in-path keep exists for, so it must not count against the track while the keep conditions hold.
      self.preferred_gross_distance_stale_counts[lead_index] += 1
    else:
      self.preferred_gross_distance_stale_counts[lead_index] = 0
    challenger_stale = self.preferred_challenger_stale_counts[lead_index] >= HONDA_BOSCH_A_CHALLENGER_STALE_CYCLES
    distance_stale = self.preferred_gross_distance_stale_counts[lead_index] >= HONDA_BOSCH_A_GROSS_DISTANCE_STALE_CYCLES
    if challenger_stale or distance_stale:
      self.prev_lead_track_ids[lead_index] = -1
      self._reset_preferred_stale_evidence(lead_index)

  def _prepare_post_standstill_gate(self, standstill: bool) -> None:
    if standstill:
      self._post_standstill_gate_active = False
      self._post_standstill_candidate_id = -1
      self._post_standstill_candidate_frames = 0
    elif self._was_standstill and (not self._standstill_had_lead):
      self._post_standstill_gate_active = True
      self._post_standstill_candidate_id = -1
      self._post_standstill_candidate_frames = 0

  def _filter_post_standstill_lead(self, lead: dict[str, Any]) -> dict[str, Any]:
    if not self._post_standstill_gate_active:
      return lead
    model_lead = float(lead.get('modelProb', 0.0)) > float(getattr(self.starpilot_toggles, 'lead_detection_probability', 0.35))
    radar_only = bool(lead.get('present', False) and lead.get('radar', False) and (not model_lead))
    if not radar_only:
      if lead.get('present', False):
        self._post_standstill_gate_active = False
      self._post_standstill_candidate_id = -1
      self._post_standstill_candidate_frames = 0
      return lead
    track_id = int(lead.get('radarTrackId', -1))
    if track_id == self._post_standstill_candidate_id:
      self._post_standstill_candidate_frames += 1
    else:
      self._post_standstill_candidate_id = track_id
      self._post_standstill_candidate_frames = 1
    persistent = self._post_standstill_candidate_frames >= POST_STANDSTILL_RADAR_LEAD_PERSISTENCE_FRAMES
    if persistent or post_standstill_radar_lead_is_urgent(lead):
      self._post_standstill_gate_active = False
      return lead
    return {'present': False}

  def _remember_post_standstill_state(self, standstill: bool, lead_status: bool) -> None:
    if standstill:
      self._was_standstill = True
      self._standstill_had_lead |= lead_status
    else:
      self._was_standstill = False
      self._standstill_had_lead = False

  def __init__(self, *, xcp_assist: bool = False, xcp_path: Path | None = XCP_SHM_PATH):
    self.starpilot_toggles = SimpleNamespace(lead_detection_probability=0.35)
    self.vision_state = SimpleNamespace(prev_aLeadK=0.0)
    self.prev_lead_track_ids = [-1, -1]
    self._stab_pub = [-1, -1]  # radar track id of the lead published last cycle (-1: none or vision), for the vision-gate hysteresis
    self.preferred_stale_track_ids = [-1, -1]
    self.preferred_challenger_stale_counts = [0, 0]
    self.preferred_gross_distance_stale_counts = [0, 0]
    self._was_standstill = False
    self._standstill_had_lead = False
    self._post_standstill_gate_active = False
    self._post_standstill_candidate_id = -1
    self._post_standstill_candidate_frames = 0
    self._last_tracks_frame = -1
    self.camera_witness = CameraWitness()  # C-012: the 1 s tapered cap hold is always on
    self.camera_slow_bound = CameraSlowBound()
    self.near_newborn_bound = NearNewbornBound()
    self.camera_ranges: list[deque[float]] = [deque(maxlen=TREND_SAMPLES) for _ in range(2)]  # model lead x per cycle
    self.xcp_assist = bool(xcp_assist)
    self._xcp_path = Path(xcp_path) if xcp_path is not None else None
    self._xcp_file_sig: tuple[int, int] | None = None
    self._xcp_snapshot: dict[str, Any] | None = None
    self._xcp_sm_frame: int = -1
    self._xcp_sm_snapshot: dict[str, Any] | None = None
    self._replay_xcp_snapshot: dict[str, Any] | None = None
    self._xcp_snapshot_now: dict[str, Any] | None = None
    self.xcp_range = XcpRangeAuthority()
    # R4: shadow witness/slow-bound that always see the raw camera lead, so an unpaired track can
    # publish exactly the assist-off value (their state kept warm through the paired stretches).
    self.camera_witness_shadow = CameraWitness()
    self.camera_slow_bound_shadow = CameraSlowBound()
    self._shadow_published: list[dict[str, Any] | None] = [None, None]
    # Bosch hold (leadOne only): the previously published leadOne is the only state the hold may remember
    self.lead_hold_active = False          # this cycle leadOne is a held list track (exposed for logging/tests)
    self.lead_hold_age_s = 0.0             # s since the first cycle without a base lead (exposed for logging/tests)
    self._lead_hold_started_ns = 0         # mono_ns of the first cycle without a base lead; 0 = the clock is not running
    self._last_published_lead_one: dict[str, Any] | None = None  # the previous cycle's published leadOne
    self._last_published_lead_one_ns = 0   # mono_ns of that publication cycle
    # Early confirm (leadOne only): the persistence run of the nearest in-lane list track
    self.lead_early_active = False         # this cycle leadOne is an early-confirmed list track (exposed for logging/tests)
    self._lead_early_id = -1               # track id of the currently tracked nearest in-lane track
    self._lead_early_drel = 0.0            # its dRel at the last tracked cycle (for the continuity prediction)
    self._lead_early_vrel = 0.0            # its vRel at the last tracked cycle
    self._lead_early_last_ns = 0           # mono_ns of the last tracked cycle
    self._lead_early_start_ns = 0          # mono_ns when the current continuous run started; 0 = no run

  def set_xcp_snapshot(self, snapshot: dict[str, Any] | None, *, mono_ns: int | None = None) -> None:
    """Inject an XCP snapshot (from rlog xcp_array_b_20hz or /dev/shm JSON) for offline replay/tests."""
    if snapshot is None:
      self._replay_xcp_snapshot = None
      return
    snap_mono = snapshot.get("mono_ns", 0) if mono_ns is None else mono_ns
    targets = list(snapshot.get("targets") or ())
    by_id = dict(snapshot.get("tracks_by_op_id") or {})
    if not by_id and targets:
      for t in targets:
        op_tid = t.get("op_track_id")
        if op_tid is not None and t.get("stage") == "measured" and not t.get("ghost", False):
          by_id[str(op_tid)] = t
    self._replay_xcp_snapshot = {"mono_ns": int(snap_mono), "tracks_by_op_id": by_id, "targets": targets}

  def _read_xcp_snapshot(self, now_ns: int, *, sm=None, used_boot_clock: bool = False) -> dict[str, Any] | None:
    if not self.xcp_assist:
      return None
    from_disk = False
    snap = self._replay_xcp_snapshot
    if snap is None:
      recv_frame_map = getattr(sm, "recv_frame", None) if sm is not None else None
      if sm is not None and isinstance(recv_frame_map, dict) and "xcpRadar" in recv_frame_map:
        recv_frame = int(recv_frame_map["xcpRadar"])
        if recv_frame <= 0:
          return None
        if recv_frame != self._xcp_sm_frame:
          try:
            x = sm["xcpRadar"]
            ev_ts = int((getattr(sm, "logMonoTime", None) or {}).get("xcpRadar", 0) or 0)
            mono_ts = int(getattr(x, "monoNs", 0) or 0)
            if used_boot_clock:
              snap_ts = ev_ts if ev_ts > 0 else (mono_ts + _boot_minus_mono_ns() if mono_ts > 0 else 0)
            else:
              snap_ts = mono_ts if mono_ts > 0 else ev_ts
            self._xcp_sm_snapshot = _snapshot_from_xcp_radar_msg(x, snap_ts)
            self._xcp_sm_frame = recv_frame
          except Exception:
            return None
        snap = self._xcp_sm_snapshot
      else:
        from_disk = True
        if self._xcp_path is None:
          return None
        try:
          st = self._xcp_path.stat()
        except OSError:
          self._xcp_file_sig = None
          self._xcp_snapshot = None
          return None
        sig = (int(getattr(st, "st_ino", 0)), int(st.st_mtime_ns))
        if sig != self._xcp_file_sig:
          try:
            data = json.loads(self._xcp_path.read_bytes())
            self._xcp_file_sig = sig
            self._xcp_snapshot = data if isinstance(data, dict) else None
          except Exception:
            self._xcp_file_sig = None
            self._xcp_snapshot = None
            return None
        snap = self._xcp_snapshot
    if snap is None:
      return None
    try:
      snap_mono = int(snap.get("mono_ns", 0))
      if from_disk and used_boot_clock:
        snap_mono += int(snap.get("boot_offset_ns", 0) or 0)
    except (TypeError, ValueError):
      return None
    if not (-XCP_ASSIST_MAX_FUTURE_SKEW_NS <= (now_ns - snap_mono) <= XCP_ASSIST_MAX_SNAPSHOT_AGE_NS):
      return None
    return snap

  @staticmethod
  def _xcp_snapshot_xd(xcp_snapshot: dict[str, Any], key: tuple[Any, Any]) -> float | None:
    """dRel_m of the snapshot target with slot key `key` (same candidate set as the matcher), or None."""
    cands = [t for t in (xcp_snapshot.get("targets") or ()) if isinstance(t, dict)]
    by_id = xcp_snapshot.get("tracks_by_op_id")
    if isinstance(by_id, dict):
      cands += [dt for dt in by_id.values() if isinstance(dt, dict) and dt.get("slot") is not None]
    for t in cands:
      if (t.get("slot"), t.get("rtid", t.get("radar_track_id"))) == key:
        try:
          return float(t["dRel_m"])
        except (KeyError, TypeError, ValueError):
          return None
    return None

  @staticmethod
  def _match_xcp_targets_one_to_one(
    points: dict[int, Any],
    xcp_snapshot: dict[str, Any] | None,
    v_ego: float,
    *,
    locked_slot_keys: dict[int, tuple[Any, Any]] | None = None,
    release_ids: set[int] | None = None,
    refuse_keys: dict[int, tuple[Any, Any]] | None = None,
    dv_grace_ids: set[int] | None = None,
    link_keep_ids: set[int] | None = None,
    vision_ds: list[float] | None = None,
    prev_vs: dict[int, float] | None = None,
    model_leads: list[tuple[float, float]] | None = None,
    newborn_ids: set[int] | None = None,
  ) -> dict[int, dict[str, Any]]:
    if xcp_snapshot is None or not points:
      return {}
    targets_raw = [t for t in (xcp_snapshot.get("targets") or ()) if isinstance(t, dict)]
    candidates_list: list[dict[str, Any]] = list(targets_raw)
    seen_keys: set[tuple[Any, Any]] = {
      (t.get("slot"), t.get("rtid", t.get("radar_track_id")))
      for t in candidates_list
      if t.get("slot") is not None
    }
    by_id = xcp_snapshot.get("tracks_by_op_id")
    if isinstance(by_id, dict):
      for tid_str, dt in by_id.items():
        if not isinstance(dt, dict):
          continue
        skey = (dt.get("slot"), dt.get("rtid", dt.get("radar_track_id")))
        if dt.get("slot") is not None and skey in seen_keys:
          continue
        dt_copy = dict(dt)
        if dt_copy.get("op_track_id") is None:
          try:
            dt_copy["op_track_id"] = int(tid_str)
          except (TypeError, ValueError):
            pass
        candidates_list.append(dt_copy)
        if dt_copy.get("slot") is not None:
          seen_keys.add(skey)

    pairs: list[tuple[int, float, int, int]] = []
    for identifier, point in points.items():
      locked_sk = locked_slot_keys.get(identifier) if locked_slot_keys else None
      for ti, t in enumerate(candidates_list):
        ok, cost = _xcp_target_qualifies(
          t, point, v_ego, locked_slot_key=locked_sk,
          hyst_release=None if release_ids is None else identifier in release_ids,
          refuse_key=refuse_keys.get(identifier) if refuse_keys else None, prev_v=prev_vs.get(identifier) if prev_vs else None,
          dv_grace=bool(dv_grace_ids) and identifier in dv_grace_ids,
          model_leads=model_leads,
          newborn=bool(newborn_ids) and identifier in newborn_ids,
        )
        if (
          not ok
          and LEAD_STAB_XCP_LINK_KEEP
          and link_keep_ids
          and identifier in link_keep_ids
          and locked_sk is not None
          and (t.get("slot"), t.get("rtid", t.get("radar_track_id"))) == locked_sk
          and not (refuse_keys and refuse_keys.get(identifier) == locked_sk)
          and _xcp_link_keep_ok(t, point, vision_ds)
        ):
          ok, cost = True, 1e6  # kept link: last resort, any normally-qualifying target wins
        if not ok:
          continue
        op_tid = t.get("op_track_id")
        try:
          op_confirmed = op_tid is not None and int(op_tid) == int(identifier)
        except (TypeError, ValueError):
          op_confirmed = False
        pairs.append((0 if op_confirmed else 1, cost, int(identifier), ti))
    pairs.sort(key=lambda item: item)

    used_points: set[int] = set()
    used_targets: set[int] = set()
    used_slots: set[Any] = set()
    matched: dict[int, dict[str, Any]] = {}
    for _, _, identifier, ti in pairs:
      if identifier in used_points or ti in used_targets:
        continue
      t = candidates_list[ti]
      slot = t.get("slot")
      if slot is not None and slot in used_slots:
        continue
      used_points.add(identifier)
      used_targets.add(ti)
      if slot is not None:
        used_slots.add(slot)
      matched[identifier] = t
    return matched

  @classmethod
  def _match_xcp_for_point(cls, point, xcp_snapshot: dict[str, Any] | None, v_ego: float) -> dict[str, Any] | None:
    if point is None or xcp_snapshot is None:
      return None
    return cls._match_xcp_targets_one_to_one({int(point.trackId): point}, xcp_snapshot, v_ego).get(int(point.trackId))

  def update_tracks(self, sm, rr, radar):
    self.ready = radar.ready
    self.v_ego = radar.v_ego
    self.tracks = radar.tracks
    self._prepare_post_standstill_gate(bool(sm['carState'].standstill))
    fresh = sm.recv_frame['radarTracks'] != self._last_tracks_frame
    self._last_tracks_frame = sm.recv_frame['radarTracks']
    points = {point.trackId: point for point in rr.points}
    statuses = radar_point_status.read(sm)
    for identifier in list(self.tracks):
      if identifier not in points:
        del self.tracks[identifier]
    if len(sm['modelV2'].leadsV3) < 2:
      self._remember_post_standstill_state(bool(sm['carState'].standstill), False)
    log_times = getattr(sm, 'logMonoTime', None)
    now_ns = max(
      int(log_times.get('modelV2', 0) or 0),
      int(log_times.get('radarTracks', 0) or 0),
    ) if isinstance(log_times, dict) else 0
    used_boot_clock = now_ns > 0
    if now_ns <= 0:
      now_ns = time.monotonic_ns()
    xcp_snapshot = self._read_xcp_snapshot(now_ns, sm=sm, used_boot_clock=used_boot_clock) if self.xcp_assist else None
    self._xcp_snapshot_now = xcp_snapshot
    locked_slot_keys = (
      {
        ident: tr.xcp_slot_key
        for ident, tr in self.tracks.items()
        if tr.xcp_active and tr.xcp_slot_key is not None
      }
      if xcp_snapshot is not None
      else None
    )
    vision_ds: list[float] = []
    if xcp_snapshot is not None and (LEAD_STAB_XCP_HYST or LEAD_STAB_XCP_LINK_KEEP):
      vision_ds = [float(ld.x[0]) - RADAR_TO_CAMERA for ld in sm['modelV2'].leadsV3 if float(ld.prob) >= CAMERA_PROB_MIN]
    model_leads: list[tuple[float, float]] = []
    if xcp_snapshot is not None:
      try:
        model_leads = [
          (float(ld.x[0]) - RADAR_TO_CAMERA, float(ld.v[0]) - self.v_ego) for ld in sm['modelV2'].leadsV3 if float(ld.prob) >= CAMERA_PROB_MIN
        ]
      except (AttributeError, IndexError, TypeError, ValueError):
        model_leads = []
    link_keep_ids: set[int] | None = None
    keep_hold_ids: set[int] = set()
    if LEAD_STAB_XCP_LINK_KEEP and xcp_snapshot is not None and locked_slot_keys:
      link_keep_ids = set()
      cands = [t for t in (xcp_snapshot.get("targets") or ()) if isinstance(t, dict)]
      for ident, lk in locked_slot_keys.items():
        tr = self.tracks.get(ident)
        if tr is None:
          continue
        tgt = None
        for t in cands:
          if (t.get("slot"), t.get("rtid", t.get("radar_track_id"))) == lk:
            try:
              if t.get("op_track_id") is not None and int(t["op_track_id"]) == int(ident):
                tr.xcp_link_ns = now_ns
            except (TypeError, ValueError):
              pass
            tgt = t
            break
        if tr.xcp_link_ns > 0 and now_ns - tr.xcp_link_ns <= LEAD_STAB_XCP_LINK_GRACE_S * 1e9:
          link_keep_ids.add(ident)
          if ident in points and tgt is not None and _xcp_link_keep_ok(tgt, points[ident], vision_ds):
            keep_hold_ids.add(ident)  # held by the link: the near-release logic below must not drop it
    release_ids: set[int] | None = None
    refuse_keys: dict[int, tuple[Any, Any]] | None = None
    if LEAD_STAB_XCP_HYST and xcp_snapshot is not None:
      release_ids = set()
      if LEAD_STAB_XCP_RELEASED_NO_REENTRY:
        refuse_keys = {}
        for ident, tr in self.tracks.items():
          if tr.xcp_released_key is None:
            continue
          xd_rel = self._xcp_snapshot_xd(xcp_snapshot, tr.xcp_released_key)
          cond = False
          if xd_rel is not None and ident in points:
            cond = _xcp_near_release_cond(xd_rel, float(points[ident].dRel), vision_ds)
          if cond:
            refuse_keys[ident] = tr.xcp_released_key
          else:
            tr.xcp_released_key = None  # first frame the condition is false (or target/point gone)
      for ident, tr in self.tracks.items():
        lm = tr.last_xcp_match
        if not (tr.xcp_active and tr.xcp_slot_key is not None and lm is not None and ident in points):
          tr.xcp_rel_since_ns = 0
          continue
        try:
          cond = _xcp_near_release_cond(float(lm["dRel_m"]), float(points[ident].dRel), vision_ds)
        except (KeyError, TypeError, ValueError):
          cond = False
        if ident in keep_hold_ids:
          tr.xcp_rel_since_ns = 0
          continue
        if _xcp_release_persist(tr, cond, now_ns):
          release_ids.add(ident)
          if LEAD_STAB_XCP_RELEASED_NO_REENTRY and refuse_keys is not None:
            tr.xcp_released_key = tr.xcp_slot_key
            refuse_keys[ident] = tr.xcp_slot_key
    dv_grace_ids = {
      ident
      for ident, tr in self.tracks.items()
      if tr.xcp_active
      and tr.xcp_lock_ns > 0
      and now_ns - tr.xcp_lock_ns >= XCP_ASSIST_GLITCH_LOCK_S * 1e9
      and (tr.xcp_dv_onset_ns == 0 or now_ns - tr.xcp_dv_onset_ns <= XCP_ASSIST_GLITCH_HOLD_S * 1e9)
    }
    # T1d: list points whose track is younger than XCP_HIGH_SIDE_NEWBORN_S (a point with no track yet is new this cycle)
    newborn_ids = {
      ident for ident in points
      if ident not in self.tracks or self.tracks[ident].age_cycles * DT_MDL <= XCP_HIGH_SIDE_NEWBORN_S
    }
    matches = (
      self._match_xcp_targets_one_to_one(
        points, xcp_snapshot, self.v_ego, locked_slot_keys=locked_slot_keys, release_ids=release_ids, refuse_keys=refuse_keys,
        dv_grace_ids=dv_grace_ids, link_keep_ids=link_keep_ids, vision_ds=vision_ds,
        prev_vs=self._lead_policy_prev_vs(), model_leads=model_leads, newborn_ids=newborn_ids,
      )
      if xcp_snapshot is not None
      else {}
    )
    for identifier, point in points.items():
      v_lead_base = float(point.vRel + radar.v_ego_hist[0])
      measured_base = bool(point.deprecated.measured and fresh)
      leads_v3 = sm['modelV2'].leadsV3
      # lead vote: the vision reference is the slot-0 model lead; None when the lead list is empty (tests)
      vote_vrel = self._xcp_lead_vote_vrel(float(point.dRel), float(point.vRel), leads_v3[0] if len(leads_v3) > 0 else None, now_ns, point.trackId)
      vote_vlead_base = vote_vrel + float(radar.v_ego_hist[0])
      existing_track = self.tracks.get(identifier)
      if (XCP_LEAD_VOTE and existing_track is not None and not existing_track.vote_reseeded
          and existing_track.first_seen_ns > 0
          and now_ns - existing_track.first_seen_ns < int(XCP_VOTE_RESEED_S * 1e9)
          and math.isfinite(vote_vrel) and vote_vrel > float(point.vRel) + 1e-9):
        # lead vote: the vote bounded this cycle's measurement of a track younger than XCP_VOTE_RESEED_S:
        # re-seed base_kf and the main kf (both seeded (v_lead, 0.0) at Track init) at the bounded speed
        # with zero acceleration, once per track, so the creation-seed step is not read as a lead deceleration.
        existing_track.base_kf.set_x([[float(vote_vlead_base)], [0.0]])
        existing_track.kf.set_x([[float(vote_vlead_base)], [0.0]])
        existing_track.vote_reseeded = True
      if not self.xcp_assist:
        if existing_track is None:
          existing_track = Track(identifier, vote_vlead_base, radar.kalman_params)  # lead vote: bounded seed
          existing_track.first_seen_ns = now_ns
          self.tracks[identifier] = existing_track
        track = existing_track
        track.xcp_active = False
        track.update(point.dRel, point.yRel, vote_vrel, vote_vlead_base, measured_base, measured_base)
      elif not XCP_LEAD_POLICY:
        if existing_track is None:
          existing_track = Track(identifier, v_lead_base, radar.kalman_params)
          self.tracks[identifier] = existing_track
        track = existing_track
        if measured_base:
          if track.base_cnt > 0:
            track.base_kf.update(v_lead_base)
          track.base_cnt += 1
        xcp_match = matches.get(identifier)
        if xcp_match is not None:
          slot_key = (xcp_match.get("slot"), xcp_match.get("rtid", xcp_match.get("radar_track_id")))
          try:
            if xcp_match.get("op_track_id") is not None and int(xcp_match["op_track_id"]) == int(identifier):
              track.xcp_link_ns = now_ns  # LINK_KEEP: link seen on this very match
          except (TypeError, ValueError):
            pass
          kin_poll_ts_int = _parse_ns_int(xcp_match.get("kin_updated_ns"))
          kin_chg_ts_int = _parse_ns_int(xcp_match.get("kin_changed_ns"))
          kin_ts_int = kin_chg_ts_int if kin_chg_ts_int > 0 else kin_poll_ts_int
          kin_sig = (
            (slot_key, kin_chg_ts_int)
            if kin_chg_ts_int > 0
            else (slot_key, xcp_match.get("dRel_m"), xcp_match.get("vRel_mps"), xcp_match.get("ax_mps2"))
          )
          v_rel_raw = float(xcp_match["vRel_mps"])
          v_lead_raw = v_rel_raw + float(radar.v_ego_hist[0])
          d_pub = float(xcp_match["dRel_m"]) if XCP_RANGE_AUTHORITY else float(point.dRel)  # XCP owns dRel on a matched lead
          handoff = (not track.xcp_active) or (track.xcp_slot_key != slot_key)
          if handoff:
            track.xcp_rel_since_ns = 0
            if track.xcp_released_key != slot_key:
              track.xcp_released_key = None
            track.xcp_lock_ns = now_ns
            track.xcp_dv_onset_ns = 0
          else:
            dv_bank_closer = v_rel_raw - float(point.vRel)
            if dv_bank_closer <= 0.5 * XCP_ASSIST_MAX_DV_MPS:
              track.xcp_dv_onset_ns = 0
            elif dv_bank_closer > XCP_ASSIST_MAX_DV_MPS and track.xcp_dv_onset_ns == 0:
              track.xcp_dv_onset_ns = now_ns
          flat_heartbeat = (
            not handoff
            and kin_sig == track.xcp_kin_sig
            and kin_poll_ts_int > 0
            and track.xcp_last_kin_ts_ns > 0
            and (kin_poll_ts_int - track.xcp_last_kin_ts_ns) >= int(XCP_ASSIST_KF_MAX_DT_S * 1e9)
          )
          if handoff:
            init_a = float(track.base_kf.x[ACCEL][0]) if track.cnt > 0 else 0.0
            track.xcp_var_kf.reset(v_lead_raw, init_a)
            track.kf.set_x([[float(v_lead_raw)], [init_a]])
            track.xcp_slot_key = slot_key
            track.xcp_kin_sig = kin_sig
            # seeded now: an old kin_changed_ns here would fire a dt=0.2 flat heartbeat next cycle and decay init_a
            track.xcp_last_kin_ts_ns = max(kin_poll_ts_int, kin_ts_int)
            track.xcp_v_lead = float(v_lead_raw)
            track.xcp_active = True
            track.last_xcp_match = xcp_match
            track.update(d_pub, point.yRel, v_rel_raw, v_lead_raw, measured_base, False, hist_d_rel=point.dRel)
            if track.cnt == 0 and measured_base:
              track.cnt = 1
          elif kin_sig != track.xcp_kin_sig or flat_heartbeat:
            step_ts_int = kin_poll_ts_int if flat_heartbeat else kin_ts_int
            if step_ts_int > 0 and track.xcp_last_kin_ts_ns > 0 and step_ts_int > track.xcp_last_kin_ts_ns:
              dt_real = max(
                XCP_ASSIST_KF_MIN_DT_S,
                min(XCP_ASSIST_KF_MAX_DT_S, (step_ts_int - track.xcp_last_kin_ts_ns) * 1e-9),
              )
            else:
              dt_real = DT_MDL
            max_neg_step = max(
              XCP_ASSIST_MAX_STEP_DV_MPS,
              min(XCP_ASSIST_MAX_STEP_DV_CAP_MPS, XCP_ASSIST_MAX_STEP_DECEL_MPS2 * dt_real),
            )
            vk, ak = track.xcp_var_kf.update(v_lead_raw, dt_real, max_neg_step=max_neg_step)
            track.xcp_kin_sig = kin_sig
            track.xcp_last_kin_ts_ns = step_ts_int
            track.xcp_v_lead = float(v_lead_raw)
            track.xcp_active = True
            track.last_xcp_match = xcp_match
            track.update(d_pub, point.yRel, v_rel_raw, v_lead_raw, measured_base, True, xcp_kf_state=(vk, ak), hist_d_rel=point.dRel)
          else:
            v_lead_hold = float(track.xcp_v_lead)
            v_rel_hold = v_lead_hold - float(radar.v_ego_hist[0])
            track.xcp_active = True
            track.last_xcp_match = xcp_match
            track.update(d_pub, point.yRel, v_rel_hold, v_lead_hold, measured_base, False, hist_d_rel=point.dRel)
          a_base = float(track.base_kf.x[ACCEL][0]) if track.base_cnt > 0 else 0.0
          if a_base > -2.0 and track.aLeadK <= -2.0:
            track.aLeadK = XCP_ASSIST_LATCH_GUARD_ACCEL
        else:
          if track.xcp_active:
            track.kf.set_x([[float(track.base_kf.x[SPEED][0])], [float(track.base_kf.x[ACCEL][0])]])
            track.xcp_active = False
            track.last_xcp_match = None
            track.xcp_slot_key = None
            track.xcp_rel_since_ns = 0
            track.xcp_lock_ns = 0
            track.xcp_dv_onset_ns = 0
            track.xcp_kin_sig = None
            track.xcp_last_kin_ts_ns = 0
            track.update(point.dRel, point.yRel, point.vRel, v_lead_base, measured_base, False)
            if track.cnt == 0 and measured_base:
              track.cnt = 1
          else:
            track.xcp_active = False
            track.update(point.dRel, point.yRel, point.vRel, v_lead_base, measured_base, measured_base)
      else:
        track = self._lead_policy_update_track(identifier, point, radar, now_ns, matches, existing_track, v_lead_base, measured_base,
                                               vote_vrel, vote_vlead_base)
      track.cam_vrel = vote_vrel if track.xcp_publishing_fallback else float(point.vRel)  # lead vote: the R4 shadow publishes this as vRel
      track.direct = bool(point.deprecated.measured)
      if not track.direct:
        # A range-based coast can close faster than its frozen velocity filter.
        track.vLeadK = min(track.vLeadK, track.vLead)
      if track.direct:
        track.last_direct_vrel = float(point.vRel)
        track.direct_age = 0
      else:
        track.direct_age += 1
      track.held_vrel_cycles = track.held_vrel_cycles + 1 if held_vrel_condition(track) else 0
      track.age_cycles += 1
      self.tracks[identifier].objectStatus = statuses.get(identifier, 0)

  def leads(self, sm, radar, model_v_ego):
    leads = sm['modelV2'].leadsV3
    for index in range(2):
      self._update_honda_bosch_a_preferred_staleness(index, leads[index], radar.lead_prob_filters[index].x)
      self.camera_ranges[index].append(float(leads[index].x[0]) if leads[index].prob >= CAMERA_PROB_MIN else math.nan)
    lead_candidates = self.tracks
    if self.xcp_assist and XCP_ANCHOR_ONLY:
      cam_vleads = [self.v_ego + float(ld.v[0]) - model_v_ego for ld in leads if float(ld.prob) >= CAMERA_PROB_MIN]
      cam_floor = min(cam_vleads) + XCP_ANCHOR_HOLD_CAM_DV_MPS if cam_vleads else -math.inf
      lead_candidates = {ident: tr for ident, tr in self.tracks.items()
                         if tr.xcp_active or (0.0 <= tr.xcp_hold_age < XCP_ANCHOR_HOLD_S and tr.vLead <= cam_floor)}
    output = [
      get_lead(
        self.v_ego,
        self.ready,
        lead_candidates,
        leads[index],
        model_v_ego,
        self.starpilot_toggles,
        low_speed_override=index == 0,
        lead_prob=radar.lead_prob_filters[index].x,
        preferred_track_id=self.prev_lead_track_ids[index],
        vision_state=self.vision_state,
        preferred_hyst=LEAD_STAB_VISION_HYST and self._stab_pub[index] == self.prev_lead_track_ids[index] >= 0,
      )
      for index in range(2)
    ]
    log_times = getattr(sm, 'logMonoTime', None)
    now_ns = max(
      int(log_times.get('modelV2', 0) or 0),
      int(log_times.get('radarTracks', 0) or 0),
    ) if isinstance(log_times, dict) else 0
    if now_ns <= 0:
      now_ns = time.monotonic_ns()
    self._apply_lead_hold(sm, radar, output, now_ns)  # before the later stages: a held lead is a list lead to them
    output[0] = self._filter_post_standstill_lead(output[0])
    lead_probs = [radar.lead_prob_filters[index].x for index in range(2)]
    lead_tracks = [self.tracks.get(int(lead.get('radarTrackId', -1))) if lead.get('present', False) and lead.get('radar', False)
                   else None for lead in output]
    if self.xcp_assist and XCP_LEAD_POLICY and XCP_R4_OFF_FALLBACK:
      self._lead_policy_warm_shadow(output, lead_tracks, lead_probs, leads, model_v_ego)
    if HELD_VREL_SLOPE_BOUND_ENABLED:
      # Before the witness stages see the lead; track.vRel stays raw (the witness's camera_contradiction reads it).
      output = [held_vrel_bound(lead, track) if held_vrel_active(track) else lead for lead, track in zip(output, lead_tracks, strict=False)]  # ty: ignore[invalid-argument-type]
    urgent_v_rels = [urgency_v_rel(track) for track in lead_tracks]
    output = self.camera_witness.apply(
      output,
      leads,
      self.v_ego,
      model_v_ego,
      lead_probs,
      self.tracks,
      [track.objectStatus if track is not None else 0 for track in lead_tracks],
      [weak_lead_distance_ratio(track, leads[index], model_v_ego) if track is not None else 0.0
       for index, track in enumerate(lead_tracks)],
      [weak_lead_contradiction(track, self.camera_ranges[index], leads[index], model_v_ego) if track is not None else 0.0
       for index, track in enumerate(lead_tracks)],
      self.camera_ranges,
      urgent_v_rels,
    )
    output = self.camera_slow_bound.apply(output, leads, self.v_ego, model_v_ego, lead_probs)
    if self.xcp_assist and XCP_LEAD_POLICY:
      output = self._lead_policy_apply_shadow(output, lead_tracks)
    if NEAR_NEWBORN_BOUND:
      output = self.near_newborn_bound.apply(output, leads, self.tracks, lead_probs, float(self.starpilot_toggles.lead_detection_probability),
                                             self.v_ego, model_v_ego)
    if self.xcp_assist and XCP_RANGE_AUTHORITY:
      output = self.xcp_range.apply(output, self.tracks, self._xcp_snapshot_now, float(radar.v_ego_hist[0]), leads, model_v_ego)
    self._stab_pub = [int(ld.get('radarTrackId', -1)) if ld.get('present', False) and ld.get('radar', False) else -1 for ld in output]
    for index, lead in enumerate(output):
      if lead.get('present', False) and lead.get('radar', False):
        identifier = int(lead.get('radarTrackId', -1))
        if identifier != self.prev_lead_track_ids[index]:
          self._reset_preferred_stale_evidence(index, identifier)
        self.prev_lead_track_ids[index] = identifier
      elif not lead.get('present', False) or self.prev_lead_track_ids[index] not in self.tracks:
        self.prev_lead_track_ids[index] = -1
        self._reset_preferred_stale_evidence(index)
    self._remember_post_standstill_state(bool(sm['carState'].standstill), bool(output[0].get('present', False)))
    if self.xcp_assist and XCP_LEAD_POLICY and LEAD_HOLD_ENABLED:
      # the Bosch hold may only remember the PUBLISHED leadOne (after every stage), from the last cycle
      self._last_published_lead_one = output[0]
      self._last_published_lead_one_ns = now_ns
    return output


_lead_policy.R = sys.modules[__name__]  # the moved lead-policy code reads this module's (monkeypatchable) globals
