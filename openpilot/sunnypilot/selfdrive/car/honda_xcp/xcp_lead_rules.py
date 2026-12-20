"""Based on Edward (EdwardApollo)'s XCP Lead Policy, Biscuit-Labs/openpilot PR #283.

Alpha lead policy for the Bosch-A XCP assist (radar.py XCP_LEAD_POLICY): the R1-R6 speed rules, lead tweaks, Bosch hold, early
confirm and lead vote. Armed by radard only when the XCP Lead Policy (Alpha) setting is on (xcp_radar_assist.lead_policy_enabled); with it off,
none of this runs and radar.py is the upstream assist exactly. Kept out of radar.py for the 120 KiB file limit. Every radar.py
constant is read through R (radar.py binds it at the end of its import), so tests and radard set them on radar as before."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
  from openpilot.sunnypilot.selfdrive.car.honda_xcp.lead_policy import Track

R: Any = None  # the radar module

# T2 gate: the lead-speed floor only acts while the ego drives at least this fast. Below it (creep / stop-and-go) the floor moved the
# published speed off the XCP read for no gain (replay: lead ground speed < -0.3 m/s counted 18 vs 19 frames at v_ego < 0.5 m/s with and
# without it, but mean |vRel err| 0.023 vs 0.010); at 2-5 m/s it halves those frames (44 -> 21, 50 -> 27).
XCP_LEAD_SPEED_FLOOR_MIN_V_EGO_MPS = 2.0


def _xcp_velocity_fresh(xcp_match: dict[str, Any], now_ns: int) -> bool:
  """R1: age of the velocity read a target carries, from the fields the code already has.
  Uses kin_changed_ns (the last time the kinematics changed) when present, else kin_age_ms.
  Fresh while younger than XCP_R1_FRESH_MAX_S."""
  kin_chg = R._parse_ns_int(xcp_match.get("kin_changed_ns"))
  if kin_chg > 0 and now_ns > 0:
    age_s = (now_ns - kin_chg) * 1e-9
  else:
    try:
      age_s = float(xcp_match.get("kin_age_ms", 9999.0)) / 1000.0
    except (TypeError, ValueError):
      age_s = float("inf")
  return age_s < R.XCP_R1_FRESH_MAX_S


class LeadPolicyMixin:
  def _raw_cam_lead(self, track: Track, lead_prob: float) -> dict[str, Any]:
    """R4: the assist-off lead dict for this track: the raw camera vRel and the camera-KF
    vLeadK/aLeadK (base_kf tracks the camera speed, as the off path's KF does)."""
    lead = track.get_RadarState(lead_prob)
    if track.base_cnt > 0:
      cam_vlead = float(track.base_kf.x[R.SPEED][0])
      cam_alead = float(track.base_kf.x[R.ACCEL][0])
    else:
      cam_vlead = track.cam_vrel + self.v_ego
      cam_alead = 0.0
    if R.XCP_LEAD_VOTE:
      # lead vote: the unpaired shadow's published aLeadK takes the main filter's published clamp
      # (BOSCH_A_LEAD_ACCEL_MIN, the Track.update clamp below); base_kf itself is not clamped.
      cam_alead = max(cam_alead, R.BOSCH_A_LEAD_ACCEL_MIN)
    lead['vRel'] = track.cam_vrel
    lead['vLead'] = cam_vlead
    lead['vLeadK'] = cam_vlead
    lead['aLeadK'] = cam_alead
    return lead

  def _path_left_at(self, position, d_rel: float) -> float | None:
    """The model path sideways position (left-positive like yRel) at a radar dRel, linearly interpolated.
    The model x is measured from the camera (RADAR_TO_CAMERA ahead of dRel's origin) and yRel = -model y
    (see get_RadarState_from_vision). None if the path is missing or shorter than the range."""
    x = getattr(position, 'x', None)
    y = getattr(position, 'y', None)
    if x is None or y is None or len(x) < 2 or len(y) < len(x):
      return None
    target = d_rel + R.RADAR_TO_CAMERA
    if target > float(x[-1]):
      return None
    if target <= float(x[0]):
      return -float(y[0])
    for i in range(1, len(x)):
      if target <= float(x[i]):
        x0, x1 = float(x[i - 1]), float(x[i])
        frac = (target - x0) / (x1 - x0) if x1 > x0 else 0.0
        return -(float(y[i - 1]) * (1.0 - frac) + float(y[i]) * frac)
    return -float(y[-1])

  def _apply_lead_hold(self, sm, radar, output: list[dict[str, Any]], now_ns: int) -> None:
    """Bosch leadOne rules (assist switch on), evaluated before the later stages (post-standstill filter,
    held-vRel bound, witness, slow bound) so a kept lead is a list lead to them: first the hold (keep a
    dropped list leadOne for up to LEAD_HOLD_MAX_S while the same track is in lane), then the early
    confirm (publish the nearest persistent in-lane list track when a vision lead tags it)."""
    self.lead_hold_active = False
    self.lead_early_active = False
    if not (self.xcp_assist and R.XCP_LEAD_POLICY):
      self.lead_hold_age_s = 0.0
      self._lead_hold_started_ns = 0
      return
    if R.LEAD_EARLY_ENABLED:
      self._update_lead_early_tracker(sm, now_ns)  # the persistence clock runs every cycle
    base = output[0]
    if base.get('present', False):
      self.lead_hold_age_s = 0.0
      self._lead_hold_started_ns = 0
      return
    if R.LEAD_HOLD_ENABLED:
      # no base lead this cycle: the hold clock starts (or runs) from the first such cycle
      if self._lead_hold_started_ns == 0:
        self._lead_hold_started_ns = now_ns
      elapsed_ns = now_ns - self._lead_hold_started_ns
      self.lead_hold_age_s = elapsed_ns * 1e-9
      prev = self._last_published_lead_one
      track: Track | None = None
      if (prev is not None and prev.get('present', False) and prev.get('radar', False)
          and elapsed_ns <= int(R.LEAD_HOLD_MAX_S * 1e9)
          and self.v_ego >= R.LEAD_HOLD_MIN_V_EGO):
        candidate = self.tracks.get(int(prev.get('radarTrackId', -1)))
        if candidate is not None:
          dt_s = max(0.0, (now_ns - self._last_published_lead_one_ns) * 1e-9)
          prev_drel = float(prev.get('dRel', 0.0))
          predicted_drel = prev_drel + float(prev.get('vRel', 0.0)) * dt_s
          range_gate = max(R.LEAD_HOLD_RANGE_M, R.LEAD_HOLD_RANGE_FRAC * prev_drel)
          if abs(candidate.dRel - predicted_drel) <= range_gate:
            path_left = self._path_left_at(getattr(sm['modelV2'], 'position', None), candidate.dRel)
            if path_left is not None and abs(candidate.yRel - path_left) < R.LEAD_HOLD_LANE_M:
              track = candidate
      if track is not None:
        output[0] = track.get_RadarState(radar.lead_prob_filters[0].x)
        self.lead_hold_active = True
        return
      # released: the base result stands, and the hold cannot restart until a base lead is present again
      self._last_published_lead_one = None
      self._lead_hold_started_ns = 0
      self.lead_hold_age_s = 0.0
    if R.LEAD_EARLY_ENABLED:
      self._apply_lead_early(sm, radar, output, now_ns)

  def _nearest_early_candidate(self, sm) -> Track | None:
    """Early-confirm condition 1: the nearest list track with dRel >= LEAD_EARLY_MIN_RANGE_M in the
    widened lane. None if the model path is missing or shorter than a track's range."""
    position = getattr(sm['modelV2'], 'position', None)
    best: Track | None = None
    for track in self.tracks.values():
      if track.dRel < R.LEAD_EARLY_MIN_RANGE_M:
        continue
      path_left = self._path_left_at(position, track.dRel)
      if path_left is None:
        continue
      if abs(track.yRel - path_left) < R.LEAD_EARLY_LANE_M + R.LEAD_EARLY_LANE_SLOPE * track.dRel:
        if best is None or track.dRel < best.dRel:
          best = track
    return best

  def _update_lead_early_tracker(self, sm, now_ns: int) -> None:
    """Early-confirm condition 2: keep the persistence run of the nearest in-lane track (same id and the
    range continuous through the hold's position-continuity gate); any break restarts the clock."""
    candidate = self._nearest_early_candidate(sm)
    if candidate is None:
      self._lead_early_id = -1
      self._lead_early_start_ns = 0
      return
    continuous = False
    if candidate.identifier == self._lead_early_id and self._lead_early_id >= 0:
      dt_s = max(0.0, (now_ns - self._lead_early_last_ns) * 1e-9)
      predicted_drel = self._lead_early_drel + self._lead_early_vrel * dt_s
      range_gate = max(R.LEAD_HOLD_RANGE_M, R.LEAD_HOLD_RANGE_FRAC * self._lead_early_drel)
      continuous = abs(candidate.dRel - predicted_drel) <= range_gate
    if not continuous:
      self._lead_early_start_ns = now_ns
    self._lead_early_id = candidate.identifier
    self._lead_early_drel = float(candidate.dRel)
    self._lead_early_vrel = float(candidate.vRel)
    self._lead_early_last_ns = now_ns

  def _apply_lead_early(self, sm, radar, output: list[dict[str, Any]], now_ns: int) -> None:
    """Early confirm (leadOne only): with no base lead and no hold active, publish the tracked nearest
    in-lane list track when it has persisted for LEAD_EARLY_MIN_S, a vision lead (slot 0/1) tags it
    this cycle, and v_ego is above LEAD_EARLY_MIN_V_EGO."""
    if self._lead_early_id < 0:
      return
    if self._lead_early_start_ns <= 0 or (now_ns - self._lead_early_start_ns) < int(R.LEAD_EARLY_MIN_S * 1e9):
      return
    if self.v_ego < R.LEAD_EARLY_MIN_V_EGO:
      return
    candidate = self.tracks.get(self._lead_early_id)
    if candidate is None:
      return
    range_gate = max(R.LEAD_EARLY_RANGE_M, R.LEAD_EARLY_RANGE_FRAC * candidate.dRel)
    tagged = False
    for slot in (0, 1):
      lead = sm['modelV2'].leadsV3[slot]
      if float(lead.prob) > R.LEAD_EARLY_VISION_PROB and abs(float(lead.x[0]) - R.RADAR_TO_CAMERA - candidate.dRel) <= range_gate:
        tagged = True
        break
    if not tagged:
      return
    output[0] = candidate.get_RadarState(radar.lead_prob_filters[0].x)
    self.lead_early_active = True

  def _lead_policy_prev_vs(self) -> dict[int, float]:
    """Last paired XCP vRel per track (the R2 far-cluster speed reference)."""
    out: dict[int, float] = {}
    if R.XCP_LEAD_POLICY:
      for ident, tr in self.tracks.items():
        m = tr.last_xcp_match
        if m is not None and tr.xcp_active:
          try:
            out[ident] = float(m["vRel_mps"])
          except (KeyError, TypeError, ValueError):
            pass
    return out

  def _xcp_lead_vote_vrel(self, d_rel: float, v_rel: float, vlead, now_ns: int, track_id=None) -> float:
    """Lead vote: the 2-of-3 vote on the list vRel MEASUREMENT of an UNPAIRED track (the caller applies it
    where the list speed enters the track: the new-track KF seed, the track.update vRel/vLead, the base_kf
    update, the published camera fallback): when the gated vision-lead ref and the NEAREST measured in-path
    XCP row within XCP_VOTE_XCP_RANGE_M both exist and agree within XCP_VOTE_AGREE_MPS, raise the measurement
    to at least min(refA, refB) - XCP_VOTE_MARGIN_MPS. Never lowers; returns v_rel unchanged otherwise
    (incl. nan)."""
    if not (self.xcp_assist and R.XCP_LEAD_POLICY and R.XCP_LEAD_VOTE) or not R.math.isfinite(v_rel):
      return v_rel
    ref_a: float | None = None
    if vlead is not None and float(vlead.prob) >= R.XCP_VOTE_VISION_PROB and abs(float(vlead.x[0]) - d_rel) <= max(R.XCP_VOTE_VISION_RANGE_M,
                                                                                                          R.XCP_VOTE_VISION_RANGE_FRAC * d_rel):
      ref_a = float(vlead.v[0]) - self.v_ego
    ref_b: float | None = None
    best_dd = float("inf")
    snap = self._xcp_snapshot_now  # this cycle's snapshot (sm/replay/shm, age-gated at now_ns), the one the pairing uses
    if snap is not None:
      for t in snap.get("targets") or ():
        if t.get("stage") != "measured" or t.get("ghost", False):
          continue
        try:
          td, ty, tv = float(t["dRel_m"]), float(t["yRel_m"]), float(t["vRel_mps"])
        except (KeyError, TypeError, ValueError):
          continue
        dd = abs(td - d_rel)
        op = t.get("op_track_id")
        if op is not None and track_id is not None and int(op) != int(track_id):
          continue  # linked to another camera object
        same = op is not None or dd <= R.XCP_VOTE_XCP_RANGE_M + R.XCP_VOTE_XCP_RANGE_FRAC * d_rel
        if same and abs(ty) <= R.XCP_VOTE_INPATH_Y_M and dd < best_dd:
          best_dd = dd
          ref_b = tv
    if ref_a is None or ref_b is None:
      return v_rel
    if abs(ref_a - ref_b) > R.XCP_VOTE_AGREE_MPS:
      return v_rel
    return max(v_rel, min(ref_a, ref_b) - R.XCP_VOTE_MARGIN_MPS)

  def _lead_policy_update_track(self, identifier, point, radar, now_ns, matches, existing_track, v_lead_base, measured_base, vote_vrel, vote_vlead_base):
    if existing_track is None:
      existing_track = R.Track(identifier, vote_vlead_base, radar.kalman_params)  # lead vote: bounded seed
      existing_track.first_seen_ns = now_ns
      self.tracks[identifier] = existing_track
    track = existing_track
    xcp_match = matches.get(identifier)
    # R1: a target dictates speed only while its velocity read is fresh; otherwise unpaired for speed.
    if xcp_match is not None and R.XCP_R1_FRESH_ONLY and not _xcp_velocity_fresh(xcp_match, now_ns):
      xcp_match = None
    if measured_base:
      # lead vote: the camera KF of an UNPAIRED track (the source of its published vLead/vLeadK/aLeadK
      # via the R4 shadow) tracks the bounded measurement; a paired track keeps the raw one.
      if track.base_cnt > 0:
        track.base_kf.update(vote_vlead_base if xcp_match is None else v_lead_base)
      track.base_cnt += 1
    track.xcp_speed_applied = False
    track.xcp_publishing_fallback = False
    if xcp_match is not None:
      v_rel_raw = float(xcp_match["vRel_mps"])
      slot_key = (xcp_match.get("slot"), xcp_match.get("rtid", xcp_match.get("radar_track_id")))
      try:
        if xcp_match.get("op_track_id") is not None and int(xcp_match["op_track_id"]) == int(identifier):
          track.xcp_link_ns = now_ns  # LINK_KEEP: link seen on this very match
      except (TypeError, ValueError):
        pass
      d_pub = float(xcp_match["dRel_m"]) if R.XCP_RANGE_AUTHORITY else float(point.dRel)  # XCP owns dRel on a matched lead
      if (not track.xcp_active) or (track.xcp_slot_key != slot_key):
        track.xcp_rel_since_ns = 0
        if track.xcp_released_key != slot_key:
          track.xcp_released_key = None
        track.xcp_lock_ns = now_ns
        track.xcp_dv_onset_ns = 0
      else:
        dv_bank_closer = v_rel_raw - float(point.vRel)
        if dv_bank_closer <= 0.5 * R.XCP_ASSIST_MAX_DV_MPS:
          track.xcp_dv_onset_ns = 0
        elif dv_bank_closer > R.XCP_ASSIST_MAX_DV_MPS and track.xcp_dv_onset_ns == 0:
          track.xcp_dv_onset_ns = now_ns
      kin_poll_ts_int = R._parse_ns_int(xcp_match.get("kin_updated_ns"))
      kin_chg_ts_int = R._parse_ns_int(xcp_match.get("kin_changed_ns"))
      kin_ts_int = kin_chg_ts_int if kin_chg_ts_int > 0 else kin_poll_ts_int
      kin_sig = (
        (slot_key, kin_chg_ts_int)
        if kin_chg_ts_int > 0
        else (slot_key, xcp_match.get("dRel_m"), xcp_match.get("vRel_mps"), xcp_match.get("ax_mps2"))
      )
      v_lead_raw = v_rel_raw + float(radar.v_ego_hist[0])
      if R.XCP_LEAD_TWEAKS and R.XCP_LEAD_SPEED_FLOOR and v_lead_raw < 0.0 and float(radar.v_ego_hist[0]) >= XCP_LEAD_SPEED_FLOOR_MIN_V_EGO_MPS:
        floor = min(0.0, float(point.vRel) + float(radar.v_ego_hist[0])) if bool(point.deprecated.measured) else 0.0
        if v_lead_raw < floor:
          v_lead_raw = floor
          v_rel_raw = v_lead_raw - float(radar.v_ego_hist[0])
      handoff = (not track.xcp_active) or (track.xcp_slot_key != slot_key)
      flat_heartbeat = (
        not handoff
        and kin_sig == track.xcp_kin_sig
        and kin_poll_ts_int > 0
        and track.xcp_last_kin_ts_ns > 0
        and (kin_poll_ts_int - track.xcp_last_kin_ts_ns) >= int(R.XCP_ASSIST_KF_MAX_DT_S * 1e9)
      )
      if handoff:
        # anchor only: the bank track's own accel (a newborn's settling speed reads as hard braking) never seeds the XCP filter
        init_a = float(track.base_kf.x[R.ACCEL][0]) if (track.cnt > 0 and not R.XCP_ANCHOR_ONLY) else 0.0
        track.xcp_var_kf.reset(v_lead_raw, init_a)
        track.kf.set_x([[float(v_lead_raw)], [init_a]])
        track.xcp_slot_key = slot_key
        track.xcp_kin_sig = kin_sig
        # seeded now: an old kin_changed_ns here would fire a dt=0.2 flat heartbeat next cycle and decay init_a
        track.xcp_last_kin_ts_ns = max(kin_poll_ts_int, kin_ts_int)
        track.xcp_v_lead = float(v_lead_raw)
        track.xcp_active = True
        track.last_xcp_match = xcp_match
        track.update(d_pub, point.yRel, v_rel_raw, v_lead_raw, measured_base, False, count=measured_base, hist_d_rel=point.dRel)
        if track.cnt == 0 and measured_base:
          track.cnt = 1
      elif kin_sig != track.xcp_kin_sig or flat_heartbeat:
        step_ts_int = kin_poll_ts_int if flat_heartbeat else kin_ts_int
        if step_ts_int > 0 and track.xcp_last_kin_ts_ns > 0 and step_ts_int > track.xcp_last_kin_ts_ns:
          dt_real = max(
            R.XCP_ASSIST_KF_MIN_DT_S,
            min(R.XCP_ASSIST_KF_MAX_DT_S, (step_ts_int - track.xcp_last_kin_ts_ns) * 1e-9),
          )
        else:
          dt_real = R.DT_MDL
        max_neg_step = max(
          R.XCP_ASSIST_MAX_STEP_DV_MPS,
          min(R.XCP_ASSIST_MAX_STEP_DV_CAP_MPS, R.XCP_ASSIST_MAX_STEP_DECEL_MPS2 * dt_real),
        )
        vk, ak = track.xcp_var_kf.update(v_lead_raw, dt_real, max_neg_step=max_neg_step)
        track.xcp_kin_sig = kin_sig
        track.xcp_last_kin_ts_ns = step_ts_int
        track.xcp_v_lead = float(v_lead_raw)
        track.xcp_active = True
        track.last_xcp_match = xcp_match
        track.update(d_pub, point.yRel, v_rel_raw, v_lead_raw, measured_base, True,
                     xcp_kf_state=(vk, ak), count=measured_base, hist_d_rel=point.dRel)
      else:
        v_lead_hold = float(track.xcp_v_lead)
        v_rel_hold = v_lead_hold - float(radar.v_ego_hist[0])
        track.xcp_active = True
        track.last_xcp_match = xcp_match
        track.update(d_pub, point.yRel, v_rel_hold, v_lead_hold, measured_base, False, count=measured_base, hist_d_rel=point.dRel)
      track.xcp_speed_applied = True
      track.xcp_hold_age = -1.0
      a_base = float(track.base_kf.x[R.ACCEL][0]) if track.base_cnt > 0 else 0.0
      if a_base > -2.0 and track.aLeadK <= -2.0:
        track.aLeadK = R.XCP_ASSIST_LATCH_GUARD_ACCEL
    else:
      just_lost = track.xcp_active
      if R.XCP_R3_HOLD and just_lost:
        # R3: pairing just dropped; start the hold from the last radar ground speed
        track.xcp_hold_vlead = float(track.xcp_v_lead)
        track.xcp_hold_d = float(track.dRel)
        track.xcp_hold_age = 0.0
        track.xcp_active = False
        track.last_xcp_match = None
        track.xcp_slot_key = None
        track.xcp_rel_since_ns = 0
        track.xcp_lock_ns = 0
        track.xcp_dv_onset_ns = 0
        track.xcp_kin_sig = None
        track.xcp_last_kin_ts_ns = 0
      # anchor only: the hold lasts XCP_ANCHOR_HOLD_S and the track stays the lead for it (leads()); the bank accel is not used
      hold_s = R.XCP_ANCHOR_HOLD_S if R.XCP_ANCHOR_ONLY else R.XCP_R3_HOLD_S
      in_hold = R.XCP_R3_HOLD and 0.0 <= track.xcp_hold_age < hold_s + R.XCP_R3_RAMP_S
      if in_hold:
        if track.xcp_hold_age < hold_s:
          v_lead_eff = track.xcp_hold_vlead
        else:
          frac = (track.xcp_hold_age - hold_s) / R.XCP_R3_RAMP_S
          v_lead_eff = track.xcp_hold_vlead * (1.0 - frac) + v_lead_base * frac
        a_base = float(track.base_kf.x[R.ACCEL][0]) if track.base_cnt > 0 else 0.0
        d_hold = float(point.dRel)
        if R.XCP_ANCHOR_ONLY and track.xcp_hold_age < hold_s:
          # the bank track's accel and range are not used: the range is the last XCP range moved on by the held speed
          a_base = 0.0
          track.xcp_hold_d = max(0.0, track.xcp_hold_d + (v_lead_eff - float(radar.v_ego_hist[0])) * R.DT_MDL)
          d_hold = track.xcp_hold_d
        track.kf.set_x([[float(v_lead_eff)], [a_base]])
        track.update(d_hold, point.yRel, v_lead_eff - float(radar.v_ego_hist[0]), v_lead_eff,
                     measured_base, False, count=measured_base, hist_d_rel=point.dRel)
        track.xcp_hold_age += R.DT_MDL
      else:
        track.xcp_hold_age = -1.0
        track.xcp_active = False
        track.xcp_publishing_fallback = True
        if just_lost and not R.XCP_R3_HOLD:
          # the current assist's drop: reset the KF to the camera state, no measurement update
          track.kf.set_x([[float(track.base_kf.x[R.SPEED][0])], [float(track.base_kf.x[R.ACCEL][0])]])
          track.last_xcp_match = None
          track.xcp_slot_key = None
          track.xcp_rel_since_ns = 0
          track.xcp_lock_ns = 0
          track.xcp_dv_onset_ns = 0
          track.xcp_kin_sig = None
          track.xcp_last_kin_ts_ns = 0
          track.update(point.dRel, point.yRel, vote_vrel, vote_vlead_base, measured_base, False, count=measured_base)
          if track.cnt == 0 and measured_base:
            track.cnt = 1
        else:
          # never paired (or the R3 hold expired): the camera fallback, KF tracks the camera
          track.last_xcp_match = None
          track.update(point.dRel, point.yRel, vote_vrel, vote_vlead_base, measured_base, measured_base)
    return track

  def _lead_policy_warm_shadow(self, output, lead_tracks, lead_probs, leads, model_v_ego):
    # R4: run the shadow witness/slow-bound on the raw-camera lead every cycle so their state stays
    # warm (as in the assist-off path); a track publishing the fallback takes their output below.
    raw_output = [
      self._raw_cam_lead(track, lead_probs[index]) if track is not None else lead
      for index, (lead, track) in enumerate(zip(output, lead_tracks, strict=False))
    ]
    shadow = self.camera_witness_shadow.apply(
      raw_output,
      leads,
      self.v_ego,
      model_v_ego,
      lead_probs,
      self.tracks,
      [track.objectStatus if track is not None else 0 for track in lead_tracks],
      [R.weak_lead_distance_ratio(track, leads[index], model_v_ego) if track is not None else 0.0
       for index, track in enumerate(lead_tracks)],
      [R.weak_lead_contradiction(track, self.camera_ranges[index], leads[index], model_v_ego) if track is not None else 0.0
       for index, track in enumerate(lead_tracks)],
      self.camera_ranges,
      [R.urgency_v_rel(track) for track in lead_tracks],
    )
    shadow = self.camera_slow_bound_shadow.apply(shadow, leads, self.v_ego, model_v_ego, lead_probs)
    self._shadow_published = list(shadow)


  def _lead_policy_apply_shadow(self, output, lead_tracks):
    if self.xcp_assist and R.XCP_LEAD_POLICY and R.XCP_R4_OFF_FALLBACK:
      # R4: an unpaired track publishing the fallback takes the shadow's (assist-off) value
      output = [
        self._shadow_published[index]
        if (lead_tracks[index] is not None and lead_tracks[index].xcp_publishing_fallback
            and self._shadow_published[index] is not None)
        else lead
        for index, lead in enumerate(output)
      ]
    # anchor only: no cap by the bank track's speed; a hold the camera reads as more closing is ended in leads() instead
    if self.xcp_assist and R.XCP_LEAD_POLICY and R.XCP_R3_CAP_OFF and not R.XCP_ANCHOR_ONLY:
      # R3 cap: in the hold/ramp the published value never ends up LESS closing than the assist-off
      # value; a more-closing off value applies at once. Needs R4's shadow (warmed only while XCP_R4_OFF_FALLBACK
      # is on; with it off _shadow_published stays None and this is a no-op).
      output = [
        self._shadow_published[index]
        if (lead_tracks[index] is not None and lead_tracks[index].xcp_hold_age >= 0.0
            and self._shadow_published[index] is not None
            and float(self._shadow_published[index].get("vRel", float("inf")))
            < float(lead.get("vRel", float("-inf"))) - 1e-9)
        else lead
        for index, lead in enumerate(output)
      ]
    return output
