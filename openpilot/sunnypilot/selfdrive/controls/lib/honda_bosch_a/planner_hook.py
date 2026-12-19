"""The Honda Bosch-A longitudinal tuning from Biscuit-Labs/openpilot, hooked into this fork's planner.

BoschAPlanner runs the same modules at the same places, in the same order, as their default planner
(selfdrive/controls/lib/longitudinal_planner.py on Biscuit-Labs/openpilot):

  before the MPC   HumanAcceleration cap, newborn-lead and implausible-drop bounds on the leads the MPC sees,
                   HumanFollowing lead paths
  lead candidate   Stock Brake Feel depth cap, need floor, TTC brake floor   (the MPC candidate only)
  final target     HumanAcceleration cap, brake onset ramp, coast first, brake release (ghost let-off, smoothing, dwell),
                   stop gap

With the setting off, or on any other car, `active` is False and the planner never calls in here.

The MPC itself is not edited (long_mpc.py is a code generation source). HumanFollowing and HumanAcceleration reach it
through two wrappers on the planner's own MPC object, as their human_following.install() does: process_lead returns the
HumanFollowing path, or the raw aLeadK extrapolation when there is none, and run applies the acceleration cap to the
solver's upper bound just before it solves.
"""
import math
import time

from opendbc.car.interfaces import ACCEL_MAX
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a import gate, human_acceleration, human_following
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a.bosch_a_release import BoschARelease
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a.bosch_a_stop_gap import BoschAStopGap
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a.bosch_a_turnoff import raw_track_y
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a.honda_bosch_a_long import HondaBoschALongEnhancement, _model_lead0
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a.model_leads import ModelLeadHistory, qualified_model_leads

OPTIONAL_SERVICES = ('radarTracks',)  # raw track lateral positions for the brake let-off; never gate planning


class BoschAPlanner:
  def __init__(self, CP, CP_SP, mpc, dt: float, params=None):
    self.active = False
    car = gate.tuning_car(Params() if params is None else params, CP, CP_SP)
    if car is None:
      return
    self.active = True
    self.dt = dt
    self.human_driving = human_following.enabled_for(car)
    self.long = HondaBoschALongEnhancement(car, dt)
    self.release = BoschARelease(car, dt)
    self.stop_gap = BoschAStopGap(car, dt)
    self.model_lead_history = ModelLeadHistory()
    self.radar_state = None
    self.human_accel = False
    self.accel_cap = None
    self._paths = (None, None)
    self._lead_index = 0
    if self.human_driving:
      self._install(mpc)

  def _install(self, mpc):
    base_process_lead = type(mpc).process_lead
    base_run = type(mpc).run

    def process_lead(model_lead, radar_lead):
      # update() asks for leadOne, then leadTwo; before_mpc() built one path for each
      path = self._paths[self._lead_index] if self._lead_index < len(self._paths) else None
      self._lead_index += 1
      return path if path is not None else base_process_lead(mpc, None, radar_lead)  # None: raw aLeadK extrapolation

    def run():
      cap = self.accel_cap
      if cap is not None and math.isfinite(cap) and 0.0 <= cap <= ACCEL_MAX:
        mpc.params[:, 1] = cap
      return base_run(mpc)

    mpc.process_lead = process_lead
    mpc.run = run

  def action_t(self, actuator_delay: float) -> float:
    return self.release.action_t(actuator_delay)

  def before_mpc(self, sm, mpc, *, v_ego: float, v_cruise: float, max_accel: float):
    """Returns the radarState the MPC and the lead law read this cycle. Call after mpc.set_cur_state()."""
    self.human_accel = self.human_driving and human_acceleration.applies(sm['selfdriveState'].personality)
    self.accel_cap = human_acceleration.cap(max_accel, v_cruise, v_ego) if self.human_accel else None
    self.radar_state = self.long.planner_radar_state(sm['radarState'], float(sm['carState'].aEgo), model_v2=sm['modelV2'])
    self._lead_index = 0
    self._paths = (None, None)
    if self.human_driving:
      model = qualified_model_leads(sm, time.monotonic_ns(), self.model_lead_history)
      self._paths = human_following.upstream_lead_paths(model, self.radar_state, mpc.x0[1])
    return self.radar_state

  def lead(self, sm, *, target: float, v_ego: float, stopping: bool, reset_state: bool, fcw: bool) -> float:
    """The lead MPC candidate, before min(candidates)."""
    cs = sm['carState']
    return self.long.lead(
      lead_one=self.radar_state.leadOne, lead_two=self.radar_state.leadTwo, target=float(target), v_ego=v_ego,
      stopping=bool(stopping), standstill=bool(cs.standstill), reset_state=bool(reset_state), fcw=bool(fcw),
      driver_override=bool(cs.gasPressed or cs.brakePressed))

  def engage_init(self, reset_state: bool) -> bool:
    """True while long is off with Stock Brake Feel: the planner then starts a_cruise at min(aEgo, cruise target)."""
    return bool(self.long.stock_feel and reset_state)

  def finish(self, sm, *, prev: float, target: float, should_stop: bool, v_ego: float, reset_state: bool, fcw: bool,
             follow_s: float) -> tuple[float, bool]:
    """The final target, after min(candidates) and before the final clip."""
    cs = sm['carState']
    lead_one, lead_two = self.radar_state.leadOne, self.radar_state.leadTwo
    if self.human_accel and self.accel_cap is not None:
      target = min(target, self.accel_cap)  # throttle side only: the cap is >= 0, so a braking target passes through
    target = self.long.step(
      lead_one=lead_one, lead_two=lead_two, prev=float(prev), target=float(target), v_ego=v_ego, stopping=bool(should_stop),
      standstill=bool(cs.standstill), reset_state=bool(reset_state), fcw=bool(fcw), follow_s=float(follow_s))
    target = self.release.step(
      lead_one=lead_one, prev=float(prev), target=float(target), lane_change_state=sm['modelV2'].meta.laneChangeState,
      left_blinker=bool(cs.leftBlinker), right_blinker=bool(cs.rightBlinker), gas_pressed=bool(cs.gasPressed),
      reset_state=bool(reset_state), standstill=bool(cs.standstill),
      raw_y=raw_track_y(sm) if self.release.coast_enabled else None, v_ego=float(v_ego), model_lead0=_model_lead0(sm['modelV2']))
    return self.stop_gap.step(
      lead_one=lead_one, lead_two=lead_two, target=float(target), should_stop=bool(should_stop), v_ego=v_ego,
      standstill=bool(cs.standstill), reset_state=bool(reset_state))
