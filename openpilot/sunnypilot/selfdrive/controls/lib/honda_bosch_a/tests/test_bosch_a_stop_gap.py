"""Static tests for bosch_a_stop_gap (stop hold + no gas inside the stop gap). Not road evidence."""
from types import SimpleNamespace
import unittest

from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a import bosch_a_stop_gap as sg

BOSCH_A = SimpleNamespace(brand="honda", carFingerprint="HONDA_CIVIC_BOSCH", openpilotLongitudinalControl=True,
                          radarUnavailable=False)
NO_RADAR = SimpleNamespace(brand="honda", carFingerprint="HONDA_CIVIC_BOSCH", openpilotLongitudinalControl=True,
                           radarUnavailable=True)
NONE = SimpleNamespace(present=False, radar=False, dRel=0.0, vLead=0.0)


def lead(d, v, radar=True, trk=None):
  out = SimpleNamespace(present=True, radar=radar, dRel=d, vLead=v)
  if trk is not None:
    out.radarTrackId = trk
  return out


def step(gap, l1, target, should_stop, v_ego, standstill=False, l2=NONE, reset_state=False):
  return gap.step(lead_one=l1, lead_two=l2, target=target, should_stop=should_stop, v_ego=v_ego, standstill=standstill,
                  reset_state=reset_state)


class TestStopHold(unittest.TestCase):
  def test_route46_flicker_keeps_the_stop(self):
    # 46 15:37.92: stopped 4.11 m behind the stopped Audi, the model's shouldStop drops for two frames
    gap = sg.BoschAStopGap(BOSCH_A)
    self.assertEqual(step(gap, lead(4.11, 0.2), -0.4, True, 0.0, standstill=True), (-0.4, True))
    for target in (-0.10, -0.06):
      out, stop = step(gap, lead(4.11, 0.42), target, False, 0.0, standstill=True)
      self.assertTrue(stop)
      self.assertLessEqual(out, sg.NO_GAS_ACCEL)

  def test_lead_pulling_off_releases(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    step(gap, lead(4.5, 0.0), -0.3, True, 0.0, standstill=True)
    self.assertTrue(gap.holding)
    self.assertEqual(step(gap, lead(4.6, sg.RELEASE_LEAD_V), 0.4, False, 0.0, standstill=True), (0.4, False))
    self.assertFalse(gap.holding)

  def test_lost_lead_and_disengage_release(self):
    for kwargs in ({'l1': NONE}, {'l1': lead(4.5, 0.0), 'reset_state': True}, {'l1': lead(4.5, 0.0, radar=False)}):
      gap = sg.BoschAStopGap(BOSCH_A)
      step(gap, lead(4.5, 0.0), -0.3, True, 0.0, standstill=True)
      self.assertEqual(step(gap, target=0.3, should_stop=False, v_ego=0.0, standstill=True, **kwargs), (0.3, False))

  def test_no_hold_behind_a_far_or_moving_lead(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    self.assertEqual(step(gap, lead(sg.HOLD_D_M + 0.1, 0.0), 0.2, False, 0.0, standstill=True), (0.2, False))
    self.assertEqual(step(gap, lead(4.0, 1.0), 0.2, False, 0.0, standstill=True), (0.2, False))
    self.assertFalse(gap.holding)

  def test_not_a_bosch_a_car_with_radar(self):
    gap = sg.BoschAStopGap(NO_RADAR)
    self.assertEqual(step(gap, lead(4.0, 0.0), 0.2, False, 0.0, standstill=True), (0.2, False))


class TestCrawlCap(unittest.TestCase):
  def test_route46_crawl_gets_no_gas(self):
    # 46 15:52.06: 0.68 m/s, 3.67 m behind the Audi rolling at 0.69, target +0.12
    gap = sg.BoschAStopGap(BOSCH_A)
    self.assertEqual(step(gap, lead(3.67, 0.69), 0.12, False, 0.68), (sg.NO_GAS_ACCEL, False))

  def test_harder_brake_passes(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    self.assertEqual(step(gap, lead(3.0, 0.2), -1.0, False, 1.0), (-1.0, False))

  def test_lead_pulling_away_gets_gas(self):
    # 46 15:54.30: 0.39 m/s, the Audi at 0.95 and the gap growing
    gap = sg.BoschAStopGap(BOSCH_A)
    self.assertEqual(step(gap, lead(2.98, 0.95), 0.11, False, 0.39), (0.11, False))

  def test_outside_the_gap_or_faster_untouched(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    self.assertEqual(step(gap, lead(sg.CRAWL_D_M + 0.1, 0.5), 0.3, False, 1.0), (0.3, False))
    self.assertEqual(step(gap, lead(5.5, 1.0), 0.3, False, 1.0), (0.3, False))  # matched speed past CRAWL_CLOSE_D_M
    self.assertEqual(step(gap, lead(5.5, 0.7), 0.3, False, 1.0), (sg.NO_GAS_ACCEL, False))  # closing
    self.assertEqual(step(gap, lead(5.0, 2.0), 0.3, False, sg.CRAWL_V_MAX), (0.3, False))

  def test_closest_radar_lead_is_used(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    self.assertEqual(step(gap, lead(20.0, 5.0), 0.3, False, 1.0, l2=lead(3.5, 0.5)), (sg.NO_GAS_ACCEL, False))


class TestConstants(unittest.TestCase):
  def test_no_gas_is_under_the_bosch_gas_floor(self):
    from opendbc.car.honda.values import CarControllerParams
    self.assertLess(sg.NO_GAS_ACCEL, CarControllerParams.BOSCH_GAS_LOOKUP_BP[0])


class TestGapGrowthRelease(unittest.TestCase):
  def test_gap_opening_releases_before_the_lead_reaches_release_speed_and_stays_released(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    self.assertEqual(step(gap, lead(4.7, 0.0), 0.5, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))
    # route 7c 16:58.5: the lead creeps off, still under RELEASE_LEAD_V
    self.assertEqual(step(gap, lead(4.9, 0.35), 0.5, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))
    self.assertEqual(step(gap, lead(5.15, 0.45), 0.5, False, 0.0, standstill=True), (0.5, False))
    self.assertFalse(gap.holding)
    # still standstill and still under RELEASE_LEAD_V: the latch keeps it from re-holding next tick
    self.assertEqual(step(gap, lead(5.3, 0.5), 0.5, False, 0.0, standstill=True), (0.5, False))
    self.assertEqual(step(gap, lead(5.6, 0.7), 0.5, False, 0.1, standstill=False), (0.5, False))

  def test_close_release_is_not_capped_by_the_crawl_gap(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    step(gap, lead(2.98, 0.0), 0.5, False, 0.0, standstill=True)  # route 46 15:46.9 launch, hold_d 2.98
    self.assertEqual(step(gap, lead(3.42, 0.54), 0.5, False, 0.0, standstill=True), (0.5, False))

  def test_route46_stopped_audi_doppler_does_not_release(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    for d in (4.10, 4.12, 4.16, 4.14):  # 15:37.9: vLead 0.29-0.32 on a stopped car, gap opens 0.06 m
      self.assertEqual(step(gap, lead(d, 0.32), 0.5, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))

  def test_gap_growth_with_a_too_slow_lead_or_a_closing_gap_holds_again(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    step(gap, lead(4.0, 0.0), 0.5, False, 0.0, standstill=True)
    self.assertEqual(step(gap, lead(4.5, 0.2), 0.5, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))
    self.assertEqual(step(gap, lead(4.5, 0.4), 0.5, False, 0.0, standstill=True), (0.5, False))
    # the lead stops again inside the opened gap: the latch clears and the stop is held
    self.assertEqual(step(gap, lead(4.3, 0.0), 0.5, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))
    self.assertTrue(gap.holding)


class TestRelaunchGuard(unittest.TestCase):
  """Route 000000f6--f374eb69f9 29:07-29:11, radarState leadOne at 10 Hz (d, vLead, radar) and vEgo. Radar track 15
  drives off, the radar drops it (camera lead), then tracks 53 and 2 come up reading slow."""
  F6 = [(5.9, 0.0, True, 0.0), (6.0, 0.1, True, 0.0), (6.1, 0.3, True, 0.0), (6.2, 0.4, True, 0.0), (6.4, 0.8, True, 0.0),
        (6.5, 1.0, True, 0.0), (6.7, 1.7, True, 0.0), (6.9, 1.8, True, 0.0), (7.1, 1.9, True, 0.0), (7.5, 1.9, True, 0.0),
        (6.2, 2.3, False, 0.0), (6.7, 2.4, False, 0.0), (6.8, 2.4, False, 0.0), (7.1, 2.6, False, 0.0),
        (7.8, 0.1, True, 0.0), (7.6, 0.2, True, 0.0), (7.7, 0.3, True, 0.4), (7.9, 0.6, True, 0.5),
        (8.9, 3.6, False, 0.6), (9.3, 3.9, False, 0.7), (10.1, 3.9, False, 0.7), (10.6, 4.0, False, 0.7),
        (11.0, 0.9, True, 0.7), (12.2, 1.0, True, 0.6), (12.2, 1.1, True, 0.5), (12.4, 1.1, True, 0.4)]

  def run_f6(self, gap):
    out = []
    for n, (d, v, radar, v_ego) in enumerate(self.F6):
      for _ in range(2):  # the planner runs at 20 Hz
        trk = (15 if n < 10 else 53 if n < 18 else 2) if radar else -1
        out.append(step(gap, lead(d, v, radar=radar, trk=trk), 0.8, False, v_ego, standstill=v_ego < 0.1))
    return out

  def test_f6_new_track_after_the_departure_does_not_hold_again(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    for _ in range(20):
      self.assertEqual(step(gap, lead(5.9, 0.0, trk=15), 0.8, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))
    out = self.run_f6(gap)
    self.assertEqual(out[:6], [(sg.NO_GAS_ACCEL, True)] * 6)  # held until the gap has opened 0.4 m
    self.assertEqual(out[8:], [(0.8, False)] * (len(out) - 8))
    self.assertFalse(gap.holding)

  def test_guard_runs_out(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    step(gap, lead(5.9, 0.0), 0.8, False, 0.0, standstill=True)
    step(gap, lead(6.4, 0.8), 0.8, False, 0.0, standstill=True)
    frames = int(round(sg.RELAUNCH_GUARD_S / gap.dt))
    for _ in range(frames - 1):
      self.assertEqual(step(gap, lead(7.0, 0.0), 0.8, False, 0.0, standstill=True), (0.8, False))
    self.assertEqual(step(gap, lead(7.0, 0.0), 0.8, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))

  def test_camera_lead_driving_off_after_the_radar_lost_it_starts_the_guard(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    step(gap, lead(5.9, 0.0), 0.8, False, 0.0, standstill=True)
    self.assertEqual(step(gap, lead(6.2, 2.3, radar=False), 0.8, False, 0.0, standstill=True), (0.8, False))
    self.assertEqual(step(gap, lead(7.8, 0.1), 0.8, False, 0.0, standstill=True), (0.8, False))
    self.assertFalse(gap.holding)

  def test_radar_flicker_on_a_stopped_lead_still_holds_again(self):
    for lost in (NONE, lead(5.8, 0.2, radar=False)):
      gap = sg.BoschAStopGap(BOSCH_A)
      step(gap, lead(5.9, 0.0), 0.8, False, 0.0, standstill=True)
      self.assertEqual(step(gap, lost, 0.8, False, 0.0, standstill=True), (0.8, False))
      self.assertEqual(step(gap, lead(5.9, 0.1), 0.8, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))

  def test_same_track_stopping_again_is_held_at_once(self):
    # 0000009d 9:15-9:19: track 7 creeps at 0.67-0.74 m/s from 5.7 to 6.9 m and stops again
    gap = sg.BoschAStopGap(BOSCH_A)
    step(gap, lead(5.3, 0.15, trk=7), 0.8, False, 0.0, standstill=True)
    self.assertEqual(step(gap, lead(5.7, 0.67, trk=7), 0.8, False, 0.0, standstill=True), (0.8, False))
    self.assertEqual(step(gap, lead(6.3, 0.62, trk=7), 0.8, False, 0.0, standstill=True), (0.8, False))
    self.assertEqual(step(gap, lead(6.4, 0.21, trk=7), 0.8, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))
    # a different track in its place is not held inside the guard
    gap = sg.BoschAStopGap(BOSCH_A)
    step(gap, lead(5.3, 0.15, trk=7), 0.8, False, 0.0, standstill=True)
    step(gap, lead(5.7, 0.67, trk=7), 0.8, False, 0.0, standstill=True)
    self.assertEqual(step(gap, lead(6.4, 0.21, trk=8), 0.8, False, 0.0, standstill=True), (0.8, False))

  def test_camera_departure_then_the_old_track_back_and_slow_is_held(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    step(gap, lead(5.9, 0.0, trk=15), 0.8, False, 0.0, standstill=True)
    step(gap, lead(6.2, 2.3, radar=False), 0.8, False, 0.0, standstill=True)
    self.assertEqual(step(gap, lead(6.4, 0.1, trk=15), 0.8, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))

  def test_guard_leaves_the_crawl_cap_and_harder_braking_alone(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    step(gap, lead(5.9, 0.0), 0.8, False, 0.0, standstill=True)
    step(gap, lead(6.4, 0.8), 0.8, False, 0.0, standstill=True)
    self.assertEqual(step(gap, lead(4.0, 0.0), 0.8, False, 0.5), (sg.NO_GAS_ACCEL, False))
    self.assertEqual(step(gap, lead(7.0, 0.0), -1.2, True, 0.0, standstill=True), (-1.2, True))

  def test_disengage_clears_the_guard(self):
    gap = sg.BoschAStopGap(BOSCH_A)
    step(gap, lead(5.9, 0.0), 0.8, False, 0.0, standstill=True)
    step(gap, lead(6.4, 0.8), 0.8, False, 0.0, standstill=True)
    step(gap, lead(7.0, 0.0), 0.8, False, 0.0, standstill=True, reset_state=True)
    self.assertEqual(step(gap, lead(7.0, 0.0), 0.8, False, 0.0, standstill=True), (sg.NO_GAS_ACCEL, True))


if __name__ == "__main__":
  unittest.main()
