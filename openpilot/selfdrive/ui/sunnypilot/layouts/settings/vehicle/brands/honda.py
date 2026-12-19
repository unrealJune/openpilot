"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from opendbc.car.honda.values import CAR, HONDA_BOSCH, HONDA_BOSCH_CANFD, HONDA_BOSCH_RADARLESS, HondaFlags

from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle.brands.base import BrandSettings
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.widgets import DialogResult
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog
from openpilot.system.ui.sunnypilot.widgets.list_view import toggle_item_sp

DESCRIPTIONS = {
  'enforce_stock_longitudinal': tr_noop(
    'sunnypilot will not take over control of gas and brakes. Factory Honda Nidec longitudinal control will be used.'
  ),
  'xcp_radar': tr_noop(
    'Reads the Bosch radar\'s own track list over read-only XCP and logs it. Nothing else changes. ' +
    'The radar only answers after its XCP flag has been enabled once, parked, with enable_bosch_a_xcp.py. ' +
    'Applies on the next drive.'
  ),
  'bosch_radar_tracks': tr_noop(
    'Decodes the object list on the camera-side CAN bus into radar tracks for lead detection. ' +
    'Off: leads come from vision only, as before. Experimental. Applies on the next drive.'
  ),
  'xcp_radar_refine': tr_noop(
    'Replaces the speed of those radar tracks with the radar\'s own Doppler speed read over XCP. ' +
    'XCP never creates a track or a lead. Needs both settings above on. ' +
    'Experimental and not road tested. Applies on the next drive.'
  ),
  'bosch_lead_policy': tr_noop(
    'Replaces stock lead selection with the lead policy from Biscuit Labs: keeps a lead through brief camera ' +
    'disagreement, bounds lead braking, and filters the XCP speed when the XCP refine setting is on. ' +
    'Needs Radar Tracks on. Tuned on other cars and not road tested here. Applies on the next drive.'
  ),
  'xcp_lead_rules': tr_noop(
    'Adds the extra XCP lead rules on top of the lead policy: a short hold when the pairing drops, an early lead ' +
    'when the camera agrees, and a vote against a contradicted camera speed. ' +
    'Needs the lead policy and the XCP refine setting on. Not road tested here. Applies on the next drive.'
  ),
  'bosch_long_tuning': tr_noop(
    'Use the Biscuit Labs gas and brake tuning for Honda Bosch cars with sunnypilot longitudinal control: the lead ' +
    'path follows the driving model, gentler acceleration below the set speed, and smoother brake release. ' +
    'With Radar Tracks and Lead Policy also on, it adds stock-like brake feel, a gentler brake onset, coasting ' +
    'before braking, and a hold inside the stopping gap. Off by default. Takes effect on the next drive.'
  ),
}


class HondaSettings(BrandSettings):
  def __init__(self):
    super().__init__()

    self.enforce_stock_longitudinal = toggle_item_sp(
      lambda: tr("Nidec: Enforce Factory Longitudinal Control"),
      description=lambda: tr(DESCRIPTIONS["enforce_stock_longitudinal"]),
      initial_state=ui_state.params.get_bool("HondaEnforceStockLongitudinal"),
      callback=self._on_enable_enforce_stock_longitudinal,
      enabled=lambda: not ui_state.engaged,
    )

    self.xcp_radar = toggle_item_sp(
      lambda: tr("Bosch: XCP Radar Reader (Beta)"),
      description=lambda: tr(DESCRIPTIONS["xcp_radar"]),
      initial_state=ui_state.params.get_bool("HondaXcpRadar"),
      callback=self._on_xcp_radar,
      enabled=lambda: not ui_state.engaged,
    )
    self.bosch_radar_tracks = toggle_item_sp(
      lambda: tr("Bosch: Radar Tracks (Alpha)"),
      description=lambda: tr(DESCRIPTIONS["bosch_radar_tracks"]),
      initial_state=ui_state.params.get_bool("HondaBoschRadarTracks"),
      callback=self._on_bosch_radar_tracks,
      enabled=lambda: not ui_state.engaged,
    )
    self.xcp_radar_refine = toggle_item_sp(
      lambda: tr("Bosch: Refine Radar Tracks with XCP (Alpha)"),
      description=lambda: tr(DESCRIPTIONS["xcp_radar_refine"]),
      initial_state=ui_state.params.get_bool("HondaXcpRadarRefine"),
      callback=self._on_xcp_radar_refine,
      enabled=lambda: (not ui_state.engaged and ui_state.params.get_bool("HondaXcpRadar") and
                       ui_state.params.get_bool("HondaBoschRadarTracks")),
    )

    self.bosch_lead_policy = toggle_item_sp(
      lambda: tr("Bosch: Lead Policy (Alpha)"),
      description=lambda: tr(DESCRIPTIONS["bosch_lead_policy"]),
      initial_state=ui_state.params.get_bool("HondaBoschLeadPolicy"),
      callback=self._on_bosch_lead_policy,
      enabled=lambda: not ui_state.engaged and ui_state.params.get_bool("HondaBoschRadarTracks"),
    )
    self.xcp_lead_rules = toggle_item_sp(
      lambda: tr("Bosch: XCP Lead Rules (Alpha)"),
      description=lambda: tr(DESCRIPTIONS["xcp_lead_rules"]),
      initial_state=ui_state.params.get_bool("HondaXcpLeadRules"),
      callback=self._on_xcp_lead_rules,
      enabled=lambda: (not ui_state.engaged and ui_state.params.get_bool("HondaBoschLeadPolicy") and
                       ui_state.params.get_bool("HondaXcpRadarRefine")),
    )

    self.bosch_long_tuning = toggle_item_sp(
      lambda: tr("Bosch: Longitudinal Tuning (Alpha)"),
      description=lambda: tr(DESCRIPTIONS["bosch_long_tuning"]),
      initial_state=ui_state.params.get_bool("HondaBoschLongTuning"),
      callback=self._on_bosch_long_tuning,
      enabled=lambda: not ui_state.engaged,
    )

    self.items = [self.enforce_stock_longitudinal, self.bosch_radar_tracks, self.xcp_radar, self.xcp_radar_refine,
                  self.bosch_lead_policy, self.xcp_lead_rules, self.bosch_long_tuning]

  def _request_onroad_cycle(self):
    # Bosch (alphaLongitudinalAvailable): the CarController applies the change through an onroad cycle
    # itself, after handing longitudinal control back to the stock radar; cycling from here first would
    # stop card before the radar is transmitting again and latch a brake-module fault for the drive.
    # Nidec has no radar to hand back and no controller-side handling, so the cycle is requested here.
    if ui_state.CP is not None and ui_state.CP.alphaLongitudinalAvailable:
      return
    ui_state.params.put_bool("OnroadCycleRequested", True)

  def _on_enable_enforce_stock_longitudinal(self, state: bool):
    if state:
      def confirm_callback(result: int):
        if result == DialogResult.CONFIRM:
          ui_state.params.put_bool("HondaEnforceStockLongitudinal", True)
          self._request_onroad_cycle()
        else:
          self.enforce_stock_longitudinal.action_item.set_state(False)

      content = (f"<h1>{self.enforce_stock_longitudinal.title}</h1><br>" +
                 f"<p>{self.enforce_stock_longitudinal.description}</p>")

      dlg = ConfirmDialog(content, tr("Enable"), rich=True, callback=confirm_callback)
      gui_app.push_widget(dlg)

    else:
      ui_state.params.put_bool("HondaEnforceStockLongitudinal", False)
      self._request_onroad_cycle()

  def _confirm_then_set(self, item, key: str, state: bool):
    if not state:
      ui_state.params.put_bool(key, False)
      return

    def confirm_callback(result: int):
      if result == DialogResult.CONFIRM:
        ui_state.params.put_bool(key, True)
      else:
        item.action_item.set_state(False)

    content = f"<h1>{item.title}</h1><br><p>{item.description}</p>"
    gui_app.push_widget(ConfirmDialog(content, tr("Enable"), rich=True, callback=confirm_callback))

  def _clear_lead_rules(self):
    ui_state.params.put_bool("HondaXcpLeadRules", False)
    self.xcp_lead_rules.action_item.set_state(False)

  def _clear_refine(self):
    ui_state.params.put_bool("HondaXcpRadarRefine", False)
    self.xcp_radar_refine.action_item.set_state(False)
    self._clear_lead_rules()

  def _clear_lead_policy(self):
    ui_state.params.put_bool("HondaBoschLeadPolicy", False)
    self.bosch_lead_policy.action_item.set_state(False)
    self._clear_lead_rules()

  def _on_bosch_radar_tracks(self, state: bool):
    self._confirm_then_set(self.bosch_radar_tracks, "HondaBoschRadarTracks", state)
    if not state:
      self._clear_refine()
      self._clear_lead_policy()

  def _on_bosch_lead_policy(self, state: bool):
    self._confirm_then_set(self.bosch_lead_policy, "HondaBoschLeadPolicy", state)
    if not state:
      self._clear_lead_rules()

  def _on_xcp_lead_rules(self, state: bool):
    self._confirm_then_set(self.xcp_lead_rules, "HondaXcpLeadRules", state)

  def _on_bosch_long_tuning(self, state: bool):
    self._confirm_then_set(self.bosch_long_tuning, "HondaBoschLongTuning", state)

  def _on_xcp_radar(self, state: bool):
    ui_state.params.put_bool("HondaXcpRadar", state)
    if not state:
      self._clear_refine()

  def _on_xcp_radar_refine(self, state: bool):
    self._confirm_then_set(self.xcp_radar_refine, "HondaXcpRadarRefine", state)

  def update_settings(self):
    nidec = False
    bosch_radar = False
    bundle = ui_state.params.get("CarPlatformBundle")
    if bundle and bundle.get("brand") == "honda":
      platform = bundle.get("platform")
      if platform in CAR:
        nidec = CAR[platform] not in HONDA_BOSCH
        bosch_radar = CAR[platform] in (HONDA_BOSCH - HONDA_BOSCH_RADARLESS - HONDA_BOSCH_CANFD)
    elif ui_state.CP is not None and ui_state.CP.brand == "honda":
      nidec = not bool(ui_state.CP.flags & HondaFlags.BOSCH)
      bosch_radar = bool(ui_state.CP.flags & HondaFlags.BOSCH) and not bool(ui_state.CP.flags & (HondaFlags.BOSCH_RADARLESS | HondaFlags.BOSCH_CANFD))

    self.enforce_stock_longitudinal.set_visible(nidec)
    self.bosch_radar_tracks.set_visible(bosch_radar)
    self.xcp_radar.set_visible(bosch_radar)
    self.xcp_radar_refine.set_visible(bosch_radar)
    self.bosch_lead_policy.set_visible(bosch_radar)
    self.xcp_lead_rules.set_visible(bosch_radar)
    self.bosch_long_tuning.set_visible(bosch_radar)
