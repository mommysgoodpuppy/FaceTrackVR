"""VRCFTClient sends face and eye tracking to VRChat using VRCFT's
Unified Expressions parameter namespace, without the VRCFT app.

    ft = VRCFTClient()
    ft.start()
    ft.set("EyeLeftX", -0.2)   # resolves to e.g. /avatar/parameters/FT/v2/EyeLeftX
    ft.set("JawOpen", 0.4)     # float / bool / binary bits, per the avatar
    ...
    ft.stop()

Behavior mirrors VRCFT:
  * sends only changed values, packed into OSC bundles, ~100 Hz to :9000
  * listens on :9001 for /avatar/change and re-resolves parameters
  * avatar params come from VRChat's OSCQuery endpoint (mDNS-discovered)
    or, failing that, VRChat's avatar config JSON on disk
  * honors /vrcft/settings/forceRelevant
"""

from __future__ import annotations

import logging
import socket
import threading
import time

from . import mdns, osc
from .avatar import AvatarInfo, fetch_avatar_oscquery, load_avatar_config
from .expressions import (
    UnifiedTrackingData,
    compute_legacy_outputs,
    compute_outputs,
    native_eyelids_relevant,
    native_gaze_relevant,
)
from . import native_face as _native_face
from .params import DEFAULT_PREFIX, FloatSlot, OutputSlot, resolve_slots, suffix_regex

logger = logging.getLogger("pyvrcft")

V2_PREFIX = "v2/"


class _DirectSlot(OutputSlot):
    """Fixed-address, always-relevant message (VRChat native endpoints
    like /tracking/eye/LeftRightPitchYaw). Value may be a tuple."""

    __slots__ = ("pending",)

    def __init__(self, address: str):
        super().__init__(address)
        self.pending = None

    def encode(self, value):
        return value


class _RawBoolSlot(OutputSlot):
    """Bool sent as-is (VRCFT's plain BaseParam<bool>, e.g. EyeTrackingActive
    unlike the EParam bool variant, with no threshold inversion)."""

    def encode(self, value):
        return bool(value)


class VRCFTClient:
    def __init__(
        self,
        send_host: str = "127.0.0.1",
        send_port: int = 9000,
        recv_port: int = 9001,
        rate: float = 100.0,
        use_oscquery: bool = True,
        force_relevant: bool = False,
        bool_threshold: float = 0.5,
        native_face: bool = True,
    ):
        self.send_host = send_host
        self.send_port = send_port
        self.recv_port = recv_port
        self.interval = 1.0 / rate
        self.use_oscquery = use_oscquery
        self.force_relevant = force_relevant
        self.bool_threshold = bool_threshold
        # Send VRChat's native /tracking/face/v1 blob to avatars whose OSC
        # config declares no VRCFT parameters (see update_native_face).
        self.native_face = native_face

        # Callbacks (assign your own)
        self.on_avatar_change = None  # fn(AvatarInfo)
        self.on_message = None  # fn(address, args) for every received OSC message

        self.avatar: AvatarInfo | None = None

        self._values: dict[str, float] = {}  # logical name -> value
        self._slots: dict[str, list[OutputSlot]] = {}  # logical name -> outputs
        self._bool_values: dict[str, bool] = {}  # raw-bool params (see set_bool)
        self._bool_slots: dict[str, list[OutputSlot]] = {}
        self._force_slots: dict[str, OutputSlot] = {}  # forceRelevant defaults
        self._direct: dict[str, _DirectSlot] = {}  # raw address -> slot
        # Native /tracking/eye/* endpoints default to relevant until an
        # avatar config says the avatar has its own FT eye params.
        self._native_gaze_ok = True
        self._native_lids_ok = True
        self._lock = threading.Lock()

        self._oscquery_endpoint = None  # (host, port) of VRChat's HTTP server
        self._avatar_resolution_warning_logged = False
        self._running = False
        self._threads: list[threading.Thread] = []
        self._send_sock: socket.socket | None = None
        self._recv_sock: socket.socket | None = None
        # Lightweight timing/signal telemetry used by EyeTrackVR's face debug
        # view. It observes the real resolved output path, including VRChat's
        # OSC echo when the avatar config exposes matching output addresses.
        self._last_tracking_at = None
        self._tracking_dt_ema = None
        self._last_send_at = None
        self._send_dt_ema = None
        self._last_send_message_count = 0
        self._sent_at: dict[str, tuple[float, object]] = {}
        self._echo_latency_ema_ms = None

    # ------------------------------------------------------------- public API

    def set(self, name: str, value: float, v2: bool = True) -> None:
        """Set a VRCFT parameter by its Unified Expressions name.

        "JawOpen" -> logical param "v2/JawOpen" (pass v2=False for legacy
        v1 names like "LeftEyeLidExpandedSqueeze"). The library resolves the
        avatar's actual address/encoding; unsupported params are just held.
        """
        key = name if (not v2 or name.startswith(V2_PREFIX)) else V2_PREFIX + name
        with self._lock:
            new = key not in self._values
            self._values[key] = float(value)
            if new:
                self._resolve_one(key)

    def set_many(self, values: dict, v2: bool = True) -> None:
        """Set several UE params at once: ft.set_many({"JawOpen": 0.3, ...})"""
        for name, value in values.items():
            self.set(name, value, v2=v2)

    def send_immediate(self, values: dict, v2: bool = True) -> int:
        """Encode and transmit changed resolved values on the calling thread.

        This is intentionally narrower than update_tracking(): it bypasses the
        expression graph and periodic sender, and is used by EyeTrackVR's
        experimental mouth path after it has already produced compact v2
        values. The regular send loop observes the same slot state, so it does
        not duplicate the packet on its next tick.
        """
        started = time.monotonic()
        messages = []
        with self._lock:
            force = self.force_relevant
            for name, value in values.items():
                key = name if (not v2 or name.startswith(V2_PREFIX)) else V2_PREFIX + name
                new = key not in self._values
                self._values[key] = float(value)
                if new:
                    self._resolve_one(key)
                if force:
                    slot = self._force_slots.get(key)
                    if slot is None:
                        slot = self._force_slots[key] = FloatSlot(DEFAULT_PREFIX + key)
                    slots = (slot,)
                else:
                    slots = self._slots.get(key, ())
                for slot in slots:
                    wire = slot.update(value)
                    if wire is not None:
                        messages.append(osc.encode_message(slot.address, [wire]))
                        self._sent_at[slot.address] = (started, wire)

        if messages and self._send_sock is not None:
            try:
                for bundle in osc.pack_bundles(messages):
                    self._send_sock.sendto(bundle, (self.send_host, self.send_port))
                self._record_send(time.monotonic(), len(messages))
            except OSError:
                logger.exception("Immediate OSC send failed")
        return len(messages)

    def set_bool(self, name: str, value: bool) -> None:
        """Set a plain bool param sent as-is (e.g. "EyeTrackingActive").
        Unlike set(), no v2/ prefix and no threshold conversion."""
        with self._lock:
            new = name not in self._bool_values
            self._bool_values[name] = bool(value)
            if new:
                self._resolve_one_bool(name)

    def update_tracking(
        self,
        data: UnifiedTrackingData,
        overrides: dict[str, float] | None = None,
    ) -> None:
        """Feed one frame of raw tracking data through VRCFT's full
        expression pipeline: computes every v2 base/simple/combined/head
        parameter, the legacy v1 (SRanipal-era) eye and lip parameters for older
        avatars, the native /tracking/eye/* endpoints (only when the avatar
        has no FT eye params, like VRCFT), and the *TrackingActive status
        bools.

        The v2, v1, and native outputs are all emitted every frame; the client
        resolves each against the current avatar and only what the avatar
        declares reaches the wire, so a v2 avatar, a legacy v1 avatar, and an
        avatar with no FT params at all (native eye tracking) are each driven
        correctly from the same tracking frame."""
        now = time.monotonic()
        with self._lock:
            if self._last_tracking_at is not None:
                dt = now - self._last_tracking_at
                self._tracking_dt_ema = (
                    dt if self._tracking_dt_ema is None
                    else self._tracking_dt_ema * 0.9 + dt * 0.1
                )
            self._last_tracking_at = now
        params, native = compute_outputs(data)
        # Apply tracker-owned values before exposing the new parameter set to
        # the sender thread. In particular, EyeTrackVR's pupil dilation is
        # already normalized; publishing VRCFT's adaptive normalization first
        # and overwriting it in a second call allowed a one-packet spike to
        # escape between the two updates.
        if overrides:
            params.update(overrides)
        self.set_many(params)
        # Legacy v1 eye and lip params (bare names, no "v2/" prefix) for older avatars.
        self.set_many(compute_legacy_outputs(data), v2=False)
        if self._native_gaze_ok:
            self.send_direct("/tracking/eye/LeftRightPitchYaw", *native["/tracking/eye/LeftRightPitchYaw"])
        if self._native_lids_ok:
            self.send_direct("/tracking/eye/EyesClosedAmount", *native["/tracking/eye/EyesClosedAmount"])
        self.update_native_face(data, params.get("v2/PupilDilation", 0.5))
        if data.eye_tracking_active is not None:
            self.set_bool("EyeTrackingActive", data.eye_tracking_active)
        if data.expression_tracking_active is not None:
            self.set_bool("ExpressionTrackingActive", data.expression_tracking_active)
            self.set_bool("LipTrackingActive", data.expression_tracking_active)

    def _avatar_uses_native_face_locked(self) -> bool:
        """Whether VRChat confirmed native face tracking for this avatar (caller holds lock)."""
        return bool(
            self.native_face
            and self.avatar is not None
            and self.avatar.native_face is True
        )

    def native_face_relevant(self) -> bool:
        """Whether VRChat's native face tracking should be driven.

        When VRChat reports ``/avatar/avatarfullfacetracking`` via OSCQuery or
        OSC, trust that flag directly: native-FT avatars often expose bare local
        animator parameters (e.g. ``JawOpen``, ``MouthX``) driven by VRChat's
        native FT behaviors that would otherwise collide with legacy VRCFT v1
        names. When that flag is unavailable (disk fallback or before
        resolution), fall back to sending the native blob whenever no VRCFT
        parameters matched.
        """
        if not self.native_face:
            return False
        with self._lock:
            if self.avatar is not None and self.avatar.native_face is not None:
                return self.avatar.native_face
            return not any(self._slots.values())

    def update_native_face(self, data: UnifiedTrackingData, pupil: float = 0.5) -> None:
        """Queue the native /tracking/face/v1 payload when it is relevant.

        ``pupil`` is the normalized (0..1, 0.5 neutral) pupil value."""
        if self.native_face_relevant():
            self.send_direct(
                _native_face.ADDRESS, _native_face.encode_native_face(data, pupil)
            )

    def send_direct(self, address: str, *values) -> None:
        """Queue a message to an absolute OSC address, always sent (deduped).
        e.g. ft.send_direct("/tracking/eye/EyesClosedAmount", 0.1)"""
        with self._lock:
            slot = self._direct.get(address)
            if slot is None:
                slot = self._direct[address] = _DirectSlot(address)
            slot.pending = tuple(values) if len(values) != 1 else values[0]

    def get_diagnostics(self) -> dict:
        """Snapshot resolved values and timing without affecting transport."""
        with self._lock:
            resolved_mouth = {
                name: value
                for name, value in self._values.items()
                if self._slots.get(name) and any(
                    token in name.lower()
                    for token in (
                        "jaw", "mouth", "lip", "tongue", "cheek", "smile",
                    )
                )
            }
            return {
                "tracking_hz": (
                    1.0 / self._tracking_dt_ema if self._tracking_dt_ema else 0.0
                ),
                "send_hz": 1.0 / self._send_dt_ema if self._send_dt_ema else 0.0,
                "send_messages": self._last_send_message_count,
                "echo_ms": self._echo_latency_ema_ms,
                "resolved_mouth": resolved_mouth,
            }

    def _record_send(self, sent_at: float, message_count: int) -> None:
        """Update transport telemetry for periodic and immediate sends."""
        with self._lock:
            if self._last_send_at is not None:
                dt = sent_at - self._last_send_at
                self._send_dt_ema = (
                    dt if self._send_dt_ema is None
                    else self._send_dt_ema * 0.9 + dt * 0.1
                )
            self._last_send_at = sent_at
            self._last_send_message_count = message_count

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        try:
            self._recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._recv_sock.bind(("127.0.0.1", self.recv_port))
            self._recv_sock.settimeout(0.5)
        except OSError:
            logger.warning(
                "Could not bind OSC receive port %d (is VRCFT or another OSC app "
                "running?). Avatar-change detection is disabled; relying on "
                "OSCQuery polling / force_relevant.",
                self.recv_port,
            )
            self._recv_sock = None

        self._threads = [threading.Thread(target=self._send_loop, daemon=True, name="pyvrcft-send")]
        if self._recv_sock is not None:
            self._threads.append(
                threading.Thread(target=self._recv_loop, daemon=True, name="pyvrcft-recv")
            )
        if self.use_oscquery:
            self._threads.append(
                threading.Thread(target=self._discover_loop, daemon=True, name="pyvrcft-mdns")
            )
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._running = False
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []
        for sock in (self._send_sock, self._recv_sock):
            if sock is not None:
                sock.close()
        self._send_sock = self._recv_sock = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    # ---------------------------------------------------------- avatar config

    def _resolve_avatar(self, avatar_id: str = "") -> bool:
        """Fetch the current avatar's parameter list and rebuild changed slots.

        Returns whether a usable avatar was resolved. OSCQuery can be reachable
        before VRChat has populated ``/avatar``; callers may safely retry.
        """
        info = None
        if self._oscquery_endpoint is not None:
            info = fetch_avatar_oscquery(*self._oscquery_endpoint)
        if (info is None or not info.parameters) and avatar_id:
            info = load_avatar_config(avatar_id)
        if info is None or not info.parameters:
            if not self._avatar_resolution_warning_logged:
                logger.warning(
                    "Could not resolve avatar config for %r (OSCQuery has no "
                    "usable avatar yet and no disk config was found). Will retry.",
                    avatar_id or "<unknown>",
                )
                self._avatar_resolution_warning_logged = True
            return False
        if avatar_id and not info.id:
            info.id = avatar_id

        # When port 9001 belongs to another OSC app, OSCQuery is polled to
        # detect avatar changes. Avoid rebuilding slots (and resending every
        # value) when the polled avatar data has not changed.
        if self.avatar == info:
            self._avatar_resolution_warning_logged = False
            return True

        with self._lock:
            self.avatar = info
            resolved = self._rebuild_slots_locked()
            use_native_face = self._avatar_uses_native_face_locked()

        logger.info(
            "Avatar %s (%s): %d avatar params, %d/%d VRCFT params matched%s",
            info.id or "?",
            info.name or "?",
            len(info.parameters),
            resolved,
            len(self._values),
            " [native face]" if use_native_face else "",
        )
        if self.on_avatar_change:
            try:
                self.on_avatar_change(info)
            except Exception:
                logger.exception("on_avatar_change callback failed")
        self._avatar_resolution_warning_logged = False
        return True

    def _rebuild_slots_locked(self) -> int:
        """Rebuild resolved parameter slots for the current avatar (caller holds lock)."""
        use_native_face = self._avatar_uses_native_face_locked()
        self._slots.clear()
        for name in self._values:
            self._resolve_one(name)
        self._bool_slots.clear()
        for name in self._bool_values:
            self._resolve_one_bool(name)
        if use_native_face:
            # Native /tracking/face/v1 carries per-eye gaze, lids, squint, wide,
            # and pupil keys; avoid overriding them with /tracking/eye/* (which
            # collapses independent winks into EyesClosedAmount).
            self._native_gaze_ok = False
            self._native_lids_ok = False
            self._direct.pop("/tracking/eye/LeftRightPitchYaw", None)
            self._direct.pop("/tracking/eye/EyesClosedAmount", None)
            # Ensure the first frame for this avatar is not suppressed by the
            # previous avatar's deduplicated payload.
            self._direct.pop(_native_face.ADDRESS, None)
        else:
            params = self.avatar.parameters if self.avatar is not None else ()
            self._native_gaze_ok = native_gaze_relevant(params)
            self._native_lids_ok = native_eyelids_relevant(params)
            if not self._native_gaze_ok:
                self._direct.pop("/tracking/eye/LeftRightPitchYaw", None)
            if not self._native_lids_ok:
                self._direct.pop("/tracking/eye/EyesClosedAmount", None)
            if self.avatar is not None and self.avatar.native_face is False:
                self._direct.pop(_native_face.ADDRESS, None)
        return sum(1 for s in self._slots.values() if s)

    def _set_avatar_native_face(self, enabled: bool) -> None:
        with self._lock:
            if self.avatar is None or self.avatar.native_face == enabled:
                return
            self.avatar.native_face = enabled
            resolved = self._rebuild_slots_locked()
            avatar_id = self.avatar.id or "?"
            avatar_name = self.avatar.name or "?"
            use_native_face = self._avatar_uses_native_face_locked()
            total = len(self._values)
        logger.info(
            "Avatar %s (%s): avatarfullfacetracking=%s (%d/%d VRCFT params matched%s)",
            avatar_id,
            avatar_name,
            enabled,
            resolved,
            total,
            ", native face active" if use_native_face else "",
        )

    def _resolve_one(self, name: str) -> None:
        """Build output slots for one logical param (caller holds the lock)."""
        if self.avatar is not None and not self._avatar_uses_native_face_locked():
            self._slots[name] = resolve_slots(
                name, self.avatar.parameters, self.bool_threshold
            )
        else:
            self._slots[name] = []

    def _resolve_one_bool(self, name: str) -> None:
        """Build slots for one raw-bool param (caller holds the lock)."""
        slots = []
        if self.avatar is not None:
            pattern = suffix_regex(name)
            slots = [
                _RawBoolSlot(p.address)
                for p in self.avatar.parameters
                if p.type is bool and pattern.search(p.address)
            ]
        self._bool_slots[name] = slots

    # ---------------------------------------------------------------- threads

    def _send_loop(self) -> None:
        while self._running:
            start = time.monotonic()
            messages = []
            with self._lock:
                force = self.force_relevant
                for name, value in self._values.items():
                    if force:
                        # VRCFT's forceRelevant: default address, raw float
                        slot = self._force_slots.get(name)
                        if slot is None:
                            slot = self._force_slots[name] = FloatSlot(DEFAULT_PREFIX + name)
                        slots = (slot,)
                    else:
                        slots = self._slots.get(name, ())
                    for slot in slots:
                        wire = slot.update(value)
                        if wire is not None:
                            messages.append(osc.encode_message(slot.address, [wire]))
                            self._sent_at[slot.address] = (start, wire)
                for name, value in self._bool_values.items():
                    if force:
                        slot = self._force_slots.get(name)
                        if slot is None:
                            slot = self._force_slots[name] = _RawBoolSlot(DEFAULT_PREFIX + name)
                        slots = (slot,)
                    else:
                        slots = self._bool_slots.get(name, ())
                    for slot in slots:
                        wire = slot.update(value)
                        if wire is not None:
                            messages.append(osc.encode_message(slot.address, [wire]))
                for slot in self._direct.values():
                    if slot.pending is None:
                        continue
                    wire = slot.update(slot.pending)
                    if wire is not None:
                        args = wire if isinstance(wire, tuple) else (wire,)
                        messages.append(osc.encode_message(slot.address, list(args)))

            if messages and self._send_sock is not None:
                try:
                    for bundle in osc.pack_bundles(messages):
                        self._send_sock.sendto(bundle, (self.send_host, self.send_port))
                    self._record_send(time.monotonic(), len(messages))
                except OSError:
                    logger.exception("OSC send failed")

            elapsed = time.monotonic() - start
            time.sleep(max(0.0, self.interval - elapsed))

    def _recv_loop(self) -> None:
        while self._running:
            try:
                data, _ = self._recv_sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            for address, args in osc.parse(data):
                self._dispatch(address, args)

    def _dispatch(self, address: str, args: list) -> None:
        if args:
            with self._lock:
                sent = self._sent_at.get(address)
                echoed_matches = False
                if sent is not None:
                    try:
                        echoed_matches = abs(float(args[0]) - float(sent[1])) <= 1e-6
                    except (TypeError, ValueError):
                        echoed_matches = args[0] == sent[1]
                if sent is not None and echoed_matches:
                    latency = (time.monotonic() - sent[0]) * 1000.0
                    self._echo_latency_ema_ms = (
                        latency if self._echo_latency_ema_ms is None
                        else self._echo_latency_ema_ms * 0.9 + latency * 0.1
                    )
        if address == "/avatar/change" and args and isinstance(args[0], str):
            self._resolve_avatar(args[0])
        elif (
            address == "/avatar/avatarfullfacetracking"
            and args
            and isinstance(args[0], bool)
        ):
            self._set_avatar_native_face(args[0])
        elif address == "/vrcft/settings/forceRelevant" and args and isinstance(args[0], bool):
            self.force_relevant = args[0]
        if self.on_message:
            try:
                self.on_message(address, args)
            except Exception:
                logger.exception("on_message callback failed")

    def _discover_loop(self) -> None:
        """Discover VRChat and keep avatar state current through OSCQuery.

        Normally ``/avatar/change`` on port 9001 handles changes. If another
        OSC program owns that port, polling is the only reliable path. It also
        closes the startup race where OSCQuery is online before an avatar has
        been populated.
        """
        while self._running:
            if self._oscquery_endpoint is None:
                endpoint = mdns.discover_vrchat_oscquery(timeout=3.0)
                if endpoint is None:
                    self._wait_while_running(10.0)
                    continue
                self._oscquery_endpoint = endpoint
                logger.info("Found VRChat OSCQuery at http://%s:%d", *endpoint)

            resolved = self._resolve_avatar()

            # A bound receiver will provide subsequent avatar-change events.
            # Without it, continue polling so coexisting OSC apps are safe.
            if resolved and self._recv_sock is not None:
                return
            self._wait_while_running(2.0)

    def _wait_while_running(self, seconds: float) -> None:
        """Wait in short steps so shutdown never blocks on a poll interval."""
        deadline = time.monotonic() + seconds
        while self._running:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.25, remaining))
