"""Publish action telemetry using the ThingsBoard device MQTT API."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import ssl
import threading
import time
import uuid

from .deploy_log import log

TOPIC = "v1/devices/me/telemetry"
QUEUE_LIMIT = 16


class CoreIoTPublisher:
    def __init__(self, host, port, token, *, use_tls):
        import paho.mqtt.client as mqtt

        self.mqtt = mqtt
        self.host = host
        self.port = port
        self.use_tls = use_tls
        self.token = token
        self.state = "connecting"
        self._submit_lock = threading.Lock()
        self._ack_lock = threading.Lock()
        self._pending = {}
        self._early_acks = set()
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"agrivla-{uuid.uuid4().hex[:14]}",
            protocol=mqtt.MQTTv311,
        )
        self.client.username_pw_set(token)
        if use_tls:
            self.client.tls_set_context(ssl.create_default_context())
        self.client.max_queued_messages_set(QUEUE_LIMIT)
        self.client.max_inflight_messages_set(1)
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        self.client.on_connect = self._on_connect
        self.client.on_connect_fail = self._on_connect_fail
        self.client.on_disconnect = self._on_disconnect
        self.client.on_publish = self._on_publish

    @classmethod
    def from_environment(cls, root: Path):
        if os.environ.get("AGRI_MQTT_ENABLED", "0") != "1":
            log("MQTT", "disabled", reason="AGRI_MQTT_ENABLED")
            return None
        token = os.environ.get("AGRI_MQTT_TOKEN")
        if token is None:
            token_path = Path(os.environ.get("AGRI_MQTT_TOKEN_FILE", root / ".coreiot-token"))
            if token_path.is_file():
                token = token_path.read_text().strip()
        if not token or not token.strip():
            log("MQTT", "disabled", level=logging.WARNING, reason="missing_token")
            return None
        use_tls = os.environ.get("AGRI_MQTT_TLS", "0") == "1"
        host = os.environ.get("AGRI_MQTT_HOST", "app.coreiot.io").strip()
        port = int(os.environ.get("AGRI_MQTT_PORT", "8883" if use_tls else "1883"))
        if not host or any(c in host for c in "/@ \t\n\r") or not 1 <= port <= 65535:
            raise ValueError("Invalid MQTT host or port")
        return cls(host, port, token.strip(), use_tls=use_tls)

    def start(self):
        log("MQTT", "connecting", host=self.host, port=self.port, tls=self.use_tls,
            topic=TOPIC, qos=1, queue_limit=QUEUE_LIMIT)
        self.client.connect_async(self.host, self.port, keepalive=30)
        result = self.client.loop_start()
        if result != self.mqtt.MQTT_ERR_SUCCESS:
            raise RuntimeError(f"Unable to start MQTT network loop: {result}")

    def close(self):
        self.state = "stopping"
        self.client.disconnect()
        self.client.loop_stop()
        with self._ack_lock:
            log("MQTT", "stopped", pending=len(self._pending))

    def status_payload(self):
        with self._ack_lock:
            return {"status": self.state, "pending": len(self._pending), "topic": TOPIC}

    def _on_connect(self, _client, _userdata, _flags, reason, _properties):
        if reason.is_failure:
            self.state = "retrying"
            log("MQTT", "connect_refused", level=logging.WARNING, reason=str(reason))
        else:
            self.state = "connected"
            log("MQTT", "connected", host=self.host, port=self.port)

    def _on_connect_fail(self, _client, _userdata):
        self.state = "retrying"
        log("MQTT", "retry_pending", level=logging.WARNING, host=self.host, port=self.port,
            backoff_seconds="1–30")

    def _on_disconnect(self, _client, _userdata, _flags, reason, _properties):
        if self.state != "stopping":
            self.state = "retrying"
            log("MQTT", "disconnected", level=logging.WARNING, reason=str(reason), retry=True)

    def submit(self, inference_id, action):
        if len(action) != 3 or any(type(value) is not int or not 0 <= value <= 3 for value in action):
            raise ValueError("Action must contain three integers in [0,3]")
        payload = json.dumps({
            "ts": time.time_ns() // 1_000_000,
            "values": {"action_vector": action, "zone1": action[0], "zone2": action[1],
                       "zone3": action[2], "inference_id": inference_id},
        }, separators=(",", ":"))
        submitted_at = time.monotonic()
        # The Paho callback may run before publish() returns. Never hold the
        # callback lock while calling into Paho, which has its own publish lock.
        with self._submit_lock:
            info = self.client.publish(TOPIC, payload, qos=1, retain=False)
            with self._ack_lock:
                if info.rc == self.mqtt.MQTT_ERR_QUEUE_SIZE:
                    log("MQTT", "queue_full", level=logging.WARNING, trace=inference_id,
                        vector=action, queue_limit=QUEUE_LIMIT)
                    return
                if info.rc not in (self.mqtt.MQTT_ERR_SUCCESS, self.mqtt.MQTT_ERR_NO_CONN):
                    log("MQTT", "publish_error", level=logging.WARNING, trace=inference_id,
                        vector=action, reason=self.mqtt.error_string(info.rc))
                    return
                entry = (inference_id, action, submitted_at)
                event = ("queued" if self.state == "connected" and info.rc == self.mqtt.MQTT_ERR_SUCCESS
                         else "queued_offline")
                log("MQTT", event, trace=inference_id, mid=info.mid, vector=action)
                if info.mid in self._early_acks:
                    self._early_acks.remove(info.mid)
                    self._acknowledged(info.mid, entry)
                else:
                    self._pending[info.mid] = entry

    def _on_publish(self, _client, _userdata, mid, _reason, _properties):
        with self._ack_lock:
            entry = self._pending.pop(mid, None)
            if entry is None:
                self._early_acks.add(mid)
            else:
                self._acknowledged(mid, entry)

    @staticmethod
    def _acknowledged(mid, entry):
        inference_id, action, submitted_at = entry
        log("MQTT", "puback", trace=inference_id, mid=mid, vector=action,
            ms=round((time.monotonic() - submitted_at) * 1000, 1))
