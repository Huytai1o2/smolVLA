"""Run the native SmolVLA 9000 checkpoint for the live camera demo."""

import logging
from uuid import uuid4

from .dataset import read_json, require
from .demo_server import DemoRuntime
from .deploy_log import log
from .preflight import project_root


CHECKPOINT = (
    project_root()
    / "outputs/train/full-control-research-run1-to12000"
    / "full-control-research-run1-to12000-phase-009000/checkpoints/009000/pretrained_model"
)


class NativeLiveRuntime(DemoRuntime):
    def __init__(self, device):
        super().__init__(CHECKPOINT, device=device)
        self.publisher = None

    def load(self):
        log("MODEL", "loading", id="smolvla-9000", device=self.device, checkpoint=str(self.checkpoint))
        try:
            from .late_vlm import load_policy
            from .training import load_training_config

            metadata = read_json(self.checkpoint / "late_vlm.json")
            require(metadata["kind"] == "native_trained_checkpoint"
                    and metadata["arm"] == "control" and metadata["new_optimizer_updates"] == 9000,
                    "Checkpoint cần là bản SmolVLA native control đã train tới step 9000.")
            config = load_training_config(project_root() / "configs/training_v0.yaml")
            policy, pre, post = load_policy(self.checkpoint, device=self.device)
            self._model = (config, policy, pre, post)
            self.params = {"trainable": metadata["trainable_parameters"]}
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            self.status = "error"
            log("MODEL", "load_error", level=logging.ERROR, error=self.error)
            return
        self.status = "ready"
        log("MODEL", "ready", id="smolvla-9000", device=self.device)

    def status_payload(self):
        return {
            **super().status_payload(),
            "model_name": "SmolVLA native · 9.000",
            "quality_warning": "Checkpoint native 9.000 đã được đánh giá trên VALID720.",
            "mqtt": self.publisher.status_payload() if self.publisher else {"status": "disabled"},
        }

    def predict(self, payload):
        prediction = super().predict({**payload, "wilt_notes": [None, None, None]})
        inference_id = uuid4().hex
        action = prediction["quantized_action"]
        log("ACTION", "predicted", trace=inference_id, vector=action)
        if self.publisher:
            try:
                self.publisher.submit(inference_id, action)
            except Exception as error:
                log("MQTT", "submit_error", level=logging.WARNING, trace=inference_id,
                    error=type(error).__name__)
        return prediction
