import torch

from .models.wan22.wbwam_optional_idm import WBWAMOptionalIDM


class SonicWBWAM(WBWAMOptionalIDM):
    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, **kwargs):
        if tiled:
            raise NotImplementedError("Batched SONIC training does not use tiled VAE encoding")
        # Upstream always compiles the VAE even with compile_training_denoise=false.
        # Eager VAE avoids compile workspaces and graph caches on DLC workers.
        return self.vae.model.encode(video_tensor.to(device=self.device, dtype=self.torch_dtype), self.vae.scale)

    def load_checkpoint(self, path, optimizer=None, strict=True):
        """Local weight-only checkpoints must match exactly; no silent partial load."""
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        self.mot.load_state_dict(payload["mot"], strict=True)
        self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
