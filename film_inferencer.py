"""
FILM-SECURE · FILM Inferencer
===============================
Loads the trained Pyramid model and runs frame interpolation on videos.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np


# ─── Model Architecture ────────────────────────────────────────────────────────
# These 4 classes must match exactly how your teammate built and saved the model.

class FeatureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )
    def forward(self, x):
        return self.encoder(x)


class OpticalFlowNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flow_net = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),  nn.ReLU(),
            nn.Conv2d(32, 4, 3, padding=1),
        )
    def forward(self, feat1, feat3):
        return self.flow_net(torch.cat([feat1, feat3], dim=1))


class WarpingLayer(nn.Module):
    def warp(self, img, flow):
        B, C, H, W = img.shape
        gy, gx = torch.meshgrid(
            torch.arange(H, dtype=torch.float32, device=img.device),
            torch.arange(W, dtype=torch.float32, device=img.device),
            indexing="ij",
        )
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
        new_grid = grid + flow.permute(0, 2, 3, 1)
        new_grid[..., 0] = (new_grid[..., 0] / (W - 1)) * 2 - 1
        new_grid[..., 1] = (new_grid[..., 1] / (H - 1)) * 2 - 1
        return F.grid_sample(img, new_grid, align_corners=True, padding_mode="border")

    def forward(self, f1, f3, flow):
        return self.warp(f1, flow[:, :2]), self.warp(f3, flow[:, 2:])


class SynthesisNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(6,   64,  3, padding=1),          nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(64,  128, 3, stride=2, padding=1), nn.ReLU())
        self.enc3 = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU())
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.ReLU())
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(256, 64,  4, stride=2, padding=1), nn.ReLU())
        self.out  = nn.Conv2d(128, 3, 3, padding=1)

    def forward(self, w1, w3):
        x  = torch.cat([w1, w3], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        d2 = self.dec2(e3)
        d1 = self.dec1(torch.cat([d2, e2], dim=1))
        return torch.sigmoid(self.out(torch.cat([d1, e1], dim=1)))


class FILMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder  = FeatureEncoder()
        self.flow_net = OpticalFlowNet()
        self.warper   = WarpingLayer()
        self.synth    = SynthesisNet()

    def forward(self, f1, f3):
        feat1      = self.encoder(f1)
        feat3      = self.encoder(f3)
        flow       = self.flow_net(feat1, feat3)
        w1, w3     = self.warper(f1, f3, flow)
        return self.synth(w1, w3)


# ─── Inferencer ────────────────────────────────────────────────────────────────

class FILMInferencer:
    def __init__(self, model_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[FILMInferencer] Using device: {self.device}")

        self.model = FILMModel().to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device)
        # Handle different checkpoint formats your teammate may have used
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        print("[FILMInferencer] Model loaded successfully.")

    def _preprocess(self, frame: np.ndarray) -> torch.Tensor:
        """Convert OpenCV frame → normalised tensor the model expects."""
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (224, 224))
        t = torch.from_numpy(frame).float() / 255.0   # 0-255 → 0.0-1.0
        return t.permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _postprocess(self, tensor: torch.Tensor, size: tuple) -> np.ndarray:
        """Convert model output tensor → OpenCV frame at original resolution."""
        frame = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        frame = (frame * 255).clip(0, 255).astype(np.uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return cv2.resize(frame, size)

    @torch.no_grad()
    def _interpolate_pair(self, f1: np.ndarray, f3: np.ndarray) -> np.ndarray:
        """Generate one intermediate frame between f1 and f3."""
        h, w = f1.shape[:2]
        t2 = self.model(self._preprocess(f1), self._preprocess(f3))
        return self._postprocess(t2, (w, h))

    def enhance_video(self, input_path: str, output_path: str) -> dict:
        """
        Read a video, insert an AI-generated frame between every pair of frames,
        and write the result to output_path (2× FPS).
        Returns a dict with stats for the frontend to display.
        """
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {input_path}")

        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        W        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        new_fps  = orig_fps * 2

        print(f"[enhance_video] {W}x{H} @ {orig_fps}fps · {total} frames → {new_fps}fps")

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            new_fps, (W, H)
        )

        # Read all frames into memory first
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        # Write original + interpolated frames alternately
        for i in range(len(frames) - 1):
            writer.write(frames[i])                                    # real frame
            writer.write(self._interpolate_pair(frames[i], frames[i+1]))  # AI frame
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(frames)-1} frame pairs processed...")

        if frames:
            writer.write(frames[-1])   # don't forget the very last frame
        writer.release()

        print(f"[enhance_video] Done. Saved to {output_path}")
        return {
            "original_fps":            orig_fps,
            "enhanced_fps":            new_fps,
            "original_frames":         total,
            "interpolated_frames_added": len(frames) - 1,
            "resolution":              f"{W}x{H}",
        }