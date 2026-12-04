import os
import re
import json
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from studio.config import settings
from studio.edit_engine.multilingual_nlp import score_segment_information_density

RETENTION_CKPT = settings.models_dir / "neural_retention_net.pt"
RETENTION_META = settings.models_dir / "neural_retention_metrics.json"


def build_timeline_bin_features(record: Dict[str, Any], num_bins: int = 100) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Convert a real harvested YouTube video (transcript_events + chapters + heatmap)
    into aligned [num_bins, 12] timeline features and [num_bins] target heatmap values.
    """
    heatmap = record.get("heatmap") or []
    duration = float(record.get("duration") or 0.0)
    if len(heatmap) < 20 or duration <= 5.0:
        return None

    # Resample heatmap cleanly to fixed num_bins
    hm_arr = np.array(heatmap, dtype=np.float32)
    if len(hm_arr) != num_bins:
        x_old = np.linspace(0.0, 1.0, len(hm_arr))
        x_new = np.linspace(0.0, 1.0, num_bins)
        hm_arr = np.interp(x_new, x_old, hm_arr).astype(np.float32)
    hm_arr = np.clip(hm_arr, 0.0, 1.0)

    events = record.get("transcript_events") or []
    chapters = record.get("chapters") or []
    bin_dur = duration / float(num_bins)

    # Pre-bucket transcript text per bin
    bin_texts: List[List[str]] = [[] for _ in range(num_bins)]
    bin_ev_counts = np.zeros(num_bins, dtype=np.float32)
    for ev in events:
        t0 = float(ev.get("start", 0.0))
        b = min(num_bins - 1, max(0, int(t0 / max(bin_dur, 1e-3))))
        txt = ev.get("text", "").strip()
        if txt:
            bin_texts[b].append(txt)
            bin_ev_counts[b] += 1.0

    # Precompute chapter starts per bin
    chapter_bins = set()
    for ch in chapters:
        st = float(ch.get("start_time", 0.0))
        b = min(num_bins - 1, max(0, int(st / max(bin_dur, 1e-3))))
        chapter_bins.add(b)

    log_dur = math.log1p(duration) / 10.0
    feats = np.zeros((num_bins, 12), dtype=np.float32)

    for b in range(num_bins):
        pos = b / float(max(1, num_bins - 1))
        joined = " ".join(bin_texts[b])
        word_count = len(joined.split())
        wps = word_count / max(bin_dur, 0.5)
        info_dens = score_segment_information_density(joined) if joined else 0.25
        has_num = 1.0 if re.search(r"\d+", joined) else 0.0
        has_q = 1.0 if any(q in joined for q in ("?", "？", "؟")) else 0.0
        has_exclam = 1.0 if "!" in joined else 0.0
        chap_start = 1.0 if b in chapter_bins else 0.0
        is_intro = 1.0 if pos < 0.08 else 0.0
        is_outro = 1.0 if pos > 0.90 else 0.0

        # Local novelty / pacing change compared to previous bin
        prev_cnt = bin_ev_counts[b - 1] if b > 0 else bin_ev_counts[b]
        pacing_shift = min(1.0, abs(bin_ev_counts[b] - prev_cnt) / 3.0)

        feats[b] = [
            pos,
            is_intro,
            is_outro,
            min(2.0, wps / 3.5),
            info_dens,
            has_num,
            has_q,
            has_exclam,
            chap_start,
            log_dur,
            pacing_shift,
            1.0 if joined else 0.0,
        ]

    return feats, hm_arr


class NeuralRetentionTransformer(nn.Module):
    """Multi-modal Temporal Conv1D + Transformer Encoder predicting viewer engagement/retention
    at each segment of a YouTube video timeline (trained on real Most-Replayed heatmaps).
    """

    def __init__(self, in_dim: int = 12, d_model: int = 64, nhead: int = 4, num_layers: int = 2, max_len: int = 128):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, in_dim]
        B, T, _ = x.shape
        h = self.in_proj(x)
        # Conv1d expects [B, C, T]
        h_conv = self.local_conv(h.transpose(1, 2)).transpose(1, 2)
        h = h + h_conv + self.pos_emb[:, :T, :]
        h = self.encoder(h)
        pred = self.head(h).squeeze(-1)  # [B, T] in [0, 1]
        return pred


class _RetentionDataset(Dataset):
    def __init__(self, pairs: List[Tuple[np.ndarray, np.ndarray]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        x, y = self.pairs[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


class NeuralRetentionTrainer:
    """Trains and validates NeuralRetentionTransformer against real YouTube Most-Replayed heatmap curves."""

    def __init__(self, ckpt_path: Optional[Path] = None):
        self.ckpt_path = ckpt_path or RETENTION_CKPT
        self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cpu")
        self.model = NeuralRetentionTransformer().to(self.device)
        self.is_trained = False
        self.load_checkpoint()

    def load_checkpoint(self) -> bool:
        if self.ckpt_path.exists():
            try:
                state = torch.load(self.ckpt_path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state)
                self.model.eval()
                self.is_trained = True
                return True
            except Exception:
                return False
        return False

    @torch.no_grad()
    def predict_segment_engagement(self, segment_features: np.ndarray) -> np.ndarray:
        """Predict [T] normalized engagement/retention scores for T video segments (T <= 128)."""
        self.model.eval()
        T = segment_features.shape[0]
        if T == 0:
            return np.array([], dtype=np.float32)
        # Process in chunks if T > 120
        if T <= 120:
            x_t = torch.tensor(segment_features[None, :, :], dtype=torch.float32, device=self.device)
            return self.model(x_t)[0].numpy()

        out = np.zeros(T, dtype=np.float32)
        for s in range(0, T, 100):
            chunk = segment_features[s:s + 100]
            x_t = torch.tensor(chunk[None, :, :], dtype=torch.float32, device=self.device)
            out[s:s + len(chunk)] = self.model(x_t)[0].numpy()
        return out

    def train_and_evaluate(
        self,
        records: List[Dict[str, Any]],
        epochs: int = 40,
        batch_size: int = 8,
        lr: float = 2e-3,
        seed: int = 42
    ) -> Dict[str, Any]:
        """Train and evaluate on real YouTube videos that carry 100-bin Most-Replayed heatmaps."""
        pairs = []
        for r in records:
            built = build_timeline_bin_features(r, num_bins=100)
            if built is not None:
                pairs.append(built)

        if len(pairs) < 8:
            return {"status": "insufficient_heatmap_videos", "count": len(pairs)}

        rng = np.random.default_rng(seed)
        idx = np.arange(len(pairs))
        rng.shuffle(idx)
        shuffled = [pairs[i] for i in idx]

        n_train = max(5, int(len(shuffled) * 0.75))
        n_val = max(1, int(len(shuffled) * 0.125))
        train_p = shuffled[:n_train]
        val_p = shuffled[n_train:n_train + n_val]
        test_p = shuffled[n_train + n_val:] or val_p

        tr_loader = DataLoader(_RetentionDataset(train_p), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(_RetentionDataset(val_p), batch_size=len(val_p), shuffle=False)
        test_loader = DataLoader(_RetentionDataset(test_p), batch_size=len(test_p), shuffle=False)

        self.model = NeuralRetentionTransformer().to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        mse = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        history = []

        for ep in range(1, epochs + 1):
            self.model.train()
            tr_l = 0.0
            for x_b, y_b in tr_loader:
                opt.zero_grad()
                pred = self.model(x_b)
                # Combine point MSE with shape gradient loss (difference across adjacent timeline bins)
                grad_loss = mse(pred[:, 1:] - pred[:, :-1], y_b[:, 1:] - y_b[:, :-1])
                loss = mse(pred, y_b) + 0.5 * grad_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                opt.step()
                tr_l += float(loss.item()) * x_b.shape[0]
            sched.step()
            tr_l /= max(1, len(train_p))

            self.model.eval()
            val_l = 0.0
            with torch.no_grad():
                for x_b, y_b in val_loader:
                    pred = self.model(x_b)
                    val_l += float(mse(pred, y_b).item()) * x_b.shape[0]
            val_l /= max(1, len(val_p))

            if val_l < best_val:
                best_val = val_l
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

            if ep == 1 or ep % 8 == 0 or ep == epochs:
                history.append({"epoch": ep, "train_loss": round(tr_l, 4), "val_mse": round(val_l, 4)})

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        torch.save(self.model.state_dict(), self.ckpt_path)
        self.is_trained = True

        # Evaluate strictly on unseen holdout test videos
        maes, mses, corrs, top_peak_hits = [], [], [], []
        with torch.no_grad():
            for x_b, y_b in test_loader:
                pred = self.model(x_b).numpy()
                true = y_b.numpy()
                for i in range(len(pred)):
                    maes.append(float(np.mean(np.abs(pred[i] - true[i]))))
                    mses.append(float(np.mean((pred[i] - true[i]) ** 2)))
                    if np.std(pred[i]) > 1e-6 and np.std(true[i]) > 1e-6:
                        c = float(np.corrcoef(pred[i], true[i])[0, 1])
                        if not np.isnan(c):
                            corrs.append(c)
                    # Check if model's top-20% peak segments overlap true top-20% replayed bins
                    top_p = set(np.argsort(pred[i])[-20:])
                    top_t = set(np.argsort(true[i])[-20:])
                    top_peak_hits.append(len(top_p & top_t) / 20.0)

        metrics = {
            "status": "trained_and_verified",
            "model": "NeuralRetentionTransformer (PyTorch Conv1D+Transformer)",
            "total_heatmap_videos": len(pairs),
            "train_videos": len(train_p),
            "val_videos": len(val_p),
            "test_videos": len(test_p),
            "best_val_mse": round(best_val, 4),
            "test_mae": round(float(np.mean(maes)), 4),
            "test_mse": round(float(np.mean(mses)), 4),
            "test_mean_pearson_r": round(float(np.mean(corrs)) if corrs else 0.0, 4),
            "test_top20_peak_recall": round(float(np.mean(top_peak_hits)) if top_peak_hits else 0.0, 4),
            "history": history,
            "checkpoint": str(self.ckpt_path)
        }
        if self.ckpt_path == RETENTION_CKPT:
            try:
                with open(RETENTION_META, "w", encoding="utf-8") as mf:
                    json.dump(metrics, mf, indent=2)
            except Exception:
                pass
        return metrics
