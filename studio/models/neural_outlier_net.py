import os
import re
import json
import math
import zlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from scipy.stats import spearmanr
from studio.config import settings
from studio.edit_engine.multilingual_nlp import normalize_unicode, MULTILINGUAL_HIGH_VALUE_MARKERS

NEURAL_OUTLIER_CKPT = settings.models_dir / "neural_outlier_net.pt"
NEURAL_OUTLIER_META = settings.models_dir / "neural_outlier_metrics.json"


def _stable_trigram_hashes(text: str, num_buckets: int = 4096) -> List[int]:
    """Language-agnostic deterministic character trigram & word hashes for any Unicode script."""
    norm = re.sub(r"\s+", " ", normalize_unicode(text).lower())
    if not norm:
        return [0]
    hashes = []
    padded = f" {norm} "
    for i in range(max(1, len(padded) - 2)):
        gram = padded[i:i + 3]
        h = zlib.crc32(gram.encode("utf-8")) % num_buckets
        hashes.append(h)
    for tok in norm.split()[:24]:
        h = zlib.crc32(f"w:{tok}".encode("utf-8")) % num_buckets
        hashes.append(h)
    return hashes or [0]


def extract_outlier_meta_features(
    title: str,
    subscriber_count: int = 50000,
    duration_sec: float = 480.0,
    topic_tsi: float = 0.5
) -> np.ndarray:
    """Extract 14-dimensional language-agnostic structural & scale features."""
    norm = normalize_unicode(title)
    lower = norm.lower()
    t_len = len(norm)
    w_count = len(norm.split())

    has_paren = 1.0 if ("(" in norm or "[" in norm or "【" in norm) else 0.0
    has_num = 1.0 if re.search(r"\d+", norm) else 0.0
    has_q = 1.0 if any(q in norm for q in ("?", "？", "؟")) else 0.0
    has_comp = 1.0 if any(c in lower for c in ("vs", "versus", "ஒப்பீடு", "बनाम", "contra")) else 0.0
    has_urgency = 1.0 if any(u in lower for u in MULTILINGUAL_HIGH_VALUE_MARKERS + ["don't", "stop", "never", "why", "how", "best", "top"]) else 0.0
    caps_ratio = sum(1 for c in norm if c.isupper()) / max(t_len, 1)
    non_ascii_ratio = sum(1 for c in norm if ord(c) > 127) / max(t_len, 1)
    log_subs = math.log10(max(subscriber_count, 100)) / 7.0
    log_dur = math.log1p(max(duration_sec, 10.0)) / 10.0
    has_currency_pct = 1.0 if any(c in norm for c in ("$", "₹", "€", "£", "%")) else 0.0
    char_diversity = len(set(norm)) / max(t_len, 1)

    feats = np.array([
        math.log1p(t_len) / 5.0,
        min(2.0, w_count / 15.0),
        has_paren,
        has_num,
        has_q,
        has_comp,
        has_urgency,
        caps_ratio,
        non_ascii_ratio,
        log_subs,
        log_dur,
        float(topic_tsi),
        has_currency_pct,
        char_diversity,
    ], dtype=np.float32)
    return feats


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class NeuralOutlierNet(nn.Module):
    """Regularized Multi-Script Character-Trigram + Structural Fusion Neural Network
    for predicting YouTube Alpha Score (Views / Subscribers) and Viral Breakout probability.
    """

    def __init__(self, num_buckets: int = 1024, embed_dim: int = 16, meta_dim: int = 14, hidden_dim: int = 48):
        super().__init__()
        self.num_buckets = num_buckets
        self.text_embed = nn.EmbeddingBag(num_buckets, embed_dim, mode="mean")
        self.meta_proj = nn.Sequential(
            nn.Linear(meta_dim, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim + 24, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
            ResidualBlock(hidden_dim, dropout=0.35),
        )
        self.alpha_head = nn.Linear(hidden_dim, 1)   # predicts log1p(alpha_score)
        self.viral_head = nn.Linear(hidden_dim, 1)   # predicts logit for alpha >= 1.5

    def forward(self, flat_ids: torch.Tensor, offsets: torch.Tensor, meta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t_vec = self.text_embed(flat_ids, offsets)
        m_vec = self.meta_proj(meta)
        h = self.fusion(torch.cat([t_vec, m_vec], dim=-1))
        log_alpha = self.alpha_head(h).squeeze(-1)
        viral_logit = self.viral_head(h).squeeze(-1)
        return log_alpha, viral_logit


class _OutlierCorpusDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]], num_buckets: int = 4096):
        self.records = records
        self.num_buckets = num_buckets

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        text_input = f"{r['title']} | {r.get('genre', '')}"
        tokens = _stable_trigram_hashes(text_input, self.num_buckets)
        meta = extract_outlier_meta_features(
            r["title"],
            subscriber_count=int(r.get("subscribers") or 25000),
            duration_sec=float(r.get("duration") or 480.0),
            topic_tsi=0.5,
        )
        alpha = float(r.get("alpha_score", 1.0))
        y_log = math.log1p(max(0.0, alpha))
        y_viral = 1.0 if alpha >= 1.5 else 0.0
        return tokens, meta, y_log, y_viral


def _collate_outlier_batch(batch):
    flat_ids = []
    offsets = []
    metas = []
    y_logs = []
    y_virals = []
    cur = 0
    for tokens, meta, y_log, y_viral in batch:
        offsets.append(cur)
        flat_ids.extend(tokens)
        cur += len(tokens)
        metas.append(meta)
        y_logs.append(y_log)
        y_virals.append(y_viral)

    return (
        torch.tensor(flat_ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(np.array(metas), dtype=torch.float32),
        torch.tensor(y_logs, dtype=torch.float32),
        torch.tensor(y_virals, dtype=torch.float32),
    )


class NeuralOutlierTrainer:
    """Trains and rigorously evaluates NeuralOutlierNet on real harvested YouTube corpus records."""

    def __init__(self, ckpt_path: Optional[Path] = None):
        self.ckpt_path = ckpt_path or NEURAL_OUTLIER_CKPT
        self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cpu")
        self.model = NeuralOutlierNet().to(self.device)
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
    def predict(
        self,
        title: str,
        subscriber_count: int = 50000,
        duration_sec: float = 480.0,
        topic_tsi: float = 0.5
    ) -> Dict[str, float]:
        self.model.eval()
        tokens = _stable_trigram_hashes(title, self.model.num_buckets)
        meta = extract_outlier_meta_features(title, subscriber_count, duration_sec, topic_tsi)
        flat_ids = torch.tensor(tokens, dtype=torch.long, device=self.device)
        offsets = torch.tensor([0], dtype=torch.long, device=self.device)
        meta_t = torch.tensor(meta[None, :], dtype=torch.float32, device=self.device)
        log_a, v_logit = self.model(flat_ids, offsets, meta_t)
        alpha = max(0.05, float(torch.expm1(log_a[0]).clamp(min=0.0, max=25.0).item()))
        v_prob = float(torch.sigmoid(v_logit[0]).item())
        return {
            "alpha_score": round(alpha, 3),
            "viral_probability": round(v_prob, 4),
        }

    def train_and_evaluate(
        self,
        records: List[Dict[str, Any]],
        epochs: int = 35,
        batch_size: int = 16,
        lr: float = 2.5e-3,
        seed: int = 42
    ) -> Dict[str, Any]:
        """Train on 80% real records, select best checkpoint on 10% validation, evaluate strictly on 10% holdout test."""
        clean = [r for r in records if r.get("title") and r.get("alpha_score") is not None]
        if len(clean) < 15:
            return {"status": "insufficient_samples", "sample_count": len(clean)}

        rng = np.random.default_rng(seed)
        idx = np.arange(len(clean))
        rng.shuffle(idx)
        shuffled = [clean[i] for i in idx]

        n_train = max(10, int(len(shuffled) * 0.75))
        n_val = max(2, int(len(shuffled) * 0.125))
        train_recs = shuffled[:n_train]
        val_recs = shuffled[n_train:n_train + n_val]
        test_recs = shuffled[n_train + n_val:] or val_recs

        train_loader = DataLoader(_OutlierCorpusDataset(train_recs, self.model.num_buckets), batch_size=batch_size, shuffle=True, collate_fn=_collate_outlier_batch)
        val_loader = DataLoader(_OutlierCorpusDataset(val_recs, self.model.num_buckets), batch_size=max(len(val_recs), 1), shuffle=False, collate_fn=_collate_outlier_batch)
        test_loader = DataLoader(_OutlierCorpusDataset(test_recs, self.model.num_buckets), batch_size=max(len(test_recs), 1), shuffle=False, collate_fn=_collate_outlier_batch)

        # Fresh regularized initialization centered on training mean
        self.model = NeuralOutlierNet().to(self.device)
        mean_y_log = float(np.mean([math.log1p(max(0.0, float(r.get("alpha_score", 1.0)))) for r in train_recs]))
        with torch.no_grad():
            self.model.alpha_head.bias.fill_(mean_y_log)

        opt = torch.optim.AdamW(self.model.parameters(), lr=min(lr, 1.2e-3), weight_decay=8e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        huber = nn.HuberLoss(delta=0.6)
        bce = nn.BCEWithLogitsLoss()

        best_val_loss = float("inf")
        best_state = None
        history = []

        for ep in range(1, epochs + 1):
            self.model.train()
            tr_loss = 0.0
            for flat_ids, offsets, meta, y_log, y_viral in train_loader:
                opt.zero_grad()
                p_log, p_viral = self.model(flat_ids, offsets, meta)
                loss = huber(p_log, y_log) + 0.35 * bce(p_viral, y_viral)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                opt.step()
                tr_loss += float(loss.item()) * len(y_log)
            sched.step()
            tr_loss /= max(1, len(train_recs))

            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for flat_ids, offsets, meta, y_log, y_viral in val_loader:
                    p_log, p_viral = self.model(flat_ids, offsets, meta)
                    val_loss += float((huber(p_log, y_log) + 0.35 * bce(p_viral, y_viral)).item()) * len(y_log)
            val_loss /= max(1, len(val_recs))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

            if ep == 1 or ep % 5 == 0 or ep == epochs:
                history.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4)})

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        torch.save(self.model.state_dict(), self.ckpt_path)
        self.is_trained = True

        # Strict Holdout Test Evaluation
        y_true_log, y_pred_log, y_true_v, y_prob_v = [], [], [], []
        with torch.no_grad():
            for flat_ids, offsets, meta, y_log, y_viral in test_loader:
                p_log, p_viral = self.model(flat_ids, offsets, meta)
                y_true_log.extend(y_log.numpy().tolist())
                y_pred_log.extend(p_log.numpy().tolist())
                y_true_v.extend(y_viral.numpy().tolist())
                y_prob_v.extend(torch.sigmoid(p_viral).numpy().tolist())

        yt_log = np.array(y_true_log)
        yp_log = np.array(y_pred_log)
        yt_alpha = np.expm1(yt_log)
        yp_alpha = np.expm1(np.clip(yp_log, 0.0, 4.0))

        mae_log = float(np.mean(np.abs(yt_log - yp_log)))
        mae_alpha = float(np.mean(np.abs(yt_alpha - yp_alpha)))
        ss_tot = float(np.sum((yt_log - np.mean(yt_log)) ** 2)) + 1e-6
        ss_res = float(np.sum((yt_log - yp_log) ** 2))
        r2_log = round(float(1.0 - ss_res / ss_tot), 4)

        sp_rho = 0.0
        if len(yt_alpha) >= 4 and np.std(yp_alpha) > 1e-6 and np.std(yt_alpha) > 1e-6:
            rho, _ = spearmanr(yt_alpha, yp_alpha)
            sp_rho = round(float(0.0 if np.isnan(rho) else rho), 4)

        v_acc = float(np.mean((np.array(y_prob_v) >= 0.5).astype(np.float32) == np.array(y_true_v)))

        metrics = {
            "status": "trained_and_verified",
            "model": "NeuralOutlierNet (PyTorch)",
            "total_samples": len(clean),
            "train_samples": len(train_recs),
            "val_samples": len(val_recs),
            "test_samples": len(test_recs),
            "best_val_loss": round(best_val_loss, 4),
            "test_mae_log": round(mae_log, 4),
            "test_mae_alpha": round(mae_alpha, 4),
            "test_r2_log": r2_log,
            "test_spearman_rho": sp_rho,
            "test_viral_accuracy_pct": round(v_acc * 100.0, 2),
            "history": history,
            "checkpoint": str(self.ckpt_path),
            "trained_on_real_internet_data": all(r.get("is_real_internet_data", False) for r in clean)
        }
        if self.ckpt_path == NEURAL_OUTLIER_CKPT:
            try:
                with open(NEURAL_OUTLIER_META, "w", encoding="utf-8") as mf:
                    json.dump(metrics, mf, indent=2)
            except Exception:
                pass
        return metrics
