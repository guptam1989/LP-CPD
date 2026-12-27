"""Convolutional autoencoder (CAE) detector: a learned online baseline (presubmission audit round 2, experiment E2).

Model: a 1-D convolutional autoencoder on half-windows of h = w/2 standardised observations with d channels.
    encoder  Conv1d(d,32,5) - ReLU - Conv1d(32,32,5) - ReLU - AdaptiveAvgPool1d(P) - Linear(32P, 16)
    decoder  Linear(16, 32P) - Upsample(h) - Conv1d(32,32,5) - ReLU - Conv1d(32,d,5),   with P = min(h, 8).
Training: mean squared reconstruction error on half-windows drawn inside the change-free fit segments only, never
across a segment boundary. Adam (lr 1e-3), batch 256, at most 3000 steps, early stopping on a 10% validation split
(checked every 100 steps, patience 5, best weights restored). The seed is fixed per fold. GPU training is not bit-for-bit
reproducible.
Scores at step t (NaN until defined):
    rec  mean squared reconstruction error of the latest half-window (x_{t-h+1..t}). It is high when recent data look
         unlike the change-free training data, e.g. a window that straddles a change;
    lat  Euclidean distance between the codes of the two halves of the current window W_t = (W_t^-, W_t^+). It is high
         when the two halves differ: a learned two-window statistic.
"""
import numpy as np
import torch
from torch import nn

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCORES = ("rec", "lat")


class CAE(nn.Module):
    def __init__(self, d, h, code=16, ch=32):
        super().__init__()
        P = min(h, 8)
        self.P, self.ch, self.h = P, ch, h
        self.enc = nn.Sequential(nn.Conv1d(d, ch, 5, padding=2), nn.ReLU(), nn.Conv1d(ch, ch, 5, padding=2), nn.ReLU(),
                                 nn.AdaptiveAvgPool1d(P), nn.Flatten(), nn.Linear(ch * P, code))
        self.dec_in = nn.Linear(code, ch * P)
        self.dec = nn.Sequential(nn.Upsample(size=h, mode="linear", align_corners=False),
                                 nn.Conv1d(ch, ch, 5, padding=2), nn.ReLU(), nn.Conv1d(ch, d, 5, padding=2))

    def forward(self, x):  # x: (B, d, h)
        z = self.enc(x)
        return self.dec(self.dec_in(z).view(-1, self.ch, self.P)), z


class AEDetector:
    def __init__(self, w, seed=0, steps=3000, batch=256, lr=1e-3):
        self.w, self.h = w, w // 2
        self.seed, self.steps, self.batch, self.lr = seed, steps, batch, lr

    def fit(self, segs):
        """segs: list of change-free arrays (T_i x d); half-windows never cross a segment boundary."""
        X = np.vstack(segs)
        mu, sd = X.mean(0), X.std(0)
        self.mu, self.sd = mu, np.where(sd < 1e-8, 1.0, sd)
        h = self.h
        starts, off = [], 0
        for s in segs:
            if len(s) >= h:
                starts.append(off + np.arange(len(s) - h + 1))
            off += len(s)
        starts = np.concatenate(starts)
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        perm = starts[torch.randperm(len(starts), generator=g).numpy()]
        nv = max(1, len(perm) // 10)
        val, tr = perm[:nv], perm[nv:] if len(perm) > nv else perm
        Xc = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32, device=DEV)
        ar = torch.arange(h, device=DEV)
        win = lambda idx: Xc[torch.as_tensor(idx, device=DEV)[:, None] + ar].permute(0, 2, 1)
        self.net = CAE(X.shape[1], h).to(DEV)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        Xv = win(val[:4096])
        best, best_state, bad = np.inf, None, 0
        for step in range(1, self.steps + 1):
            idx = tr[torch.randint(len(tr), (min(self.batch, len(tr)),), generator=g).numpy()]
            xb = win(idx)
            rec, _ = self.net(xb)
            loss = ((rec - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 100 == 0:
                with torch.no_grad():
                    v = float(((self.net(Xv)[0] - Xv) ** 2).mean())
                if v < best - 1e-6:
                    best, bad = v, 0
                    best_state = {k: t.detach().clone() for k, t in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 5:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self.train_steps, self.val_loss = step, best
        return self

    @torch.no_grad()
    def scores(self, X):
        """-> {"rec": array, "lat": array} aligned with the rows of X (NaN while undefined)."""
        T, h, w = len(X), self.h, self.w
        out = {k: np.full(T, np.nan) for k in SCORES}
        if T < h:
            return out
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32, device=DEV)
        W = Z.unfold(0, h, 1)  # (T-h+1, d, h); window j covers rows j .. j+h-1
        err, codes = [], []
        for i in range(0, len(W), 8192):
            xb = W[i:i + 8192].contiguous()
            rec, z = self.net(xb)
            err.append(((rec - xb) ** 2).mean((1, 2)).cpu()); codes.append(z.cpu())
        err = torch.cat(err).numpy(); codes = torch.cat(codes)
        out["rec"][h - 1:] = err  # step t = j + h - 1
        if T >= w:
            # W_t^- starts at t-w+1 = j, W_t^+ starts at t-h+1 = j+h, for t = j + w - 1
            out["lat"][w - 1:] = torch.linalg.norm(codes[h:] - codes[:-h], dim=1).numpy()
        return out
