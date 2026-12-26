import torch, torch.nn as nn, torch.nn.functional as F
class Block(nn.Module):
    def __init__(s, i, o, st, k=9, drop=.1):
        super().__init__()
        s.a = nn.Sequential(nn.Conv1d(i, o, 1, bias=False), nn.BatchNorm1d(o), nn.ReLU(inplace=True),
              nn.Conv1d(o, o, k, st, k//2, groups=o//16, bias=False), nn.BatchNorm1d(o), nn.ReLU(inplace=True), nn.Dropout(drop),
              nn.Conv1d(o, o, 1, bias=False), nn.BatchNorm1d(o))
        s.se = nn.Sequential(nn.Linear(o, o//8), nn.ReLU(inplace=True), nn.Linear(o//8, o), nn.Sigmoid())
        s.sk = nn.Sequential(nn.AvgPool1d(st, st, ceil_mode=True) if st > 1 else nn.Identity(), nn.Conv1d(i, o, 1, bias=False), nn.BatchNorm1d(o)) if i != o or st > 1 else nn.Identity()
    def forward(s, x):
        y = s.a(x); y = y * s.se(y.mean(2)).unsqueeze(2); return F.relu(y + s.sk(x), inplace=True)
class Net(nn.Module):
    """x: (batch, 12, 1000) in millivolt at 100 Hz. A missing lead is a row of zeros. Last output is the red-flag composite."""
    def __init__(s, w=64, out=12):
        super().__init__(); c = [w, w, int(w*1.5), w*2, w*3, w*4]; c = [v//16*16 for v in c]
        s.stem = nn.Sequential(nn.Conv1d(24, c[0], 15, 2, 7, bias=False), nn.BatchNorm1d(c[0]), nn.ReLU(inplace=True))
        L = []
        for i in range(5): L += [Block(c[i], c[i+1], 2 if i else 1), Block(c[i+1], c[i+1], 1)]
        s.body = nn.Sequential(*L); s.att = nn.Conv1d(c[-1], 1, 1); s.drop = nn.Dropout(.3); s.fc = nn.Linear(c[-1]*3, out)
    def feats(s, x):
        x = x.clamp(-5, 5); m = (x.abs().amax(2, keepdim=True) > 0).float().expand(-1, -1, x.shape[2]); return s.body(s.stem(torch.cat([x, m], 1)))
    def forward(s, x):
        h = s.feats(x); a = torch.softmax(s.att(h), 2); return s.fc(s.drop(torch.cat([h.mean(2), h.amax(2), (h*a).sum(2)], 1)))
