"""Root-cause diagnostic 1: width of E1's cut posterior vs. the real sampling spread of the
chosen cut, as n grows.  Smooth truth y = sin(2 pi x) + noise on x ~ U(0,1), squared loss,
first boosting round (G = -(y - mean), H = 1), Taylor evidence with beta = 1/sigma^2 (E1's
'val' temperature at the optimum), lambda = 1, 256 quantile bins of a fixed fine grid.
Posterior sd: sd of the cut location under p(c) ∝ exp(score).  Sampling sd: sd of the argmax
cut over 200 independent datasets of the same n."""
import numpy as np
from scipy.special import logsumexp

rng = np.random.default_rng(0)
sigma, lam = 0.5, 1.0
B = 256
edges = np.linspace(0, 1, B + 1)[1:-1]


def scores(x, y):
    g = -(y - y.mean()); h = np.ones_like(y); beta = 1 / sigma ** 2
    b = np.searchsorted(edges, x, side="right")
    G = np.bincount(b, g, B); H = np.bincount(b, h, B)
    GL, HL = np.cumsum(G)[:-1], np.cumsum(H)[:-1]
    GR, HR = G.sum() - GL, H.sum() - HL
    f = lambda G, H: 0.5 * beta ** 2 * G ** 2 / (beta * H + lam) - 0.5 * np.log1p(beta * H / lam)
    s = f(GL, HL) + f(GR, HR)
    s[(HL < 5) | (HR < 5)] = -np.inf
    return s


cuts = edges
print(f"{'n':>7} {'posterior sd':>13} {'sampling sd':>12} {'ratio':>7}  n^-1/3 scale  n^-1 scale")
for n in [200, 1000, 5000, 20000, 100000]:
    post_sd, arg = [], []
    for r in range(200):
        x = rng.random(n); y = np.sin(2 * np.pi * x) + sigma * rng.normal(size=n)
        s = scores(x, y); p = np.exp(s - logsumexp(s))
        m = p @ cuts; post_sd.append(np.sqrt(p @ (cuts - m) ** 2)); arg.append(cuts[np.argmax(s)])
    ps, ss = np.mean(post_sd), np.std(arg)
    print(f"{n:7d} {ps:13.4f} {ss:12.4f} {ss/ps:7.1f}  {n**(-1/3):.4f}       {1/n:.6f}")
