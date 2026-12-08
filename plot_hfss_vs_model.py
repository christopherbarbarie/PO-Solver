import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import cmasher as cmr
FRACTAL_SIM = '/Users/chba2870/Desktop/Work/fractal_sim'
sys.path.insert(0, FRACTAL_SIM)
from model import disk_loss
from sim import grid_floor

DATA = Path(__file__).resolve().parent / 'hfss_data'
HURSTS, MARKERS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9), 'os^Dv<>'              
RUNS = {0.3: 'H_0p3_h_2000_seed_31', 0.9: 'H_0p9_h_2000_seed_32'}
db = lambda x: 10 * np.log10(np.maximum(x, 1e-30))


def coherence_loss(csv):
    d = np.loadtxt(csv, delimiter=',', skiprows=1)                               
    flat = d[d[:, 0] == 0, 4].mean()
    s = np.unique(d[:, 0])[1:]
    P = [d[np.isclose(d[:, 0], v), 4]**2 / flat**2 for v in s]
    return s, np.array([p.mean() for p in P]), np.array([p.std(ddof=1) / np.sqrt(len(p)) for p in P])


def plot_hfss_vs_model(h=2000.0, dx=0.25, margin=10.0, below=10.0, smax=0.25, save_path='hfss_vs_model_h2000.png'):
    plt.style.use(Path(FRACTAL_SIM) / 'paper.mplstyle')
    plt.rcParams['font.size'] = 10
    colors = plt.get_cmap('cmr.sapphire')(np.linspace(0.2, 0.92, len(HURSTS)))
    floor = db(grid_floor(h, dx))
    fig = plt.figure(figsize=(3.6, 4.1))
    g = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.06, top=0.8, bottom=0.12, left=0.2, right=0.93)
    ax = fig.add_subplot(g[0]); dax = fig.add_subplot(g[1], sharex=ax)
    fine = np.linspace(0, smax, 101)
    for j, (H, run) in enumerate(RUNS.items()):
        k = HURSTS.index(H); col, mk = colors[k], MARKERS[k]
        ax.plot(fine, db(disk_loss(fine, H, h)), color=col, lw=1.5)
        ax.plot([], [], color=col, lw=1.5, marker=mk, ms=3.5, label=f'H = {H}')
        for f, mfc, o in [('single', col, -0.0015), ('multi', 'none', 0.0015)]:
            s, m, se = coherence_loss(DATA / f'{run}_{f}_bounce.csv')
            use = db(m) > floor + margin
            s, m, se = s[use], m[use], se[use]
            x = s + o + 0.004 * (j - 0.5)                                         
            ax.plot(x, db(m), mk, color=col, mfc=mfc, ms=3.5)
            dax.errorbar(x, db(m) - db(disk_loss(s, H, h)), yerr=[db(m) - db(m - se), db(m + se) - db(m)],
                         fmt=mk, color=col, mfc=mfc, ms=3, lw=0.8, capsize=0)
    ax.axhline(floor, color='grey', ls=':', label='Grid floor')
    ax.plot([], [], color='k', lw=1.5, label='Analytical model')
    ax.plot([], [], 'o', color='k', ms=3.5, label='HFSS, 1 bounce')
    ax.plot([], [], 'o', color='k', mfc='none', ms=3.5, label='HFSS, up to 5 bounces')
    ax.set_ylim(floor - below, 3)
    ax.text(0.98, 0.95, f'Altitude = {h:g} $\\lambda$', transform=ax.transAxes, ha='right', va='top', fontsize=9)
    ax.tick_params(labelbottom=False)
    dax.axhline(0, color='k', lw=0.8)
    for a in (ax, dax):
        a.grid(alpha=0.3)
    ax.set_xlim(-0.005, smax)
    ax.set_ylabel('Coherence Loss (dB)'); dax.set_ylabel('Difference\n(dB)')
    dax.set_xlabel('$\\sigma_\\lambda$ (RMS height at lag $\\lambda$, in $\\lambda$)')
    fig.align_ylabels([ax, dax])
    hs, labels = ax.get_legend_handles_labels()
    fig.legend(hs, labels, ncol=2, loc='upper center', fontsize=8)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_hfss_vs_model()
