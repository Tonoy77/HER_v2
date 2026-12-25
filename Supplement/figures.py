"""Generate the reproducible manuscript figures (Fig0-Fig5, Fig7, FigS1, FigS2,
FigS4, FigS5) from Supplement/ CSV tables and scripts/ml_upgrades.json.

Notes:
- Fig6_lobster_pdos_coop.png and FigS3_additional_lobster_pdos_coop.png are
  pre-rendered from the LOBSTER 6.0.0 outputs in Supplement/lobster.csv and
  controls_tier1_zpe_lobster/ and are kept intact in Supplement/figures/.
- Legacy removed figures (NEB F6, optics FS2/FS3, and Gini importance FS_ml)
  have been removed. Fig. 7d-e plot out-of-fold permutation importance and
  32-element LOEO ΔMAE directly from scripts/ml_upgrades.json.

Usage:
  python figures.py                 # writes into Supplement/figures/
  python figures.py --out <dir>     # writes into a custom output directory
"""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
import sys as _sys
_argv = _sys.argv
if '--out' in _argv:
    out = Path(_argv[_argv.index('--out') + 1])
else:
    out = root / 'figures'
out.mkdir(parents=True, exist_ok=True)

def r(name):
    return pd.read_csv(next(root.glob(name + '*.csv')))

def lab(s):
    return str(s).replace('_Si', '').replace('_', '–')

BLUE, ORANGE, GREEN, RED, SLATE, PURPLE, GOLD, TEAL = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#5c6f84', '#9467bd', '#e69f00', '#008080'
]
DARK = '#111111'

# 1:1 print scale for 16.3 cm (6.42 in) Word width -> large, crisp non-bold Arial
mpl.rcParams.update({
    'font.family': 'Arial',
    'font.weight': 'normal',
    'font.size': 11.8,
    'axes.spines.top': True,
    'axes.spines.right': True,
    'axes.edgecolor': '#222222',
    'axes.linewidth': 0.9,
    'axes.labelcolor': DARK,
    'axes.labelsize': 13.4,
    'axes.labelweight': 'normal',
    'axes.titlecolor': '#000000',
    'axes.titleweight': 'bold',
    'axes.titlelocation': 'left',
    'axes.titlesize': 18.0,
    'axes.titlepad': 3,
    'xtick.color': DARK,
    'ytick.color': DARK,
    'xtick.labelsize': 11.4,
    'ytick.labelsize': 11.4,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.pad': 3,
    'ytick.major.pad': 3,
    'axes.grid': True,
    'grid.color': '#D5DCE2',
    'grid.linestyle': ':',
    'grid.linewidth': 0.5,
    'grid.alpha': 0.75,
    'axes.axisbelow': True,
    'legend.frameon': True,
    'legend.facecolor': 'white',
    'legend.edgecolor': '#BBBBBB',
    'legend.framealpha': 0.93,
    'legend.fontsize': 8.9,
    'legend.borderpad': 0.25,
    'legend.handletextpad': 0.32,
    'legend.labelspacing': 0.22,
    'lines.linewidth': 1.6,
})

def make_fig(nrows, ncols, figsize=(6.8, 5.25), **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, layout='constrained', **kw)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.02, hspace=0.03)
    return fig, axes

def save(name):
    plt.savefig(out / f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.025)
    plt.close()

def panel(ax, letter):
    ax.set_title(f'({letter})', loc='left', fontweight='bold', fontsize=18.0, pad=3)

# Shared datasets
s = r('systems')
core = s[s.batch == 'Bench304']
M = r('minima')
m_idx = M.set_index('system')
ss_idx = s.set_index('system')
st = r('stability').set_index('system')
cov = r('coverage')
keys9 = M.sort_values('combined', key=abs).system.tolist()[:8] + ['Zn_Pd_Si']
ret7 = ['Zr_Nb_Si', 'Zn_Os_Si', 'Zr_Ni_Si', 'Co_Cu_Si', 'Mn_Cu_Si', 'Cu_Ag_Si', 'Zr_Fe_Si']
sl = r('shortlist')

# ---------------------------------------------------------------------------
# Metallic 3D Blinn-Phong sphere sprite & shaded bond renderer
# ---------------------------------------------------------------------------
from ase.io import read as ase_read

def _hex_to_rgb01(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)

_SPHERE_CACHE = {}
def _make_metallic_sphere(rgb_hex, size_px=96, metallic=True):
    key = (rgb_hex, size_px, metallic)
    if key in _SPHERE_CACHE:
        return _SPHERE_CACHE[key]
    base = _hex_to_rgb01(rgb_hex)
    yy, xx = np.mgrid[1.0:-1.0:complex(0, size_px), -1.0:1.0:complex(0, size_px)]
    rr2 = xx**2 + yy**2
    zz = np.sqrt(np.clip(1.0 - rr2, 0.0, 1.0))

    L1 = np.array([-0.42, 0.50, 0.76], dtype=np.float32); L1 /= np.linalg.norm(L1)
    L2 = np.array([0.55, -0.45, 0.70], dtype=np.float32); L2 /= np.linalg.norm(L2)
    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H1 = L1 + V; H1 /= np.linalg.norm(H1)

    ndotl1 = np.clip(xx * L1[0] + yy * L1[1] + zz * L1[2], 0.0, 1.0)
    ndotl2 = np.clip(xx * L2[0] + yy * L2[1] + zz * L2[2], 0.0, 1.0)
    ndoth1 = np.clip(xx * H1[0] + yy * H1[1] + zz * H1[2], 0.0, 1.0)

    if metallic:
        ambient = 0.24
        diffuse = 0.62 * ndotl1 + 0.16 * ndotl2
        spec_broad = 0.34 * (ndoth1 ** 6)
        spec_sharp = 0.92 * (ndoth1 ** 28)
        fresnel = 0.14 * ((1.0 - zz) ** 2.4)
        rgb = base * (ambient + diffuse)[..., None]
        rgb += (0.55 * base + 0.45) * spec_broad[..., None]
        rgb += np.array([1.0, 1.0, 1.0], dtype=np.float32) * spec_sharp[..., None]
        rgb += (0.65 * base + 0.35) * fresnel[..., None]
    else:
        ambient = 0.34
        diffuse = 0.58 * ndotl1 + 0.10 * ndotl2
        spec_sharp = 0.55 * (ndoth1 ** 20)
        rgb = base * (ambient + diffuse)[..., None] + spec_sharp[..., None]

    r_dist = np.sqrt(rr2)
    rim_shade = np.clip((1.0 - r_dist) / 0.10, 0.32, 1.0)
    rgb *= rim_shade[..., None]
    alpha = np.clip((1.0 - r_dist) / 0.035, 0.0, 1.0)
    rgba = np.zeros((size_px, size_px, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0)
    rgba[..., 3] = alpha
    _SPHERE_CACHE[key] = rgba
    return rgba

METALLIC_COLORS = {
    'Si_fix': ('#96A4B2', False),
    'Si_mob': ('#DCA94F', True),
    'M1':     ('#1B6CA8', True),
    'M2':     ('#C93B38', True),
    'H':      ('#EEF2F6', False),
}

def _wrap_pos(atoms, frac_shift=(0.0, 0.0, 0.0)):
    pos = atoms.get_positions().copy()
    cell = atoms.get_cell()
    inv = np.linalg.inv(cell.T)
    frac = (inv @ pos.T).T
    frac[:, 0] = (frac[:, 0] + frac_shift[0]) % 1.0
    frac[:, 1] = (frac[:, 1] + frac_shift[1]) % 1.0
    return (cell.T @ frac.T).T, frac

def _tile_slab(atoms, nx=(-1, 0, 1), ny=(-1, 0, 1)):
    cell = atoms.get_cell().array
    syms = atoms.get_chemical_symbols()
    base_pos, _ = _wrap_pos(atoms)
    all_pos, all_sym, all_z, all_role = [], [], [], []
    m_idxs = [i for i, sym in enumerate(syms) if sym not in ('Si', 'H')]
    m1_i, m2_i = m_idxs[0], m_idxs[1]
    si_z_sorted = sorted(base_pos[[i for i, sym in enumerate(syms) if sym == 'Si'], 2])
    z_split = 0.5 * (si_z_sorted[15] + si_z_sorted[16])
    for ix in nx:
        for iy in ny:
            shift = ix * cell[0] + iy * cell[1]
            for i, sym in enumerate(syms):
                p = base_pos[i] + shift
                all_pos.append(p)
                all_sym.append(sym)
                all_z.append(p[2])
                if i == m1_i:
                    all_role.append('M1')
                elif i == m2_i:
                    all_role.append('M2')
                elif sym == 'Si':
                    all_role.append('Si_mob' if base_pos[i, 2] > z_split else 'Si_fix')
                else:
                    all_role.append('H')
    return np.array(all_pos), all_sym, np.array(all_z), all_role, z_split

def _draw_atoms_and_bonds(ax, pos, roles, x_idx=0, y_idx=1, z_idx=2, xlim=None, ylim=None,
                          bond_cut_si=2.62, bond_cut_m=2.95, bond_cut_h=2.25,
                          radii_map=None, draw_cell=None, alpha_fix=0.68):
    if radii_map is None:
        radii_map = {'Si_fix': 0.40, 'Si_mob': 0.44, 'M1': 0.66, 'M2': 0.66, 'H': 0.31}
    in_box = np.ones(len(pos), dtype=bool)
    if xlim is not None:
        in_box &= (pos[:, x_idx] >= xlim[0] - 2.8) & (pos[:, x_idx] <= xlim[1] + 2.8)
    if ylim is not None:
        in_box &= (pos[:, y_idx] >= ylim[0] - 2.8) & (pos[:, y_idx] <= ylim[1] + 2.8)
    idxs = np.where(in_box)[0]

    segs = []
    for a_i in range(len(idxs)):
        i = idxs[a_i]
        ri = roles[i]
        for b_i in range(a_i + 1, len(idxs)):
            j = idxs[b_i]
            rj = roles[j]
            d = np.linalg.norm(pos[i] - pos[j])
            is_h = (ri == 'H' or rj == 'H')
            is_m = (ri in ('M1', 'M2') or rj in ('M1', 'M2'))
            depth = 0.5 * (pos[i, z_idx] + pos[j, z_idx])
            if is_h:
                if d < bond_cut_h:
                    segs.append((depth, i, j, '#2C343D', '#C9D2DC', 2.4, 0.95))
            elif is_m:
                if d < bond_cut_m and not (ri in ('M1', 'M2') and rj in ('M1', 'M2')):
                    segs.append((depth, i, j, '#49535E', '#B4BEC8', 2.3, 0.88))
                elif ri in ('M1', 'M2') and rj in ('M1', 'M2') and d < 3.15:
                    segs.append((depth, i, j, '#5E3232', '#C28A8A', 2.6, 0.90))
            else:
                if d < bond_cut_si:
                    if ri == 'Si_fix' and rj == 'Si_fix':
                        segs.append((depth, i, j, '#687480', '#B6C1CC', 1.65, 0.62))
                    else:
                        segs.append((depth, i, j, '#7A633A', '#D9BC84', 1.85, 0.78))

    items = [(d, 'bond', (i, j, c_out, c_in, lw, al)) for d, i, j, c_out, c_in, lw, al in segs]
    items += [(pos[i, z_idx], 'atom', i) for i in idxs]
    items.sort(key=lambda t: t[0])

    if draw_cell is not None:
        v1, v2 = draw_cell[0, [x_idx, y_idx]], draw_cell[1, [x_idx, y_idx]]
        o = np.array([0.0, 0.0])
        poly = np.array([o, v1, v1 + v2, v2, o])
        ax.plot(poly[:, 0], poly[:, 1], ls='--', color='#222222', lw=1.0, zorder=2)

    z_step = 3.0
    for rank, (_, kind, payload) in enumerate(items):
        z_cur = z_step + 0.002 * rank
        if kind == 'bond':
            i, j, c_out, c_in, lw, al = payload
            xs = [pos[i, x_idx], pos[j, x_idx]]
            ys = [pos[i, y_idx], pos[j, y_idx]]
            ax.plot(xs, ys, color=c_out, lw=lw, alpha=al, zorder=z_cur, solid_capstyle='round')
            ax.plot(xs, ys, color=c_in, lw=lw * 0.42, alpha=al * 0.85, zorder=z_cur + 0.0005, solid_capstyle='round')
        else:
            i = payload
            r_i = roles[i]
            hex_c, is_met = METALLIC_COLORS[r_i]
            spr = _make_metallic_sphere(hex_c, size_px=96, metallic=is_met)
            rad = radii_map[r_i]
            al = alpha_fix if r_i == 'Si_fix' else 1.0
            ax.imshow(spr, extent=[pos[i, x_idx] - rad, pos[i, x_idx] + rad,
                                   pos[i, y_idx] - rad, pos[i, y_idx] + rad],
                      origin='upper', interpolation='bilinear', alpha=al, zorder=z_cur)

def _load_local_around_h(job_name, r_cut=4.35, z_min=-3.8):
    at_m = ase_read(str(struct_dir / 'raw_H' / job_name / 'CONTCAR'), format='vasp')
    cell_m = at_m.get_cell().array
    syms_m = at_m.get_chemical_symbols()
    h_i = [i for i, sym in enumerate(syms_m) if sym == 'H'][0]
    m_idxs = [i for i, sym in enumerate(syms_m) if sym not in ('Si', 'H')]
    m1_i, m2_i = m_idxs[0], m_idxs[1]
    pos_raw = at_m.get_positions()
    h_ref = pos_raw[h_i].copy()
    p_list, r_list = [], []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            sh = ix * cell_m[0] + iy * cell_m[1]
            for i, sym in enumerate(syms_m):
                p = pos_raw[i] + sh - h_ref
                if np.linalg.norm(p) <= r_cut and p[2] >= z_min:
                    p_list.append(p)
                    if i == h_i:
                        r_list.append('H')
                    elif i == m1_i:
                        r_list.append('M1')
                    elif i == m2_i:
                        r_list.append('M2')
                    else:
                        r_list.append('Si_mob')
    return np.array(p_list), r_list

struct_dir = root / 'structures'
clean_zrnb = ase_read(str(struct_dir / 'raw_clean' / 'Zr_Nb_Si_clean' / 'CONTCAR'), format='vasp')
cell_c = clean_zrnb.get_cell().array
pos_top, sym_top, z_top, role_top, z_split = _tile_slab(clean_zrnb, nx=(-1, 0, 1), ny=(-1, 0, 1))

# Load actual relaxed H positions from the 4 Zr_Nb_Si CONTCARs and wrap into primary cell
site_specs = [
    ('Si_top',  '1', '#2CA02C', '① Si top'),
    ('TM1_top', '2', '#1F77B4', '② M1 top'),
    ('TM2_top', '3', '#D64541', '③ M2 top'),
    ('bridge',  '4', '#9467BD', '④ M1–M2 bridge'),
]
h_sites = []
inv_c = np.linalg.inv(cell_c.T)
for s_key, badge_num, b_col, b_lbl in site_specs:
    at_h = ase_read(str(struct_dir / 'raw_H' / f'Zr_Nb_Si__{s_key}' / 'CONTCAR'), format='vasp')
    h_i = [i for i, sym in enumerate(at_h.get_chemical_symbols()) if sym == 'H'][0]
    hp = at_h.get_positions()[h_i].copy()
    hf = inv_c @ hp
    hf[0] %= 1.0
    hf[1] %= 1.0
    hp_w = cell_c.T @ hf
    h_sites.append((s_key, badge_num, b_col, b_lbl, hp_w))

# Build Figure F0 (new Main Figure 1)
fig = plt.figure(figsize=(7.0, 6.75))
gs_top = fig.add_gridspec(3, 1, height_ratios=[1.28, 1.02, 0.90],
                          left=0.055, right=0.975, top=0.95, bottom=0.055, hspace=0.28)

# --- Panel (a): Top view, Side view, Legend ---
gs_a = gs_top[0].subgridspec(1, 3, width_ratios=[1.38, 1.12, 0.72], wspace=0.06)

ax_top = fig.add_subplot(gs_a[0, 0])
ax_top.set_aspect('equal')
xl_t, yl_t = (-1.1, 12.1), (-1.1, 8.2)
_draw_atoms_and_bonds(ax_top, pos_top, role_top, 0, 1, 2, xlim=xl_t, ylim=yl_t,
                      radii_map={'Si_fix': 0.36, 'Si_mob': 0.42, 'M1': 0.66, 'M2': 0.66, 'H': 0.30},
                      draw_cell=cell_c, alpha_fix=0.58)
for _, badge_num, b_col, _, hp in h_sites:
    ax_top.scatter(hp[0], hp[1], s=145, c=b_col, edgecolors='#FFFFFF', linewidths=1.1, zorder=20)
    ax_top.text(hp[0], hp[1], badge_num, ha='center', va='center', fontsize=8.5, color='#FFFFFF',
                fontweight='normal', zorder=21)
ax_top.set_xlim(*xl_t); ax_top.set_ylim(*yl_t)
ax_top.set_xticks([]); ax_top.set_yticks([])
for sp in ax_top.spines.values():
    sp.set_visible(False)
ax_top.text(0.5, -0.02, 'Top view', transform=ax_top.transAxes, ha='center', va='top', fontsize=10.5)
ax_top.text(-0.08, 1.07, '(a)', transform=ax_top.transAxes, ha='left', va='bottom',
            fontsize=18.0, fontweight='bold', color='#000000')

ax_side = fig.add_subplot(gs_a[0, 1])
ax_side.set_aspect('equal')
pos_s, sym_s, z_s, role_s, _ = _tile_slab(clean_zrnb, nx=(0, 1), ny=(0,))
_keep_s = pos_s[:, 0] <= 12.3
pos_s, role_s = pos_s[_keep_s], [role_s[k] for k in np.where(_keep_s)[0]]
xl_s, yl_s = (-0.8, 15.8), (6.8, 22.8)
_draw_atoms_and_bonds(ax_side, pos_s, role_s, 0, 2, 1, xlim=(-0.8, 12.3), ylim=yl_s,
                      radii_map={'Si_fix': 0.40, 'Si_mob': 0.45, 'M1': 0.68, 'M2': 0.68, 'H': 0.30},
                      alpha_fix=0.72)
# Subtle dividing line between fixed and mobile Si bilayers
ax_side.plot([-0.8, 12.3], [z_split, z_split], color='#444444', ls='--', lw=0.75, alpha=0.8)
ax_side.text(12.8, 16.3, 'Mobile\n16 Si', ha='left', va='center', fontsize=8.0, color='#5A4620')
ax_side.text(12.8, 10.2, 'Fixed\n16 Si', ha='left', va='center', fontsize=8.0, color='#4B5560')
for s_key, badge_num, b_col, _, hp in h_sites:
    dx_b, dy_b = 0.0, 0.0
    if s_key == 'Si_top':
        dy_b = 0.45
    elif s_key == 'TM2_top':
        dy_b = 0.25
    ax_side.scatter(hp[0] + dx_b, hp[2] + dy_b, s=135, c=b_col, edgecolors='#FFFFFF', linewidths=1.0, zorder=20)
    ax_side.text(hp[0] + dx_b, hp[2] + dy_b, badge_num, ha='center', va='center', fontsize=8.2,
                 color='#FFFFFF', fontweight='normal', zorder=21)
ax_side.set_xlim(*xl_s); ax_side.set_ylim(*yl_s)
ax_side.set_xticks([]); ax_side.set_yticks([])
for sp in ax_side.spines.values():
    sp.set_visible(False)
ax_side.text(0.5, -0.02, 'Side view', transform=ax_side.transAxes, ha='center', va='top', fontsize=10.5)

ax_leg = fig.add_subplot(gs_a[0, 2])
ax_leg.set_xlim(0, 1); ax_leg.set_ylim(0, 1)
ax_leg.set_aspect('equal', adjustable='box')
ax_leg.axis('off')
leg_items = [
    ('Si_mob', 0.046, 'Si (mobile)'),
    ('Si_fix', 0.043, 'Si (fixed)'),
    ('M1',     0.053, 'M1 (CN = 2)'),
    ('M2',     0.053, 'M2 (CN = 4)'),
]
y0 = 0.90
for role_k, rad_l, txt in leg_items:
    hc, is_m = METALLIC_COLORS[role_k]
    spr = _make_metallic_sphere(hc, 64, is_m)
    ax_leg.imshow(spr, extent=[0.08 - rad_l, 0.08 + rad_l, y0 - rad_l, y0 + rad_l],
                  origin='upper', interpolation='bilinear', zorder=5)
    ax_leg.text(0.20, y0, txt, va='center', ha='left', fontsize=9.1)
    y0 -= 0.12
y0 -= 0.04
for _, badge_num, b_col, b_lbl, _ in h_sites:
    clean_lbl = b_lbl[2:]
    ax_leg.scatter(0.08, y0, s=115, c=b_col, edgecolors='#FFFFFF', lw=0.8, zorder=5)
    ax_leg.text(0.08, y0, badge_num, ha='center', va='center', fontsize=7.6, color='#FFFFFF', zorder=6)
    ax_leg.text(0.20, y0, clean_lbl, va='center', ha='left', fontsize=9.1)
    y0 -= 0.118

# --- Panel (b): 4-site DFT ΔE heatmap across 9 highlighted systems ---
gs_b = gs_top[1].subgridspec(1, 2, width_ratios=[1.0, 0.026], wspace=0.015)
ax_hm = fig.add_subplot(gs_b[0, 0])
ax_cb = fig.add_subplot(gs_b[0, 1])

rh = r('raw_H')
hm_systems = ['Zr_Nb_Si', 'Zn_Os_Si', 'Zr_Ni_Si', 'Co_Cu_Si', 'Mn_Cu_Si', 'Cu_Ag_Si', 'Zr_Fe_Si', 'Cu_Ce_Si', 'Zn_Pd_Si']
hm_col_lbls = ['Zr–Nb', 'Zn–Os', 'Zr–Ni', 'Co–Cu', 'Mn–Cu', 'Cu–Ag', 'Zr–Fe', 'Cu–Ce*', 'Zn–Pd†']
hm_rows = ['Si_top', 'TM1_top', 'TM2_top', 'bridge']
hm_row_lbls = ['① Si', '② M1', '③ M2', '④ Bridge']
hm_mat = np.zeros((4, len(hm_systems)))
for j, sys_k in enumerate(hm_systems):
    for i, st_k in enumerate(hm_rows):
        row = rh[rh.job == f'{sys_k}__{st_k}']
        hm_mat[i, j] = float(row.dE.iloc[0])

cmap_hm = plt.cm.RdYlBu_r
norm_hm = mpl.colors.TwoSlopeNorm(vmin=-0.40, vcenter=0.05, vmax=0.75)
im = ax_hm.imshow(hm_mat, cmap=cmap_hm, norm=norm_hm, aspect='auto')
for i in range(4):
    for j in range(len(hm_systems)):
        v = hm_mat[i, j]
        txt_col = '#FFFFFF' if (v < -0.24 or v > 0.50) else '#111111'
        s_val = f'{v:+.2f}'.replace('-', '−')
        ax_hm.text(j, i, s_val, ha='center', va='center', fontsize=9.5, color=txt_col, fontweight='normal')
# Outline each column's minimum-energy cell
for j in range(len(hm_systems)):
    i_min = int(np.argmin(hm_mat[:, j]))
    rect = mpatches.Rectangle((j - 0.48, i_min - 0.48), 0.96, 0.96, fill=False,
                              edgecolor='#000000', linewidth=1.8, zorder=10)
    ax_hm.add_patch(rect)

ax_hm.set_xticks(np.arange(len(hm_systems)))
ax_hm.set_xticklabels(hm_col_lbls, fontsize=10.0)
ax_hm.set_yticks(np.arange(4))
ax_hm.set_yticklabels(['Start: Si', 'Start: M1', 'Start: M2', 'Start: Bridge'], fontsize=9.8)
ax_hm.tick_params(length=0)
ax_hm.grid(False)
for x_sep in np.arange(-0.5, len(hm_systems), 1.0):
    ax_hm.axvline(x_sep, color='#FFFFFF', lw=0.8)
for y_sep in np.arange(-0.5, 4, 1.0):
    ax_hm.axhline(y_sep, color='#FFFFFF', lw=0.8)
ax_hm.text(-0.075, 1.05, '(b)', transform=ax_hm.transAxes, ha='left', va='bottom',
           fontsize=18.0, fontweight='bold', color='#000000')
cb = fig.colorbar(im, cax=ax_cb)
cb.set_label('ΔE (eV)', fontsize=11.0)
cb.ax.tick_params(labelsize=9.5)

# --- Panel (c): 4 representative DFT-relaxed active-site close-ups ---
gs_c = gs_top[2].subgridspec(1, 4, wspace=0.06)
motifs = [
    ('Zr_Nb_Si__TM2_top', 'Zr–Nb (M2)', 'd(H–Nb) = 1.79 Å'),
    ('Zn_Os_Si__TM1_top', 'Zn–Os (M1)', 'd(H–Zn) = 1.55 Å'),
    ('Zr_Ni_Si__bridge',  'Zr–Ni (Bridge)', 'H–Ni 1.67, H–Zr 2.07 Å'),
    ('Co_Cu_Si__Si_top',  'Co–Cu (Si)', 'd(H–Si) = 1.51 Å'),
]
for idx_m, (job_m, lbl_m, d_lbl) in enumerate(motifs):
    ax_m = fig.add_subplot(gs_c[0, idx_m])
    ax_m.set_aspect('equal')
    rc_m = 4.95 if 'Zn_Os' in job_m else 4.35
    xl_m = (-4.35, 4.35) if 'Zn_Os' in job_m else (-3.55, 3.55)
    yl_m = (-4.25, 1.85) if 'Zn_Os' in job_m else (-3.65, 1.40)
    p_arr, r_list = _load_local_around_h(job_m, r_cut=rc_m, z_min=-4.0)
    _draw_atoms_and_bonds(ax_m, p_arr, r_list, x_idx=0, y_idx=2, z_idx=1,
                          xlim=(xl_m[0] + 0.05, xl_m[1] - 0.05), ylim=(yl_m[0] + 0.05, yl_m[1] - 0.05),
                          radii_map={'Si_fix': 0.42, 'Si_mob': 0.46, 'M1': 0.68, 'M2': 0.68, 'H': 0.34})
    ax_m.set_xlim(*xl_m)
    ax_m.set_ylim(*yl_m)
    ax_m.set_xticks([]); ax_m.set_yticks([])
    for sp in ax_m.spines.values():
        sp.set_edgecolor('#888888')
        sp.set_linewidth(0.7)
    ax_m.text(0.5, 0.96, lbl_m, transform=ax_m.transAxes, ha='center', va='top', fontsize=9.3, color='#111111')
    ax_m.text(0.5, -0.05, d_lbl, transform=ax_m.transAxes, ha='center', va='top', fontsize=8.6, color='#222222')
    if idx_m == 0:
        ax_m.text(-0.32, 1.07, '(c)', transform=ax_m.transAxes, ha='left', va='bottom',
                  fontsize=18.0, fontweight='bold', color='#000000')

save('F0')

# ---------------------------------------------------------------------------
# F1: Clean-slab electronic structure (n=76)
# ---------------------------------------------------------------------------
desc = r('descriptors')
fig, axes = make_fig(2, 2, (6.8, 5.2))

ax = axes[0, 0]
wf = np.sort(desc.wf_phi_catalytic_eV.values)
idx = np.arange(len(wf))
ax.vlines(idx, 1.0, wf, color='#D0D7DE', lw=0.6, zorder=1)
ax.scatter(idx, wf, c='#56A3D9', s=20, edgecolors='#1A4E73', linewidths=0.35, zorder=3, label='Library (n=76)')
ax.axhline(np.median(wf), color=PURPLE, ls='--', lw=1.2, label=f'Median: {np.median(wf):.2f} eV')
ax.set_ylim(1.2, 5.7)
ax.set_xlim(-2, 77)
ax.set_xlabel('Catalyst Index')
ax.set_ylabel('Work Function Φ (eV)')
ax.legend(loc='lower right', fontsize=8.8)
panel(ax, 'a')

ax = axes[0, 1]
dc = np.sort(desc.dc.dropna().values)
idx = np.arange(len(dc))
ax.vlines(idx, 0.0, dc, color='#D0D7DE', lw=0.6, zorder=1)
ax.scatter(idx, dc, c='#56A3D9', s=20, edgecolors='#1A4E73', linewidths=0.35, zorder=3, label=f'Library (n={len(dc)})')
ax.axhline(np.mean(dc), color=ORANGE, ls='--', lw=1.2, label=f'Mean: {np.mean(dc):.3f} eV')
ax.axhline(0.0, color='#333333', lw=0.75)
ax.set_xlim(-2, 77)
ax.set_xlabel('Catalyst Index')
ax.set_ylabel(r'Mean $d$-Band Center (eV)')
ax.legend(loc='lower right', fontsize=8.8)
panel(ax, 'b')

ax = axes[1, 0]
sc_b = ax.scatter(desc.bader_tm1_net_charge_e, desc.bader_tm2_net_charge_e,
                  c=desc.mag_clean_muB.abs(), cmap='viridis', s=26, edgecolors='#222222', linewidths=0.3)
ax.axhline(0, color='#777777', ls='--', lw=0.7)
ax.axvline(0, color='#777777', ls='--', lw=0.7)
cb = plt.colorbar(sc_b, ax=ax, pad=0.02, aspect=20)
cb.set_label(r'$|M_{\mathrm{tot}}|$ ($\mu_B$)', fontsize=11.0)
cb.ax.tick_params(labelsize=10.0)
ax.set_xlabel('Bader M1 (e)')
ax.set_ylabel('Bader M2 (e)')
panel(ax, 'c')

ax = axes[1, 1]
mg = np.sort(desc.mag_clean_muB.abs().values)
idx = np.arange(len(mg))
ax.vlines(idx, 0.0, mg, color='#D0D7DE', lw=0.6, zorder=1)
ax.scatter(idx, mg, c='#45C47C', s=20, edgecolors='#195C36', linewidths=0.35, zorder=3, label='Library (n=76)')
ax.axhline(np.mean(mg), color='#8C5A2B', ls='--', lw=1.2, label=f'Mean: {np.mean(mg):.2f} μB')
ax.set_ylim(-0.2, 5.9)
ax.set_xlim(-2, 77)
ax.set_xlabel('Catalyst Index')
ax.set_ylabel(r'$|M_{\mathrm{tot}}|$ ($\mu_B$)')
ax.legend(loc='upper left', fontsize=8.8)
panel(ax, 'd')
save('F1')

# ---------------------------------------------------------------------------
# F2: Multisite H adsorption landscape (split 76-bar chart for large readable labels)
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(7.0, 6.75), layout='constrained')
fig.get_layout_engine().set(w_pad=0.03, h_pad=0.025, wspace=0.02, hspace=0.03)
gs = fig.add_gridspec(3, 2, height_ratios=[1.12, 0.96, 0.96])

ax = fig.add_subplot(gs[0, 0])
g_grid = np.linspace(-3.0, 1.0, 400)
ax.plot(g_grid, -8.45 * np.abs(g_grid), '--', color='#1b365d', lw=1.3, label='α=0.5')
ax.plot(g_grid, -16.90 * np.abs(g_grid), ':', color='#555555', lw=1.2, label='α=1.0')
ax.axvspan(-0.10, 0.10, color='#A8E6A3', alpha=0.20, label='±0.10 eV')
ax.axvspan(-0.026, 0.026, color=GREEN, alpha=0.28, label='±0.026 eV')
ret_mask = (M.combined.abs() <= 0.10) & (M.system != 'Cu_Ce_Si')
ce_mask = M.system == 'Cu_Ce_Si'
oth_mask = ~(ret_mask | ce_mask)
ax.scatter(M.combined[oth_mask], -8.45 * np.abs(M.combined[oth_mask]), c='#56A3D9', s=22, edgecolors='#1A4E73', linewidths=0.3, label='Other (68)')
ax.scatter(M.combined[ret_mask], -8.45 * np.abs(M.combined[ret_mask]), c=GREEN, s=38, edgecolors='#111111', linewidths=0.4, zorder=5, label='Retained (7)')
ax.scatter(M.combined[ce_mask], -8.45 * np.abs(M.combined[ce_mask]), c=ORANGE, s=48, marker='D', edgecolors='#111111', linewidths=0.5, zorder=6, label='Cu–Ce (1)')
ax.set_xlim(-3.05, 1.05)
ax.set_ylim(-29, 2.5)
ax.set_xlabel('Minimum ΔG* (eV)')
ax.set_ylabel(r'$\log_{10}(i_0 / i_0^{\max})$')
ax.legend(loc='lower left', fontsize=8.0)
panel(ax, 'a')

ax = fig.add_subplot(gs[0, 1])
order = ['Si_top', 'TM1_top', 'TM2_top', 'bridge']
olabels = ['Si', 'M1', 'M2', 'Bridge']
init_c = [int((M.intended_start == k).sum()) for k in order]
fin_c = [int((M.final_motif == k).sum()) for k in order]
xo = np.arange(4)
bw = 0.37
bi = ax.bar(xo - bw / 2, init_c, bw, color='#56A3D9', edgecolor='#222222', linewidth=0.45, label='Initial')
bf = ax.bar(xo + bw / 2, fin_c, bw, color='#1B4168', edgecolor='#222222', linewidth=0.45, label='Final')
for bars in (bi, bf):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f'{int(h)}', ha='center', va='bottom', fontsize=10.4)
ax.set_xticks(xo)
ax.set_xticklabels(olabels, fontsize=11.0)
ax.set_ylim(0, 56)
ax.set_ylabel('Systems (/76)')
ax.legend(loc='upper right', fontsize=9.0)
panel(ax, 'b')

M_f2 = M.copy()
v12_zpe_updates = {
    'Mg_Ni_Si': -0.1604,
    'Pd_Cu_Si': -0.1968,
    'Zr_Cu_Si': -0.2718,
    'Co_Ni_Si': -0.2085,
    'Co_Cr_Si': -0.1881,
}
for _sys_k, _dg_new in v12_zpe_updates.items():
    M_f2.loc[M_f2['system'] == _sys_k, 'combined'] = _dg_new
    M_f2.loc[M_f2['system'] == _sys_k, 'with_follow'] = _dg_new
ms = M_f2.sort_values('combined').reset_index(drop=True)
colors_76 = []
n_vib_out = 0
n_ret7 = 0
n_ce = 0
n_off = 0
for row in ms.itertuples():
    if row.system == 'Cu_Ce_Si':
        colors_76.append(ORANGE); n_ce += 1
    elif pd.notna(row.with_follow) and abs(row.combined) <= 0.10:
        colors_76.append(GREEN); n_ret7 += 1
    elif pd.notna(row.with_follow):
        colors_76.append('#2B4C7E'); n_vib_out += 1
    else:
        colors_76.append('#B8BFC6'); n_off += 1

handles = [
    mpatches.Patch(facecolor='#2B4C7E', edgecolor='#444444', linewidth=0.4, label=f'Vib. outside ({n_vib_out})'),
    mpatches.Patch(facecolor=GREEN, edgecolor='#444444', linewidth=0.4, label=f'Retained ({n_ret7})'),
    mpatches.Patch(facecolor=ORANGE, edgecolor='#444444', linewidth=0.4, label=f'Cu–Ce excl. ({n_ce})'),
    mpatches.Patch(facecolor='#B8BFC6', edgecolor='#444444', linewidth=0.4, label=f'+0.24 offset ({n_off})'),
]

for row_idx, slc, add_panel in [(1, slice(0, 38), True), (2, slice(38, 76), False)]:
    ax = fig.add_subplot(gs[row_idx, :])
    sub = ms.iloc[slc]
    cols_sub = colors_76[slc]
    xr_sub = np.arange(len(sub))
    ax.axhspan(-0.10, 0.10, color=GREEN, alpha=0.14)
    ax.bar(xr_sub, sub.combined, color=cols_sub, edgecolor='#444444', linewidth=0.25, width=0.76)
    ax.axhline(0, color='#222222', lw=0.7)
    ax.set_xticks(xr_sub)
    ax.set_xticklabels([lab(k) for k in sub.system], rotation=90, fontsize=9.2, fontweight='normal')
    ax.set_xlim(-0.7, len(sub) - 0.3)
    ax.set_ylabel('ΔG* (eV)')
    if add_panel:
        ax.set_ylim(-3.55, 0.15)
        ax.legend(handles=handles, loc='lower right', fontsize=9.0, ncol=2)
        panel(ax, 'c')
    else:
        ax.set_ylim(-0.50, 0.65)
save('F2')

# ---------------------------------------------------------------------------
# F3: Stability, bulk vs pairing, convergence controls, 1H/2H controls
# ---------------------------------------------------------------------------
t7 = r('table7_convergence_and_spin_term_controls')
fig, axes = make_fig(2, 2, (6.9, 5.3))

ax = axes[0, 0]
ax.axhspan(-0.10, 0.10, color=GREEN, alpha=0.13, label='±0.10 eV')
ax.axvline(0.0, color='#222222', ls='--', lw=0.9)
for k in keys9:
    ef = st.loc[k, 'Ef']
    dg = ss_idx.loc[k, 'dG_min']
    if k == 'Cu_Ce_Si':
        col, mk, sz = ORANGE, 'D', 50
    elif k == 'Zn_Pd_Si':
        col, mk, sz = PURPLE, 's', 46
    elif ef > 0:
        col, mk, sz = RED, 'o', 42
    else:
        col, mk, sz = GREEN, 'o', 42
    ax.scatter(ef, dg, c=col, marker=mk, s=sz, edgecolors='#111111', linewidths=0.45, zorder=5)
    dx, dy = 0.06, 0.010
    if k == 'Cu_Ag_Si':
        dx, dy = -0.58, -0.022
    elif k == 'Zn_Pd_Si':
        dx, dy = -0.52, 0.020
    elif k == 'Co_Cu_Si':
        dx, dy = -0.52, 0.014
    elif k == 'Zr_Nb_Si':
        dx, dy = 0.06, 0.011
    elif k == 'Cu_Ce_Si':
        dx, dy = 0.07, -0.015
    elif k == 'Zn_Os_Si':
        dx, dy = -0.44, 0.019
    elif k == 'Zr_Ni_Si':
        dx, dy = 0.06, 0.013
    ax.text(ef + dx, dg + dy, lab(k) + ('*' if k == 'Cu_Ce_Si' else ''), fontsize=8.2)
ax.set_xlim(-2.05, 1.48)
ax.set_ylim(-0.135, 0.145)
ax.set_xlabel(r'$E_{\mathrm{form}}$ (eV/pair)')
ax.set_ylabel('Minimum ΔG* (eV)')
leg_5a = [
    mpl.lines.Line2D([], [], marker='o', ls='', mfc=GREEN, mec='#111111', mew=0.45, ms=6.2, label=r'$E_{\mathrm{form}} \leq 0$'),
    mpl.lines.Line2D([], [], marker='o', ls='', mfc=RED, mec='#111111', mew=0.45, ms=6.2, label=r'$E_{\mathrm{form}} > 0$'),
    mpl.lines.Line2D([], [], marker='D', ls='', mfc=ORANGE, mec='#111111', mew=0.45, ms=6.0, label='Cu–Ce*'),
    mpl.lines.Line2D([], [], marker='s', ls='', mfc=PURPLE, mec='#111111', mew=0.45, ms=6.0, label='Zn–Pd†'),
]
ax.legend(handles=leg_5a, loc='upper right', fontsize=7.6, ncol=1, handletextpad=0.28, borderpad=0.28)
panel(ax, 'a')

ax = axes[0, 1]
yp = np.arange(len(keys9))
ax.axvline(0.0, color='#222222', lw=0.75)
ax.barh(yp - 0.19, [st.loc[k, 'Ef'] for k in keys9], 0.36, color=TEAL, edgecolor='#222222', linewidth=0.35, label=r'$E_{\mathrm{form}}$')
ax.barh(yp + 0.19, [st.loc[k, 'pair'] for k in keys9], 0.36, color=ORANGE, edgecolor='#222222', linewidth=0.35, label=r'$\Delta E_{\mathrm{pair}}$')
ax.set_yticks(yp)
ax.set_yticklabels([lab(k) for k in keys9], fontsize=9.6)
ax.set_ylim(8.7, -1.7)
ax.set_xlabel('Energy (eV/pair)')
ax.legend(loc='upper right', ncol=2, fontsize=8.4)
panel(ax, 'b')

ax = axes[1, 0]
t7_map = dict(zip(t7['check_id'], t7['shift_vs_baseline_eV']))
names_t7 = [
    '500 (Mn–Cu)', '500 (Zr–Nb)', '4×4 (Mn–Cu)', '4×4 (Zr–Nb)',
    '3×3 (Zr–Nb)', 'Tight (Zr–Nb)', 'AFM (Co–Cu)',
    'NM (Zr–Nb)', 'Top H (Zr–Nb)', '6×6* (Zr–Nb)',
    '4×4 (Zr–Ni)', '4×4 (Co–Cu)', '4×4 (Zn–Os)', '3×3 (Zr–Ni)',
    '4×4 (Cu–Ag)', '4×4 (Zr–Fe)', '4×4 (Zn–Pd†)',
    'Bot H§ (Zr–Nb)',
]
vals_t7 = [
    t7_map['conv_e500_Mn_Cu_Si'], t7_map['conv_e500_Zr_Nb_Si'],
    t7_map['conv_k441_Mn_Cu_Si'], t7_map['conv_k441_Zr_Nb_Si'],
    t7_map['conv_sc3x3_Zr_Nb_Si'], t7_map['conv_f001_Zr_Nb_Si'],
    t7_map['spin_AFM_Co_Cu_Si_1H'], t7_map['spin_ISPIN1_Zr_Nb_Si_1H'],
    t7_map['termH_Zr_Nb_Si_1H'], t7_map['P1_Zr_Nb_Si_k661'],
    t7_map['P1_Zr_Ni_Si_k441'], t7_map['P1_Co_Cu_Si_k441'],
    t7_map['P1_Zn_Os_Si_k441'], t7_map['P1_Zr_Ni_Si_sc3x3'],
    t7_map['k441_Cu_Ag_Si'], t7_map['k441_Zr_Fe_Si'], t7_map['k441_Zn_Pd_Si'],
    t7_map['termH_bot_Zr_Nb_Si_1H'],
]
yc = np.arange(len(vals_t7))
ax.axvspan(-0.05, 0.05, color=GREEN, alpha=0.14, label='±0.05 eV')
ax.axvline(0.0, color='#222222', lw=0.75)
cols_c = [RED if abs(v) > 0.15 else (ORANGE if abs(v) > 0.05 else GREEN) for v in vals_t7]
ax.barh(yc, vals_t7, color=cols_c, edgecolor='#222222', linewidth=0.35, height=0.68)
ax.set_yticks(yc)
ax.set_yticklabels(names_t7, fontsize=6.9)
ax.invert_yaxis()
ax.set_xlim(-0.29, 0.25)
ax.set_xlabel('ΔE Shift (eV)')
ax.legend(loc='lower right', fontsize=8.2)
panel(ax, 'c')

ax = axes[1, 1]
ctrl5 = ['Zr_V_Si', 'Mn_Cu_Si', 'Zn_Co_Si', 'Fe_Pd_Si', 'Cr_Co_Si']
xc5 = np.arange(len(ctrl5))
bw = 0.26
d1h = [m_idx.loc[k, 'combined'] for k in ctrl5]
d2m = [cov[cov.job.str.contains(k + '_2H_altM')].dG.mean() for k in ctrl5]
d2s = [cov[cov.job.str.contains(k + '_2H_Si')].dG.mean() if len(cov[cov.job.str.contains(k + '_2H_Si')]) else np.nan for k in ctrl5]
ax.axhline(0.0, color='#222222', lw=0.75)
ax.bar(xc5 - bw, d1h, bw, color=BLUE, edgecolor='#222222', linewidth=0.4, label='1H')
ax.bar(xc5, d2m, bw, color=ORANGE, edgecolor='#222222', linewidth=0.4, label='2H M')
ax.bar(xc5 + bw, [0 if np.isnan(v) else v for v in d2s], bw, color=PURPLE, edgecolor='#222222', linewidth=0.4, label='2H Si')
ax.text(xc5[0] + bw + 0.03, -0.09, 'N/A', ha='center', va='top', fontsize=7.4, color=RED, rotation=0)
ax.set_xticks(xc5)
ax.set_xticklabels([lab(k) for k in ctrl5], fontsize=8.8, rotation=15)
ax.set_ylabel('Diff. ΔG (eV)')
ax.set_ylim(min(min(d1h) - 0.10, -0.58), 1.15)
ax.legend(loc='upper left', fontsize=8.4)
panel(ax, 'd')
save('F3')

# ---------------------------------------------------------------------------
# F4: SAC baselines, regioisomer swaps, finalist 2H, U_diss
# ---------------------------------------------------------------------------
sac = r('single_atom_sources')
sw = r('swap').copy()
sw.loc[sw['reverse'] == 'Co_Cr_Si', 'reversed'] = -0.1881
sw.loc[sw['reverse'] == 'Co_Cr_Si', 'proxy'] = False
fig, axes = make_fig(2, 2, (6.9, 5.3))

ax = axes[0, 0]
def get_sac(el, reg):
    sub = sac[(sac.atom == el) & (sac.registry == reg)]
    return float(sub.dG_H_eV.iloc[0]) if len(sub) else np.nan
xr = np.arange(len(ret7))
bw = 0.26
ax.axhspan(-0.10, 0.10, color=GREEN, alpha=0.14, label='±0.10')
ax.axhline(-0.550, color=RED, ls='--', lw=0.95, label='Bare Si')
ax.bar(xr - bw, [get_sac(k.split('_')[0], 'S1') for k in ret7], bw, color='#56A3D9', edgecolor='#222222', linewidth=0.4, label='M1')
ax.bar(xr, [get_sac(k.split('_')[1], 'S2') for k in ret7], bw, color=ORANGE, edgecolor='#222222', linewidth=0.4, label='M2')
ax.bar(xr + bw, [m_idx.loc[k, 'combined'] for k in ret7], bw, color=GREEN, edgecolor='#222222', linewidth=0.4, label='DAC')
ax.axhline(0.0, color='#222222', lw=0.65)
ax.set_xticks(xr)
ax.set_xticklabels([lab(k) for k in ret7], fontsize=8.4, rotation=28)
ax.set_ylabel('ΔG* (eV)')
ax.legend(loc='lower right', fontsize=7.9, ncol=2, columnspacing=0.5)
panel(ax, 'a')

ax = axes[0, 1]
ysw = np.arange(len(sw))
ax.axvspan(-0.10, 0.10, color=GREEN, alpha=0.14)
ax.axvline(0.0, color='#222222', lw=0.7)
for i, row in sw.iterrows():
    ax.plot([row.forward, row.reversed], [i, i], color='#777777', lw=1.1, zorder=2)
ax.scatter(sw.forward, ysw, c=BLUE, s=30, edgecolors='#111111', linewidths=0.4, zorder=4, label='Forward')
m_corr = ~sw.proxy
ax.scatter(sw.reversed[m_corr], ysw[m_corr], c=RED, marker='s', s=30, edgecolors='#111111', linewidths=0.4, zorder=4, label='Swap (vib.)')
ax.scatter(sw.reversed[sw.proxy], ysw[sw.proxy], c=ORANGE, marker='x', s=36, linewidths=1.4, zorder=4, label='Swap (+0.24)')
ax.set_yticks(ysw)
ax.set_yticklabels([lab(k) for k in sw.reverse], fontsize=9.2)
ax.invert_yaxis()
ax.set_xlabel('First-H ΔG* (eV)')
ax.legend(loc='lower left', fontsize=7.9)
panel(ax, 'b')

ax = axes[1, 0]
fin6 = ['Zr_Nb_Si', 'Zn_Os_Si', 'Zr_Ni_Si', 'Co_Cu_Si', 'Cu_Ag_Si', 'Zr_Fe_Si']
xf6 = np.arange(len(fin6))
ax.axhspan(-0.10, 0.10, color=GREEN, alpha=0.14)
ax.axhline(0.0, color='#222222', lw=0.7)
ax.bar(xf6 - bw, [m_idx.loc[k, 'combined'] for k in fin6], bw, color=BLUE, edgecolor='#222222', linewidth=0.4, label='1H')
ax.bar(xf6, [cov[cov.job.str.contains(k + '_2H_altM')].dG.mean() for k in fin6], bw, color=ORANGE, edgecolor='#222222', linewidth=0.4, label='2H M')
ax.bar(xf6 + bw, [cov[cov.job.str.contains(k + '_2H_Si')].dG.mean() for k in fin6], bw, color=PURPLE, edgecolor='#222222', linewidth=0.4, label='2H Si')
ax.set_xticks(xf6)
ax.set_xticklabels([lab(k) for k in fin6], fontsize=8.8, rotation=22)
ax.set_ylabel('Diff. ΔG (eV)')
ax.legend(loc='upper right', fontsize=8.4)
panel(ax, 'c')

ax = axes[1, 1]
ax.axhline(0.0, color='#222222', ls='--', lw=0.9)
ax.axvline(0.0, color='#222222', ls='--', lw=0.9)
ax.fill_between([0, 1.0], 0, 1.6, color=GREEN, alpha=0.11)
ax.fill_between([-1.8, 0], -2.8, 0, color=RED, alpha=0.06)
sub_st = st.loc[keys9]
sc_u = ax.scatter(sub_st.U1, sub_st.U2, c=sub_st.Ef, cmap='RdYlGn_r', vmin=-1.7, vmax=1.0,
                  s=54, edgecolors='#111111', linewidths=0.5, zorder=5)
cb = plt.colorbar(sc_u, ax=ax, pad=0.02, aspect=20)
cb.set_label(r'$E_{\mathrm{form}}$ (eV)', fontsize=10.6)
cb.ax.tick_params(labelsize=9.6)
for k, row in sub_st.iterrows():
    offsets = {
        'Cu_Ce_Si': (-0.58, 0.25),
        'Zn_Pd_Si': (-0.42, 0.20),
        'Zr_Nb_Si': (0.14, -0.35),
        'Zr_Fe_Si': (0.16, -0.10),
        'Mn_Cu_Si': (-0.18, 0.36),
        'Zn_Os_Si': (0.16, -0.22),
        'Co_Cu_Si': (0.10, 0.28),
        'Zr_Ni_Si': (-0.64, -0.18),
        'Cu_Ag_Si': (0.08, -0.36),
    }
    dx, dy = offsets.get(k, (0.06, 0.12))
    ax.annotate(
        lab(k) + ('†' if k == 'Zn_Pd_Si' else ('*' if k == 'Cu_Ce_Si' else '')),
        xy=(row.U1, row.U2), xytext=(row.U1 + dx, row.U2 + dy),
        fontsize=7.8, color='#111111',
        arrowprops=dict(arrowstyle='-', lw=0.80, color='#333333', shrinkA=1, shrinkB=4),
        zorder=6,
    )
ax.text(0.05, 1.00, '>0 V', fontsize=8.6, color='#145A32')
ax.text(-1.68, -2.42, '<0 V', fontsize=8.6, color='#78281F')
ax.set_xlim(-1.78, 0.80)
ax.set_ylim(-2.68, 1.56)
ax.set_xlabel(r'$U_1$ (V vs SHE)')
ax.set_ylabel(r'$U_2$ (V vs SHE)')
panel(ax, 'd')
save('F4')

# ---------------------------------------------------------------------------
# F7: Restored n=15 (60 starts) ML Benchmark
# ---------------------------------------------------------------------------
sc = r('scores')
cp = r('corrected_predictions')
fig, axes = make_fig(2, 2, (6.9, 5.3))

ax = axes[0, 0]
mkeys = ['Raw_MACE_omat_pbe', 'Raw_MultiArch_3Mean', 'Delta_Ridge', 'Delta_GPR_Matern', 'Delta_SVR_RBF', 'Delta_ExtraTrees', 'Pairwise_Rank_ET']
mnames = ['MACE', '3-Pot', 'Δ-Rdg', 'Δ-GPR', 'Δ-SVR', 'Δ-ET', 'P-ET']
sc60 = sc[sc.n == 60].set_index('model').loc[mkeys]
xm = np.arange(len(mkeys))
bw = 0.37
bars_r2 = ax.bar(xm - bw / 2, sc60.R2, bw, color=BLUE, edgecolor='#222222', linewidth=0.4, label='R²')
ax.set_ylabel('R² (60)', color=BLUE)
ax.tick_params(axis='y', labelcolor=BLUE)
ax.set_ylim(0.0, 0.90)
ax.set_xticks(xm)
ax.set_xticklabels(mnames, fontsize=8.4, rotation=26)
for bar, v in zip(bars_r2, sc60.R2):
    ax.text(bar.get_x() + bar.get_width() / 2, max(v, 0.0) + 0.020, f'{v:.2f}', ha='center', va='bottom', fontsize=5.8, color=BLUE, rotation=90)
ax2 = ax.twinx()
ax2.spines['right'].set_visible(True)
ax2.tick_params(direction='in', labelsize=10.6)
bars_mae = ax2.bar(xm + bw / 2, sc60.MAE, bw, color=ORANGE, edgecolor='#222222', linewidth=0.4, label='MAE')
ax2.set_ylabel('MAE (eV)', color=ORANGE)
ax2.tick_params(axis='y', labelcolor=ORANGE)
ax2.set_ylim(0.0, 0.50)
for bar, v in zip(bars_mae, sc60.MAE):
    ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f'{v:.2f}', ha='center', va='bottom', fontsize=5.8, color='#B85400', rotation=90)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc='upper left', ncol=2, fontsize=8.2)
panel(ax, 'a')

ax = axes[0, 1]
sc44 = sc[sc.n == 44].set_index('model').loc[mkeys]
b_names = ['Elem'] + mnames
b_n15 = [11] + sc60.near.astype(int).tolist()
b_n11 = [7] + sc44.near.astype(int).tolist()
xb = np.arange(len(b_names))
b15 = ax.bar(xb - bw / 2, [v / 15 * 100 for v in b_n15], bw, color=TEAL, edgecolor='#222222', linewidth=0.4, label='Set 1+2 (n=15)')
b11 = ax.bar(xb + bw / 2, [v / 11 * 100 for v in b_n11], bw, color=PURPLE, edgecolor='#222222', linewidth=0.4, label='Set 2 (n=11)')
for bar, cnt in zip(b15, b_n15):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f'{cnt}', ha='center', va='bottom', fontsize=6.4, color='#005A5A')
for bar, cnt in zip(b11, b_n11):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f'{cnt}', ha='center', va='bottom', fontsize=6.4, color='#5B2C6F')
ax.set_xticks(xb)
ax.set_xticklabels(b_names, fontsize=7.8, rotation=28)
ax.set_ylim(0, 118)
ax.set_ylabel('Top-2 Near (%)')
ax.legend(loc='upper right', ncol=2, fontsize=7.5, columnspacing=0.5, handlelength=1.1)
panel(ax, 'b')

ax = axes[1, 0]
lims = [-1.85, 1.15]
ax.plot(lims, lims, 'k--', lw=1.0, label='y = x')
ax.fill_between(lims, [v - 0.25 for v in lims], [v + 0.25 for v in lims], color=GREEN, alpha=0.12, label='±0.25 eV')
b1_cp = cp[cp.batch == 'Batch1']
b2_cp = cp[cp.batch == 'Batch2']
ax.scatter(b1_cp.dE_H_eV, b1_cp.dE_omat, c=ORANGE, s=22, marker='^', alpha=0.65, edgecolors='#222222', linewidths=0.25, label='MACE V1')
ax.scatter(b2_cp.dE_H_eV, b2_cp.dE_omat, c=SLATE, s=22, marker='o', alpha=0.58, edgecolors='#222222', linewidths=0.25, label='MACE V2')
ax.scatter(b1_cp.dE_H_eV, b1_cp.Delta_ExtraTrees, c=RED, s=26, marker='s', edgecolors='#222222', linewidths=0.3, label='Δ-ET V1')
ax.scatter(b2_cp.dE_H_eV, b2_cp.Delta_ExtraTrees, c=TEAL, s=26, marker='D', edgecolors='#222222', linewidths=0.3, label='Δ-ET V2')
ax.text(0.97, 0.04, 'MACE: R²=0.47, MAE=0.33\nΔ-ET: R²=0.62, MAE=0.26',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=7.6,
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#BBBBBB', alpha=0.93))
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel('DFT ΔE (eV)')
ax.set_ylabel('Pred. ΔE (eV)')
ax.legend(loc='upper left', fontsize=7.4, ncol=2, columnspacing=0.4, handletextpad=0.2)
panel(ax, 'c')

ax = axes[1, 1]
sys_mae = cp.groupby('system').apply(
    lambda g: pd.Series({
        'mace': np.mean(np.abs(g.dE_omat - g.dE_H_eV)),
        'et': np.mean(np.abs(g.Delta_ExtraTrees - g.dE_H_eV)),
    }),
    include_groups=False,
).sort_values('mace', ascending=True)
ys = np.arange(len(sys_mae))
ax.barh(ys - 0.19, sys_mae.mace, 0.36, color=SLATE, edgecolor='#222222', linewidth=0.3, label='MACE')
ax.barh(ys + 0.19, sys_mae.et, 0.36, color=TEAL, edgecolor='#222222', linewidth=0.3, label='Δ-ET')
ax.set_yticks(ys)
ax.set_yticklabels([lab(k) for k in sys_mae.index], fontsize=8.4)
ax.set_xlabel('Per-System MAE (eV)')
ax.legend(loc='lower right', fontsize=8.6)
panel(ax, 'd')
save('F7')

# ---------------------------------------------------------------------------
# F8: Two-start recovery, cutoff sensitivity, misses, DFT cost reduction
# ---------------------------------------------------------------------------
pol = r('policies').set_index(['group', 'method'])
cut = r('cutoffs')
iv = r('intervals')
fig, axes = make_fig(2, 2, (6.9, 5.3))

ax = axes[0, 0]
methods = [
    ('dE_omat', 'MACE'), ('dE_chgnet', 'CHG'), ('dE_m3gnet', 'M3G'),
    ('dE_mean3', '3-Pot'), ('diverse', 'Geom.'),
    ('Si_top+TM1_top', 'Si+M1'), ('Si_top+TM2_top', 'Si+M2*'),
]
x = np.arange(len(methods))
w = 0.27
core_exact = [pol.loc[('Core', k), 'exact'] / 76 * 100 for k, _ in methods]
core_near = [pol.loc[('Core', k), 'near'] / 76 * 100 for k, _ in methods]
b2_near = [pol.loc[('B2', k), 'near'] / 11 * 100 for k, _ in methods]
b1 = ax.bar(x - w, core_exact, w, color=SLATE, edgecolor='#222222', linewidth=0.4, label='Exact')
b2 = ax.bar(x, core_near, w, color=TEAL, edgecolor='#222222', linewidth=0.4, label='Core ≤.05')
b3 = ax.bar(x + w, b2_near, w, color=ORANGE, edgecolor='#222222', linewidth=0.4, label='V2 ≤.05')
ax.axhline(90.0, color=RED, ls='--', lw=0.85, alpha=0.75)
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f'{h:.0f}', ha='center', va='bottom', fontsize=6.7)
ax.set_xticks(x)
ax.set_xticklabels([n for _, n in methods], fontsize=8.4, rotation=26)
ax.set_ylim(0, 118)
ax.set_ylabel('Recovery (%)')
ax.legend(loc='upper center', ncol=3, fontsize=7.0, handlelength=1.0, columnspacing=0.45, frameon=True)
panel(ax, 'a')

ax = axes[0, 1]
# d12 basin-distance histogram for 76 core + 11 Validation Set 2 systems
d12_core = s[s.batch == 'Bench304']['d12'].dropna().values
d12_b2 = s[s.batch == 'Batch2']['d12'].dropna().values
bins_d = np.linspace(0.0, 4.7, 20)
ax.axvspan(0.446, 1.00, color=GREEN, alpha=0.14, label='Empty gap (0.45–1.0 Å)')
ax.hist([d12_core, d12_b2], bins=bins_d, stacked=True, color=[BLUE, ORANGE],
        edgecolor='#222222', linewidth=0.4, label=['Core (n=76)', 'Val. 2 (n=11)'])
ax.axvline(0.50, color=RED, ls='--', lw=1.4, label='0.50 Å cutoff')
ax.set_xlim(-0.05, 4.75)
ax.set_ylim(0, 27)
ax.set_xlabel(r'Rank 1–2 Displacement $d_{12}$ (Å)')
ax.set_ylabel('Systems')
ax.legend(loc='upper right', fontsize=7.5, handlelength=1.1)
panel(ax, 'b')

ax = axes[1, 0]
misses = s[s.diverse > 0.05].sort_values('diverse', ascending=True)
colors = [ORANGE if b == 'Batch2' else (RED if g >= 0.20 else GOLD) for b, g in zip(misses.batch, misses.diverse)]
bars = ax.barh([lab(k) + ('*' if b == 'Batch2' else '') for k, b in zip(misses.system, misses.batch)],
               misses.diverse, color=colors, edgecolor='#222222', linewidth=0.4, height=0.64)
ax.axvline(0.05, color=GREEN, ls='--', lw=0.95)
ax.axvline(0.20, color=RED, ls=':', lw=0.95)
for bar, v in zip(bars, misses.diverse):
    ax.text(v + 0.025, bar.get_y() + bar.get_height() / 2, f'{v:.3f}', va='center', fontsize=8.2)
ax.set_xlim(0, 1.70)
ax.tick_params(axis='y', labelsize=8.8)
ax.set_xlabel('Missed Min. (eV)')
p_core = mpatches.Patch(facecolor=GOLD, edgecolor='#222222', linewidth=0.4, label='Core <0.20')
p_big = mpatches.Patch(facecolor=RED, edgecolor='#222222', linewidth=0.4, label='Core ≥0.20')
p_b2 = mpatches.Patch(facecolor=ORANGE, edgecolor='#222222', linewidth=0.4, label='Val. Set 2*')
ax.legend(handles=[p_core, p_big, p_b2], loc='lower right', fontsize=7.9)
panel(ax, 'c')

ax = axes[1, 1]
r0 = sl[sl.proxy_window == 0.0].iloc[0]
r15 = sl[np.isclose(sl.proxy_window, 0.15)].iloc[0]
labels_d = ['S1: H runs', 'S1: SCF', 'S1: Time', '±.15: H runs', '±.15: SCF', '±.15: Time', '±.15: All', '±.15: All t']
vals_d = [
    r0.fraction_saved * 100, r0.scf_saved * 100, r0.elapsed_saved * 100,
    r15.fraction_saved * 100, r15.scf_saved * 100, r15.elapsed_saved * 100,
    r15.with_clean_saved * 100, r15.elapsed_incl_clean_saved * 100,
]
cols_d = [BLUE, BLUE, BLUE, TEAL, TEAL, TEAL, GREEN, GREEN]
bars = ax.barh(labels_d[::-1], vals_d[::-1], color=cols_d[::-1], edgecolor='#222222', linewidth=0.4, height=0.66)
for bar, v in zip(bars, vals_d[::-1]):
    ax.text(v + 0.9, bar.get_y() + bar.get_height() / 2, f'{v:.1f}%', va='center', fontsize=8.6)
ax.set_xlim(0, 74)
ax.tick_params(axis='y', labelsize=8.8)
ax.set_xlabel('Reduction (%)')
panel(ax, 'd')
save('F8')

# ---------------------------------------------------------------------------
# F_diag: Main Figure 5 (1x3) - Reconstruction, ZPE hist, single-start vs 4-start min
# ---------------------------------------------------------------------------
tr_all_diag = pd.concat([r('train'), r('test')], ignore_index=True)
t_core_d = tr_all_diag[tr_all_diag.batch == 'Bench304']
r1_vals, m4_vals = [], []
for sys_k, g in t_core_d.groupby('system'):
    gs = g.sort_values('dE_mean3')
    r1_vals.append(float(gs.iloc[0]['dE_H_eV']))
    m4_vals.append(float(g['dE_H_eV'].min()))
r1_vals, m4_vals = np.array(r1_vals), np.array(m4_vals)

rec = r('reconciled_outcomes')
m_rec = rec.max_slab_disp_A >= 0.8
m_int = ~m_rec
q87 = r('frequencies')
q87 = q87[(q87.cohort == 'Core') & q87.accepted]
offs = (q87.ZPE + 0.0685).dropna().values
mu, sd = float(np.mean(offs)), float(np.std(offs))

fig, axes = make_fig(1, 3, (7.0, 2.70))

ax = axes[0]
ax.axvspan(0.8, 3.6, color=RED, alpha=0.07)
ax.axvline(0.8, color=RED, ls='--', lw=1.0)
ax.scatter(rec.max_slab_disp_A[m_int], rec.dE_H_eV[m_int], c=BLUE, s=14, alpha=0.72, edgecolors='#222222', linewidths=0.2, label=f'Intact ({int(m_int.sum())})')
ax.scatter(rec.max_slab_disp_A[m_rec], rec.dE_H_eV[m_rec], c=ORANGE, s=15, marker='s', alpha=0.78, edgecolors='#222222', linewidths=0.2, label=f'≥0.8 Å ({int(m_rec.sum())})')
ax.set_xlim(0, 3.55)
ax.set_xlabel('Max Slab Disp. (Å)', fontsize=11.0)
ax.set_ylabel('DFT ΔE (eV)', fontsize=11.0)
ax.tick_params(labelsize=9.5)
ax.legend(loc='lower left', fontsize=7.2)
panel(ax, 'a')

ax = axes[1]
ax.axvspan(mu - sd, mu + sd, color=GREEN, alpha=0.18, label=f'±1σ ({sd:.3f})')
ax.hist(offs, bins=14, color='#3CB371', edgecolor='#222222', linewidth=0.45, alpha=0.86)
ax.axvline(mu, color='#222222', ls='--', lw=1.1, label=f'Mean: +{mu:.3f}')
ax.set_xlabel('ΔG* − ΔE (eV)', fontsize=11.0)
ax.set_ylabel('Count (n = 87)', fontsize=11.0)
ax.tick_params(labelsize=9.5)
ax.legend(loc='upper left', fontsize=7.2)
panel(ax, 'b')

ax = axes[2]
lim_d = (-3.65, 0.45)
ax.plot(lim_d, lim_d, '--', color='#222222', lw=0.95, label='Parity')
miss_m = (r1_vals - m4_vals) > 0.05
ax.scatter(m4_vals[~miss_m], r1_vals[~miss_m], c=TEAL, s=18, edgecolors='#111111', linewidths=0.25, label='≤0.05 eV (45)')
ax.scatter(m4_vals[miss_m], r1_vals[miss_m], c=RED, s=21, marker='^', edgecolors='#111111', linewidths=0.25, label='>0.05 eV (31)')
ax.set_xlim(lim_d); ax.set_ylim(lim_d)
ax.set_xlabel('4-Start Min ΔE (eV)', fontsize=11.0)
ax.set_ylabel('Rank-1 ΔE (eV)', fontsize=11.0)
ax.tick_params(labelsize=9.5)
ax.legend(loc='upper left', fontsize=6.9, handletextpad=0.2)
panel(ax, 'c')
save('F_diag')

# ---------------------------------------------------------------------------
# F_wf: Main Figure 1 - Two-stage uMLIP + DFT screening workflow schematic
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(7.0, 2.50))
ax = fig.add_axes([0.005, 0.02, 0.99, 0.96])
ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis('off')

def _box(x, y, w, h, title, body, fc, ec):
    rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.14',
                                   facecolor=fc, edgecolor=ec, linewidth=1.25, zorder=2)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.66, title, ha='center', va='center', fontsize=8.4,
            color='#111111', fontweight='bold', zorder=3)
    ax.text(x + w / 2, y + h * 0.30, body, ha='center', va='center', fontsize=7.2,
            color='#222222', fontweight='normal', zorder=3)

def _arr(x1, y1, x2, y2, col='#333333'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>,head_width=0.22,head_length=0.35',
                                lw=1.25, color=col), zorder=4)

# Row 1: main screening pipeline
_box(0.15, 1.95, 1.48, 1.15, '1. DAC Library', '76 core (69 pairs)\n+ 15 val. pairs\n4 nominal H starts', '#EAF2F8', '#1B6CA8')
_box(1.98, 1.95, 1.52, 1.15, '2. uMLIP Pre-opt.', 'MACE-MH-1 relax\nScore with MACE,\nCHGNet, M3GNet', '#E8F6F3', '#008080')
_box(3.85, 1.95, 1.60, 1.15, '3. 2-Start Rule', 'Sort 3-pot. mean;\n$d_{12}$ < 0.50 & $d_{13}$ ≥ 0.50 Å\n→ swap rank 2 ↔ 3', '#FEF5E7', '#D35400')
_box(5.80, 1.95, 1.42, 1.15, '4. Stage-1 DFT', 'Run 2 selected\nH relaxations\n(50% H saved)', '#EBF5FB', '#1F4E78')
_box(7.57, 1.95, 1.52, 1.15, '5. Window Check', 'Add +0.24 eV;\nis |ΔE + 0.24|\n≤ 0.15 eV?', '#F4ECF7', '#7D3C98')

_arr(1.69, 2.52, 1.92, 2.52)
_arr(3.56, 2.52, 3.79, 2.52)
_arr(5.51, 2.52, 5.74, 2.52)
_arr(7.28, 2.52, 7.51, 2.52)

# Row 2: decision branches + validation outcomes
_box(5.30, 0.56, 1.95, 0.86, 'Yes → Verify', 'Run remaining 2 starts\n15/76 core verified\n(182/304 H; 40.1% saved)', '#FDEDEC', '#C0392B')
_box(7.60, 0.56, 2.15, 0.86, 'No → Stop (2 Starts)', '61/76 core accepted\n(2 DFT starts only)', '#EAFAF1', '#1E8449')
_box(5.30, 0.08, 4.45, 0.34, 'Overall: 8/8 core hits retained  •  8/11 Val. Set 2 near', '', '#EEF4F8', '#5C6F84')
_box(0.15, 0.35, 4.70, 0.98, 'ML Benchmarks & Controls (Full 4-Start Set)', '364 H DFT starts  •  27/27 ±0.30 eV vib.  •  LOBSTER, stability\nLOEO Δ-ET: 24/32 elements improved (P = 0.007; CI [−0.070, −0.012] eV)', '#F8F9F9', '#5C6F84')

_arr(8.05, 1.88, 6.60, 1.48, '#C0392B')
ax.text(7.15, 1.72, 'Yes', fontsize=7.6, color='#C0392B', ha='center')
_arr(8.60, 1.88, 8.60, 1.48, '#1E8449')
ax.text(8.88, 1.69, 'No', fontsize=7.6, color='#1E8449', ha='left')
_arr(5.23, 0.88, 4.91, 0.88, '#5C6F84')

ax.text(0.15, 3.30, 'Two-Stage uMLIP-Guided Screening & Verification Workflow (Graphical Abstract)',
        fontsize=9.4, color='#111111', fontweight='bold')
save('F_wf')

# ---------------------------------------------------------------------------
# F_lc: Main Figure 11 (1x2) - Expanded 364-start grouped learning curves
# ---------------------------------------------------------------------------
lc364 = r('table_learning_curve_364')
styles364 = [
    (SLATE, 'o', 'Δ-Ridge'),
    (BLUE, 's', 'Δ-GPR'),
    (ORANGE, '^', 'Δ-SVR'),
    (TEAL, 'D', 'Δ-ET'),
]
fig, axes = make_fig(1, 2, (6.8, 2.95))
for (mname, g), (color, mk, lbl) in zip(lc364.groupby('model', sort=False), styles364):
    xv = g['n_train_comps'].values
    ym = g['Val_MAE_mean'].values
    ys = g['Val_MAE_sd'].values if 'Val_MAE_sd' in g.columns else np.zeros_like(ym)
    axes[0].plot(xv, ym, color=color, marker=mk, ms=4.8, lw=1.6, label=lbl)
    axes[0].fill_between(xv, ym - ys, ym + ys, color=color, alpha=0.11)
    yr, yrs = g['Val_R2_mean'].values, g['Val_R2_sd'].values
    axes[1].plot(xv, yr, color=color, marker=mk, ms=4.8, lw=1.6, label=lbl)
    axes[1].fill_between(xv, yr - yrs, np.minimum(yr + yrs, 1.0), color=color, alpha=0.11)

axes[0].set_xlabel('Training Pairs')
axes[0].set_ylabel('Val. MAE (eV)')
axes[0].legend(loc='upper right', fontsize=8.5)
panel(axes[0], 'a')

axes[1].set_xlabel('Training Pairs')
axes[1].set_ylabel('Val. R²')
axes[1].legend(loc='lower right', fontsize=8.5)
panel(axes[1], 'b')
save('F_lc')

# ---------------------------------------------------------------------------
# FS_struct: 3x3 metallic 3D DFT-relaxed 1H structures for 9 candidates (Fig. S1)
# ---------------------------------------------------------------------------
sm_df = r('structure_minima').set_index('system')
grid9 = [
    ('Zr_Nb_Si', 'Zr–Nb', 'M2'),
    ('Zn_Os_Si', 'Zn–Os', 'M1'),
    ('Zr_Ni_Si', 'Zr–Ni', 'Bridge'),
    ('Co_Cu_Si', 'Co–Cu', 'Si'),
    ('Mn_Cu_Si', 'Mn–Cu', 'M1/Si'),
    ('Cu_Ag_Si', 'Cu–Ag', 'Si'),
    ('Zr_Fe_Si', 'Zr–Fe', 'Si'),
    ('Cu_Ce_Si', 'Cu–Ce*', 'Bridge'),
    ('Zn_Pd_Si', 'Zn–Pd†', 'Si'),
]

fig = plt.figure(figsize=(7.0, 6.85))
ax_lg = fig.add_axes([0.08, 0.935, 0.84, 0.05])
ax_lg.set_xlim(0, 1); ax_lg.set_ylim(0, 1); ax_lg.axis('off')
strip_items = [
    ('Si_mob', 0.10, 'Si (mobile)'),
    ('Si_fix', 0.34, 'Si (fixed)'),
    ('M1',     0.56, 'M1 (Site 1)'),
    ('M2',     0.77, 'M2 (Site 2)'),
    ('H',      0.93, 'H*'),
]
for role_k, xc, txt in strip_items:
    hc, is_m = METALLIC_COLORS[role_k]
    spr = _make_metallic_sphere(hc, 64, is_m)
    rx, ry = 0.017, 0.30
    ax_lg.imshow(spr, extent=[xc - rx, xc + rx, 0.5 - ry, 0.5 + ry],
                 origin='upper', interpolation='bilinear', zorder=5, aspect='auto')
    ax_lg.text(xc + 0.024, 0.5, txt, va='center', ha='left', fontsize=9.6, color='#111111')

gs9 = fig.add_gridspec(3, 3, left=0.04, right=0.97, top=0.92, bottom=0.045, wspace=0.07, hspace=0.28)
for idx9, (sys_k, pair_lbl, motif_lbl) in enumerate(grid9):
    rr, cc = divmod(idx9, 3)
    ax9 = fig.add_subplot(gs9[rr, cc])
    ax9.set_aspect('equal')
    job_k = str(sm_df.loc[sys_k, 'job'])
    dg_val = float(ss_idx.loc[sys_k, 'dG_min'])
    mm_d = float(sm_df.loc[sys_k, 'ads_MM'])
    m1_el, m2_el = sys_k.split('_')[:2]
    d_hm1, d_hm2, d_hsi = float(sm_df.loc[sys_k, 'H_M1']), float(sm_df.loc[sys_k, 'H_M2']), float(sm_df.loc[sys_k, 'H_Si'])
    d_min, el_min = min([(d_hm1, m1_el), (d_hm2, m2_el), (d_hsi, 'Si')], key=lambda t: t[0])

    widen = ('Zn_Os' in sys_k) or ('Zr_Fe' in sys_k)
    rc9 = 5.2 if widen else 4.65
    xl9 = (-4.5, 4.5) if widen else (-3.9, 3.9)
    yl9 = (-4.1, 1.9) if widen else (-3.6, 1.6)
    p_arr, r_list = _load_local_around_h(job_k, r_cut=rc9, z_min=-4.1)
    _draw_atoms_and_bonds(ax9, p_arr, r_list, x_idx=0, y_idx=2, z_idx=1,
                          xlim=(xl9[0] + 0.05, xl9[1] - 0.05), ylim=(yl9[0] + 0.05, yl9[1] - 0.05),
                          radii_map={'Si_fix': 0.42, 'Si_mob': 0.46, 'M1': 0.68, 'M2': 0.68, 'H': 0.34})
    ax9.set_xlim(*xl9); ax9.set_ylim(*yl9)
    ax9.set_xticks([]); ax9.set_yticks([])
    for sp in ax9.spines.values():
        sp.set_edgecolor('#888888'); sp.set_linewidth(0.75)
    dg_s = f'{dg_val:+.3f}'.replace('-', '−')
    ax9.text(0.5, 0.96, f'{pair_lbl} ({motif_lbl}, {dg_s} eV)',
             transform=ax9.transAxes, ha='center', va='top', fontsize=8.3, color='#111111')
    ax9.text(0.5, -0.055, f'H–{el_min}: {d_min:.2f} Å  |  M–M: {mm_d:.2f} Å',
             transform=ax9.transAxes, ha='center', va='top', fontsize=7.9, color='#222222')
    ax9.text(0.01, 1.03, f'({chr(97 + idx9)})', transform=ax9.transAxes, ha='left', va='bottom',
             fontsize=12.5, fontweight='bold', color='#000000')
save('FS_struct')

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Manuscript-aligned output names & Fig. 7d-e (OOF perm. imp. + LOEO)
# ---------------------------------------------------------------------------
import json as _json, shutil as _shutil

_ml_json = root.parent / 'scripts' / 'ml_upgrades.json'
if _ml_json.exists():
    _ml = _json.loads(_ml_json.read_text(encoding='utf-8'))
    _rows = sorted(_ml['loeo_per_element'], key=lambda rr: rr['diff_ET_minus_MACE'])
    _top_pi = list(reversed(_ml['oof_permutation_importance_all'][:12]))
    _lmap = {
        'start_Si_top': 'Start: Si', 'dE_chgnet': 'CHGNet ΔE',
        'mace_H_M_min': 'Min d(H–M)', 'dE_mean3': '3-model mean ΔE',
        'omat_sys_mean': 'MACE sys. mean', 'dE_omat': 'MACE ΔE',
        'dE_m3gnet': 'M3GNet ΔE', 'dE_omat_minus_chgnet': 'MACE − CHGNet',
        'absdiff_ie': '|ΔIE|', 'absdiff_rad': '|Δr_cov|',
        'abs_mag_clean_muB': 'Clean |μ|', 'omat_sys_std': 'MACE sys. SD',
    }
    fig, (_ax_pi, _ax_lo) = plt.subplots(1, 2, figsize=(6.8, 3.2), layout='constrained')
    _yp = np.arange(len(_top_pi))
    _ax_pi.barh(_yp, [t['oof_perm_delta_MAE_eV'] * 1000 for t in _top_pi], color=SLATE, edgecolor='#222222', lw=0.35, height=0.68)
    _ax_pi.axvline(0, color='#222222', lw=0.75)
    _ax_pi.set_yticks(_yp)
    _ax_pi.set_yticklabels([_lmap.get(t['feature'], t['feature']) for t in _top_pi], fontsize=8)
    _ax_pi.set_xlabel('OOF permutation ΔMAE (meV)')
    panel(_ax_pi, 'd')
    _d = [rr['diff_ET_minus_MACE'] for rr in _rows]
    _x = np.arange(len(_rows))
    _ax_lo.bar(_x, _d, color=[TEAL if v < 0 else RED for v in _d], edgecolor='#222222', lw=0.35)
    _ax_lo.axhline(0, color='#222222', lw=0.8)
    _ax_lo.set_xticks(_x)
    _ax_lo.set_xticklabels([rr['element'] for rr in _rows], rotation=90, fontsize=7)
    _ax_lo.set_ylabel('LOEO ΔMAE (eV)')
    _ax_lo.text(0.02, 0.94, f"{_ml['loeo_summary']['et_wins']}/32 improved", transform=_ax_lo.transAxes, va='top', fontsize=8)
    panel(_ax_lo, 'e')
    fig.savefig(out / 'Fig7_ml_performance_and_loeo.png', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.04)
    plt.close(fig)

for _src_n, _dst_n in [
    ('F_wf.png', 'Fig0_workflow.png'),
    ('F0.png', 'Fig1_model_and_motifs.png'),
    ('F1.png', 'Fig2_clean_slab_electronics.png'),
    ('F8.png', 'Fig3_multisite_and_two_start_screening.png'),
    ('F2.png', 'Fig4_her_adsorption_landscape.png'),
    ('F3.png', 'Fig5_stability_and_controls.png'),
    ('F_diag.png', 'FigS1_reconstruction_and_zpe_offset.png'),
    ('FS_struct.png', 'FigS2_active_site_geometries.png'),
    ('F7.png', 'FigS4_per_system_ml_mae.png'),
    ('F_lc.png', 'FigS5_learning_curves_364.png'),
]:
    _sp = out / _src_n
    if _sp.exists():
        _shutil.move(str(_sp), str(out / _dst_n))

# Clean up intermediate F4.png if left alongside Fig5
if (out / 'F4.png').exists():
    (out / 'F4.png').unlink()

print(f'Generated 11 reproducible manuscript PNGs in {out} (Fig6 & FigS3 LOBSTER figures are pre-rendered).')
