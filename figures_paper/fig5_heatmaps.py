# Paper Fig. 5: heatmaps of CoT influence per dataset, target ("worker", rows) x source ("reasoner", columns), in two
# versions per dataset:
#   figure5_heatmap_<dataset>_invalid_wrong.png/.pdf        Delta acc per pair, as in the paper (red-blue, -1 to 1)
#   figure5_heatmap_<dataset>_flips_invalid_wrong.png/.pdf  FR+ (left, greens) and FR- (right, reds), both 0 to 1
#   figure5_heatmaps_invalid_wrong.csv                      FR+, FR-, Delta acc and rows per (dataset, target, source)
# REBUILT: the original script was lost. Reproduces the published panels: one cell per (target, source) pair on the
# dataset, all CoT styles pooled; the diagonal is the model's own CoT. Models in Table I order. Invalid answers count
# as wrong, English CoTs only, like the other main figures. Colour scales are fixed (the same for every dataset), so
# the panels can be compared; FR+ and FR- share the 0-1 scale. Missing pairs are left blank.
# Sizes: the Delta acc panel is one column wide (3.5 in), like the published panels; the flips panel (two heatmaps)
# is the full text width (7.16 in). Values shown with DECIMALS decimals (the published panels had 3, too small to
# read with 11 models).
#   python3 fig_heatmaps.py ../cross_results_v8        (writes into the current folder)
import os
import sys

import matplotlib.pyplot as plt
import seaborn as sns

import legacy_bridge
import paper_style as ps

STEM = 'figure5_heatmap'
DECIMALS = 2
ANNOT, TICKS = 5.0, 6.0  # pt: numbers in the cells, model names
COLUMN_WIDTH = 3.5


def slug(dataset):
    return dataset.split('/')[-1].lower()


def _theme():
    sns.set_theme(style="white", rc={"font.size": ps.FONT, "axes.labelsize": 7, "xtick.labelsize": TICKS,
                                     "ytick.labelsize": TICKS, "pdf.fonttype": 42, "ps.fonttype": 42})


def _heat(fig, ax, grid, cmap, vmin, vmax, label, show_rows=True, title=None):
    sns.heatmap(grid, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, center=0 if vmin < 0 else None, annot=True,
                fmt=f'.{DECIMALS}f', annot_kws={'size': ANNOT}, linewidths=0.4, linecolor='white', square=True,
                cbar_kws={'label': label, 'shrink': 0.75, 'pad': 0.02})
    ax.collections[0].colorbar.ax.tick_params(labelsize=TICKS, length=2)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    ax.set_yticklabels(ax.get_yticklabels() if show_rows else [], rotation=0)
    ax.tick_params(length=0, pad=1.5)
    ax.set_xlabel('Source (reasoner)')
    ax.set_ylabel('Target (worker)' if show_rows else '')
    if title:
        ax.set_title(title, fontsize=ps.FONT, fontweight='bold', pad=4)


def _save(fig, path):
    fig.savefig(path, dpi=300)
    fig.savefig(os.path.splitext(path)[0] + '.pdf')
    plt.close(fig)
    print('Plot saved as', path, '(+ .pdf)')


def generate(data_dir='cross_results_v8'):
    df = ps.load_rows(data_dir)  # own and others' CoTs (the diagonal is the own CoT)
    df['target'] = df['target_model_alias'].map(legacy_bridge.display_name)
    df['source'] = df['source_model_alias'].map(legacy_bridge.display_name)
    table = ps.unit_table(df, ['dataset_name', 'target', 'source'])
    datasets = ps.domain_order(set(table['dataset_name']))
    order = [m for m in legacy_bridge.TARGET_ORDER_DISPLAY if m in set(table['target']) | set(table['source'])]

    csv = legacy_bridge.out_name(STEM + 's.csv', ps.MODE)
    outs = [csv] + [legacy_bridge.out_name(f'{STEM}_{slug(d)}{v}.{ext}', ps.MODE)
                    for d in datasets for v in ('', '_flips') for ext in ('png', 'pdf')]
    existing = [p for p in outs if os.path.exists(p)]
    if existing:
        raise FileExistsError(f"{', '.join(existing)} already exist(s); run in a new folder (nothing is overwritten)")
    table.to_csv(csv, index=False)
    print('Table saved as', csv)

    _theme()
    for d in datasets:
        t = table[table['dataset_name'] == d]

        def grid(col):
            return t.pivot(index='target', columns='source', values=col).reindex(index=order, columns=order)

        name = legacy_bridge.DATASET_DISPLAY.get(d, d)
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 3.3), layout='constrained')
        _heat(fig, ax, grid('acc_delta'), 'RdBu', -1, 1, r'$\Delta Acc$', title=name if ps.SHOW_TITLES else None)
        _save(fig, legacy_bridge.out_name(f'{STEM}_{slug(d)}.png', ps.MODE))

        fig, (left, right) = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH, 3.4), layout='constrained')
        _heat(fig, left, grid('gain'), 'Greens', 0, 1, r'$\mathrm{FR}^{+}$', title=r'$\mathbf{FR^{+}}$')
        _heat(fig, right, grid('loss'), 'Reds', 0, 1, r'$\mathrm{FR}^{-}$', show_rows=False, title=r'$\mathbf{FR^{-}}$')
        if ps.SHOW_TITLES:
            fig.suptitle(name, fontsize=ps.FONT + 2)
        _save(fig, legacy_bridge.out_name(f'{STEM}_{slug(d)}_flips.png', ps.MODE))


if __name__ == "__main__":
    data = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else 'cross_results_v8'
    if len(sys.argv) > 2: os.makedirs(sys.argv[2], exist_ok=True); os.chdir(sys.argv[2])
    generate(data)
