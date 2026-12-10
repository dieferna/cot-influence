# Paper Fig. 2: "Baseline and self-influence." REBUILT - the original script was lost, so this
# reproduces the published figure from its image and caption:
#   - black dot   = accuracy without CoT (greedy baseline)
#   - arrow head  = accuracy when the model is given its OWN CoT (condition 'self')
#   - number      = proportion of answers that change (baseline answer vs. answer with own CoT;
#                   an invalid answer counts as an answer of its own, so valid<->invalid is a change)
#   - one band per domain (Math / Logic / Code), models ordered per family and by decreasing size
#     (top to bottom), x-axis 0-1 with a dashed line at 0.5.
# All three numbers are computed on the same rows: every 'self' row (all CoT styles and both
# languages) of every question with a usable baseline, using the same loader and rules as the other
# figures (last closed \boxed{}, greedy baseline, too-long rows dropped).
# FINAL: one run writes two versions (legacy_bridge.MODES): '_invalid_wrong' (invalid = wrong) and
# '_valid_only' (only rows where both answers are valid; there "changed" means a different valid value).
# The drawing is in arrow_plot(), shared with fig2_baseline_self_by_dataset.py and
# fig_wrong_answer_adoption.py so all three look the same.
# With INCLUDE_NEW_MODELS=1 the GLM and OLMoE models get their own rows; with INCLUDE_NEW_DATASETS=1
# CleanVul is pooled with DiverseVul in Code (as in every other per-domain figure).
import matplotlib.pyplot as plt

import legacy_bridge

DOMAINS = ['Math', 'Logic', 'Code']
BAND = {'Math': '#ebf3fb', 'Logic': '#fdf5ea', 'Code': '#eff7ee'}
ARROW = '#2b7bba'

# Top-to-bottom order inside each band: per family, decreasing size, thinker above non-thinker
# (the published order), with the new families above the paper's two.
ORDER_TOP_DOWN = [
    'glm45_air_think', 'glm45_air_nothink',
    'allenai_OLMoE-1B-7B-0125-Instruct',
    'magistral_small_2506', 'mistralai_Mistral-Small-3.2-24B-Instruct-2506',
    'ministral_8b_reasoning', 'mistralai_Mistral-7B-Instruct-v0.2',
    'qwen3_30b_a3b_thinking', 'qwen3_30b_a3b_instruct', 'qwen3_8b', 'Qwen_Qwen2.5-7B-Instruct',
]


def arrow_plot(table, groups, models, band_colours, group_labels, out_png,
               xlabel='Accuracy', title=None, footnote=None):
    """table: DataFrame indexed by (group, model) with columns 'start' (dot), 'end' (arrow head) and
    'label' (number written next to the arrow head). One band per group, one row per model."""
    rows = [(g, m) for g in groups for m in models if (g, m) in table.index]
    n = len(rows)
    if n == 0:
        print(f"nothing to plot for {out_png}")
        return

    # plain matplotlib style, whatever another script set before (e.g. seaborn's grid in make_all_figures)
    with plt.style.context('default'):
        _draw(table, rows, groups, band_colours, group_labels, out_png, xlabel, title, footnote)


def _draw(table, rows, groups, band_colours, group_labels, out_png, xlabel, title, footnote):
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9.5, 0.205 * n + 1.0))
    for i, (g, m) in enumerate(rows):
        y = n - 1 - i
        start, end, lab = table.loc[(g, m), ['start', 'end', 'label']]
        ax.annotate('', xy=(end, y), xytext=(start, y),
                    arrowprops=dict(arrowstyle='->', color=ARROW, lw=1.3, shrinkA=0, shrinkB=0))
        ax.plot(start, y, 'o', color='black', ms=3.5, zorder=3)
        up = end >= start
        ax.text(end + (0.008 if up else -0.008), y, f"{lab:.2f}", va='center',
                ha='left' if up else 'right', fontsize=8)

    for g in groups:
        ys = [n - 1 - i for i, r in enumerate(rows) if r[0] == g]
        if not ys:
            continue
        lo, hi = min(ys) - 0.5, max(ys) + 0.5
        ax.axhspan(lo, hi, color=band_colours[g], zorder=0, linewidth=0)
        ax.text(1.02, (lo + hi) / 2, group_labels.get(g, g), transform=ax.get_yaxis_transform(),
                rotation=270, va='center', ha='left', fontsize=10, fontweight='bold', color='gray')

    ax.axvline(0.5, color='gray', ls='--', lw=0.8, zorder=1)
    ax.set_yticks([n - 1 - i for i in range(n)])
    ax.set_yticklabels([legacy_bridge.display_name(m) for _, m in rows], fontsize=8)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(axis='x', labelsize=9)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    if footnote:
        fig.text(0.01, 0.0, footnote, fontsize=7, color='dimgray', ha='left', va='top')

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()
    print('Plot saved as', out_png)


def self_table(data_dir, mode, group_col):
    """Per (group, model): accuracy without CoT, with own CoT, and share of answers that change."""
    df = legacy_bridge.load_frame(data_dir, mode)
    df = df[df['condition'] == 'self'].copy()
    df['domain'] = df['dataset_name'].map(legacy_bridge.get_domain)
    df['acc_injected'] = df['is_answer_correct'].fillna(False).astype(int)
    df['acc_baseline'] = df['is_baseline_correct'].fillna(False).astype(int)
    df['changed'] = df['answer_changed'].fillna(False).astype(int)
    agg = df.groupby([group_col, 'target_model_alias']).agg(
        rows=('changed', 'size'), acc_baseline=('acc_baseline', 'mean'),
        acc_injected=('acc_injected', 'mean'), changed=('changed', 'mean'))
    table = agg.rename(columns={'acc_baseline': 'start', 'acc_injected': 'end', 'changed': 'label'})
    models = [m for m in ORDER_TOP_DOWN if m in set(df['target_model_alias'])]
    return agg, table, models


def generate_figure_2(data_dir='cross_results_v8', mode='invalid_wrong'):
    agg, table, models = self_table(data_dir, mode, 'domain')
    agg.to_csv(legacy_bridge.out_name('figure2_baseline_self.csv', mode))  # the plotted numbers
    arrow_plot(table, DOMAINS, models, BAND, {}, legacy_bridge.out_name('figure2_baseline_self.png', mode))


if __name__ == "__main__":
    import sys
    for mode in legacy_bridge.MODES:
        generate_figure_2(sys.argv[1] if len(sys.argv) > 1 else 'cross_results_v8', mode)
