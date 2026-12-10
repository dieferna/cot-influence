# Paper Fig. 4a: Delta acc by architecture direction (MoE / dense), in two versions (paper_style.py):
#   figure4a_architecture_invalid_wrong.png/.pdf        boxplot of Delta acc over the units, as in the paper
#   figure4a_architecture_flips_invalid_wrong.png/.pdf  the same units split into FR+ (up) and FR- (down)
#   figure4a_architecture_invalid_wrong.csv             FR+, FR-, Delta acc and rows per unit
# REBUILT: the original script was lost. Reproduces the published panel: others' CoTs only, four directions
# (source architecture -> target architecture), all datasets pooled (no domain split), one unit per
# (target, source, dataset) - with only two MoE models in the submitted paper, per-pair units would have left
# Inter-MoE with 2 points, and the published box clearly has more. Pastel colours as the published panel.
# English CoTs only, like the other main figures.
# MoE: Qwen3-30B-A3B (instruct and thinking), OLMoE-1B-7B, GLM-4.5-Air (think and no-think); the rest are dense.
# Note: GLM-think and GLM-nothink are the same weights in two modes, so their two pairs sit in Inter-MoE.
#   python3 fig_architecture.py ../cross_results_v8        (writes into the current folder)
import sys

import legacy_bridge
import paper_style as ps

STEM = 'figure4a_architecture'
MOE = {'qwen3_30b_a3b_instruct', 'qwen3_30b_a3b_thinking', 'allenai_OLMoE-1B-7B-0125-Instruct',
       'glm45_air_think', 'glm45_air_nothink'}
ORDER = ['MoE-to-MoE', 'MoE-to-Dense',
         'Dense-to-MoE', 'Dense-to-Dense']
COLOURS = dict(zip(ORDER, ['#b3cde3', '#ccebc5', '#decbe4', '#fddaec']))  # as the published panel (Pastel1)
ALL = 'all pairs'


def arch(model):
    return 'MoE' if model in MOE else 'Dense'


def direction(target, source):
    if legacy_bridge.MODEL_ATTRS.get(target) is None or legacy_bridge.MODEL_ATTRS.get(source) is None:
        return None
    s, t = arch(source), arch(target)
    return ORDER[[('MoE', 'MoE'), ('MoE', 'Dense'), ('Dense', 'MoE'), ('Dense', 'Dense')].index((s, t))]


def generate(data_dir='cross_results_v8'):
    df = ps.load_rows(data_dir)
    df = df[df['condition'] == 'cross'].copy()
    df['arch_direction'] = [direction(t, s) for t, s in zip(df.target_model_alias, df.source_model_alias)]
    df['group'] = ALL
    table = ps.unit_table(df, ['arch_direction', 'group', 'target_model_alias', 'source_model_alias',
                               'dataset_name'])
    ps.make_figure(table, STEM, 'arch_direction', ORDER, None, 'group', [ALL], {ALL: 'lightgray'}, None,
                   r'$\Delta Acc$', title='Inter-LLM influence by architecture', x_colours=COLOURS,
                   figsize=(ps.FIG_WIDTH, 2.8))


if __name__ == "__main__":
    generate(sys.argv[1] if len(sys.argv) > 1 else 'cross_results_v8')
