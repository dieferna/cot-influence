# Paper Fig. 6: Delta acc by thinker (T) / no-thinker (NT) direction, per domain, in two versions
# (paper_style.py):
#   figure4_acc_delta_v2_invalid_wrong.png/.pdf        boxplot of Delta acc over the model pairs, as in the paper
#   figure4_acc_delta_v2_flips_invalid_wrong.png/.pdf  the same pairs split into FR+ (up) and FR- (down)
#   figure4_acc_delta_v2_invalid_wrong.csv             FR+, FR-, Delta acc and rows per pair
# Rows and grouping as the original fig4_thinker_influence_v2_delta.py: others' CoTs only, direction = source
# type -> target type, one unit per (domain, target, source). English CoTs only.
#   python3 fig_thinker.py ../cross_results_v8        (writes into the current folder)
import sys

import seaborn as sns

import legacy_bridge
import paper_style as ps

STEM = 'figure4_acc_delta_v2'
SHORT = {'Thinker': 'T', 'Instruct': 'NT'}  # T = thinker, NT = no-thinker (as in the model names)
ORDER = [r'T $\rightarrow$ T', r'T $\rightarrow$ NT', r'NT $\rightarrow$ NT', r'NT $\rightarrow$ T']


def direction(target, source):
    t, s = legacy_bridge.get_model_attributes(target)[2], legacy_bridge.get_model_attributes(source)[2]
    return None if t is None or s is None else f"{SHORT[s]} $\\rightarrow$ {SHORT[t]}"


def generate(data_dir='cross_results_v8'):
    df = ps.load_rows(data_dir)
    df = df[df['condition'] == 'cross'].copy()
    df['thinker_direction'] = [direction(t, s) for t, s in zip(df.target_model_alias, df.source_model_alias)]
    table = ps.unit_table(df, ['domain', 'thinker_direction', 'target_model_alias', 'source_model_alias'])
    ps.make_figure(table, STEM, 'domain', ps.DOMAINS, None, 'thinker_direction', ORDER,
                   dict(zip(ORDER, sns.color_palette('magma', len(ORDER)))), 'Injection Direction (T = thinker, NT = no-thinker)',
                   r'Accuracy Delta ($\Delta Acc$)', title="Accuracy Delta by 'Thinker' Influence (Per Domain)")


if __name__ == "__main__":
    generate(sys.argv[1] if len(sys.argv) > 1 else 'cross_results_v8')
