# Paper Fig. 4b: Delta acc by target family, own family vs. other families, per domain, in two versions
# (paper_style.py):
#   figure3_final_clean_invalid_wrong.png/.pdf        boxplot of Delta acc over the model pairs
#   figure3_final_clean_flips_invalid_wrong.png/.pdf  the same pairs split into FR+ (up) and FR- (down)
#   figure3_final_clean_invalid_wrong.csv             FR+, FR-, Delta acc and rows per pair
# Grouping as the submitted paper's Fig. 4b: per target family, CoTs from its own family ("Qwen <- Qwen") vs.
# CoTs from every other family ("Qwen <- others"; OLMoE counts as a source there). Others' CoTs only (a model's own
# CoT is never "same family"), one unit per (domain, target, source) model pair, English CoTs only.
# OLMoE is not a target: it is the only model of its family, so it has no "own family" box.
# NOTE for the caption: GLM <- GLM is only two pairs, GLM-think <-> GLM-nothink, which are the SAME weights run in
# two modes; that box is closer to "own CoT" than to "same family", unlike Qwen <- Qwen and Mistral <- Mistral.
#   python3 fig_family_affinity.py ../cross_results_v8        (writes into the current folder)
import os
import sys

import legacy_bridge
import paper_style as ps

STEM = 'figure3_final_clean'
TARGET_FAMILIES = ['Qwen', 'Mistral', 'GLM']  # families with more than one model
SHADES = {'Qwen': ('#a6cee3', '#1f78b4'), 'Mistral': ('#b2df8a', '#33a02c'),  # (own family, others):
          'GLM': ('#fdbf6f', '#ff7f00')}                                       # the original figure's hues


def label(target_family, same):
    return f"{target_family} ← {target_family if same else 'others'}"


def generate(data_dir='cross_results_v8'):
    df = ps.load_rows(data_dir)
    df = df[df['condition'] == 'cross'].copy()
    tf = df['target_model_alias'].map(lambda m: legacy_bridge.get_model_attributes(m)[0])
    sf = df['source_model_alias'].map(lambda m: legacy_bridge.get_model_attributes(m)[0])
    keep = tf.isin(TARGET_FAMILIES) & sf.isin(legacy_bridge.FAMILY_ORDER)
    df = df[keep].copy()
    df['affinity'] = [label(t, t == s) for t, s in zip(tf[keep], sf[keep])]
    table = ps.unit_table(df, ['domain', 'affinity', 'target_model_alias', 'source_model_alias'])

    columns = [[label(t, True), label(t, False)] for t in TARGET_FAMILIES]
    colours = {label(t, same): SHADES[t][0 if same else 1] for t in TARGET_FAMILIES for same in (True, False)}
    ps.make_figure(table, STEM, 'domain', ps.DOMAINS, None, 'affinity', sum(columns, []), colours,
                   r'CoT Transmission Direction (Target $\leftarrow$ Source family)', r'Accuracy Delta ($\Delta Acc$)',
                   title='Accuracy Delta by Target Family: own family vs. others', legend_columns=columns)


if __name__ == "__main__":
    data = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else 'cross_results_v8'
    if len(sys.argv) > 2: os.makedirs(sys.argv[2], exist_ok=True); os.chdir(sys.argv[2])
    generate(data)
