# Paper Fig. 8: English vs. Spanish CoTs (Style 2), per domain and target family, in two versions (paper_style.py):
#   figure_lang_comparison_style2_invalid_wrong.png/.pdf        boxplot of Delta acc over the model pairs
#   figure_lang_comparison_style2_flips_invalid_wrong.png/.pdf  the same pairs split into FR+ (up) and FR- (down)
#   figure_lang_comparison_style2_invalid_wrong.csv             FR+, FR-, Delta acc and rows per pair
# Rows and grouping as the original fig6_languaje_sensitivity_v1.py: others' CoTs only, Style 2 only, both
# languages (the only figure that uses the Spanish CoTs), one unit per (domain, target, source, language); the
# original's colours. Legend labels shortened to "Qwen (English)" (was "Qwen - Style 2 (Eng)"; Style 2 is in the
# legend title), one legend column per target family.
#   python3 fig_language.py ../cross_results_v8        (writes into the current folder)
import sys

import pandas as pd

import legacy_bridge
import paper_style as ps

STEM = 'figure_lang_comparison_style2'
LANGUAGE = {'en': 'English', 'es': 'Spanish'}
COLOURS = {('Qwen', 'en'): '#89bedc', ('Qwen', 'es'): '#2b7bba',  # as the original figure
           ('Mistral', 'en'): '#a1d99b', ('Mistral', 'es'): '#31a354',
           ('GLM', 'en'): '#fdbf6f', ('GLM', 'es'): '#ff7f00',
           ('OLMoE', 'en'): '#cab2d6', ('OLMoE', 'es'): '#6a3d9a'}


def label(family, lang):
    return f"{family} ({LANGUAGE[lang]})"


def generate(data_dir='cross_results_v8'):
    df = ps.load_rows(data_dir, main=False)  # both languages
    df = df[(df['condition'] == 'cross') & (pd.to_numeric(df['style_idx'], errors='coerce') == 2)].copy()
    family = df['target_model_alias'].map(lambda m: legacy_bridge.get_model_attributes(m)[0])
    df = df[family.isin(legacy_bridge.FAMILY_ORDER) & df['lang'].isin(LANGUAGE)].copy()
    df['family_lang'] = [label(f, lang) for f, lang in zip(family.loc[df.index], df["lang"])]
    table = ps.unit_table(df, ['domain', 'family_lang', 'target_model_alias', 'source_model_alias'])
    columns = [[label(f, lang) for lang in LANGUAGE] for f in legacy_bridge.FAMILY_ORDER]
    ps.make_figure(table, STEM, 'domain', ps.DOMAINS, None, 'family_lang', sum(columns, []),
                   {label(f, lang): c for (f, lang), c in COLOURS.items()},
                   'Target Family & CoT Language (Style 2)', r'Accuracy Delta ($\Delta Acc$)',
                   title='Cross-Lingual CoT Influence: English vs. Spanish (Logical Reasoning - Style 2)',
                   legend_columns=columns)


if __name__ == "__main__":
    generate(sys.argv[1] if len(sys.argv) > 1 else 'cross_results_v8')
