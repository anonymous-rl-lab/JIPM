"""Check the v52 numerical results and reproduce the six main and seven supplementary figures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from scripts.v52_sources import HERE, ROOT, manuscript_data, stage_legacy_inputs

SCRIPTS = HERE / 'scripts'

def execute(script, *arguments):
    subprocess.run([sys.executable, '-B', str(script), *map(str, arguments)], check=True)

def draw(figures, stage):
    figures.mkdir()
    manuscript_data(stage)
    plotters = stage / 'SourceData/Figures_v52'
    shutil.copytree(HERE / 'plotters', plotters)
    execute(plotters / 'draw_figures.py', '--out', figures)
    # S7 was rendered under its own style before the current main-figure style was introduced.
    execute(SCRIPTS / 'plot_si_parpi.py', plotters, figures)
    execute(SCRIPTS / 'plot_si_atr.py', '--out', figures)
    historical = stage / 'historical_si'
    stage_legacy_inputs(historical)
    historical_figures = historical / 'figures'
    historical_figures.mkdir()
    for path in sorted((SCRIPTS / 'si').glob('*.py')):
        subprocess_script = historical / path.name
        shutil.copyfile(path, subprocess_script)
        execute(subprocess_script)
    for image in historical_figures.iterdir():
        shutil.move(image, figures / image.name)

def compare_figures(figures):
    import fitz
    expectations = json.loads((HERE / 'data/figure_hashes.json').read_text())
    results = {}
    for name, reference in expectations.items():
        path = figures / name
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        with fitz.open(path) as doc:
            if len(doc) != 1:
                raise ValueError(f'{name} must be a one-page figure')
            page = doc[0]
            matches = {}
            for scale in (1, 2, 4):
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                key = f'{scale * 72}dpi'
                matches[f'pixel_match_{key}'] = (
                    hashlib.sha256(pix.samples).hexdigest() == reference[f'pixel_sha256_{key}'])
            words = '\n'.join(sorted(w[4] for w in page.get_text('words')))
            text_hash = hashlib.sha256(words.encode()).hexdigest()
            size_error = max(abs(a - b) for a, b in zip(
                [page.rect.width, page.rect.height], reference['page_size_pt']))
        results[name] = {
            'figure': reference['figure'], 'sha256': file_hash,
            'byte_match': file_hash == reference['sha256'],
            **matches,
            'all_text_tokens_match': text_hash == reference['word_multiset_sha256'],
            'max_dimension_difference_pt': size_error}
    return results

def run(mode, output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f'The output directory must be empty: {output}')
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', SOURCE_DATE_EPOCH='1795996800')
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    receipt = {'manuscript':'JIPM v52', 'mode':mode, 'study_refitting_performed':False}
    if mode in ('check','all'):
        receipt['v52_source_members_verified'] = manuscript_data()
        checks = output / 'checks'
        checks.mkdir()
        scripts = [
            (SCRIPTS/'check_theory_yeast.py',),
            (SCRIPTS/'verify_sources.py','--output',checks),
            (SCRIPTS/'verify_holdout.py','--out',checks/'atr_holdout.json'),
            (SCRIPTS/'verify_atr_and_opportunities.py','--out',checks/'atr_and_opportunities.json'),
            (SCRIPTS/'verify_nominations.py','--out',checks/'paired_nomination_checks.json'),
            (SCRIPTS/'verify_paper_contrasts.py','--out',checks/'paper_contrasts.json'),
            (SCRIPTS/'extract_fig6.py','--out',checks/'fig6_tables'),
            (SCRIPTS/'rebuild_fixed_choices.py','--out',checks/'fixed_choices'),
            (ROOT/'Diagnostics/reproduce.py','--out',checks/'prediction_correction')]
        for command in scripts:
            print(f'Running {command[0].name}', flush=True)
            execute(*command)
        receipt['numeric_check_scripts'] = [str(k[0].relative_to(ROOT)) for k in scripts]
    if mode in ('all','figures'):
        figures = output / 'figures'
        with tempfile.TemporaryDirectory(prefix='jipm-figures-') as name:
            draw(figures, Path(name))
        results = compare_figures(figures)
        receipt['figure_comparison_to_v52'] = results
    (output/'paper_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if 'figure_comparison_to_v52' in receipt:
        failed = [name for name, result in results.items()
                  if not all(result[key] for key in ('all_text_tokens_match', 'pixel_match_72dpi',
                                                      'pixel_match_144dpi', 'pixel_match_288dpi'))
                  or result['max_dimension_difference_pt'] > 0.01]
        if failed:
            raise ValueError(f'Verify rendered figure text, visual comparison and dimensions for {failed}; see paper_receipt.json')
        print(f"Verified v52 data, printed labels and rendered pixels of {len(results)} figures.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check','figures','all'])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Use normal Python to enable the numeric verification checks.')
    if args.out.resolve().is_relative_to(ROOT):
        parser.error('Use an output directory outside the repository.')
    run(args.mode, args.out.resolve())
