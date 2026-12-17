"""Verify ZIP manifests and the historical PDF tables against the archived CSVs."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from pypdf import PdfReader


def manifest(path):
    with ZipFile(path) as archive:
        entries = archive.read('SHA256SUMS.txt').decode('utf8').splitlines()
        for line in entries:
            expected, file = line.split('  ', 1)
            assert sha256(archive.read(file)).hexdigest() == expected, (path, file)
        assert len(entries) == len(set(l.split('  ', 1)[1] for l in entries))
        files={item.filename for item in archive.infolist() if not item.is_dir()}
        assert files-{l.split('  ', 1)[1] for l in entries} == {'SHA256SUMS.txt'}
        return dict(archive=path.name, files=len(entries), sha256=sha256(path.read_bytes()).hexdigest())


def read_csv(archive, file):
    return list(csv.DictReader(StringIO(archive.read('tables/by_cell/'+file).decode('utf8'))))


def pdf_tables(file, input_dir):
    document = PdfReader(file)
    for name in ('01_counts_and_figures.zip','02_replicate_scores.zip'):
        assert document.attachments[name] == [(input_dir/name).read_bytes()]
    with ZipFile(input_dir/'01_counts_and_figures.zip') as archive:
        u = read_csv(archive, 'size_univariate_native_wide.csv')
        v = read_csv(archive, 'size_5d_native_wide.csv')
        a,b = [page.extract_text(extraction_mode='layout') for page in document.pages]
        row_text = lambda s: [line.split() for line in s.splitlines()]
        first = [[int(x) for x in row[-8:]] for row in row_text(a)
                 if len(row) in (8,9) and all(x.isdigit() for x in row[-8:])
                 and row[-8] in {r['N'] for r in u}]
        last = [[x if x != '—' else 'NA' for x in row[-8:]] for row in row_text(b)
                if len(row) in (8,9,10) and row[-8] in ('100','300','500')
                and all(x.isdigit() or x=='—' for x in row[-8:])]
        assert first == [[int(r[key]) for key in r if key not in ('coupling','reps')] for r in u]
        assert last == [[r[key] for key in r if key not in ('model','rho','reps')] for r in v]
    return dict(pages=len(document.pages), embedded_ZIPs_match=2, original_1d_rows=len(first),original_5d_rows=len(last))


def audit(input_dir,pdf):
    files=['01_counts_and_figures.zip','02_replicate_scores.zip','Hidden_pairing_programs.zip']
    results={'zip_manifests':[manifest(input_dir/f) for f in files]}
    if pdf is not None:
        results['pdf']=pdf_tables(pdf,input_dir)
    return results


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--inputs',type=Path,required=True)
    cli.add_argument('--pdf',type=Path)
    cli.add_argument('--out',type=Path)
    args=cli.parse_args()
    result=json.dumps(audit(args.inputs,args.pdf),ensure_ascii=False,indent=2)+'\n'
    if args.out:
        args.out.write_text(result,encoding='utf8')
    print(result)
