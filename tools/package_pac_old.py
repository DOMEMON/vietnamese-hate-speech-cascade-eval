"""Conservative, non-destructive cold archive of completed training artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import time
import zipfile
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY = Path('D:/CODEFPT/dpl/final')
STAGE = ROOT / 'PAC_old'
AUDIT = ROOT / 'audits/storage_archive_20261025'
ARCHIVE = ROOT / 'PAC_old.zip'
GIB = 1024 ** 3
RECENT = {'boundary_contrast_v1', 'boundary_contrast_smoke_v1'}
MODEL_SUFFIXES = {'.pt', '.pth', '.bin', '.safetensors', '.npy', '.npz', '.pkl'}
LATEX_SUFFIXES = {'.aux', '.blg', '.fls', '.fdb_latexmk', '.synctex.gz'}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def inside(root, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f'Outside expected source tree: {path}')
    return resolved


def source_files(root, errors):
    def onerror(error):
        errors.append({'path': error.filename, 'error': str(error)})
    found = []
    for current, directories, names in os.walk(root, followlinks=False, onerror=onerror):
        directory = Path(current)
        kept = []
        for name in directories:
            p = directory / name
            if p == STAGE or p == AUDIT:
                continue
            try:
                attributes = p.stat(follow_symlinks=False).st_file_attributes
                if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    errors.append({'path': str(p), 'error': 'Skipped reparse point; never followed'})
                    continue
            except OSError as error:
                onerror(error)
                continue
            kept.append(name)
        directories[:] = kept
        for name in names:
            p = directory / name
            if p == ARCHIVE or p.name.startswith('PAC_old.zip.'):
                continue
            try:
                attributes = p.stat(follow_symlinks=False).st_file_attributes
                if p.is_symlink() or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    errors.append({'path': str(p), 'error': 'Skipped linked file'})
                    continue
                found.append(p)
            except OSError as error:
                onerror(error)
    return found


def referenced_models(files):
    protected, errors = {}, []
    def visit(value, document):
        if isinstance(value, dict):
            for k, v in value.items():
                visit(k, document)
                visit(v, document)
        elif isinstance(value, list):
            for v in value:
                visit(v, document)
        elif isinstance(value, str) and len(value) < 2048:
            try:
                p = Path(value)
                if p.suffix.lower() not in MODEL_SUFFIXES:
                    return
                candidates = [p] if p.is_absolute() else [ROOT / p, LEGACY / p, document.parent / p]
                for candidate in candidates:
                    resolved = candidate.resolve()
                    if resolved.is_relative_to(ROOT) or resolved.is_relative_to(LEGACY):
                        if resolved.is_file():
                            protected.setdefault(str(resolved), []).append(str(document))
            except (OSError, ValueError):
                return
    for p in files:
        if p.suffix.lower() != '.json' or any(x in {'.venv', 'dataset', 'data', 'tokenizer'} for x in p.parts):
            continue
        if p.stat().st_size > 32 * 1024 ** 2:
            errors.append({'path': str(p), 'error': 'Oversized JSON excluded from reference scan'})
            continue
        try:
            visit(load(p), p)
        except (ValueError, OSError, UnicodeError) as error:
            errors.append({'path': str(p), 'error': f'Cannot parse reference metadata: {error}'})
    return protected, errors


def classify(path, root, protected):
    relative = path.relative_to(root)
    parts = relative.parts
    if str(path.resolve()) in protected:
        return None
    if root == ROOT:
        if len(parts) >= 2 and parts[0] == 'experiments' and parts[1] not in RECENT and path.name == 'last_checkpoint.pt':
            result = path.parent / 'result.json'
            if result.is_file():
                data = load(result)
                if isinstance(data, dict) and (data.get('updates_completed', 0) > 0 or data.get('primary_dev')):
                    return '01_NLP_journal', 'Resume-only state of completed older run; keep selected model and metrics locally'
    else:
        if path.name == 'best_model.pt' and any('smoke' in part.lower() for part in parts[:-1]):
            if (path.parent / 'results.json').is_file() or (path.parent / 'result.json').is_file():
                return '02_PAC_project', 'Legacy smoke-test model; not a selected full-experiment model'
        if len(parts) >= 2 and parts[:2] == ('report_final', 'paper_archive_20260731'):
            if path.suffix.lower() not in MODEL_SUFFIXES:
                return '02_PAC_project', 'Explicitly archived superseded paper package; current sources retained'
        if path.name == 'report_final.rar' and len(parts) == 1:
            return '02_PAC_project', 'Old report snapshot; unpacked report_final and official camera-ready retained'
        if parts[0] in {'IEEE_ETECOM', 'ETE_ACCEPT', 'ETE_RE', 'report_final'} and any(path.name.endswith(s) for s in LATEX_SUFFIXES):
            return '02_PAC_project', 'Regenerable LaTeX build auxiliary; tex/bib/figures/PDF retained'
    return None


def make_plan():
    if ARCHIVE.exists():
        raise FileExistsError('PAC_old.zip already exists; never replace a completed archive')
    errors = []
    inventories = {r: source_files(r, errors) for r in (ROOT, LEGACY)}
    protected, parse_errors = referenced_models([p for files in inventories.values() for p in files])
    selected, overview = [], {}
    for root, files in inventories.items():
        overview[str(root)] = {'files': len(files), 'bytes': sum(p.stat().st_size for p in files)}
        for p in files:
            choice = classify(p, root, protected)
            if choice is None:
                continue
            prefix, reason = choice
            info = p.stat()
            relative = p.relative_to(root)
            selected.append({'source': str(inside(root, p)), 'root': str(root), 'relative': relative.as_posix(),
                             'destination': (Path(prefix) / relative).as_posix(), 'reason': reason,
                             'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns})
    # Include only small, structured context, never raw datasets or credentials.
    by_source = {r['source']: r for r in selected}
    for entry in list(selected):
        if Path(entry['source']).suffix != '.pt':
            continue
        for name in ('result.json', 'results.json', 'metadata.json', 'history.json'):
            p = Path(entry['source']).parent / name
            if not p.is_file() or str(p.resolve()) in by_source:
                continue
            info = p.stat()
            item = dict(entry, source=str(p.resolve()), relative=p.relative_to(Path(entry['root'])).as_posix(),
                        destination=(Path(entry['destination']).parent / name).as_posix(), bytes=info.st_size,
                        mtime_ns=info.st_mtime_ns, reason='Small run context accompanying archived checkpoint')
            by_source[item['source']] = item
            selected.append(item)
    selected.sort(key=lambda r: r['destination'])
    names = [r['destination'].casefold() for r in selected]
    if len(set(names)) != len(names):
        raise ValueError('Archive path collision')
    total = sum(r['bytes'] for r in selected)
    free = shutil.disk_usage(ROOT).free
    if total + 12 * GIB > free:
        raise RuntimeError(f'Insufficient conservative space: source={total/GIB:.2f}GiB free={free/GIB:.2f}GiB; no files staged')
    plan = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'roots': overview,
            'files': selected, 'selected_files': len(selected), 'selected_bytes': total,
            'free_bytes_at_plan': free, 'scan_errors': errors, 'metadata_parse_errors': parse_errors,
            'protected_model_count': len(protected), 'protected_models': protected,
            'source_policy': 'No source moves, edits or deletions. Same-volume hardlinks used only for staging.',
            'keep_policy': ['All raw/processed datasets and environments', 'All paper sources, final PDFs and presentations except explicit old archive',
                            'All full-experiment best models and metadata', 'All boundary_contrast_v1 and boundary_contrast_smoke_v1 artifacts',
                            'All model files referenced by scanned JSON metadata', 'All inaccessible paths and ambiguous/uncompleted runs']}
    dump(AUDIT / 'inventory_plan.json', plan)
    print(json.dumps({'plan': str(AUDIT / 'inventory_plan.json'), 'selected_files': len(selected),
                      'selected_gib': total/GIB, 'free_gib': free/GIB, 'protected_models': len(protected),
                      'scan_errors': len(errors), 'metadata_parse_errors': len(parse_errors),
                      'by_reason_files': dict(Counter(r['reason'] for r in selected))}, indent=2), flush=True)
    return plan


class DigestWriter:
    """Non-seekable stream makes ZIP data descriptors and a one-pass archive hash."""
    def __init__(self, file):
        self.file, self.digest, self.position = file, hashlib.sha256(), 0
    def write(self, data):
        written = self.file.write(data)
        if written != len(data):
            raise OSError('Short archive write')
        self.digest.update(data)
        self.position += written
        return written
    def tell(self):
        return self.position
    def flush(self):
        self.file.flush()


class TensorZipFile(zipfile.ZipFile):
    def _open_to_write(self, zinfo, force_zip64=False):
        stream = super()._open_to_write(zinfo, force_zip64=force_zip64)
        if zinfo.compress_type == zipfile.ZIP_DEFLATED:
            # Python 3.11 writer hook; the format remains ordinary ZIP Deflate.
            # RLE avoids expensive dictionary search on float tensors and zero Adam slots.
            stream._compressor = zlib.compressobj(1, zlib.DEFLATED, -15, zlib.DEF_MEM_LEVEL, zlib.Z_RLE)
        return stream


def unchanged(entry):
    source = inside(Path(entry['root']), Path(entry['source']))
    info = source.stat()
    if info.st_size != entry['bytes'] or info.st_mtime_ns != entry['mtime_ns']:
        raise RuntimeError(f'Source changed since inventory: {source}')
    return source


def stage_plan(plan):
    STAGE.mkdir(exist_ok=True)
    for entry in plan['files']:
        source = unchanged(entry)
        destination = inside(STAGE, STAGE / entry['destination'])
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if not os.path.samefile(source, destination):
                raise RuntimeError(f'Staging path already contains different data: {destination}')
        else:
            os.link(source, destination)
    text = ('# PAC_old - private cold archive\n\n'
            'This archive contains older completed-run resume states, legacy smoke models, '
            'superseded paper snapshots and regenerable build files.\n'
            'Current paper/source/datasets, full-run selected models and the recent boundary benchmark remain local.\n\n'
            '01_NLP_journal/ preserves paths relative to D:/CODEFPT/NLP_journal.\n'
            '02_PAC_project/ preserves paths relative to D:/CODEFPT/dpl/final.\n'
            'MANIFEST.json records every archived source path, purpose, size and SHA-256.\n'
            'Extract into a separate temporary directory first; restore only the required relative paths.\n\n'
            'No original files were moved or deleted. The local PAC_old folder uses NTFS hardlinks, '
            'not duplicate checkpoint copies. ZIP entries contain real standalone file bytes.\n'
            'Do not edit staged files: a hardlink shares its original file content.\n'
            'Creating this ZIP does not itself free disk space. Removing original files AND their staging '
            'hardlinks requires a separate verified cleanup after the private Drive upload is confirmed.\n'
            'Keep the Drive archive private; do not publish project assets or restricted data.\n\n'
            'IMPORTANT CLEANUP POLICY:\n'
            'Archive inclusion is NOT permission to delete every original listed in the manifest.\n'
            'Result/results/history/metadata JSON files accompany checkpoints only for context.\n'
            'Keep those result and provenance files at their original locations for research audits.\n'
            'Only separately approved redundant checkpoints/build snapshots may be removed later,\n'
            'after verifying the final archive and confirming the private Drive upload.\n')
    (STAGE / '00_README.txt').write_text(text, encoding='utf-8')
    dump(STAGE / 'INVENTORY.json', plan)


def pack(plan):
    if ARCHIVE.exists():
        raise FileExistsError('Completed ZIP already exists')
    temporary = ARCHIVE.with_suffix('.zip.partial')
    if temporary.exists():
        raise FileExistsError('Partial ZIP exists; inspect before creating another archive')
    stage_plan(plan)
    status_path = AUDIT / 'progress.json'
    completed, hashed = 0, []
    started, last_report = time.monotonic(), 0.
    status = {'phase': 'packing', 'total_files': len(plan['files']), 'total_source_bytes': plan['selected_bytes'], 'source_files_deleted': 0}
    def update(**values):
        nonlocal last_report
        status.update(values, elapsed_seconds=time.monotonic()-started, updated_at_utc=datetime.now(timezone.utc).isoformat())
        dump(status_path, status)
        last_report = time.monotonic()
    try:
        with temporary.open('xb') as raw:
            writer = DigestWriter(raw)
            with TensorZipFile(writer, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
                for i, entry in enumerate(plan['files']):
                    source = unchanged(entry)
                    staged = STAGE / entry['destination']
                    if not os.path.samefile(source, staged):
                        raise RuntimeError('Staging link no longer matches source')
                    digest, offset = hashlib.sha256(), 0
                    arcname = 'PAC_old/' + entry['destination']
                    with staged.open('rb') as original, z.open(arcname, 'w', force_zip64=True) as target:
                        while block := original.read(4 * 1024**2):
                            target.write(block)
                            digest.update(block)
                            offset += len(block)
                            if time.monotonic() - last_report > 10:
                                if shutil.disk_usage(ROOT).free < 5 * GIB:
                                    raise RuntimeError('Free disk below safety reserve; partial archive retained')
                                update(completed_files=i, source_bytes_packed=completed+offset,
                                       current_file=entry['destination'], zip_bytes=writer.position)
                    unchanged(entry)
                    if offset != entry['bytes']:
                        raise RuntimeError('Source size mismatch')
                    hashed.append(dict(entry, sha256=digest.hexdigest().upper(), archive_member=arcname))
                    completed += offset
                    update(completed_files=i+1, source_bytes_packed=completed,
                           current_file=entry['destination'], zip_bytes=writer.position)
                manifest = {k: v for k, v in plan.items() if k not in {'files', 'protected_models'}}
                manifest['files'] = hashed
                manifest['compression'] = 'Standard ZIP Deflate with zlib Z_RLE strategy, ZIP64 enabled'
                dump(STAGE / 'MANIFEST.json', manifest)
                for name in ('00_README.txt', 'INVENTORY.json', 'MANIFEST.json'):
                    z.write(STAGE / name, 'PAC_old/' + name)
            writer.flush()
            os.fsync(raw.fileno())
            archive_sha = writer.digest.hexdigest().upper()
        update(phase='verifying', verified_files=0, verified_source_bytes=0)
        verified_bytes = 0
        with zipfile.ZipFile(temporary) as z:
            names = [v.filename for v in z.infolist()]
            expected = [r['archive_member'] for r in hashed] + ['PAC_old/' + n for n in ('00_README.txt', 'INVENTORY.json', 'MANIFEST.json')]
            if names != expected or len(set(names)) != len(names):
                raise RuntimeError('ZIP member list mismatch')
            if json.loads(z.read('PAC_old/MANIFEST.json')) != manifest:
                raise RuntimeError('Embedded manifest differs')
            for i, entry in enumerate(hashed):
                digest = hashlib.sha256()
                info = z.getinfo(entry['archive_member'])
                if info.file_size != entry['bytes']:
                    raise RuntimeError('ZIP member size mismatch')
                offset = 0
                with z.open(info) as source:
                    while block := source.read(4 * 1024**2):
                        digest.update(block)
                        offset += len(block)
                        if time.monotonic() - last_report > 10:
                            update(verified_files=i, verified_source_bytes=verified_bytes+offset,
                                   current_file=entry['destination'])
                if digest.hexdigest().upper() != entry['sha256']:
                    raise RuntimeError('ZIP payload SHA-256 mismatch')
                unchanged(entry)
                verified_bytes += offset
                update(verified_files=i+1, verified_source_bytes=verified_bytes, current_file=entry['destination'])
            for name in ('00_README.txt', 'INVENTORY.json'):
                if z.read('PAC_old/' + name) != (STAGE / name).read_bytes():
                    raise RuntimeError('ZIP supporting document mismatch')
        os.replace(temporary, ARCHIVE)
        result = {'archive': str(ARCHIVE), 'archive_sha256_written_stream': archive_sha,
                  'archive_bytes': ARCHIVE.stat().st_size, 'source_bytes': plan['selected_bytes'],
                  'archived_source_files': len(hashed), 'all_payloads_sha256_and_crc_verified': True,
                  'compression': 'ZIP_DEFLATED / Z_RLE / ZIP64',
                  'source_files_deleted': 0, 'sources_unchanged_by_size_mtime': True,
                  'staging': str(STAGE), 'staging_mode': 'same-volume hardlinks',
                  'scan_errors': plan['scan_errors'], 'elapsed_seconds': time.monotonic()-started}
        dump(AUDIT / 'verification.json', result)
        (ROOT / 'PAC_old.zip.sha256').write_text(archive_sha + '  PAC_old.zip\n', encoding='ascii')
        update(phase='complete', **result)
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as error:
        update(phase='failed', error=str(error))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pack', action='store_true')
    args = parser.parse_args()
    if args.pack:
        pack(load(AUDIT / 'inventory_plan.json'))
    else:
        make_plan()


if __name__ == '__main__':
    main()
