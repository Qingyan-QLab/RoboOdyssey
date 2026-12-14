"""Verified per-sequence archives shared by producers and evaluators."""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
import errno
import fcntl
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

from .layout import read_json, sha256_file, write_json


def default_archive_dir():
    """Use one archive root across the sibling repositories, with an override."""
    configured = os.environ.get('ROBOODYSSEY_ARCHIVE_DIR')
    if configured:
        return Path(configured).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    if checkout.name == 'RoboOdyssey' and (checkout / '.git').exists():
        return checkout.parent / 'archives'
    return Path.cwd() / 'archives'


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8') + b'\n'


def compact_summary(value):
    """Keep identity and aggregate scalars; task details live only in the archive."""
    return {key: item for key, item in value.items()
            if not isinstance(item, (dict, list)) or key in {'sequence_identity', 'runtime_contract'}}


def _durable_json(path, value):
    write_json(path, value)
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def _name(value):
    name = PurePosixPath(value)
    if not value or name.is_absolute() or '..' in name.parts or '\\' in value:
        raise ValueError('invalid archive member: ' + value)
    return name.as_posix()


def verify_archive(path, *, expected_sha256=None):
    """Read every archived byte without extracting; reject missing/extra members."""
    path = Path(path).resolve()
    if expected_sha256 and sha256_file(path) != expected_sha256:
        raise ValueError('archive checksum mismatch: ' + str(path))
    with tarfile.open(path, 'r:') as archive:
        members = archive.getmembers()
        names = [_name(member.name) for member in members]
        if len(names) != len(set(names)) or any(not m.isfile() for m in members):
            raise ValueError('archive contains duplicate or non-file members')
        manifest = json.load(archive.extractfile('archive_manifest.json'))
        if manifest.get('format') != 'roboodyssey_archive_v1':
            raise ValueError('unsupported result archive')
        if set(names) != {'archive_manifest.json', *manifest['files']}:
            raise ValueError('archive inventory mismatch')
        for relative, expected in manifest['files'].items():
            _name(relative)
            digest = hashlib.sha256()
            with archive.extractfile(relative) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError('archive member checksum mismatch: ' + relative)
    return manifest


@contextmanager
def archive_directory(source, *, prefix=''):
    """Temporarily open a validated tar subtree for directory-based consumers."""
    source = Path(source).resolve()
    if source.is_dir():
        yield source
        return
    verify_archive(source)
    prefix = _name(prefix).rstrip('/') + '/' if prefix else ''
    with tempfile.TemporaryDirectory(prefix='roboodyssey-archive-') as temporary:
        root = Path(temporary)
        with tarfile.open(source, 'r:') as archive:
            for member in archive.getmembers():
                if not member.name.startswith(prefix):
                    continue
                relative = member.name[len(prefix):]
                if not relative:
                    continue
                destination = root / _name(relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as stream, destination.open('xb') as output:
                    shutil.copyfileobj(stream, output)
        yield root


def write_archive(directory, category, files, *, metadata):
    """Publish a content-addressed tar after readback and durable disk writes.

    Files map relative member names to Path objects or already encoded bytes.
    No media staging copy, extraction cache, or checksum sidecar is produced.
    """
    entries = {}
    for relative, source in files.items():
        relative = _name(relative)
        if relative == 'archive_manifest.json' or relative in entries:
            raise ValueError('reserved or duplicate archive member')
        if not isinstance(source, bytes):
            source = Path(source)
            if source.is_symlink() or not source.is_file():
                raise ValueError('archive source must be a regular file: ' + str(source))
        entries[relative] = source
    if not entries:
        raise ValueError('cannot archive an empty result')
    manifest = {'format': 'roboodyssey_archive_v1', 'schema_version': 1,
                'metadata': metadata, 'files': {
                    relative: hashlib.sha256(source).hexdigest() if isinstance(source, bytes) else sha256_file(source)
                    for relative, source in sorted(entries.items())}}
    encoded = _bytes(manifest)
    root = Path(directory).resolve() / _name(category)
    created = []
    parent = root
    while not parent.exists():
        created.append(parent)
        parent = parent.parent
    root.mkdir(parents=True, exist_ok=True)
    destination = root / (hashlib.sha256(encoded).hexdigest() + '.tar')
    if not destination.exists():
        descriptor, temporary = tempfile.mkstemp(prefix='.archive-', suffix='.tmp', dir=root)
        staging = Path(temporary)
        try:
            with os.fdopen(descriptor, 'wb') as output:
                with tarfile.open(fileobj=output, mode='w') as archive:
                    for relative, source in [('archive_manifest.json', encoded), *sorted(entries.items())]:
                        info = tarfile.TarInfo(relative)
                        info.mode = 0o644
                        if isinstance(source, bytes):
                            info.size = len(source)
                            archive.addfile(info, io.BytesIO(source))
                        else:
                            info.size = source.stat().st_size
                            with source.open('rb') as stream:
                                archive.addfile(info, stream)
                output.flush()
                os.fsync(output.fileno())
            if verify_archive(staging) != manifest:
                raise ValueError('archive readback differs from source')
            try:
                os.link(staging, destination)
            except FileExistsError:
                if verify_archive(destination) != manifest:
                    raise ValueError('existing archive has different content')
            except OSError as error:
                if error.errno not in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP}:
                    raise
                # Some shared filesystems do not support hard links. Serialize
                # publishers with one category lock, then atomically rename the
                # already fsynced and verified staging file on the same mount.
                # Recheck under the lock so concurrent content-addressed writes
                # never replace an independently published archive.
                with (root / '.publish.lock').open('a+b') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if destination.exists():
                        if verify_archive(destination) != manifest:
                            raise ValueError('existing archive has different content')
                    else:
                        os.replace(staging, destination)
            for directory in dict.fromkeys([root, *(path.parent for path in created)]):
                folder = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(folder)
                finally:
                    os.close(folder)
        finally:
            staging.unlink(missing_ok=True)
    elif verify_archive(destination) != manifest:
        raise ValueError('existing archive has different content')
    return {'path': str(destination), 'sha256': sha256_file(destination),
            'bytes': destination.stat().st_size, 'verified': True}


def score_result(root):
    """Retain scores and their configuration, without execution traces/media."""
    root = Path(root).resolve()
    original = read_json(root / 'manifest.json')
    if (original.get('artifact_schema') != 'benchmark_results'
            or original.get('schema_version') != 2 or original.get('kind') != 'run'):
        raise ValueError('score archives require a single current run')
    summary = read_json(root / 'summary.json')
    if summary.get('sequence_identity') != original['sequence_identity']:
        raise ValueError('run and summary sequence identities disagree')
    return {'format': 'roboodyssey_scores_v1', 'schema_version': 1,
            'sequence_identity': original['sequence_identity'],
            'manifest': {key: original[key] for key in
                         ('kind', 'sequence_identity', 'runtime_contract', 'sequences')},
            'summary': summary,
            'source': {name: read_json(root / name) for name in
                       ('run_config.json', 'provenance.json', 'synthesis_manifest.json')
                       if (root / name).is_file()},
            'raw_execution_retained': False, 'replay_available': False, 'rescore_available': False}


def read_scores(source):
    """Read stored scores from a tar or an archived run receipt, without unpacking."""
    source = Path(source).resolve()
    receipt = read_json(source / 'archive.json') if source.is_dir() else None
    path = Path(receipt['path']) if receipt else source
    verify_archive(path, expected_sha256=receipt['sha256'] if receipt else None)
    with tarfile.open(path, 'r:') as archive:
        result = json.load(archive.extractfile('results.json'))
    if result.get('format') != 'roboodyssey_scores_v1':
        raise ValueError('archive has no stored benchmark scores')
    return result


def prune_run(root, receipt):
    """Keep only a durable archive receipt and summary in this owned run."""
    root = Path(root).resolve()
    verify_archive(receipt['path'], expected_sha256=receipt['sha256'])
    summary = compact_summary(read_json(root / 'summary.json'))
    _durable_json(root / 'archive.json', receipt)
    _durable_json(root / 'summary.json', summary)
    _durable_json(root / 'manifest.json', {'artifact_schema': 'benchmark_score_receipt',
        'schema_version': 1, 'kind': 'archived_run', 'sequence_identity': summary['sequence_identity'],
        'archive': receipt, 'raw_execution_retained': False})
    for path in root.iterdir():
        if path.name in {'summary.json', 'archive.json', 'manifest.json'}:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def input_reference(scores, directory, *, sequence=None):
    """Pin a result to frozen inputs in the same archive directory."""
    from ..data import load_sequence
    if sequence is None:
        source = scores['source']
        binding = (source.get('synthesis_manifest.json', {}).get('input_archive')
                   or source.get('run_config.json', {}).get('input_archive')
                   or source.get('provenance.json', {}).get('dataset', {}).get('archive'))
        if not binding:
            raise ValueError('completed result needs its frozen sequence archive before cleanup')
        sequence = binding['path']
        if sha256_file(sequence) != binding['sha256']:
            raise ValueError('input archive changed after execution')
    frozen = load_sequence(sequence)
    identity = {key: frozen.manifest[key] for key in ('scene_id', 'sequence_id', 'scene_reference')}
    if identity != scores['sequence_identity']:
        raise ValueError('result and archived input identities disagree')
    expected = scores['source'].get('synthesis_manifest.json', {}).get('sequence_manifest_sha256')
    if expected and sha256_file(frozen.root / 'dataset_manifest.json') != expected:
        raise ValueError('result and archived sequence manifest disagree')
    receipt = archive_sequence(frozen, directory)
    return {'path': 'sequences/' + Path(receipt['path']).name, 'sha256': receipt['sha256']}


def archive_scores(root, directory, *, sequence=None, cleanup=True):
    root = Path(root).resolve()
    destination = Path(directory).resolve()
    if destination.is_relative_to(root):
        raise ValueError('archives must be outside the temporary run')
    existing = root / 'archive.json'
    if existing.exists():
        receipt = read_json(existing)
        if cleanup:
            prune_run(root, receipt)
        else:
            verify_archive(receipt['path'], expected_sha256=receipt['sha256'])
        return receipt
    result = score_result(root)
    if result['summary'].get('evaluation_valid') is not True:
        raise ValueError('cannot finalize invalid execution as scored results')
    reference = input_reference(result, destination, sequence=sequence)
    receipt = write_archive(destination, 'benchmark', {'results.json': _bytes(result)},
                            metadata={'kind': 'scores', 'sequence_identity': result['sequence_identity'],
                                      'sequence_archive': reference})
    if cleanup:
        prune_run(root, receipt)
    return receipt


def discard_failed_run(root, *, error):
    """Replace a finished failed attempt with one short failure record."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    _durable_json(root / 'failure.json', {'status': 'failed', 'error': str(error)[:1000],
                                        'process_files_deleted': True})
    for path in root.iterdir():
        if path.name == 'failure.json':
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def archive_scene(source, directory):
    """Publish the immutable scene used by Builder and downstream consumers."""
    from ..data import load_scene_version
    scene = load_scene_version(source)
    destination = Path(directory).resolve()
    if destination.is_relative_to(scene.directory):
        raise ValueError('archives must be outside frozen inputs')
    return write_archive(destination, 'scenes', {
        relative: scene.directory / relative
        for relative in {*scene.manifest['files'], 'scene_version.json'}},
        metadata={'kind': 'scene', 'scene_id': scene.manifest['scene_id'], 'scene_reference': scene.reference()})


def archive_sequence(sequence, directory):
    """Publish a sequence that resolves its pinned scene from the archive root."""
    from ..data import load_sequence
    frozen = load_sequence(sequence)
    destination = Path(directory).resolve()
    if destination.is_relative_to(frozen.root):
        raise ValueError('archives must be outside frozen inputs')
    scene_receipt = archive_scene(frozen.version, destination)
    receipt = write_archive(destination, 'sequences', {
        relative: frozen.root / relative
        for relative in {*frozen.manifest['files'], 'dataset_manifest.json'}},
        metadata={'kind': 'sequence', 'scene_id': frozen.manifest['scene_id'],
                  'sequence_id': frozen.manifest['sequence_id'],
                  'scene_reference': frozen.manifest['scene_reference'],
                  'sequence_manifest_sha256': sha256_file(frozen.root / 'dataset_manifest.json'),
                  'scene_archive': {
                      'path': 'scenes/' + Path(scene_receipt['path']).name,
                      'sha256': scene_receipt['sha256']}})
    return {**receipt, 'scene': scene_receipt}


def catalog_archives(directory):
    """Rebuild a review index from the actual verified archive files."""
    directory = Path(directory).resolve()
    entries = []
    origins = {}
    for journal in sorted((directory / 'migrations').glob('*.json')):
        migration = read_json(journal)
        for run in migration.get('runs', []):
            if run.get('archive'):
                origins.setdefault(Path(run['archive']['path']).name, []).append(run['directory'])
    sections = ['# 归档审查清单', '', '目录内的归档包及包内校验清单是仓库间接口。此索引可由 `python -m roboodyssey archive-list <归档根目录>` 重建。', '']
    for category, label in [('scenes', '冻结场景'), ('sequences', '冻结序列'),
                            ('benchmark', '评分结果'), ('training', '最终 UDS')]:
        sections += ['## ' + label, '', '| 归档文件 | 场景／序列与版本 | 容量 MiB | 来源／内容 |', '|---|---|---:|---|']
        for path in sorted((directory / category).glob('*.tar')):
            manifest = verify_archive(path)
            metadata = manifest['metadata']
            entry = {'path': path.relative_to(directory).as_posix(),
                     'sha256': sha256_file(path), 'bytes': path.stat().st_size,
                     'metadata': metadata, 'files': sorted(manifest['files']),
                     'historical_runs': origins.get(path.name, [])}
            with tarfile.open(path, 'r:') as archive:
                if category == 'sequences':
                    sequence = json.load(archive.extractfile('dataset_manifest.json'))
                    entry['tasks'] = []
                    for session in sequence['sessions']:
                        public = json.load(archive.extractfile(session['session']))
                        entry['tasks'].extend({'session_id': session['session_id'], 'task_id': task['task_id'],
                                               'instruction': task['instruction']} for task in public['tasks'])
                elif category in {'benchmark', 'training'}:
                    scores = json.load(archive.extractfile('results.json'))
                    entry['summary'] = compact_summary(scores['summary'])
            identity = metadata.get('sequence_identity', metadata)
            reference = identity.get('scene_reference', metadata.get('scene_reference', {}))
            title = ' / '.join(str(value) for value in (identity.get('scene_id'), identity.get('sequence_id'), reference.get('revision')) if value)
            detail = ', '.join(entry['historical_runs']) or ('%s 个文件' % len(entry['files']))
            if metadata.get('execution_backend'):
                detail += '; ' + metadata['execution_backend']
            sections.append(f'| [{path.name}]({path}) | {title} | {entry["bytes"] / 1048576:.2f} | {detail} |')
            entries.append(entry)
        sections.append('')
    sections += ['## 序列任务明细', '']
    for entry in entries:
        if 'tasks' not in entry:
            continue
        sections += ['### ' + entry['metadata']['scene_reference']['revision'], '',
                     '[' + entry['path'] + '](' + str(directory / entry['path']) + ')', '',
                     '| Session | Task | 冻结指令 |', '|---|---|---|']
        for task in entry['tasks']:
            instruction = str(task['instruction']).replace('|', '\\|').replace('\n', '<br>')
            sections.append(f'| {task["session_id"]} | {task["task_id"]} | {instruction} |')
        sections.append('')
    catalog = {'format': 'roboodyssey_archive_catalog_v1', 'archives': entries,
               'archive_count': len(entries), 'archive_bytes': sum(entry['bytes'] for entry in entries)}
    _durable_json(directory / 'catalog.json', catalog)
    writeup = directory / 'README.md'
    temporary = writeup.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(sections) + '\n', encoding='utf-8')
    temporary.replace(writeup)
    return {'index': str(directory / 'catalog.json'), 'review': str(writeup),
            'archives': len(entries), 'bytes': catalog['archive_bytes']}


def main(argv=None, *, check_only=False, catalog_only=False):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    if not check_only and not catalog_only:
        parser.add_argument('--archive-dir', type=Path, default=default_archive_dir())
        parser.add_argument('--sequence', type=Path, help='frozen sequence archive for a historical raw run')
    args = parser.parse_args(argv)
    if catalog_only:
        result = catalog_archives(args.source)
    elif check_only:
        manifest = verify_archive(args.source)
        result = {'valid': True, 'files': len(manifest['files']), 'metadata': manifest['metadata']}
    else:
        result = archive_scores(args.source, args.archive_dir, sequence=args.sequence)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
