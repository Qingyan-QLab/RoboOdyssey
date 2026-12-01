"""Read verified archive interfaces with temporary, automatically removed data."""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from weakref import WeakValueDictionary

from ..artifacts.layout import sha256_file, write_json


_WORKSPACES = WeakValueDictionary()
_WORKSPACE_ROOTS = WeakValueDictionary()
_UNCLAIMED = {}


def _copy_or_link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


class _ArchiveWorkspace:
    def __init__(self, source, checksum):
        from ..artifacts.archive import verify_archive
        self.source, self.sha256 = source, checksum
        self.metadata = verify_archive(source, expected_sha256=checksum)['metadata']
        self.temporary = tempfile.TemporaryDirectory(prefix='roboodyssey-input-')
        self.root = Path(self.temporary.name)
        try:
            self._open()
        except BaseException:
            self.temporary.cleanup()
            raise

    def _open(self):
        from ..artifacts.archive import _name
        with tarfile.open(self.source, 'r:') as archive:
            kind = self.metadata.get('kind')
            if kind == 'scene':
                manifest = json.load(archive.extractfile('scene_version.json'))
                revision = _name(manifest['revision'])
                destination = self.root / 'scene_versions' / revision
                self.scene_source = self.source
            elif kind == 'sequence':
                sequence = json.load(archive.extractfile('dataset_manifest.json'))
                reference = self.metadata['scene_archive']
                relative = PurePosixPath(_name(reference['path']))
                if len(relative.parts) != 2 or relative.parts[0] != 'scenes':
                    raise ValueError('sequence archive must reference scenes/<file>.tar')
                archive_root = self.source.parent.parent
                self.scene_source = (archive_root / str(relative)).resolve()
                if not self.scene_source.is_relative_to(archive_root):
                    raise ValueError('scene archive reference escapes archive directory')
                scene = _workspace(self.scene_source, expected_sha256=reference['sha256'])
                self.scene_workspace = scene
                if scene.metadata.get('kind') != 'scene':
                    raise ValueError('sequence reference is not a scene archive')
                scene_root = discover_root(scene.root)
                index = json.loads((scene_root / 'scene_manifest.json').read_text())
                revision = index['default_revision']
                source_version = scene_root / 'scene_versions' / revision
                manifest = json.loads((source_version / 'scene_version.json').read_text())
                if sequence['scene_reference'] != {'revision': revision,
                        'manifest_sha256': sha256_file(source_version / 'scene_version.json')}:
                    raise ValueError('sequence archive scene binding mismatch')
                for file in source_version.rglob('*'):
                    if file.is_file():
                        _copy_or_link(file, self.root / 'scene_versions' / revision / file.relative_to(source_version))
                destination = self.root / 'sequences' / _name(sequence['sequence_id'])
            else:
                raise ValueError('input archive must contain a frozen scene or sequence')
            for member in archive.getmembers():
                if member.name == 'archive_manifest.json':
                    continue
                target = destination / _name(member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as stream, target.open('xb') as output:
                    shutil.copyfileobj(stream, output)
        version = self.root / 'scene_versions' / revision
        index = {'schema_version': 1, 'format': 'cl_scene_collection_v1',
                 'scene_id': manifest['scene_id'], 'default_revision': revision,
                 'versions': {revision: {'manifest': f'scene_versions/{revision}/scene_version.json',
                                       'sha256': sha256_file(version / 'scene_version.json')}},
                 'sequences': {}}
        if kind == 'sequence':
            sid = sequence['sequence_id']
            index['sequences'][sid] = {'manifest': f'sequences/{sid}/dataset_manifest.json',
                'sha256': sha256_file(destination / 'dataset_manifest.json'), 'revision': revision}
        write_json(self.root / 'scene_manifest.json', index)


def _workspace(source, *, expected_sha256=None):
    checksum = sha256_file(source)
    if expected_sha256 is not None and checksum != expected_sha256:
        raise ValueError('input archive checksum mismatch: ' + str(source))
    key = (str(source), checksum)
    workspace = _WORKSPACES.get(key)
    if workspace is None:
        workspace = _ArchiveWorkspace(source, checksum)
        _WORKSPACES[key] = workspace
        _WORKSPACE_ROOTS[str(workspace.root)] = workspace
    return workspace


def claim_workspace(root):
    """Bind temporary extraction lifetime to the public loaded data object."""
    root = Path(root).resolve()
    for candidate in (root, *root.parents):
        workspace = _WORKSPACE_ROOTS.get(str(candidate))
        if workspace is not None:
            _UNCLAIMED.pop(str(workspace.root), None)
            return workspace
    return None


def cleanup_archive_inputs():
    """Remove owned extraction copies before an SDK can exit the interpreter."""
    workspaces = {id(value): value for value in [*_WORKSPACES.values(), *_UNCLAIMED.values()]}
    for workspace in workspaces.values():
        workspace.temporary.cleanup()
    _UNCLAIMED.clear()
    _WORKSPACES.clear()
    _WORKSPACE_ROOTS.clear()


def is_interface_archive(source, *, kind=None):
    source = Path(source).expanduser().resolve()
    if not source.is_file() or not tarfile.is_tarfile(source):
        return False
    with tarfile.open(source, 'r:*') as archive:
        try:
            member = archive.getmember('archive_manifest.json')
        except KeyError:
            return False
        if not member.isfile():
            raise ValueError('archive manifest must be a regular file')
        manifest = json.load(archive.extractfile(member))
    return (manifest.get('format') == 'roboodyssey_archive_v1'
            and (kind is None or manifest.get('metadata', {}).get('kind') == kind))


def discover_root(folder: Path) -> Path:
    """Accept a collection, a sequence, or the published wrapper directory."""
    for candidate in (folder, folder/'session/preparation/collection', folder/'preparation/collection'):
        if any((candidate/name).is_file() for name in ('scene_manifest.json', 'dataset_manifest.json', 'scene_version.json')):
            return candidate
    raise ValueError(f'no scene_manifest.json or dataset_manifest.json under {folder}')


def dataset_root(source: str | Path) -> Path:
    source = Path(source).expanduser().resolve()
    if source.is_dir():
        return discover_root(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not tarfile.is_tarfile(source):
        raise ValueError(f'dataset must be a directory or a tar archive: {source}')
    if is_interface_archive(source):
        workspace = _workspace(source)
        _UNCLAIMED[str(workspace.root)] = workspace
        return workspace.root
    digest = sha256_file(source)
    cache_base = Path(os.environ.get('BENCHMARK_DATA_CACHE',
        str(Path(os.environ.get('XDG_CACHE_HOME', str(Path.home()/'.cache')))/'longterm-indoor-benchmark/datasets'))).expanduser().resolve()
    cache_base.mkdir(parents=True, exist_ok=True)
    target = cache_base/digest
    if target.exists():
        return discover_root(target)
    staging = Path(tempfile.mkdtemp(prefix=f'.{digest[:12]}-', dir=cache_base))
    try:
        seen = set()
        with tarfile.open(source, 'r:*') as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if name.is_absolute() or '..' in name.parts or '\\' in member.name:
                    raise ValueError(f'archive path escapes dataset: {member.name}')
                if not member.isdir() and not member.isfile():
                    raise ValueError(f'archive links/special files are unsupported: {member.name}')
                destination = staging.joinpath(*name.parts)
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                if name.as_posix() in seen:
                    raise ValueError(f'duplicate archive member: {member.name}')
                seen.add(name.as_posix())
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as stream, destination.open('xb') as output:
                    shutil.copyfileobj(stream, output)
        discover_root(staging)
        (staging/'.benchmark_archive.json').write_text(json.dumps(
            {'schema_version': 1, 'sha256': digest, 'source_name': source.name})+'\n')
        try:
            staging.rename(target)
        except OSError:
            if not target.is_dir():
                raise
        return discover_root(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def resource_root(source: str | Path, manifest_name: str) -> Path:
    """Resolve a standalone Scene/Session directory or safe tar into the cache."""
    if manifest_name not in {"scene_resources.json", "session_resources.json"}:
        raise ValueError("unsupported resource manifest")
    source = Path(source).expanduser().resolve()

    def locate(folder: Path) -> Path:
        candidates = [folder, *(p for p in folder.iterdir() if p.is_dir())]
        matches = [p for p in candidates if (p / manifest_name).is_file()]
        if len(matches) != 1:
            raise ValueError(f"expected one {manifest_name} under {folder}")
        return matches[0]

    if source.is_dir():
        return locate(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not tarfile.is_tarfile(source):
        raise ValueError(f"resource source must be a directory or tar archive: {source}")
    digest = sha256_file(source)
    cache_base = Path(os.environ.get("BENCHMARK_DATA_CACHE",
        str(Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) /
            "longterm-indoor-benchmark/datasets"))).expanduser().resolve() / "resources"
    cache_base.mkdir(parents=True, exist_ok=True)
    target = cache_base / digest
    if target.exists():
        return locate(target)
    staging = Path(tempfile.mkdtemp(prefix=f".{digest[:12]}-", dir=cache_base))
    try:
        seen = set()
        with tarfile.open(source, "r:*") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if name.is_absolute() or ".." in name.parts or "\\" in member.name:
                    raise ValueError(f"archive path escapes resource root: {member.name}")
                if not member.isdir() and not member.isfile():
                    raise ValueError(f"archive links/special files are unsupported: {member.name}")
                destination = staging.joinpath(*name.parts)
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                if name.as_posix() in seen:
                    raise ValueError(f"duplicate archive member: {member.name}")
                seen.add(name.as_posix())
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as stream, destination.open("xb") as output:
                    shutil.copyfileobj(stream, output)
        locate(staging)
        try:
            staging.rename(target)
        except OSError:
            if not target.is_dir():
                raise
        return locate(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def scene_source_format(source: str | Path) -> str:
    """Identify one scene contract without falling back after a validation error.

    Match the same directory layouts as the two explicit loaders. Mixed inputs
    are ambiguous and require the caller to select a loader explicitly.
    """
    source = Path(source).expanduser().resolve()
    frozen_names = {"scene_manifest.json", "dataset_manifest.json", "scene_version.json"}
    frozen_parents = {(), ("session", "preparation", "collection"), ("preparation", "collection")}
    resource = frozen = False
    if source.is_dir():
        resource_roots = [source, *(path for path in source.iterdir() if path.is_dir())]
        resource = any((path / "scene_resources.json").is_file() for path in resource_roots)
        frozen = any((source.joinpath(*parent) / name).is_file()
                     for parent in frozen_parents for name in frozen_names)
    elif source.is_file():
        if not tarfile.is_tarfile(source):
            raise ValueError(f"scene source must be a directory or tar archive: {source}")
        with tarfile.open(source, "r:*") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if name.is_absolute() or ".." in name.parts or "\\" in member.name:
                    raise ValueError(f"archive path escapes scene source: {member.name}")
                if not member.isfile():
                    continue
                if name.name == "scene_resources.json" and len(name.parts) in {1, 2}:
                    resource = True
                if name.name in frozen_names and name.parts[:-1] in frozen_parents:
                    frozen = True
    else:
        raise FileNotFoundError(source)
    if resource and frozen:
        raise ValueError("ambiguous scene source: use load_scene_spec or load_scene_version explicitly")
    if not resource and not frozen:
        raise ValueError(f"no scene resource or published scene manifest under {source}")
    return "resource" if resource else "frozen"
