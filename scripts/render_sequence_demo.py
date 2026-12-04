"""Record a complete sequence with a JSONL agent and join its verified videos."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from roboodyssey.artifacts.layout import session_dir, video_dir
from roboodyssey.scenes.dataset_loader import BenchmarkDataset


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent-cmd', required=True, help='JSONL agent or Oracle adapter command')
    parser.add_argument('--dataset', type=Path, default=root / 'dataset/validation_6x3_20261114/scene000004/collection')
    parser.add_argument('--sequence', default='seq_0001')
    parser.add_argument('--output', type=Path, required=True, help='new run directory')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    args = parser.parse_args()
    if not os.environ.get('ISAACSIM_PYTHON') and not os.environ.get('ISAACSIM_ROOT'):
        parser.error('set ISAACSIM_PYTHON or ISAACSIM_ROOT')

    dataset = BenchmarkDataset(args.dataset.resolve(), sequence_id=args.sequence)
    scene, = dataset.scene_ids()
    output = args.output.resolve()
    subprocess.run([
        str(root / 'run_benchmark.sh'), '--dataset', str(args.dataset.resolve()),
        '--sequence', args.sequence, '--agent-cmd', args.agent_cmd,
        '--run-directory', str(output), '--gpu', str(args.gpu),
        '--record-video', '--video-layout', 'front_overview', '--ffmpeg', args.ffmpeg,
    ], check=True)

    summary = json.loads((output / 'summary.json').read_text())
    if summary.get('evaluation_valid') is not True or summary.get('task_success_rate') != 1:
        raise SystemExit(f'Incomplete demonstration. See {output / "summary.json"}')

    playlist = []
    for session in dataset.sessions(scene):
        folder = video_dir(session_dir(output, scene, session.session_id))
        manifest = json.loads((folder / 'video_manifest.json').read_text())
        video = folder / 'review.mp4'
        if manifest.get('status') != 'finalized' or not video.is_file():
            raise SystemExit(f'Missing finalized video for {session.session_id}')
        escaped = video.relative_to(output).as_posix().replace("'", "'\\''")
        playlist.append(f"file '{escaped}'")
    concat = output / 'sequence.ffconcat'
    concat.write_text('ffconcat version 1.0\n' + '\n'.join(playlist) + '\n', encoding='utf-8')
    video = output / f'{scene}__{args.sequence}.mp4'
    subprocess.run([
        args.ffmpeg, '-nostdin', '-v', 'error', '-n', '-f', 'concat',
        '-safe', '0', '-i', str(concat), '-c', 'copy', '-movflags', '+faststart', str(video),
    ], check=True)
    print(video)


if __name__ == '__main__':
    main()
