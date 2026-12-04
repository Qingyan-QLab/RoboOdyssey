"""Serve the local Oracle recording progress dashboard."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'results/oracle-demo'
QUEUES = (
    ('scene000004', 'scene000204', 'scene000266'),
    ('scene000172', 'scene000370', 'scene000405'),
)


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        rows = []
        for gpu, scenes in enumerate(QUEUES):
            for scene in scenes:
                run = ROOT / ('full-01' if scene == 'scene000004' else f'batch-seq0001/{scene}')
                try:
                    status = json.loads((run / 'status.json').read_text())
                except (FileNotFoundError, json.JSONDecodeError):
                    status = {}
                clips = list(run.glob('sequences/*/sessions/*/video/review.mp4'))
                active = sorted(run.glob('sequences/*/sessions/*/video/review.partial.mp4'))
                session = active[-1].parents[1].name if active else ''
                videos = ', '.join(p.name for p in run.glob('*.mp4'))
                phase = status.get('phase', '等待或正在启动')
                values = (gpu, scene, phase, len(clips), session, status.get('error', ''), videos)
                rows.append('<tr>' + ''.join(f'<td>{escape(str(value))}</td>' for value in values) + '</tr>')
        page = ('<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="5">'
                '<title>RoboOdyssey 录制进度</title><style>body{font:16px system-ui;margin:40px;color:#172b3c}'
                'table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:12px;border-bottom:1px solid #ddd}'
                '</style><h1>RoboOdyssey · seq_0001 录制进度</h1><table><thead><tr>'
                '<th>GPU</th><th>场景</th><th>状态</th><th>已封装片段</th><th>当前会话</th><th>错误</th><th>视频</th>'
                '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></html>')
        payload = page.encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', 8765), Dashboard).serve_forever()
