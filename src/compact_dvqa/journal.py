"""Append completed requests and recover an interrupted final JSONL line."""
import json
import os
from pathlib import Path


def request_key(row):
    # Hardware, software commit, and attempt identity do not invalidate completed work.
    return json.dumps({key: row[key] for key in (
        'sample_id', 'dataset', 'model', 'asset_version', 'config', 'prompt', 'seed', 'repeat')},
        sort_keys=True, ensure_ascii=False)


class Journal:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = []
        if self.path.exists():
            with self.path.open('rb+') as stream:
                while line := stream.readline():
                    if not line.endswith(b'\n'):
                        # Only a newline-terminated record is a completed append.
                        tail = stream.tell() - len(line)
                        self.path.with_suffix('.interrupted').write_bytes(line)
                        stream.truncate(tail)
                        break
                    self.rows.append(json.loads(line))
        self.completed = {request_key(row) for row in self.rows}

    def append(self, row):
        key = request_key(row)
        if key in self.completed:
            return
        with self.path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.completed.add(key)
        self.rows.append(row)
