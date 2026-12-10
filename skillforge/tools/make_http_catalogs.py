"""Publish the language-neutral HTTP service tasks for every supported language.

The Scala HTTP catalog (data/scala_http.json) states each service purely in terms
of routes, status codes and bodies, and its tests are request scenarios. Only the
`language` field and the task id prefix change; statements and tests are copied
verbatim, so results are comparable across languages.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data' / 'scala_http.json'
LANGUAGES = ('python', 'javascript', 'java', 'cpp')


def main():
    source = json.loads(SOURCE.read_text())
    for language in LANGUAGES:
        tasks = []
        for task in source['tasks']:
            if 'scala' in task['problem_statement'].lower():
                raise SystemExit(f'{task["task_id"]} mentions Scala; it is not language-neutral')
            copy = dict(task, language=language)
            copy['task_id'] = language + task['task_id'].removeprefix('scala')
            tasks.append(copy)
        output = ROOT / 'data' / f'{language}_http.json'
        output.write_text(json.dumps({'schema_version': source['schema_version'], 'tasks': tasks},
                                     indent=1, ensure_ascii=False) + '\n')
        print(f'{output.relative_to(ROOT)}: {len(tasks)} tasks')


if __name__ == '__main__':
    main()
