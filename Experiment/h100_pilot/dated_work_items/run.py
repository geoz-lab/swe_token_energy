#!/usr/bin/env python3
"""Run date-screened public repository work items with offline patch grading."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commercial_agent import ENDPOINTS, run_agent
from commercial_plan import MODELS, MODERN_MODELS
from docker_adapter import offline_environment
from function_repair import IMAGE, run_checked, stage
from grade_docker import patch_paths

INPUT_LIMIT, OUTPUT_LIMIT, CALL_LIMIT, WALL_LIMIT = 140_000, 16_000, 25, 480
TEXT_INPUT_LIMIT, TEXT_OUTPUT_LIMIT = 16_000, 8_192


def copy(env, source, destination):
    subprocess.run(['docker', 'cp', str(source), f'{env.container_id}:{destination}'], check=True, timeout=60)


def initialize(env, folder, case, wheelhouse):
    copy(env, folder / 'base.tar.gz', '/tmp/base.tar.gz')
    run_checked(env, 'tar -xzf /tmp/base.tar.gz --strip-components=1 && '
                'git init -q && git add -f . && git -c user.name=Benchmark '
                '-c user.email=benchmark@localhost -c core.hooksPath=/dev/null commit -qm base')
    packages = case['dependencies']
    if packages:
        copy(env, wheelhouse, '/tmp/wheels')
        command = 'python -m pip install -q --disable-pip-version-check --no-index --find-links=/tmp/wheels '
        result = env.execute({'command': command + shlex.join(packages)}, timeout=120)
        if result['returncode']:
            raise RuntimeError('Offline dependency installation failed: ' + result['output'][-800:])
    if case.get('setup_command'):
        result = env.execute({'command':case['setup_command']}, timeout=120)
        if result['returncode']:
            raise RuntimeError('Offline source setup failed: ' + result['output'][-800:])


def apply(env, path):
    copy(env, path, '/tmp/check.patch')
    return env.execute({'command': 'git apply --check /tmp/check.patch && git apply /tmp/check.patch'})


def check(env, case, work, name):
    result = env.execute({'command': case['test_command']}, timeout=180)
    (work / f'{name}.log').write_text(result['output'], encoding='utf-8')
    return result


def baseline(folder, case, work, wheelhouse):
    result = {'id':case['id'], 'base_tar_sha256': sha256((folder/'base.tar.gz').read_bytes()).hexdigest(),
              'test_patch_sha256': sha256((folder/'tests.patch').read_bytes()).hexdigest()}
    with offline_environment(IMAGE, work) as env:
        initialize(env, folder, case, wheelhouse)
        tests = apply(env, folder/'tests.patch')
        if tests['returncode']:
            raise RuntimeError('Reference test patch cannot be applied: '+tests['output'][-500:])
        base = check(env, case, work, 'base')
        code = apply(env, folder/'reference.patch')
        if code['returncode']:
            raise RuntimeError('Reference implementation cannot be applied: '+code['output'][-500:])
        ref = check(env, case, work, 'reference')
    result.update(base_exit=base['returncode'],reference_exit=ref['returncode'])
    expected_absence = case.get('expected_import_error')
    expected_failure = case.get('expected_failure_match', 'failed')
    expected_regression = base['returncode'] == 1 and expected_failure in base['output'].lower()
    if expected_absence:
        expected_regression = expected_regression or (
            base['returncode'] == 2
            and expected_absence in base['output']
            and '1 error during collection' in base['output']
        )
    result['passed'] = expected_regression and ref['returncode'] == 0
    return result


def grade(folder, case, work, wheelhouse, prediction):
    from unidiff.errors import UnidiffParseError
    try:
        paths = patch_paths(prediction.read_text())
    except (UnicodeError, UnidiffParseError):
        return {'grade':'invalid_diff'}
    if not paths:
        return {'grade':'empty_diff'}
    if not paths <= set(case['allowed_paths']):
        return {'grade':'scope_violation', 'paths':sorted(paths)}
    with offline_environment(IMAGE, work) as env:
        initialize(env, folder, case, wheelhouse)
        if apply(env, prediction)['returncode']:
            return {'grade':'patch_did_not_apply'}
        if apply(env, folder/'tests.patch')['returncode']:
            return {'grade':'grader_patch_did_not_apply'}
        test = check(env, case, work, 'candidate')
    return {'grade':'accepted' if test['returncode'] == 0 else 'test_failure','test_exit':test['returncode']}


def written(endpoint, folder, work):
    prompt = (folder/'prompt.txt').read_text(encoding='utf-8')
    request = endpoint.request('Complete the engineering work item based on the provided public artifacts. '
                               'Use the requested deliverable format. Keep claims traceable to the evidence.',
                               [{'role':'user','content':prompt}],TEXT_OUTPUT_LIMIT)
    estimate = endpoint.count(request)
    if type(estimate) is not int or math.ceil(1.10 * estimate)+512 > TEXT_INPUT_LIMIT:
        return {'state':'input_limit','grade':'no_submission','calls':0}
    started = time.monotonic()
    returned, status, answer, raw, counts = endpoint.generate(request)
    receipt = {'request':1,'requested_model':endpoint.model,'returned_model':returned,'finish_reason':status,
               'wall_s':time.monotonic()-started,'input_count_before_request':estimate,'native_usage':raw,**counts}
    (work/'native-usage.jsonl').write_text(json.dumps(receipt)+'\n')
    if returned != endpoint.model and not (returned and returned.startswith(endpoint.model+'-')):
        raise RuntimeError('Unexpected returned model version')
    (work/'submission.txt').write_text(answer,encoding='utf-8')
    return {'state':status, 'grade':'pending_rubric' if answer.strip() else 'empty_response',
            'calls':1,'input_tokens':counts['input_tokens'],'generated_tokens':counts['generated_tokens']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wheelhouse', type=Path)
    parser.add_argument('--model', choices=MODELS | MODERN_MODELS)
    parser.add_argument('--credentials', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--native-tools', action='store_true')
    args=parser.parse_args()
    folder,work=args.case.resolve(),args.output.resolve()
    case=json.loads((folder/'case.json').read_text())
    work.mkdir()
    try:
        if not args.model:
            result=baseline(folder,case,work,args.wheelhouse)
        else:
            from dotenv import dotenv_values
            provider=(MODELS | MODERN_MODELS)[args.model][0]
            kind,keys=ENDPOINTS[provider]
            envvars=dotenv_values(args.credentials,interpolate=False)
            written_timeouts = {'Anthropic': 150, 'Gemini': 240}
            endpoint_options = ({'generation_timeout': written_timeouts[provider]}
                                if case['mode'] == 'written' and provider in written_timeouts else {})
            endpoint=kind(args.model,next(envvars[key] for key in keys if envvars.get(key)), **endpoint_options)
            if case['mode']=='written':
                result=written(endpoint,folder,work)
            else:
                gate=json.loads(args.baseline.read_text())
                if not gate['passed'] or gate['id']!=case['id']:
                    raise ValueError('Case did not pass the offline baseline gate')
                data={'problem_statement':(folder/'prompt.txt').read_text()}
                with offline_environment(IMAGE,work) as env:
                    initialize(env,folder,case,args.wheelhouse)
                    limits = dict(context_characters=24_000, input_limit=INPUT_LIMIT,
                                  output_limit=OUTPUT_LIMIT, call_limit=CALL_LIMIT, wall_limit=WALL_LIMIT)
                    if args.native_tools:
                        from native_tools import run_native
                        result = run_native(env, endpoint, data['problem_statement'], work, **limits)
                    else:
                        result = run_agent(env, endpoint, data, work, **limits)
                patch=work/'prediction.patch'
                result['grade']='no_submission'
                if patch.is_file():
                    independent=work/'grade'; independent.mkdir()
                    result.update(grade(folder,case,independent,args.wheelhouse,patch))
                    result['candidate_sha256']=sha256(patch.read_bytes()).hexdigest()
                elif (work/'trajectory.json').is_file():
                    trajectory=json.loads((work/'trajectory.json').read_text())
                    terminal=next((message for message in reversed(trajectory.get('messages', []))
                                   if message.get('role') == 'exit'), {})
                    result['outcome_detail']=terminal.get('content','')[:300]
    except (RuntimeError, TimeoutError, ValueError, subprocess.SubprocessError) as error:
        result={'grade':'incomplete','reason':str(error)}
    result.update(id=case['id'],category=case['category'],mode=case['mode'],model=args.model)
    (work/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    return 1 if result.get('grade')=='incomplete' or result.get('passed') is False else 0


if __name__=='__main__':
    raise SystemExit(main())
