"""``--base-url`` alone never pairs a saved key with a new host: only ``--provider`` does."""
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio
from persistence_assembly import close_stores_under

OWN, TYPED, NONE = 'https://own.invalid/v1', 'https://typed.invalid/tok-in-path/v1', 'no-key-required'
CN = 'https://api.minimaxi.com/anthropic'
OFFICE, DEEPSEEK, ROUTER = {'provider': 'office'}, {'provider': 'deepseek'}, {'provider': 'openrouter'}
MINIMAX, POOLED, NOBODY, OR_KEY = {'provider': 'minimax-oauth'}, {'provider': 'kilocode'}, {}, 'sk-or-v1-saved'
URL_MOVED = {'OPENAI_BASE_URL': 'https://elsewhere.invalid/v1'}


@pytest_asyncio.fixture
async def launch(tmp_path, monkeypatch):
    """``launch(model block, env, pick)``: the runtime of the first turn, its saved headers and its 401 reply."""
    from agent.turn_failure_copy import nonretryable_copy
    from gateway.session_local import create_local_session
    from gateway.session_policy import policy_scope, restore_policy, route_launch_key
    from gateway.session_worker_construct import route_runtime
    from tests.gateway.test_local_create_env_refs import _owner
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'auth.json').write_text(json.dumps({'version': 1, 'credential_pool': {'openrouter': [{
        'id': 'p', 'label': 'l', 'auth_type': 'api_key', 'priority': 0, 'source': 'manual', 'access_token': OR_KEY,
        'base_url': 'https://openrouter.ai/api/v1'}], 'kilocode': [{
        'id': 'k', 'label': 'l', 'auth_type': 'api_key', 'priority': 0, 'source': 'manual', 'access_token': 'pool-key',
        'base_url': OWN}]}, 'providers': {'minimax-oauth': {
        'region': 'cn', 'inference_base_url': CN, 'access_token': 'cn-token', 'refresh_token': 'r',
        'expires_at': '2099-01-01T00:00:00+00:00'}}}), encoding='utf-8')
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'env-key')
    monkeypatch.setenv('OPENROUTER_API_KEY', OR_KEY)
    monkeypatch.setenv('OPENAI_API_KEY', 'openai-key')
    authority, connection = await _owner(home, monkeypatch)

    def run(model, env, pick):
        from agent.auxiliary_client import _endpoint_default_headers
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        entries = {'office': OWN, 'nested': 'https://own.invalid/v1/team', 'other': 'https://other.invalid/v1'}
        (home / 'config.yaml').write_text(json.dumps({
            'platform_toolsets': {'cli': []}, 'model': {'default': 'm', 'default_headers': {'X-Saved': 'h'}, **model},
            'providers': {name: {'base_url': url, 'api_key': f'{name}-key'} for name, url in entries.items()}}), encoding='utf-8')
        ref = create_local_session(authority, connection.actor, {
            'request_id': 'r', 'source': 'cli', 'cwd': str(home), 'toolsets': [], 'model': 'm', **pick})
        policy = restore_policy(authority.persistence.bindings.receipt(ref.session_id).policy)
        with policy_scope(policy, authority=authority):
            frozen, name = policy.effective(authority)
            runtime, _ = route_runtime(policy, frozen, name, route_launch_key(authority, policy, frozen), fallback=False)
            headers = _endpoint_default_headers(runtime['base_url'], 'custom') or {}
            reply = nonretryable_copy(SimpleNamespace(is_auth=True), provider='custom', model='m', summary='HTTP 401',
                                      agent=SimpleNamespace(api_key=runtime['api_key'], base_url=runtime['base_url']))
        return runtime, 'X-Saved' in headers, reply
    try:
        yield run
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('model, env, url, flags, key', [
    # Another host, scheme or port: no key, wherever a later lookup could find one.
    (OFFICE, {}, TYPED, {}, NONE), (OFFICE, {}, 'http://own.invalid/v1', {}, NONE),
    (DEEPSEEK, {}, 'http://api.deepseek.com/v1', {}, NONE), (DEEPSEEK, {}, 'https://api.deepseek.com:8443/v1', {}, NONE),
    (ROUTER, {}, 'http://openrouter.ai/api/v1', {}, NONE), (ROUTER, {}, TYPED, {}, NONE), (DEEPSEEK, URL_MOVED, TYPED, {}, NONE),
    (DEEPSEEK, {}, 'https://api.openai.com/v1', {}, NONE), (NOBODY, URL_MOVED, 'https://api.openai.com/v1', {}, NONE),
    (POOLED, {}, 'https://api.kilo.ai/api/gateway', {}, NONE),  # its stored key runs elsewhere
    # Where the default provider runs now, sign-in region included; with no default, the environment's key at home.
    (ROUTER, {}, 'https://openrouter.ai/api/v1', {}, OR_KEY),
    (OFFICE, {}, 'https://own.invalid/v2', {}, 'office-key'), (DEEPSEEK, {}, 'https://API.deepseek.com/v1', {}, 'env-key'),
    (MINIMAX, {}, CN, {}, 'cn-token'), (NOBODY, {}, 'https://api.openai.com/v1', {}, 'openai-key'),
    (POOLED, {'KILOCODE_BASE_URL': 'https://proxy.invalid/v1'}, 'https://proxy.invalid/v1', {}, 'pool-key'),
    # An entry's own URL runs on that entry's key, also on the default's origin.
    (OFFICE, {}, 'https://other.invalid/v1', {}, 'other-key'), (OFFICE, {}, 'https://own.invalid/v1/team', {}, 'nested-key'),
    # A named provider's key, or a typed key, goes to the typed URL.
    (OFFICE, {}, TYPED, {'provider': 'office'}, 'office-key'), (DEEPSEEK, {}, TYPED, {'provider': 'deepseek'}, 'env-key'),
    (ROUTER, {}, TYPED, {'provider': 'openrouter'}, OR_KEY), (MINIMAX, {}, TYPED, {'provider': 'minimax-oauth'}, 'cn-token'),
    (MINIMAX, {}, TYPED, {'provider': 'minimax-oauth', 'api_key': 'typed'}, 'typed'), (OFFICE, {}, TYPED, {'api_key': 'typed'}, 'typed'),
    (ROUTER, {}, TYPED, {'api_key': 'typed'}, 'typed'),
])
async def test_a_typed_url_gets_the_key_that_belongs_there_or_the_named_one(launch, model, env, url, flags, key):
    runtime, saved_headers, reply = launch(model, env, {'base_url': url, **flags})
    sent = runtime['api_key']
    assert (sent() if callable(sent) else sent, runtime['base_url'].lower()) == (key, url.lower())
    if key == NONE:
        assert not saved_headers and '--api-key' in reply and '--provider' in reply
        assert url not in reply and 'tok-in-path' not in reply
