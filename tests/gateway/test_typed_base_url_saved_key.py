"""``--base-url`` alone never pairs a saved key with a new host: only ``--provider`` does."""
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio
from persistence_assembly import close_stores_under

OWN, OTHER, TYPED = 'https://own.invalid/v1', 'https://other.invalid/v1', 'https://typed.invalid/tok-in-path/v1'
SAVED = {'X-Saved': 'saved-header'}
ENTRY = {'provider': 'office', 'default': 'm', 'default_headers': SAVED}
BUILTIN = {'provider': 'deepseek', 'default': 'm', 'default_headers': SAVED}
NONE = 'no-key-required'


@pytest_asyncio.fixture
async def launch(tmp_path, monkeypatch):
    """``launch(model block, **pick)``: the key and saved headers the first turn sends, and that turn's policy."""
    from gateway.session_local import create_local_session
    from gateway.session_policy import policy_scope, restore_policy, route_launch_key
    from gateway.session_worker_construct import route_runtime
    from tests.gateway.test_local_create_env_refs import _owner
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'env-key')
    monkeypatch.setenv('DEEPSEEK_BASE_URL', OWN)
    authority, connection = await _owner(home, monkeypatch)

    def run(model, then=lambda runtime: None, **pick):
        from agent.auxiliary_client import _endpoint_default_headers
        (home / 'config.yaml').write_text(json.dumps({
            'platform_toolsets': {'cli': []}, 'model': model,
            'providers': {'office': {'base_url': OWN, 'api_key': 'office-key'},
                          'other': {'base_url': OTHER, 'api_key': 'other-key'}}}), encoding='utf-8')
        ref = create_local_session(authority, connection.actor, {
            'request_id': repr((model, pick)), 'source': 'cli', 'cwd': str(home), 'toolsets': [], **pick})
        policy = restore_policy(authority.persistence.bindings.receipt(ref.session_id).policy)
        with policy_scope(policy, authority=authority):
            frozen, name = policy.effective(authority)
            runtime, _ = route_runtime(policy, frozen, name, route_launch_key(authority, policy, frozen), fallback=False)
            headers = _endpoint_default_headers(runtime['base_url'], 'custom') or {}
            return runtime['api_key'], 'X-Saved' in headers, then(runtime)
    try:
        yield run
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('model', [ENTRY, BUILTIN], ids=['entry', 'builtin'])
async def test_a_typed_url_gets_a_saved_key_only_on_the_providers_host_or_with_the_provider(launch, model, monkeypatch):
    from agent.turn_failure_copy import nonretryable_copy
    saved = {'office': 'office-key', 'deepseek': 'env-key'}[model['provider']]

    def rejected(runtime):
        return nonretryable_copy(SimpleNamespace(is_auth=True), provider='custom', model='m', summary='HTTP 401',
                                 agent=SimpleNamespace(**{k: runtime[k] for k in ('api_key', 'base_url')}))
    key, headers, reply = launch(model, rejected, base_url=TYPED)
    assert (key, headers) == (NONE, False)
    assert '--api-key' in reply and '--provider' in reply and 'typed.invalid' not in reply and 'tok-in-path' not in reply
    # Another scheme or port of the provider's host is another host; another entry's own URL runs on that entry's key.
    assert launch(model, base_url=OWN.replace('https', 'http'))[:2] == (NONE, False)
    assert launch(model, base_url='https://own.invalid:8443/v1')[:2] == (NONE, False)
    assert launch(model, base_url=OTHER)[0] == 'other-key'
    # As before: the provider's own host (any path), a named provider, a typed key.
    assert launch(model, base_url='https://own.invalid/v2')[:2] == (saved, True)
    assert launch(model, base_url=TYPED, provider=model['provider'])[:2] == (saved, True)
    assert launch(model, base_url=TYPED, api_key='typed-key')[0] == 'typed-key'
    # A sign-in provider's host is its override or an official one.
    from gateway.session_local_route import typed_endpoint
    nous = {'model': {'provider': 'nous', 'default': 'm'}}
    monkeypatch.setenv('NOUS_INFERENCE_BASE_URL', OWN)
    assert [typed_endpoint({'base_url': url}, nous) for url in (
        OWN, 'https://welcome-api.nousresearch.com/v1', TYPED)] == [False, False, True]
