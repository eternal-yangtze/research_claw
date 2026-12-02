"""Use the same invited registration/claim flow as a real user."""


def login_account(client, user='alice', invite='test'):
    password = 'test-personal-password-' + user
    body = {'user_id': user, 'password': password, 'invite_code': invite}
    store = client.app.state.store
    with store.connect() as db:
        existing = db.execute('SELECT 1 FROM web_accounts WHERE user_id=?', (user,)).fetchone()
        historical = db.execute('SELECT 1 FROM sessions WHERE owner=? LIMIT 1', (user,)).fetchone()
    if not existing:
        action = 'claim-history' if historical else 'register'
        response = client.post('/api/v1/auth/' + action, json=body)
        assert response.status_code == 201, response.text
    response = client.post('/api/v1/auth/login', json={'user_id': user, 'password': password})
    assert response.status_code == 200, response.text
    return response
