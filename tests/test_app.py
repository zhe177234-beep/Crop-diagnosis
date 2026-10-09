import io
import importlib
import pytest
from PIL import Image
from fastapi.testclient import TestClient

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv('DATA_DIR',str(tmp_path))
    monkeypatch.delenv('APP_TOKEN',raising=False)
    for key in ['VISION_BASE_URL','VISION_API_KEY','VISION_MODEL']:
        monkeypatch.delenv(key,raising=False)
    import app.main as main
    importlib.reload(main)
    with TestClient(main.app) as client:
        yield client

def photo():
    out=io.BytesIO();Image.new('RGB',(200,200),(60,100,30)).save(out,'JPEG');return out.getvalue()

def test_no_model_never_fabricates_diagnosis(client):
    r=client.post('/api/diagnose',files={'image':('leaf.jpg',photo(),'image/jpeg')})
    assert r.status_code==200
    assert r.json()['label']=='unknown'
    assert r.json()['provider']=='unconfigured'
    assert r.json()['review_required'] is True
    assert 'confidence' not in r.json()

def test_reject_invalid_and_small_images(client):
    assert client.post('/api/diagnose',files={'image':('evil.jpg',b'not an image')}).status_code==400
    out=io.BytesIO();Image.new('RGB',(10,10)).save(out,'PNG')
    assert client.post('/api/diagnose',files={'image':('tiny.png',out.getvalue())}).status_code==400

def test_record_lifecycle(client):
    r=client.post('/api/diagnose',files={'image':('leaf.jpg',photo())}).json()
    assert len(client.get('/api/records').json())==1
    assert client.post('/api/records/'+r['id']+'/feedback',json={'feedback':'需要补拍叶背'}).status_code==200
    assert client.get('/api/records').json()[0]['feedback']=='需要补拍叶背'
    assert client.delete('/api/records/'+r['id']).status_code==200
    assert client.get('/api/records').json()==[]

def test_auth(client,monkeypatch):
    monkeypatch.setenv('APP_TOKEN','testing-secret')
    assert client.get('/api/records').status_code==401
    assert client.get('/api/records',headers={'Authorization':'Bearer testing-secret'}).status_code==200

def test_knowledge_is_not_claimed_verified(client):
    r=client.post('/api/ask',json={'question':'早疫病'}).json()
    assert r['sources'][0]['id']=='tomato-early'
    assert all(not x['reviewed'] for x in r['sources'])

def test_provider_failure_not_saved(client,monkeypatch):
    import app.main as main
    async def fail(_):
        raise main.HTTPException(502,'服务不可用')
    monkeypatch.setattr(main,'infer',fail)
    assert client.post('/api/diagnose',files={'image':('leaf.jpg',photo())}).status_code==502
    assert client.get('/api/records').json()==[]

def test_vision_adapter_parses_provider_result(client,monkeypatch):
    import app.main as main
    for key,value in [('VISION_BASE_URL','https://vision.example/v1'),('VISION_API_KEY','test-key'),('VISION_MODEL','vision-test')]:
        monkeypatch.setenv(key,value)
    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {'choices':[{'message':{'content':'{"label":"early_blight","certainty":"medium","observations":["可见叶斑"],"reason":"需要专业复核"}'}}]}
    class Stub:
        def __init__(self,**kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        async def post(self,url,headers,json):
            assert url=='https://vision.example/v1/chat/completions'
            assert json['messages'][0]['content'][1]['image_url']['url'].startswith('data:image/jpeg;base64,')
            return Response()
    monkeypatch.setattr(main.httpx,'AsyncClient',Stub)
    response=client.post('/api/diagnose',files={'image':('leaf.jpg',photo())})
    assert response.status_code==200
    assert response.json()['label']=='early_blight'
    assert response.json()['review_required'] is True

def test_oversized_upload_and_missing_record(client):
    assert client.post('/api/diagnose',files={'image':('huge.jpg',b'x'*(5*1024*1024+1))}).status_code==413
    assert client.delete('/api/records/not-found').status_code==404
    assert client.post('/api/records/not-found/feedback',json={'feedback':'test'}).status_code==404
