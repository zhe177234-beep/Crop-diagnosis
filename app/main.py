import base64
import io
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Depends, Header
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError, ImageOps
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv('DATA_DIR', str(ROOT / 'runtime')))
DATA.mkdir(parents=True, exist_ok=True)
KNOWLEDGE = json.loads((ROOT / 'data/knowledge.json').read_text())
LABELS = {'early_blight':'疑似早疫病', 'late_blight':'疑似晚疫病', 'septoria':'疑似斑枯病', 'healthy':'未见明显病斑', 'unknown':'无法确定'}
app = FastAPI(title='农识慧诊', version='0.1.0')
app.mount('/static', StaticFiles(directory=ROOT / 'app/static'), name='static')

def db():
    conn = sqlite3.connect(DATA / 'records.db')
    conn.row_factory = sqlite3.Row
    conn.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, created_at TEXT, payload TEXT)')
    return conn

with db() as conn:
    pass

def authorize(authorization: str = Header(default='')):
    import secrets
    token = os.getenv('APP_TOKEN', '')
    if token and not secrets.compare_digest(authorization, 'Bearer ' + token):
        raise HTTPException(401, '请输入正确的访问令牌')

@app.get('/')
def home():
    return FileResponse(ROOT / 'app/static/index.html')

@app.get('/api/health')
def health():
    configured = all(os.getenv(k) for k in ['VISION_BASE_URL','VISION_API_KEY','VISION_MODEL'])
    return {'status':'ok', 'version':'0.1.0', 'vision_configured':configured, 'knowledge_reviewed':sum(k['reviewed'] for k in KNOWLEDGE)}

@app.get('/api/knowledge', dependencies=[Depends(authorize)])
def knowledge(q: str = ''):
    if len(q) > 1000:
        raise HTTPException(400, '检索内容过长')
    if not q.strip():
        return KNOWLEDGE
    def score(k):
        terms = [k['title'], *k['tags']]
        return sum(3 for t in terms if t in q) + sum(1 for c in set(q) if c in k['content'])
    ranked = sorted(((score(k), k) for k in KNOWLEDGE), key=lambda x:x[0], reverse=True)
    return [k for s,k in ranked if s > 0][:3]

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

@app.post('/api/ask', dependencies=[Depends(authorize)])
def ask(body: Question):
    sources = knowledge(body.question)
    return {'answer':'以下为相关资料原文摘录，请结合实际症状向农技人员复核。' if sources else '当前知识库没有足够依据，请补充症状并联系农技人员。', 'sources':sources, 'mode':'extractive_retrieval', 'notice':'当前内置资料均为待审核教学示例，不能作为生产用药依据。'}

async def infer(raw):
    config = [os.getenv(k, '') for k in ['VISION_BASE_URL','VISION_API_KEY','VISION_MODEL']]
    if not all(config):
        return {'label':'unknown','certainty':'unknown','observations':[], 'reason':'未配置识别模型，已转为人工复核。', 'provider':'unconfigured'}
    base, key, model = config
    if not base.startswith('https://') and not base.startswith(('http://localhost','http://127.0.0.1')):
        raise HTTPException(503, '模型服务必须使用 HTTPS 或本地地址')
    prompt = '分析番茄叶片照片，仅供辅助观察。非番茄、模糊、无法确定或类别外病害必须为unknown。返回JSON: label为early_blight/late_blight/septoria/healthy/unknown之一，certainty为low/medium/high/unknown，observations为字符串数组，reason为中文字符串。不要输出药剂或剂量，不要输出概率。'
    try:
        async with httpx.AsyncClient(timeout=45, follow_redirects=False) as client:
            response = await client.post(base.rstrip('/') + '/chat/completions', headers={'Authorization':'Bearer '+key}, json={'model':model,'messages':[{'role':'user','content':[{'type':'text','text':prompt},{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(raw).decode()}}]}], 'temperature':0})
            response.raise_for_status()
            text = response.json()['choices'][0]['message']['content'].strip()
            if text.startswith('```'):
                text = text.split('\n',1)[1].rsplit('```',1)[0]
            result = json.loads(text)
            if result.get('label') not in LABELS or result.get('certainty') not in ['low','medium','high','unknown']:
                raise ValueError('schema')
            obs = result.get('observations', [])
            if not isinstance(obs,list) or len(obs)>10 or not all(isinstance(x,str) and len(x)<1000 for x in obs):
                raise ValueError('schema')
            reason = result.get('reason','')
            if not isinstance(reason,str) or len(reason)>2000:
                raise ValueError('schema')
            return {'label':result['label'],'certainty':result['certainty'],'observations':obs,'reason':reason,'provider':'vision_api'}
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
        raise HTTPException(502, '识别服务暂不可用或返回格式异常，请稍后重试或人工复核')

@app.post('/api/diagnose', dependencies=[Depends(authorize)])
async def diagnose(image: UploadFile = File(...), symptoms: str = Form(default='')):
    if len(symptoms) > 2000:
        raise HTTPException(400,'症状描述最多2000字')
    raw = await image.read(5 * 1024 * 1024 + 1)
    if len(raw) > 5*1024*1024:
        raise HTTPException(413, '图片不能超过5MB')
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format not in ['JPEG','PNG','WEBP'] or img.width*img.height > 20_000_000:
                raise ValueError('image')
            img.load()
            img = ImageOps.exif_transpose(img).convert('RGB')
            if min(img.size) < 100:
                raise ValueError('size')
            img.thumbnail((1600,1600))
            out = io.BytesIO()
            img.save(out,format='JPEG',quality=90)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, '请上传有效的 JPG/PNG/WebP 图片，最短边至少100像素')
    result = await infer(out.getvalue())
    result.update(id=uuid.uuid4().hex, created_at=datetime.now(timezone.utc).isoformat(), symptoms=symptoms, label_name=LABELS[result['label']], review_required=True, notice='多模态模型辅助观察，非经田间验证的专用分类模型；确定性描述不是校准概率。')
    result['sources'] = knowledge(result['label_name'] + ' ' + symptoms)
    with db() as conn:
        conn.execute('INSERT INTO records VALUES (?,?,?)',(result['id'],result['created_at'],json.dumps(result,ensure_ascii=False)))
    return result

@app.get('/api/records', dependencies=[Depends(authorize)])
def records():
    with db() as conn:
        return [json.loads(row['payload']) for row in conn.execute('SELECT payload FROM records ORDER BY created_at DESC LIMIT 100')]

class Feedback(BaseModel):
    feedback: str = Field(min_length=1,max_length=2000)

@app.post('/api/records/{record_id}/feedback', dependencies=[Depends(authorize)])
def feedback(record_id: str, body: Feedback):
    with db() as conn:
        row = conn.execute('SELECT payload FROM records WHERE id=?',(record_id,)).fetchone()
        if not row:
            raise HTTPException(404, '记录不存在')
        result = json.loads(row['payload']); result['feedback'] = body.feedback
        conn.execute('UPDATE records SET payload=? WHERE id=?',(json.dumps(result,ensure_ascii=False),record_id))
    return {'saved':True}

@app.delete('/api/records/{record_id}', dependencies=[Depends(authorize)])
def delete(record_id: str):
    with db() as conn:
        if conn.execute('DELETE FROM records WHERE id=?',(record_id,)).rowcount == 0:
            raise HTTPException(404,'记录不存在')
    return {'deleted':True}
