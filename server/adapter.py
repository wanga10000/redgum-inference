"""Redgum loopback adapter for Chat Completions, Responses and Messages. Never executes tools."""
import hmac, http.client, ipaddress, json, os, re, secrets, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from jinja2.exceptions import TemplateError

import serve
import vision_input
import protocols
import generation
from wanga import enabled

HOST='127.0.0.1'
LAN=ipaddress.ip_network('127.0.0.1/32')
PORT=18082
# WANGA_FUNC_12: also serve one other network. Its clients must send the key in KEY_FILE.
SHARED=ipaddress.ip_network(os.environ['REDGUM_LAN_NET']) if enabled(12) and os.getenv('REDGUM_LAN_NET') else None
KEY_FILE=os.getenv('REDGUM_API_KEY_FILE','')
FOLDER=Path(os.environ['REDGUM_TOKENIZER'])
FMT=serve.Formatter(FOLDER)
START='<｜DSML｜ calls>'
END='</｜DSML｜ calls>'
INVOKE=re.compile(r'<｜DSML｜ invoke name="([^"]+)">\s*(.*?)</｜DSML｜ invoke>',re.S)
PARAM=re.compile(r'<｜DSML｜ parameter name="([^"]+)" string="(true|false)">(.*?)</｜DSML｜ parameter>',re.S)
LIMIT=24*1024*1024
BUSY=threading.BoundedSemaphore(4)

def key_matches(headers):
    """Read the file each time, so a new key needs no restart. No readable key means no access."""
    try:key=Path(KEY_FILE).read_bytes().strip()
    except OSError:return False
    kind,_,token=headers.get('Authorization','').partition(' ')
    given=token.strip() if kind.lower()=='bearer' else headers.get('x-api-key','')
    return bool(key) and hmac.compare_digest(given.encode('latin-1','replace'),key)

def parse_block(text,names):
    if not text.startswith(START) or not text.rstrip().endswith(END):return []
    rest=text.rstrip()[len(START):-len(END)].strip()
    calls=[]
    while rest:
        m=INVOKE.match(rest)
        if not m or m[1] not in names:return []
        args={}
        params=m[2].strip()
        while params:
            p=PARAM.match(params)
            if not p or p[1] in args:return []
            try:args[p[1]]=p[3] if p[2]=='true' else json.loads(p[3])
            except ValueError:return []
            params=params[p.end():].strip()
        calls.append(dict(id='call_'+secrets.token_hex(10),type='function',
            function=dict(name=m[1],arguments=json.dumps(args,ensure_ascii=False))))
        rest=rest[m.end():].strip()
    return calls

from fast_render import Renderer
RENDER=Renderer(FMT,FOLDER)

def prepare(body):
    if not isinstance(body,dict) or body.get("model")!=serve.NAME:raise ValueError("Unknown model")
    messages=body.get('messages')
    if not isinstance(messages,list) or not messages:raise ValueError("Messages required")
    tools=body.get('tools') or []
    if body.get('tool_choice') not in (None,'none','auto'):
        raise ValueError("Only auto and none tool choices supported")
    if body.get('tool_choice')=='none':tools=[]
    if not isinstance(tools,list):raise ValueError('Expected function tools')
    names=set()
    for tool in tools:
        if tool['type']!='function':raise ValueError('Only function tools are supported')
        names.add(tool['function']['name'])
    images=[]
    image_tag=None
    for m in messages:
        if "content_blocks" in m:raise ValueError("Use standard content parts")
        if m['role']=='developer':m['role']='system'
        if m['role'] not in ('system','user','assistant','tool'):raise ValueError('Invalid message role')
        content=m.get('content') or ''
        if isinstance(content,list):
            parts=[]
            for part in content:
                if part.get("type")=="text" and isinstance(part.get("text"),str):
                    parts.append(dict(type="text",text=part["text"]))
                elif m["role"] in ("user","tool") and part.get("type") in ("image_url","image"):
                    images.append(vision_input.inline(part))
                    # The pinned template sorts parallel tool results. Track
                    # each occurrence through that sort before binding pixels.
                    if image_tag is None:image_tag=secrets.token_hex(16)
                    parts.append(dict(type="text",text=f"{image_tag}_{len(images)}_"))
                else:raise ValueError("Unsupported message part")
            content='\n'.join(p['text'] for p in parts)
        elif not isinstance(content,str):raise ValueError('Expected text')
        m['content']=content
        for tc in m.get('tool_calls') or []:
            fn=tc['function']
            if isinstance(fn['arguments'],str):fn['arguments']=json.loads(fn['arguments'] or '{}')
            if not isinstance(fn['arguments'],dict):raise ValueError('Invalid call arguments')
    prompt=RENDER.template.render(messages=messages,tools=tools,add_generation_prompt=True,
                                  **generation.template_options(body))
    if images:
        order=[]
        def marker(m):
            order.append(int(m[1])-1)
            return "<｜deepseek_image｜>"
        prompt=re.sub(image_tag+r"_(\d+)_",marker,prompt)
        if sorted(order)!=list(range(len(images))):raise ValueError("Image ordering failed")
        images=[images[i] for i in order]
    ids=RENDER.ids(prompt)
    data={k:v for k,v in body.items() if k in {'model','temperature','seed','top_p','n','max_tokens','max_completion_tokens'}}
    if 'max_tokens' not in data and 'max_completion_tokens' not in data:
        remaining=serve.MAX_CTX-len(ids)
        if images and remaining<8192+1023*len(images):
            # Count real spans near the boundary. The internal frontend
            # always enforces the final budget after decoding.
            remaining=serve.MAX_CTX-vision_input.prompt_length(ids,images)
        data['max_tokens']=min(8192,remaining)
    elif enabled(4):  # clamp max_tokens to the context that is left
        key='max_completion_tokens' if 'max_completion_tokens' in data else 'max_tokens'
        if type(data[key]) is int and data[key]>0:
            remaining=serve.MAX_CTX-len(ids)
            if images and data[key]>remaining-1023*len(images):
                remaining=serve.MAX_CTX-vision_input.prompt_length(ids,images)
            data[key]=max(1,min(data[key],remaining))
    data.update(prompt=ids,stream=True,stream_options=dict(include_usage=True),
                temperature=generation.request_temperature(body),redgum_reasoning=prompt.endswith('<think>'))
    if images:
        if len(images)>vision_input.MAX_IMAGES or ids.count(vision_input.IMAGE)!=len(images):
            raise ValueError("Invalid image count")
        data["redgum_images"]=images
    return data,names

# Optional bounded diagnostics. No prompts, outputs, tool names or headers.
TIMING_END=time.monotonic()+int(os.getenv("OPENCODE_TIMING_SECONDS","0"))
# The worker may be loading a long prefix or waiting for the model SSD.
# Keep the SSE connection alive without counting a comment as model output.
class Events:
    interval=20.
    def __init__(self,out):
        self.out=out
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.last=time.monotonic()
        self.thread=threading.Thread(target=self.run,name='sse-keepalive',daemon=True)
    def write(self,chunk,final=False):
        with self.lock:
            if final:self.stop.set()
            self.out.write(chunk)
            self.out.flush()
            self.last=time.monotonic()
    def run(self):
        while not self.stop.wait(self.interval):
            with self.lock:
                if self.stop.is_set():return
                if time.monotonic()-self.last<self.interval/2:continue
                try:
                    self.out.write(b': keep-alive\n\n')
                    self.out.flush()
                except (OSError,ValueError):return
    def __enter__(self):
        self.thread.start()
        return self
    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()



class Chat(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(90)
    def log_message(self,*args):pass
    def reply(self,status,value):
        data=json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def error(self,status,msg):
        body=dict(error=dict(message=msg,type="invalid_request_error"))
        if self.path in (protocols.MESSAGES,protocols.COUNT):body["type"]="error"
        self.reply(status,body)
    def local(self):
        return SHARED is None or ipaddress.ip_address(self.client_address[0]) in LAN
    def allowed(self):
        if self.headers.get('Origin'):return False
        if not self.local():return key_matches(self.headers)
        return self.headers.get('Host','').split(':')[0]==HOST
    def refuse(self):
        if self.local() or self.headers.get('Origin'):return self.error(403,'Local clients only')
        # Take the body first: closing with unread data can reset the connection before the client has the reply
        size=self.headers.get('Content-Length','')
        left=min(int(size),LIMIT) if size.isdecimal() else 0
        while left>0:
            part=self.rfile.read(min(left,65536))
            if not part:break
            left-=len(part)
        self.error(401,'Missing or wrong API key')
    def do_GET(self):
        if not self.allowed():return self.refuse()
        if self.path not in ('/health','/v1/models','/v1/models/'+serve.NAME):return self.error(404,'Unknown path')
        conn=http.client.HTTPConnection('127.0.0.1',18081,timeout=5)
        try:
            conn.request('GET','/health' if self.path=='/health' else '/v1/models')
            res=conn.getresponse()
            data=json.load(res)
            self.reply(res.status,data['data'][0] if self.path.endswith(serve.NAME) else data)
        except (OSError,http.client.HTTPException):self.error(503,'Worker unavailable')
        finally:conn.close()
    def do_POST(self):
        self.path=self.path.partition("?")[0]
        if not self.allowed():return self.refuse()
        if self.path not in (protocols.CHAT,protocols.RESPONSES,protocols.MESSAGES,protocols.COUNT):
            return self.error(404,'Unknown path')
        if not BUSY.acquire(False):return self.error(429,'Server busy')
        conn=http.client.HTTPConnection('127.0.0.1',18081,timeout=3600)
        self.started=False
        self.start_time=time.monotonic()
        self.measure=self.start_time<TIMING_END
        self.trace=secrets.token_hex(4) if self.measure else None
        if self.measure:print(f"ttft start id={self.trace}",flush=True)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=LIMIT:return self.error(413,'Expected up to 24 MiB')
            body=json.loads(self.rfile.read(size))
            if not isinstance(body,dict):raise ValueError('Expected object')
            body=protocols.normalize(self.path,body)
            if type(body.get("stream",False)) is not bool:raise ValueError("Invalid stream")
            data,names=prepare(body)
            self.input_count=len(data['prompt'])
            if self.path in (protocols.MESSAGES,protocols.COUNT) and 'redgum_images' in data:
                self.input_count=vision_input.prompt_length(data['prompt'],data['redgum_images'])
            if self.path==protocols.COUNT:
                return self.reply(200,dict(input_tokens=self.input_count))
            self.prepared=time.monotonic()
            conn.request('POST','/v1/completions',json.dumps(data,ensure_ascii=False).encode(),{'Content-Type':'application/json'})
            res=conn.getresponse()
            if res.status!=200:return self.reply(res.status,json.load(res))
            self.chat(body,names,res)
        except (ValueError,KeyError,TypeError,AttributeError,RecursionError,TemplateError,OverflowError):
            if not self.started:self.error(400,'Invalid chat request or tool schema')
        except (BrokenPipeError,ConnectionResetError):pass
        except (OSError,http.client.HTTPException):
            if not self.started:self.error(503,'Worker unavailable')
        finally:
            conn.close()
            BUSY.release()
    def chat(self,body,names,res):
        if not body.get('stream',False):return self.forward(body,names,res,None)
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.send_header('Cache-Control','no-cache')
        self.end_headers()
        self.started=True
        with Events(self.wfile) as events:
            self.forward(body,names,res,events)
    def forward(self,body,names,res,events):
        stream=events is not None
        wire=None if self.path==protocols.CHAT else protocols.Output(self.path,serve.NAME,events,self.input_count,body["_names"])
        info=dict(id='chatcmpl-'+secrets.token_hex(12),created=int(time.time()),model=serve.NAME,
                  object='chat.completion.chunk' if stream else 'chat.completion')
        def send(obj):
            events.write(('data: '+json.dumps(obj,ensure_ascii=False)+'\n\n').encode())
        visible=raw=None
        def mark(kind):
            nonlocal visible
            if self.measure and visible is None:
                visible=time.monotonic()-self.start_time
                print(f"ttft first id={self.trace} kind={kind} elapsed={visible:.4f}",flush=True)
        def delta(value,finish=None):
            send(dict(info,choices=[dict(index=0,delta=value,finish_reason=finish)]))
            if self.measure and visible is None:
                if value.get("tool_calls"):mark("tool")
                elif (value.get("content") or "").strip():mark("text")
        out=[]
        reasoning=[]
        def emit(s):
            if not s:return
            if wire:wire.write(s)
            elif stream:delta(dict(content=s))
            else:out.append(s)
        if stream and not wire:
            delta(dict(role='assistant',content=''))
        pending=''
        reason=usage=None
        times={}
        for line in res:
            if line.startswith(b':') and events:
                events.write(b': keep-alive\n\n')
                continue
            if not line.startswith(b'data: '):continue
            if line.strip()==b'data: [DONE]':break
            part=json.loads(line[6:])
            if 'error' in part:
                if wire and stream:wire.send("error",error=part["error"])
                elif stream:send(part)
                else:self.reply(503,part)
                return
            if 'usage' in part:
                usage=part['usage']
                times=part.get('timings') or {}
            for item in part['choices']:
                if item['finish_reason']:reason=item['finish_reason']
                if self.measure and raw is None and item.get('text'):
                    raw=time.monotonic()-self.start_time
                thought=item.get('reasoning_content')
                if thought:
                    if wire:wire.think(thought)
                    elif stream:delta(dict(reasoning_content=thought))
                    else:reasoning.append(thought)
                pending+=item.get('text') or ''
                if not names:
                    emit(pending);pending=''
                elif START not in pending:
                    pos=pending.rfind('<')
                    if pos<0 or not START.startswith(pending[pos:]):pos=len(pending)
                    emit(pending[:pos]);pending=pending[pos:]
                elif not pending.startswith(START):
                    pos=pending.index(START)
                    emit(pending[:pos]);pending=pending[pos:]
        if not usage or not reason:raise ValueError('Incomplete stream')
        calls=parse_block(pending,names) if names and reason=='stop' else []
        if calls:reason='tool_calls'
        else:emit(pending)
        if wire:
            result=wire.finish(reason,usage,calls)
            if not stream:self.reply(200,result)
            return
        if stream:
            for i,call in enumerate(calls):delta(dict(tool_calls=[dict(call,index=i)]))
            delta({},reason)
            if (body.get('stream_options') or {}).get('include_usage'):
                send(dict(info,usage=usage,choices=[]))
            events.write(b'data: [DONE]\n\n',final=True)
        else:
            message=dict(role='assistant',content=''.join(out) or (None if calls else ''))
            if reasoning:message['reasoning_content']=''.join(reasoning)
            if calls:message['tool_calls']=calls
            self.reply(200,dict(info,usage=usage,choices=[dict(index=0,message=message,finish_reason=reason)]))

            if calls or message['content'].strip():mark("nonstream")
        if self.measure:
            print("ttft done",json.dumps(dict(id=self.trace,prepared=round(self.prepared-self.start_time,4),
                  raw=raw,first=visible,total=time.monotonic()-self.start_time,
                  prompt=usage.get("prompt_tokens"),output=usage.get("completion_tokens"),
                  reused=times.get("cache_n"),prefill=times.get("prompt_seconds"),
                  decode=times.get("decode_seconds")),separators=(",",":")),flush=True)

class LocalNet(ThreadingHTTPServer):
    def verify_request(self,request,client_address):
        address=ipaddress.ip_address(client_address[0])
        return address in LAN or SHARED is not None and address in SHARED

if __name__=='__main__':
    if enabled(12) and not (SHARED and KEY_FILE and Path(KEY_FILE).read_bytes().strip()):
        raise SystemExit('WANGA_FUNC_12 needs REDGUM_LAN_NET and a key in REDGUM_API_KEY_FILE')
    with LocalNet(('0.0.0.0' if SHARED else HOST,PORT),Chat) as server:
        print('Redgum coding assistant endpoint',HOST,PORT,flush=True)
        if SHARED:print('Also serving',SHARED,'with an API key',flush=True)
        server.serve_forever()
