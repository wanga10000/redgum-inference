"""Local OpenAI Chat Completions and Completions frontend."""
import argparse, json, os, secrets, subprocess, threading, time
from pathlib import Path
import vision_input
import generation
from wanga import enabled

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from jinja2.sandbox import ImmutableSandboxedEnvironment
from jinja2.exceptions import TemplateError
from tokenizers import Tokenizer, decoders

NAME='deepseek-v4.1-flash-1214'
ROOT=Path(__file__).resolve().parents[1]
MAX_CTX=262144

def check(ok,reason):
    if not ok: raise ValueError(reason)

def fail(msg):
    raise ValueError(msg)

class Formatter:
    def __init__(self,folder):
        self.tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
        env.globals['raise_exception']=fail
        self.template=env.from_string((folder/'chat_template.jinja').read_text())
    def parse(self,d,chat):
        check(isinstance(d,dict),'Body must be a JSON object')
        check(type(d.get('cache_prompt',True)) is bool,'Expected boolean cache_prompt')
        check(d.get('model',NAME)==NAME,'Unknown model')
        check(d.get('n',1)==1 and not d.get('tools') and not d.get('logprobs'),'Only one text completion per request is supported')
        check(not d.get('stop'),'Custom stop strings are unsupported')
        check(type(d.get('stream',False)) is bool,'Invalid stream value')
        check(isinstance(d.get('stream_options',{}),dict),'Invalid stream options')
        thinking=False
        if chat:
            messages=d.get('messages')
            check(isinstance(messages,list) and len(messages)>0,'Expected messages')
            for m in messages:
                check(isinstance(m,dict) and m.get('role') in ('system','user','assistant') and isinstance(m.get('content'),str),'Text messages required')
            args=generation.template_options(d)
            prompt=self.template.render(messages=messages,add_generation_prompt=True,**args)
            thinking=prompt.endswith('<think>')
        else:
            prompt=d.get('prompt')
            # The adapter renders tool and image prompts itself. Route the
            # model's initial reasoning by token ID before decoding text.
            thinking=d.get('redgum_reasoning',False)
            check(type(thinking) is bool,'Invalid reasoning flag')
        if isinstance(prompt,str):
            ids=self.tok.encode(prompt,add_special_tokens=False).ids
        else:
            check(isinstance(prompt,list) and all(type(i) is int and 0<=i<129280 for i in prompt),'Expected text or token IDs')
            ids=prompt
        # A short raw completion budget can end a thinking chat before
        # the first answer token. Match the adapter's chat allowance.
        default_limit=min(8192,MAX_CTX-len(ids)) if chat else 128
        limit=d.get('max_completion_tokens',d.get('max_tokens',default_limit))
        check(0<len(ids)<MAX_CTX and type(limit) is int and 0<limit<=MAX_CTX-len(ids),f'Prompt and output must fit in {MAX_CTX} tokens')
        temp=generation.request_temperature(d)
        p=d.get('top_p',1.0)
        seed=d.get('seed',secrets.randbits(63))
        check(type(p) in (int,float) and 1e-8<=p<=1,'Invalid top_p')
        check(type(seed) is int and 0<=seed<2**64,'Invalid seed')
        return (ids,limit,temp,p,seed),thinking

class Worker:
    def __init__(self,model,workers,slots):
        self.vision=bool(os.environ.get("REDGUM_VISION"))
        if self.vision:
            # Preprocessing uses elementwise arithmetic only.
            os.environ["OPENBLAS_NUM_THREADS"]="1"
            vision_input.verify(os.environ["REDGUM_VISION"])
        rd,wr=os.pipe()
        self.lock=threading.Lock()
        self.scheduler=None
        self.reader=os.fdopen(rd,'r')
        try:
            # Set policy before HIP initialization and child thread creation.
            # The explicit per-rank mbind policies on expert pools take precedence.
            prefix=[]
            if os.environ.get('DS_LOCAL_POLICY')=='1':
                prefix=['/usr/bin/numactl','--localalloc']
                print('Worker memory policy local, expert pools interleaved',flush=True)
            elif os.environ.get('DS_LOCAL_POLICY')=='2':
                prefix=['/usr/bin/numactl','--interleave='+('all' if enabled(9) else '0,1,2,3')]
                print('Worker memory policy interleave 0-3, expert pools in pairs',flush=True)
            self.proc=subprocess.Popen([*prefix,str(ROOT/'build/bin/worker'),str(model),str(wr),str(workers),str(slots)],
                stdin=subprocess.PIPE,text=True,pass_fds=(wr,),cwd=ROOT)
        finally:os.close(wr)
        if self.reader.readline()!='ready\n':
            self.close()
            raise RuntimeError('Inference worker failed during loading')
        if os.environ.get("REDGUM_CONCURRENT")=="1":
            from scheduler import Scheduler
            capacity=MAX_CTX*(2 if os.environ.get("REDGUM_DOUBLE_HISTORY")=="1" else 1)
            self.scheduler=Scheduler(self.proc,self.reader,capacity)
        self.parking=None
        if enabled(13):
            from serial_power import SerialPower
            self.parking=self.scheduler or SerialPower(self.lock,self.proc.stdin,self.reader)

    def close(self):
        if self.scheduler:
            self.scheduler.close()
        # Direct movement registers a large existing host pool. Allow
        # the GPU driver to release it before escalating shutdown.
        start=time.monotonic()
        try:
            self.proc.stdin.close()
            try:
                rc=self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=30)
                raise RuntimeError("Worker exceeded the normal shutdown deadline")
            if rc:raise RuntimeError(f"Worker exited with status {rc}")
        finally:
            self.reader.close()
            print(f"worker shutdown seconds={time.monotonic()-start:.3f} rc={self.proc.returncode}",flush=True)
    def generate(self,request,emit,*,reuse=True,images=(),pulse=None):
        if self.scheduler:
            return self.scheduler.generate(request,emit,reuse,images,pulse)
        ids,limit,temp,p,seed=request
        with self.parking.request() if self.parking else self.lock:
            if not reuse:print('clear_prefix',file=self.proc.stdin)
            meta=[len(images)] if images else []
            for pos,image in images:meta.extend((pos,image.h,image.w,image.digest))
            print(len(ids),limit,temp,p,seed,*ids,*meta,file=self.proc.stdin,flush=True)
            reason='length'
            for count in range(1,limit+1):
                line=self.reader.readline()
                while line.startswith("patch "):
                    index=int(line.split()[1])
                    if count!=1 or not 0<=index<len(images):raise RuntimeError("Invalid patch request")
                    self.proc.stdin.buffer.write(images[index][1].data)
                    self.proc.stdin.buffer.flush()
                    line=self.reader.readline()
                if not line:raise RuntimeError('Inference process exited')
                token=int(line)
                more=False
                try:
                    if token==1:
                        reason='stop'
                        break
                    emit(token)
                    more=count<limit
                finally:
                    print('next' if more else 'stop',file=self.proc.stdin,flush=True)
                    if not more:
                        fields=self.reader.readline().split()
                        if len(fields)!=4 or fields[0]!='time':raise RuntimeError('Timing not returned')
            timings=dict(prompt_seconds=float(fields[1]),decode_seconds=float(fields[2]),cache_n=int(fields[3]))
        return count,reason,timings

class Handler(BaseHTTPRequestHandler):
    def respond(self,data,code=200):
        raw=json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.path=='/health':
            ok=self.server.worker.proc.poll() is None
            state=self.server.worker.parking.status() if self.server.worker.parking else {}
            return self.respond({'status':'ok' if ok else 'down',**state},200 if ok else 503)
        if self.path=='/v1/models':
            return self.respond({'object':'list','data':[{'id':NAME,'object':'model','owned_by':'local','max_model_len':MAX_CTX,'multimodal':self.server.worker.vision,'created':self.server.created}]})
        self.respond({'error':{'message':'Unknown endpoint'}},404)
    def set_power(self,target,hold=False):
        from scheduler import Busy
        try:
            self.server.worker.parking.set_power(target,hold)
        except RuntimeError as e:
            return self.respond({'error':{'message':str(e),'type':'server_error'}},409 if isinstance(e,Busy) else 503)
        self.respond(self.server.worker.parking.status())
    def do_POST(self):
        # Loopback only, like this whole port. The adapter does not forward it.
        power={'/power/park':('parked',),'/power/hold':('parked',True),'/power/unpark':('ready',)}.get(self.path)
        if power and self.server.worker.parking:return self.set_power(*power)
        chat=self.path=='/v1/chat/completions'
        if not chat and self.path!='/v1/completions':
            return self.respond({'error':{'message':'Unknown endpoint'}},404)
        fmt=self.server.fmt
        try:
            n=int(self.headers.get('Content-Length','0'))
            check(0<n<=33554432,'Request must be 1 byte to 32 MiB')
            d=json.loads(self.rfile.read(n))
            request,thinking=fmt.parse(d,chat)
            images=()
            if "redgum_images" in d:
                check(not chat and self.server.worker.vision,"Vision is disabled on this worker")
                ids,images=vision_input.expand(request[0],d["redgum_images"])
                check(len(ids)+request[1]<=MAX_CTX,"Image spans exceed the context limit")
                request=(ids,*request[1:])
            elif self.server.worker.vision:
                check(vision_input.IMAGE not in request[0],"Unbound image placeholder")
        except (ValueError,TypeError,TemplateError,OverflowError,RecursionError) as e:
            return self.respond({'error':{'message':str(e),'type':'invalid_request_error'}},400)
        stream=d.get('stream',False)
        split_reasoning=thinking
        reasoning_tokens=0
        info={'model':NAME,'created':int(time.time()),'id':('chatcmpl-' if chat else 'cmpl-')+secrets.token_hex(12),
              'object':'chat.completion.chunk' if chat and stream else 'chat.completion' if chat else 'text_completion'}
        def choice(content=None,end=None):
            value={'index':0,'finish_reason':end}
            if chat:value['delta' if stream else 'message']=content or {}
            else:
                value.update(text=(content or {}).get('content',''),logprobs=None)
                if content and 'reasoning_content' in content:
                    value['reasoning_content']=content['reasoning_content']
            return value
        def send(data):
            self.wfile.write(('data: '+json.dumps(data)+'\n\n').encode())
            self.wfile.flush()
        if stream:
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.send_header('Cache-Control','no-cache')
            self.end_headers()
            if chat:send(dict(info,choices=[choice({'role':'assistant','content':''})]))
        content={'content':[],'reasoning_content':[]}
        decoder=decoders.DecodeStream(skip_special_tokens=False)
        pending=[]
        def fragment(s):
            key='reasoning_content' if thinking else 'content'
            if s:
                if stream:send(dict(info,choices=[choice({key:s})]))
                else:content[key].append(s)
        def flush():
            if pending:
                fragment(fmt.tok.decode(pending,skip_special_tokens=False))
                pending.clear()
        def emit(token):
            nonlocal thinking,decoder,reasoning_tokens
            if thinking and token in (128821,128822):
                flush()
                decoder=decoders.DecodeStream(skip_special_tokens=False)
                thinking=token==128821
                return
            if thinking:reasoning_tokens+=1
            pending.append(token)
            s=decoder.step(fmt.tok,token)
            if s is not None:
                fragment(s)
                pending.clear()
        def pulse():
            # A comment lets a disconnected SSE client cancel even during
            # long prefill. The scheduler observes cancellation between chunks.
            self.wfile.write(b': keep-alive\n\n')
            self.wfile.flush()
        try:
            count,reason,timing=self.server.worker.generate(request,emit,images=images,
                reuse=d.get("cache_prompt",True),pulse=pulse if stream else None)
            flush()
            n=len(request[0])
            usage={'prompt_tokens':n,'completion_tokens':count,'total_tokens':n+count}
            if split_reasoning:
                usage['completion_tokens_details']={'reasoning_tokens':reasoning_tokens}
            if timing['cache_n']:
                usage['prompt_tokens_details']={'cached_tokens':timing['cache_n']}
            if stream:
                send(dict(info,choices=[choice(end=reason)]))
                if d.get('stream_options',{}).get('include_usage'):send(dict(info,usage=usage,timings=timing,choices=[]))
                self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()
            else:
                msg={'role':'assistant','content':''.join(content['content'])}
                if content['reasoning_content']:msg['reasoning_content']=''.join(content['reasoning_content'])
                self.respond(dict(info,usage=usage,choices=[choice(msg,reason)]))
        except (ConnectionResetError,BrokenPipeError):pass
        except RuntimeError as e:
            error={'error':{'message':str(e),'type':'server_error'}}
            if stream:send(error)
            else:self.respond(error,503)

def serve(args):
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as http:
        http.created=int(time.time())
        http.fmt=Formatter(args.folder)
        http.worker=Worker(args.model,args.workers,args.slots)
        try:
            print('HTTP ready',http.server_port,flush=True)
            if args.check:
                from smoke import smoke
                server=threading.Thread(target=http.serve_forever,daemon=True)
                server.start()
                try:
                    smoke(http.server_port,NAME)
                finally:http.shutdown();server.join()
            else:http.serve_forever()
        finally:http.worker.close()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',type=Path)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=28)
    parser.add_argument('--slots',type=int,default=2464)
    parser.add_argument('--port',type=int,default=18081)
    parser.add_argument('--check',action='store_true')
    serve(parser.parse_args())

