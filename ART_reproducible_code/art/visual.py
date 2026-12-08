"""Renderer and pinned frozen DINOv2 features used by both visual studies."""
import hashlib, json, math, os, uuid
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "outputs" / "features"
STOP = False
class CheckpointExit(Exception): pass
def boundary():
    if STOP: raise CheckpointExit("Checkpoint requested")
def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def render(position,appearance):
    from PIL import Image,ImageDraw
    # Fixed viewport and 4x supersampling; all centers are passed as floats.
    p=np.asarray(position)
    if np.any(abs(p)+.04>1.5):raise ValueError('Viewport violation; no clipping or dropped outcomes allowed')
    rr=np.random.default_rng(int(appearance));color=tuple(rr.integers(70,190,3).tolist());background=tuple(rr.integers(205,240,3).tolist())
    image=Image.new('RGB',(512,512),background);draw=ImageDraw.Draw(image)
    offset=int(rr.integers(32))
    for i in range(offset,512,32):
        draw.line((i,0,i,511),fill=tuple(max(0,c-8) for c in background),width=1);draw.line((0,i,511,i),fill=tuple(max(0,c-8) for c in background),width=1)
    x=(p[0]+1.5)/3*512;y=(1.5-p[1])/3*512;r=.04/3*512
    draw.ellipse((x-r,y-r,x+r,y+r),fill=color);draw.line((x,y,x+r*.8,y),fill=(20,20,20),width=2)
    return image.resize((128,128),Image.Resampling.LANCZOS)

class Encoder:
    def __init__(self):
        import torch,transformers
        from transformers import AutoImageProcessor,AutoModel
        self.torch=torch;self.device='cuda' if torch.cuda.is_available() else 'cpu'
        if self.device!='cuda':raise RuntimeError('Pretrained visual suite requires CUDA')
        model_id='facebook/dinov2-small';cache=os.environ.get('ART_MODEL_CACHE', str(ROOT/'outputs/model_cache'))
        self.processor=AutoImageProcessor.from_pretrained(model_id,cache_dir=cache, revision='ed25f3a31f01632728cabb09d1542f84ab7b0056')
        self.model=AutoModel.from_pretrained(model_id,cache_dir=cache, revision='ed25f3a31f01632728cabb09d1542f84ab7b0056').to(self.device).eval()
        for p in self.model.parameters():p.requires_grad=False
        sha=hashlib.sha256()
        for k,v in sorted(self.model.state_dict().items()):sha.update(k.encode());sha.update(v.detach().cpu().contiguous().numpy().tobytes())
        self.metadata=dict(model=model_id,weights_sha256=sha.hexdigest(),hub_commit=getattr(self.model.config,'_commit_hash',None),transformers=transformers.__version__,torch=torch.__version__,
          preprocessing=self.processor.to_dict(),feature='CLS concatenated with fixed 4x4 adaptive-average-pooled spatial patch tokens',license='Apache-2.0 according to model card',source='https://huggingface.co/facebook/dinov2-small')
        atomic(ART/'reports'/'encoder.json',self.metadata)
    def features(self,positions,appearance,tag):
        torch=self.torch;path=ART/'features'/f'{tag}.npy';progress=path.with_suffix('.json');N=len(positions)
        # Every cache key includes split and seed; validate positions and appearance too.
        digest=hashlib.sha256(np.asarray(positions).tobytes()+np.asarray(appearance).tobytes()).hexdigest();start=0;out=None
        if progress.exists():
            meta=json.loads(progress.read_text());assert meta['input_hash']==digest and meta['weights_hash']==self.metadata['weights_sha256'];start=meta['completed'];out=np.lib.format.open_memmap(path,mode='r+')
        for i in range(start,N,32):
            images=[render(p,a) for p,a in zip(positions[i:i+32],appearance[i:i+32])]
            batch=self.processor(images=images,return_tensors='pt').to(self.device)
            with torch.no_grad():
                z=self.model(**batch).last_hidden_state;patch=z[:,1:];side=int(math.sqrt(patch.shape[1]));assert side*side==patch.shape[1]
                pooled=torch.nn.functional.adaptive_avg_pool2d(patch.transpose(1,2).reshape(len(z),-1,side,side),(4,4)).flatten(1)
                feat=torch.cat([z[:,0],pooled],1).cpu().numpy()
            if out is None:out=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(N,feat.shape[1]))
            out[i:i+len(feat)]=feat;out.flush();atomic(progress,dict(completed=i+len(feat),input_hash=digest,weights_hash=self.metadata['weights_sha256']))
            boundary()
        return np.asarray(out)
