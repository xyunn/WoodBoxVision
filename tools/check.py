"""Check this extracted copy without touching historical data or starting a batch."""
from pathlib import Path
import argparse,hashlib,sys,json,shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'woodbox_ui'),str(ROOT/'experiments/size_geometry_37'),str(ROOT)]
sys.path.append(str(ROOT/'.sam3_deps'))

def require(condition,message):
    if not condition:
        raise RuntimeError(message)

def shared():
    import cv2,numpy,flask,PIL,server
    from woodbox.visible_pipeline import VERSION
    require(VERSION==60,'项目版本不匹配')
    c=server.app.test_client()
    for path in ['/health','/','/static/app.js','/static/scene_worker.js','/api/runs']:
        require(c.get(path).status_code==200,'工作台检查失败 '+path)
    print('V60 网站和几何模块正常。可用磁盘 %.1f GiB。'%(shutil.disk_usage(ROOT).free/2**30))

def weight():
    m=ROOT/'models'
    info=json.loads((m/'sam3.provenance.json').read_text(encoding='utf8'))
    path=m/'sam3.pt'
    require(path.is_file(),'未找到 models/sam3.pt。请在项目根目录运行 .venv/bin/python tools/fetch_sam3.py。')
    require(path.stat().st_size==info['size_bytes'],'模型大小异常，请重新核对传输。')
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    require(h.hexdigest()==info['sha256'],'sam3.pt 校验失败，请使用随附版本。')
    print('sam3.pt SHA-256 通过',h.hexdigest())

def gpu():
    import torch,torchvision,clip,timm
    from ultralytics.models.sam import SAM3SemanticPredictor
    require(torch.cuda.is_available(),'未发现可用 CUDA。请检查 nvidia-smi 和 PyTorch 配置。')
    print(torch.__version__,torchvision.__version__,torch.cuda.get_device_name(0))
    require(clip.tokenize(['wooden crate']).shape[0]==1,'CLIP 分词失败')
    keep=torchvision.ops.nms(torch.tensor([[0.,0.,2.,2.]],device='cuda:0'),
                             torch.tensor([.9],device='cuda:0'),.7)
    require(keep.tolist()==[0],'GPU NMS 检查失败')
    print('GPU、CLIP、SAM3 导入及 NMS 算子正常。请用一组真实输入检查完整推理。')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--weights-only',action='store_true')
    args=parser.parse_args()
    try:
        if args.weights_only:
            weight()
        else:
            shared()
            if args.gpu:
                weight()
                gpu()
    except Exception as err:
        sys.exit('检查未通过  '+str(err))
