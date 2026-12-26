"""Test training-only BatchNorm recalibration without changing original weights."""
import argparse
import json
from pathlib import Path
import torch
from inference import load_model
from utils.task_dataset import make_loader
from utils.evaluation import evaluate_loader
from utils.postprocess import batch_task_ids

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--batches',type=int,default=140)
    args=parser.parse_args()
    torch.manual_seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    yolo,film=load_model(args.checkpoint,device)
    try:
        loader=make_loader('train',8,0,film.img_size)
        loader.dataset.augment=False
        from torchvision import transforms as T
        loader.dataset.transform=T.Compose([T.Resize((film.img_size,film.img_size)),T.ToTensor()])
        norms=[m for m in yolo.model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
        for m in norms:
            m.reset_running_stats(); m.momentum=None; m.train()
        for i,(images,labels,tid) in enumerate(loader):
            if i>=args.batches: break
            film.set_task_embedding(film.task_embeddings[batch_task_ids(tid, len(images), device)])
            yolo.model(images.to(device))
            if (i+1)%20==0: print('Calibration batches',i+1,flush=True)
        yolo.model.eval()
        report=evaluate_loader(yolo,film,film.task_embeddings,make_loader('val',8,0,film.img_size),device)
        report['calibration_batches']=args.batches
        report['source_checkpoint']=args.checkpoint
        dest=Path('runs/diagnostics/bn_recalibration'); dest.mkdir(parents=True,exist_ok=True)
        (dest/'validation.json').write_text(json.dumps(report,indent=2))
        ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        ck['yolo_state']={k:v.cpu() for k,v in yolo.model.state_dict().items()}
        ck['calibration']={'split':'train','batches':args.batches,'seed':42}
        torch.save(ck,dest/'calibrated.pt')
        print('mAP',report['map'],'confidence .5',report['confidence_sweep']['0.5'],flush=True)
    finally: film.remove_hooks()

if __name__=='__main__': main()
