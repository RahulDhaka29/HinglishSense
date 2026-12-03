"""HinglishSense: dual-GPU multitask XLM-R baseline. Launch with torchrun."""
import os, sys, json, math, random, time, shutil, hashlib, subprocess, tempfile
from pathlib import Path
from datetime import timedelta
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from datasets import load_from_disk
from transformers import (AutoModel, AutoConfig, AutoTokenizer, DataCollatorWithPadding,
                          DataCollatorForTokenClassification, get_linear_schedule_with_warmup, set_seed)
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             classification_report)

TASKS = ['LID','MLI','POS','NER']
CLASSES = {'LID':3,'MLI':2,'POS':14,'NER':10}
EXPECTED = {'LID':(306732,33897),'MLI':(16543,1836),'POS':(337901,37462),'NER':(319734,35688)}
CFG = dict(model_name='FacebookAI/xlm-roberta-base', revision='e73636d4f797dec63c3081bb6ed5c7b0bb3f2089',
           dataset='processed_20261129_150548', seed=42, epochs=3, global_batch=4, accumulation=8,
           lr=2e-5, weight_decay=.01, warmup=.1, dropout=.1, precision='fp16', world_size=2,
           local_save=250, external_save=500, eval_steps=500, loss='global_mean_per_microbatch',
           sampling='length_bucketed_proportional_without_replacement', implementation='ddp_v1')
ROOT = Path('/kaggle/working/HinglishSense')
RUN = ROOT/'models/linguistic/multitask_xlmr/ddp_baseline_v1'
RESULT = ROOT/'results/linguistic/multitask_xlmr/ddp_baseline_v1'
LATEST = RUN/'latest_checkpoint.pt'
BEST = RUN/'best_model.pt'
BACKUP = 'rahuldhaka29/hinglishsense-multitask-checkpoints'

class SharedMultitaskXLMR(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder=encoder
        h=encoder.config.hidden_size
        self.dropout=nn.Dropout(CFG['dropout'])
        self.token_heads=nn.ModuleDict({t:nn.Linear(h,CLASSES[t]) for t in TASKS if t!='MLI'})
        self.mli_head=nn.Sequential(nn.Dropout(.1),nn.Linear(h,h),nn.Tanh(),nn.Dropout(.1),nn.Linear(h,2))
        for head in (self.token_heads,self.mli_head):
            for m in head.modules():
                if isinstance(m,nn.Linear):
                    nn.init.normal_(m.weight,std=encoder.config.initializer_range)
                    nn.init.zeros_(m.bias)
    def forward(self,input_ids,attention_mask,task):
        h=self.encoder(input_ids=input_ids,attention_mask=attention_mask,return_dict=True).last_hidden_state
        return self.mli_head(h[:,0,:]) if task=='MLI' else self.token_heads[task](self.dropout(h))

def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp')
    tmp.unlink(missing_ok=True)
    try:
        torch.save(obj,tmp)
        with tmp.open('rb') as f: os.fsync(f.fileno())
        os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def cli(*args, capture=False):
    return subprocess.run(['kaggle','datasets',*map(str,args)],check=True,text=True,
                          capture_output=capture,timeout=1200)

def download_file(handle,name,dest):
    dest.mkdir(parents=True,exist_ok=True)
    cli('download','-d',handle,'-f',name,'-p',dest,'--unzip','--force')
    p=dest/name
    if not p.is_file(): raise FileNotFoundError(p)
    return p

def backup_external(step, run_id):
    """Publish unique names; verify exact manifest and remote listed byte sizes.
    A full SHA-256 check is performed on recovery, not on every upload."""
    assert LATEST.exists() and BEST.exists()
    prefix=f'{run_id}_step_{step:06d}'
    stage=RUN/'upload_stage'
    if stage.exists(): shutil.rmtree(stage)
    stage.mkdir()
    names={f'{prefix}_checkpoint.pt':LATEST,f'{prefix}_best.pt':BEST}
    manifest={'type':'HINGLISHSENSE_DDP_TRAINING','run_id':run_id,'step':step,'config':CFG,'files':{}}
    for name,p in names.items():
        os.link(p,stage/name)
        manifest['files'][name]={'size':p.stat().st_size,'sha256':sha(p)}
    mn=f'{prefix}_manifest.json'
    (stage/mn).write_text(json.dumps(manifest,indent=2))
    (stage/'dataset-metadata.json').write_text(json.dumps({'title':'HinglishSense Multitask Checkpoints','id':BACKUP,'licenses':[{'name':'other'}]}))
    start=time.monotonic()
    try:
        cli('version','-p',stage,'-m',f'{run_id}: training step {step}')
        # Publishing is asynchronous; unique names prevent accepting a stale version.
        deadline=time.monotonic()+600
        while time.monotonic()<deadline:
            try:
                status=cli('status',BACKUP,capture=True).stdout.strip().lower()
                listing=cli('files',BACKUP,capture=True).stdout
                if 'ready' not in status or not all(any(line.split()[:2]==[name,str(info['size'])] for line in listing.splitlines()) for name,info in manifest['files'].items()):
                    raise RuntimeError('New checkpoint version not published yet')
                with tempfile.TemporaryDirectory(dir=RUN) as tmp:
                    remote=json.loads(download_file(BACKUP,mn,Path(tmp)).read_text())
                if remote!=manifest: raise RuntimeError('Remote manifest mismatch')
                print(f'EXTERNAL BACKUP CONFIRMED | step {step} | {time.monotonic()-start:.1f}s | {mn}',flush=True)
                (RESULT/'last_external_backup.json').write_text(json.dumps(manifest,indent=2))
                return
            except (subprocess.SubprocessError,RuntimeError,OSError,ValueError) as exc:
                print(f'Backup publication check: {type(exc).__name__}',flush=True)
                time.sleep(15)
        raise RuntimeError('External backup publication could not be verified')
    finally:
        shutil.rmtree(stage,ignore_errors=True)

def restore_external(version):
    handle=f'{BACKUP}/{version}'
    listing=cli('files',handle,capture=True).stdout
    names=[line.split()[0] for line in listing.splitlines() if line.split() and line.split()[0].endswith('_manifest.json')]
    if len(names)!=1: raise RuntimeError('Specify a real training dataset version, not the smoke-test version')
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        tmp=Path(tmp)
        manifest=json.loads(download_file(handle,names[0],tmp).read_text())
        assert manifest['type']=='HINGLISHSENSE_DDP_TRAINING' and manifest['config']==CFG
        for suffix,dest in [('_checkpoint.pt',LATEST),('_best.pt',BEST)]:
            name=next(n for n in manifest['files'] if n.endswith(suffix))
            p=download_file(handle,name,tmp)
            info=manifest['files'][name]
            assert p.stat().st_size==info['size'] and sha(p)==info['sha256']
            os.replace(p,dest)
    print(f'EXTERNAL RESTORE VERIFIED | step {manifest["step"]}',flush=True)

def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())

def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch']); torch.cuda.set_rng_state(s['cuda'])

def build_schedule(train,epoch):
    rng=random.Random(CFG['seed']+epoch); batches=[]
    for t in TASKS:
        lengths=[len(x) for x in train[t]['input_ids']]
        ids=list(range(len(lengths))); rng.shuffle(ids); tb=[]
        for start in range(0,len(ids),400):
            bucket=sorted(ids[start:start+400],key=lambda i:lengths[i])
            tb.extend((t,bucket[i:i+4]) for i in range(0,len(bucket),4))
        rng.shuffle(tb); batches.extend(tb)
    rng.shuffle(batches)
    return batches

def collate(ds,indices,collator,device):
    features=[{k:v for k,v in ds[int(i)].items() if k in ('input_ids','attention_mask','labels')} for i in indices]
    return {k:v.to(device) for k,v in collator(features).items()}

def logits_for(model,b,t):
    return model(b['input_ids'],b['attention_mask'],t)

@torch.inference_mode()
def evaluate(model,valid,collators,device,mappings,save=False):
    model.eval(); rows=[]
    for t in TASKS:
        y=[]; p=[]; offsets=[0]; loss_sum=0.
        for start in range(0,len(valid[t]),8):
            b=collate(valid[t],range(start,min(start+8,len(valid[t]))),collators[t],device)
            with torch.autocast('cuda',dtype=torch.float16): z=logits_for(model,b,t)
            loss_sum+=F.cross_entropy(z.float().reshape(-1,CLASSES[t]),b['labels'].reshape(-1),ignore_index=-100,reduction='sum').item()
            for a,c in zip(b['labels'].cpu().numpy(),z.argmax(-1).cpu().numpy()):
                a=np.atleast_1d(a); c=np.atleast_1d(c); mask=a!=-100
                y.extend(a[mask].tolist()); p.extend(c[mask].tolist()); offsets.append(len(y))
        assert len(y)==EXPECTED[t][1]
        supported=sorted(set(y))
        pr,re,f1,_=precision_recall_fscore_support(y,p,labels=supported,average='macro',zero_division=0)
        _,_,wf,_=precision_recall_fscore_support(y,p,average='weighted',zero_division=0)
        row={'Task':t,'Model':'Shared Multitask XLM-R DDP','Split':'validation','Accuracy':accuracy_score(y,p),
             'Balanced Accuracy':balanced_accuracy_score(y,p),'Macro Precision':pr,'Macro Recall':re,'Macro F1':f1,
             'Weighted F1':wf,'Evaluated Items':len(y),'Supported Classes':len(supported),'Validation Loss':loss_sum/len(y)}
        labels=mappings[t]['label2id']
        if t=='NER':
            ep,er,ef,_=precision_recall_fscore_support(y,p,labels=[i for k,i in labels.items() if k!='X'],average='micro',zero_division=0)
            row.update({'Entity Token Precision':ep,'Entity Token Recall':er,'Entity Token F1':ef})
        if save:
            ids=list(range(CLASSES[t])); names=[str(mappings[t]['id2label'][str(i)]) for i in ids]
            pd.DataFrame(classification_report(y,p,labels=ids,target_names=names,output_dict=True,zero_division=0)).T.to_csv(RESULT/f'{t.lower()}_report.csv')
            np.savez_compressed(RESULT/f'{t.lower()}_predictions.npz',labels=np.array(y),predictions=np.array(p),sentence_offsets=np.array(offsets))
        rows.append(row)
    model.train()
    return rows,float(np.mean([r['Macro F1'] for r in rows]))

def main():
    rank=int(os.environ['RANK']); local=int(os.environ['LOCAL_RANK']); device=torch.device('cuda',local)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',timeout=timedelta(minutes=45),device_id=device)
    assert dist.get_world_size()==2
    try:
        run(rank,device)
    finally:
        dist.destroy_process_group()

def run(rank,device):
    RUN.mkdir(parents=True,exist_ok=True); RESULT.mkdir(parents=True,exist_ok=True)
    if rank==0:
        assert os.environ.get('KAGGLE_API_TOKEN'), 'Kaggle secret missing'
        version=os.environ.get('HINGLISH_RESUME_VERSION','').strip()
        if version:
            assert not LATEST.exists(), 'Local checkpoint already exists; avoid ambiguous resume'
            restore_external(int(version))
        (RUN/'multitask_config.json').write_text(json.dumps(CFG,indent=2))
    dist.barrier()
    matches=list(Path('/kaggle/input').rglob(CFG['dataset']))
    assert len(matches)==1,matches
    processed=matches[0]; data=processed/'xlmr_tokenized'
    mappings=json.loads((processed/'metadata/label_mappings.json').read_text())
    # JSON keys are strings; preserve original IDs.
    for t in TASKS: assert len(mappings[t]['label2id'])==CLASSES[t]
    tok=AutoTokenizer.from_pretrained(str(data/'tokenizer'),local_files_only=True)
    train={}; valid={}; collators={}
    for t in TASKS:
        ds=load_from_disk(str(data/t)); train[t]=ds['train']; valid[t]=ds['validation']
        if t!='MLI':
            keep=[i for i,a in enumerate(train[t]['labels']) if any(v!=-100 for v in a)]
            train[t]=train[t].select(keep)
            counts=tuple(sum(sum(v!=-100 for v in a) for a in split['labels']) for split in (train[t],valid[t]))
            collators[t]=DataCollatorForTokenClassification(tok,pad_to_multiple_of=8,label_pad_token_id=-100)
        else:
            counts=(len(train[t]),len(valid[t])); collators[t]=DataCollatorWithPadding(tok,pad_to_multiple_of=8)
        assert counts==EXPECTED[t],(t,counts)
    schedule=build_schedule(train,0); steps_epoch=math.ceil(len(schedule)/CFG['accumulation']); total=steps_epoch*CFG['epochs']
    assert total==5883,total
    set_seed(CFG['seed'])
    encoder=AutoModel.from_pretrained(CFG['model_name'],revision=CFG['revision'],add_pooling_layer=False)
    encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    raw=SharedMultitaskXLMR(encoder).to(device)
    model=DDP(raw,device_ids=[device.index],output_device=device.index,find_unused_parameters=True,gradient_as_bucket_view=True)
    decay=[]; no_decay=[]
    for n,p in raw.named_parameters():
        (no_decay if n.endswith('.bias') or 'layernorm' in n.lower() or 'layer_norm' in n.lower() else decay).append(p)
    opt=torch.optim.AdamW([{'params':decay,'weight_decay':CFG['weight_decay']},{'params':no_decay,'weight_decay':0.}],lr=CFG['lr'],foreach=False)
    sched=get_linear_schedule_with_warmup(opt,math.ceil(total*CFG['warmup']),total)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
    set_seed(CFG['seed']+rank)
    state=dict(step=0,epoch=0,batch=0,best=-1.,best_step=0,successful=0,skipped=0,history=[],validation=[],elapsed=0.,run_id='')
    if LATEST.exists():
        ck=torch.load(LATEST,map_location='cpu',weights_only=False)
        assert ck['config']==CFG
        raw.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler'])
        state=ck['state']; restore_rng(ck['rng'][rank]); del ck
        assert BEST.exists() or state['best_step']==0
        if rank==0 and BEST.exists():
            best=torch.load(BEST,map_location='cpu',weights_only=False)
            assert best['step']>=state['best_step']
            # A newer best file can survive an interrupted local save.
            state['best']=best['score']; state['best_step']=best['step']; del best
    else:
        assert not BEST.exists(), 'Best-only files need a separate fine-tuning run'
    if rank==0 and not state['run_id']: state['run_id']=time.strftime('%Y%m%d_%H%M%S',time.gmtime())
    objects=[state if rank==0 else None]; dist.broadcast_object_list(objects,src=0,device=device); state=objects[0]
    if rank==0:
        raw.encoder.config.save_pretrained(RUN/'encoder_config'); tok.save_pretrained(RUN/'tokenizer')
        (RUN/'label_mappings.json').write_text(json.dumps(mappings,indent=2))
        print(f'TRAINING | 2 GPUs | {total} steps | start {state["step"]} | run {state["run_id"]}',flush=True)
    start_time=time.monotonic(); elapsed_before=state['elapsed']; interval=[]
    model.train(); opt.zero_grad(set_to_none=True)
    for epoch in range(state['epoch'],CFG['epochs']):
        batches=build_schedule(train,epoch); begin=state['batch']
        for pos in range(begin,len(batches),CFG['accumulation']):
            group=batches[pos:pos+CFG['accumulation']]; opt.zero_grad(set_to_none=True); losses=[]
            for t,ids in group:
                local_ids=ids[rank::2]; dummy=not local_ids
                # For odd tails, a dummy has zero supervised labels but participates in DDP.
                b=collate(train[t],local_ids or ids[:1],collators[t],device)
                if dummy: b['labels'].fill_(-100)
                with torch.autocast('cuda',dtype=torch.float16): z=logits_for(model,b,t)
                local_sum=F.cross_entropy(z.float().reshape(-1,CLASSES[t]),b['labels'].reshape(-1),ignore_index=-100,reduction='sum')
                count=(b['labels']!=-100).sum(); dist.all_reduce(count)
                assert count.item()>0
                loss=local_sum*2/count/len(group)
                finite=torch.isfinite(loss).to(torch.int32); dist.all_reduce(finite,op=dist.ReduceOp.MIN)
                if not finite.item(): raise FloatingPointError('Non-finite training loss')
                # Synchronize every microbatch: safe for changing unused heads.
                scaler.scale(loss).backward()
                metric=local_sum.detach().clone(); dist.all_reduce(metric)
                losses.append((t,(metric/count).item()))
            scaler.unscale_(opt); norm=torch.nn.utils.clip_grad_norm_(raw.parameters(),1.)
            old=scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale()<old: state['skipped']+=1
            else: sched.step(); state['successful']+=1
            opt.zero_grad(set_to_none=True)
            state['step']+=1; step=state['step']; end=pos+len(group); epoch_end=end==len(batches)
            state['epoch']=epoch+1 if epoch_end else epoch; state['batch']=0 if epoch_end else end
            fractional=epoch+end/len(batches)
            if rank==0:
                interval.extend(losses)
                if step%50==0 or epoch_end:
                    row={'step':step,'epoch':fractional,'training_loss':float(np.mean([v for _,v in interval])),
                         'learning_rate':opt.param_groups[0]['lr'],'grad_norm':float(norm.cpu()),'skipped_updates':state['skipped']}
                    for t in TASKS:
                        vals=[v for k,v in interval if k==t]; row[t+'_loss']=float(np.mean(vals)) if vals else None
                    state['history'].append(row); interval=[]
                    print(f'Step {step}/{total} | Epoch {fractional:.3f} | Loss {row["training_loss"]:.4f} | LR {row["learning_rate"]:.3e} | Skipped {state["skipped"]}',flush=True)
            do_eval=step%CFG['eval_steps']==0 or epoch_end
            do_backup=step%CFG['external_save']==0 or epoch_end
            if do_eval:
                if rank==0:
                    rows,score=evaluate(raw,valid,collators,device,mappings)
                    assert math.isfinite(score)
                    for r in rows:
                        print(f'{r["Task"]} | Accuracy {r["Accuracy"]:.4f} | Macro-F1 {r["Macro F1"]:.4f}',flush=True)
                        state['validation'].append(dict(r,step=step,epoch=fractional,**{'Joint Macro F1':score}))
                    print(f'Joint Macro-F1: {score:.6f}',flush=True)
                    if score>state['best']:
                        atomic_save({'config':CFG,'model':raw.state_dict(),'score':score,'step':step,'epoch':fractional},BEST)
                        state['best']=score; state['best_step']=step
                dist.barrier()
            if step%CFG['local_save']==0 or do_eval:
                all_rng=[None]*2 if rank==0 else None
                dist.gather_object(rng_state(),all_rng,dst=0)
                if rank==0:
                    state['elapsed']=elapsed_before+time.monotonic()-start_time
                    atomic_save({'config':CFG,'model':raw.state_dict(),'optimizer':opt.state_dict(),
                                 'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'state':state,'rng':all_rng},LATEST)
                    print(f'LOCAL CHECKPOINT SAVED | step {step} | {LATEST.stat().st_size/1024**3:.3f} GiB',flush=True)
                    pd.DataFrame(state['history']).to_csv(RESULT/'training_history.csv',index=False)
                    pd.DataFrame(state['validation']).to_csv(RESULT/'validation_history.csv',index=False)
                    if do_backup:
                        # Fail closed: do not run unprotected for hours if backup fails.
                        backup_external(step,state['run_id'])
                dist.barrier()
    assert state['step']==total
    del opt,sched,scaler,model
    torch.cuda.empty_cache()
    if rank==0:
        pd.DataFrame(state['history']).to_csv(RESULT/'training_history.csv',index=False)
        pd.DataFrame(state['validation']).to_csv(RESULT/'validation_history.csv',index=False)
        best=torch.load(BEST,map_location='cpu',weights_only=False); raw.load_state_dict(best['model'])
        best_step=best['step']; best_epoch=best['epoch']; del best
        rows,score=evaluate(raw,valid,collators,device,mappings,save=True)
        final=pd.DataFrame(rows); final['Best Step']=best_step; final['Best Epoch']=best_epoch; final['Joint Macro F1']=score
        final['Trainable Parameters']=sum(p.numel() for p in raw.parameters())
        final.to_csv(RESULT/'final_results.csv',index=False)
        (RESULT/'training_summary.json').write_text(json.dumps({'config':CFG,'best_step':best_step,'best_epoch':best_epoch,'joint_macro_f1':score,'attempted_updates':total,'successful_updates':state['successful'],'skipped_updates':state['skipped'],'elapsed_seconds':elapsed_before+time.monotonic()-start_time},indent=2))
        # Preserve the source used for this run and make a portable final inference archive.
        shutil.copy2(Path(__file__),RESULT/'train_multitask_ddp.py')
        import zipfile
        archive=Path('/kaggle/working/HinglishSense_Multitask_Completed.zip')
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
            for p in [BEST,RUN/'multitask_config.json',RUN/'label_mappings.json',*list((RUN/'encoder_config').rglob('*')),*list((RUN/'tokenizer').rglob('*')),*list(RESULT.rglob('*'))]:
                if p.is_file(): z.write(p,p.relative_to(ROOT))
        with zipfile.ZipFile(archive) as z: assert z.testzip() is None
        print(final.to_string(index=False),flush=True)
        print(f'TRAINING COMPLETE | joint Macro-F1 {score:.6f} | archive {archive}',flush=True)
    dist.barrier()

if __name__=='__main__': main()
