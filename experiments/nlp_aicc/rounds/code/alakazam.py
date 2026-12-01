"""Reproducible CLIP baseline; no invented validation labels.

R01 follows the public sum-of-images baseline, while fixing sample-id mapping
and handling both Tensor and pooling-output CLIP feature APIs. Direction-aware
variants remain blocked on inspecting actual option syntax after data access.
"""
from PIL import Image


def clip_tensor(result):
    if isinstance(result,torch.Tensor):return result
    if hasattr(result,'pooler_output') and result.pooler_output is not None:return result.pooler_output
    raise TypeError('Inspect the installed CLIP feature API before continuing')


def run_task(run):
    assert run==1,'Inspect real option syntax before preparing directional variants'
    cfg=dict(idea='provided_task_CLIP_image_sum_baseline',kind='zero_shot_inference_no_training',
             pretrained=True,allowed_model='CLIP ViT-B/16 only',batch_size=32,
             sample_mapping='options.sampleID to matching folder; CSV order preserved',runtime_limit_seconds=600)
    device,out,info=begin('alakazam',run,cfg,cuda=True)
    root=data_root('alakazam-aicc-round-12');csv=root/'data/options.csv';images=root/'data/images'
    assert csv.exists() and images.is_dir(),'inspect the actual competition data layout'
    options=pd.read_csv(csv,dtype={'sampleID':str},keep_default_na=False)
    assert options.sampleID.is_unique and set(['sampleID']+[f'option {j}' for j in range(1,5)]).issubset(options)
    image_pairs=[]
    for sid in options.sampleID:
        files=sorted(p for p in (images/sid).iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'})
        assert len(files)==2,f'{sid}: expected exactly two image files'
        image_pairs.append(files)
    print('ALAKAZAM_PREFLIGHT '+json.dumps(dict(rows=len(options),option_columns=[f'option {j}' for j in range(1,5)],
          image_order='sorted filename, matching the public baseline',first_filename_pairs=[[p.name for p in fs] for fs in image_pairs[:3]],
          labels_available=False,recipe_locked=True)),flush=True)
    from transformers import CLIPModel,CLIPProcessor
    provided=root/'models/clip-vit-base-patch16'
    model_id=str(provided) if provided.is_dir() else 'openai/clip-vit-base-patch16'
    model=CLIPModel.from_pretrained(model_id).eval().requires_grad_(False).to(device)
    processor=CLIPProcessor.from_pretrained(model_id)
    predictions=[];all_scores=[]
    with torch.inference_mode():
        for start in range(0,len(options),cfg['batch_size']):
            rows=options.iloc[start:start+cfg['batch_size']]
            opened=[]
            for files in image_pairs[start:start+len(rows)]:
                for path in files:
                    with Image.open(path) as im:opened.append(im.convert('RGB'))
            inputs=processor(images=opened,return_tensors='pt').to(device)
            vi=F.normalize(clip_tensor(model.get_image_features(**inputs)).float(),dim=-1).reshape(len(rows),2,-1)
            texts=[str(row[f'option {j}']) for _,row in rows.iterrows() for j in range(1,5)]
            inputs=processor(text=texts,return_tensors='pt',padding=True,truncation=True,max_length=77).to(device)
            tx=F.normalize(clip_tensor(model.get_text_features(**inputs)).float(),dim=-1).reshape(len(rows),4,-1)
            assert vi.shape[-1]==tx.shape[-1]
            scores=torch.einsum('bkd,bd->bk',tx,vi.sum(1))
            predictions.extend((scores.argmax(-1)+1).cpu().tolist());all_scores.extend(scores.cpu().tolist())
            for im in opened:im.close()
    assert time.time()-info['started']<cfg['runtime_limit_seconds']
    sub=pd.DataFrame({'sampleID':options.sampleID,'answer':predictions});np.save(out/'test_scores.npy',np.asarray(all_scores))
    return finish(info,out,dict(metric='not_available_no_training_labels',value=None,direction='maximize',samples=0,
                  gold_available=False,reason='Task provides two images and four options, no training labels; no accuracy is invented'),sub,
                  dict(ids_unique=sub.sampleID.is_unique,schema_valid=list(sub)==['sampleID','answer'],row_count=len(sub),answers_in_range=all(1<=p<=4 for p in predictions)),
                  artifacts=dict(neural_training=False,model=model_id,pretrained_allowed_by_task=True,options_sha256=file_hash(csv),
                  test_fit=False,image_sum_loses_direction=True,next_step='Inspect option syntax; compare source/destination and crossed scores before new runs'))
