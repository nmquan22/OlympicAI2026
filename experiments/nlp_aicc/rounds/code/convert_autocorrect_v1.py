from pathlib import Path
import json, shutil
import pandas as pd
root=next(Path('/kaggle/input').rglob('batch_manifest.json')).parent
manifest=json.loads((root/'batch_manifest.json').read_text())
for report in manifest['completed']:
    run=report['run_id']; src=root/run; out=Path('/kaggle/working/autocorrect')/run; out.mkdir(parents=True,exist_ok=True)
    sub=pd.read_csv(src/'submission.csv',header=None,names=['corrected'],keep_default_na=False)
    assert len(sub)==2643
    sub.insert(0,'id',range(len(sub)))
    assert list(sub)==['id','corrected'] and sub.id.is_unique
    sub.to_csv(out/'submission_kaggle.csv',index=False)
    for name in ['report.json','validation_predictions.csv']:
        shutil.copyfile(src/name,out/name)
    report['submission_checks']={'ids_unique':True,'schema_valid':True,'row_count':len(sub),'header':True,'columns':list(sub),'id_mapping':'zero-based original test order, verified mirror baseline','original_no_header_file_preserved':True}
    report['kaggle_training_script_id']=376578400
    report['conversion_only']=True
    (out/'report.json').write_text(json.dumps(report,indent=2))
    val=pd.read_csv(src/'validation_predictions.csv',keep_default_na=False)
    train=next(p for p in Path('/kaggle/input').rglob('train.csv') if 'misspell' in pd.read_csv(p,nrows=0).columns)
    original=pd.read_csv(train,keep_default_na=False)
    counts={'noisy_characters':0,'original_errors':0,'corrected_errors':0,'fixed_original_errors':0,'introduced_errors':0,'remaining_substitution_errors':0}
    from collections import Counter
    wrong=Counter()
    for row in val.itertuples(index=False):
        noisy=original.iloc[row.row_index].misspell
        for x,y,p in zip(noisy,row.truth,row.prediction):
            counts['noisy_characters']+=1;counts['original_errors']+=x!=y;counts['corrected_errors']+=p!=y;counts['fixed_original_errors']+=x!=y and p==y;counts['introduced_errors']+=x==y and p!=y;counts['remaining_substitution_errors']+=x!=y and p!=y
            if p!=y:wrong[(p,y)]+=1
    analysis={'character_alignment_counts':counts,'common_prediction_truth_errors':[(a,b,n) for (a,b),n in wrong.most_common(20)]}
    (out/'validation_error_analysis.json').write_text(json.dumps(analysis,indent=2))
    print('AICC_CONVERTED_RESULT '+json.dumps(report),flush=True)
    print('AICC_ERROR_ANALYSIS '+json.dumps({'run_id':run,**analysis}),flush=True)
(Path('/kaggle/working/autocorrect')/'batch_manifest.json').write_text(json.dumps(manifest,indent=2))
print('CONVERSION_COMPLETE no retraining; Kaggle id,corrected CSV header',flush=True)
