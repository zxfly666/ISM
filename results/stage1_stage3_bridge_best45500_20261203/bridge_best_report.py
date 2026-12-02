"""Paired, CPU-only exploratory comparison of Bridge 45.5k versus final 50k.

python .q0_transfer/bridge_best_report.py --best-run NEW --final-run ORIGINAL --repo REPO
Writes only NEW/paired_checkpoint_comparison (or a new --output directory).
Reads frozen per-configuration statistics, validates them against bootstrap
identities and raw sample scalar observables, then recomputes both checkpoints
on the final run's identical 2000 seed/MC draws. No Bridge module is imported,
no model is evaluated, and the formal final50k report is never changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import runpy
import tempfile

import numpy as np

WIDTHS=(64,96,128)
STATIC=('r','pair_count_per_configuration')
DIRECTIONS=('horizontal','vertical','axis','diagonal')
GATES={'G_raw_main_relative_error':.10,'G_connected_main_relative_error':.12,
       'W1_M':.10,'W1_abs_M':.10,'W1_energy':.10,'abs_delta_Binder':.08,
       'G_axis_main_relative_error':.15,'G_diagonal_main_relative_error':.15,
       'abs_mean_M':.05,'G_raw_far_relative_error':.10}
LABELS={'G_raw_main_relative_error':'原始 G 主区间误差','G_raw_far_relative_error':'原始 G 远区间误差',
        'G_connected_main_relative_error':'连通 Gc 主区间误差','W1_M':'W₁(M)',
        'mean_M2':'E[M²]','abs_delta_mean_M2':'|E[M²]−MC|','W1_energy':'能量 W₁',
        'abs_mean_M':'|E[M]|','W1_abs_M':'W₁(|M|)','abs_delta_Binder':'Binder 绝对误差',
        'G_axis_main_relative_error':'轴向主区间误差','G_diagonal_main_relative_error':'对角主区间误差'}


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_npz(path):
    with np.load(path,allow_pickle=False) as archive:return {key:archive[key] for key in archive.files}


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def array_hash(values):
    digest=hashlib.sha256()
    for key,value in sorted(values.items()):
        a=np.ascontiguousarray(value)
        for part in (key,str(a.dtype),str(a.shape)):digest.update(part.encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def safe(value):
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    if isinstance(value,np.ndarray):return safe(value.tolist())
    if isinstance(value,np.generic):return safe(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,Path):return str(value)
    return value


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as stream:
        json.dump(safe(value),stream,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')


def close(a,b,label):
    try:np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=2e-10,atol=3e-12,equal_nan=True)
    except AssertionError as error:raise ValueError(f'Numerical identity mismatch: {label}: {error}') from error


def cached_statistics(folder,count):
    expected=[f'chunk_{start:06d}.npz' for start in range(0,count,32)]
    require(sorted(p.name for p in Path(folder).glob('chunk_*.npz'))==expected,'Statistics chunks missing/extra')
    chunks=[load_npz(Path(folder)/name) for name in expected]
    for part in chunks:
        require(set(part)==set(chunks[0]),'Statistics chunk keys differ')
        for key in STATIC:close(part[key],chunks[0][key],f'static {key}')
    result={key:chunks[0][key] if key in STATIC else np.concatenate([part[key] for part in chunks]) for key in chunks[0]}
    require(len(result['M'])==count and all(np.isfinite(v).all() for v in result.values()),'Statistics count/nonfinite arrays')
    return result


def ensemble(stats,indices=None):
    p=slice(None) if indices is None else indices
    m=stats['M'][p];mean=float(np.mean(m));m2=float(np.mean(m*m));m4=float(np.mean(m**4))
    raw=np.mean(stats['G_raw'][p],axis=0)
    result=dict(n=len(m),mean_M=mean,mean_abs_M=float(np.mean(np.abs(m))),mean_M2=m2,mean_M4=m4,
                variance_M=m2-mean**2,positive_fraction=float(np.mean(m>0)),negative_fraction=float(np.mean(m<0)),
                zero_fraction=float(np.mean(m==0)),energy_mean=float(np.mean(stats['energy'][p])),
                Binder=1-m4/(3*m2*m2) if m2 else np.nan,G_raw=raw,G_connected=raw-mean**2,r=stats['r'])
    for direction in DIRECTIONS:
        key='G_'+direction;result[key]=np.mean(stats[key][p],axis=0);result[key+'_connected']=result[key]-mean**2
    return result


def w1(first,second):
    a,b=np.sort(first),np.sort(second);support=np.unique(np.r_[a,b])
    if len(support)<2:return 0.
    return float(np.sum(np.diff(support)*np.abs(np.searchsorted(a,support[:-1],side='right')/len(a)
                                               -np.searchsorted(b,support[:-1],side='right')/len(b))))


def relative(first,second,selected):
    denominator=np.linalg.norm(second[selected])
    return float(np.linalg.norm((first-second)[selected])/denominator) if denominator>0 else np.nan


def metrics(gen,ref,width,gi=None,ri=None):
    ge,re=ensemble(gen,gi),ensemble(ref,ri)
    value={key:item for key,item in ge.items() if np.isscalar(item)}
    for key in ('mean_M','mean_abs_M','mean_M2','variance_M','energy_mean','Binder'):
        value['delta_'+key]=ge[key]-re[key];value['abs_delta_'+key]=abs(ge[key]-re[key])
    value['abs_mean_M']=abs(ge['mean_M'])
    gp=slice(None) if gi is None else gi;rp=slice(None) if ri is None else ri
    for key in ('M','abs_M','energy'):value['W1_'+key]=w1(gen[key][gp],ref[key][rp])
    for label,lo,hi in [('main',2,width//4),('far',width//4+1,width//2)]:
        select=(gen['r']>=lo)&(gen['r']<=hi)
        for kind in ('G_raw','G_connected',*('G_'+d for d in DIRECTIONS),*('G_'+d+'_connected' for d in DIRECTIONS)):
            value[f'{kind}_{label}_relative_error']=relative(ge[kind],re[kind],select)
    return value,ge,re


def interval(values):
    values=np.asarray(values,dtype=float);finite=values[np.isfinite(values)]
    return dict(lower=float(np.quantile(finite,.025)) if len(finite) else None,
                upper=float(np.quantile(finite,.975)) if len(finite) else None,
                finite_replicates=len(finite),total_replicates=len(values))


def validate_raw_scalars(fields,statistics,label):
    width=fields.shape[1]
    m=np.mean(fields,axis=(1,2),dtype=float)
    energy=-(np.mean(fields[:,:,:-1]*fields[:,:,1:],axis=(1,2),dtype=float)
             +np.mean(fields[:,:-1,:]*fields[:,1:,:],axis=(1,2),dtype=float))
    for key,value in dict(M=m,abs_M=np.abs(m),M2=m*m,M4=m**4,energy=energy).items():close(statistics[key],value,f'{label}/{key} raw fields')


def read_inputs(root,width,expected_update,expected_checkpoint):
    e=root/'evaluation';folder=e/f'generation/C/W{width}'
    result=read(e/f'results_W{width}.json');identity=read(folder/'identity.json');summary=read(folder/'summary.json')
    require(result['complete'] and result['reference_split']=='test' and result['arm_order']==['C']
            and result['sample_count_per_arm']==256 and result['reference_count']==2048,'Incomplete/unexpected evaluation')
    seeds=identity['generation_seeds']
    require(len(seeds)==len(set(seeds))==256 and seeds==summary['generation_seeds']==result['generation_seeds'],'Generation seed identities differ')
    wanted=dict(update=expected_update,checkpoint_sha256=expected_checkpoint,steps=64,schedule='cosine',temperature=1.,rope_scale=1.,symmetrization=False)
    require(all(identity.get(k)==v for k,v in wanted.items()),f'Checkpoint or sampler protocol differs at {folder}')
    require(summary['checkpoint']['checkpoint_sha256']==expected_checkpoint,'Generation summary checkpoint differs')
    require({p.name for p in folder.glob('sample_*.npz')}=={f'sample_{i:04d}.npz' for i in range(256)},'Raw sample files missing/extra')
    samples=[];sample_hashes={}
    for i,seed in enumerate(seeds):
        path=folder/f'sample_{i:04d}.npz';data=load_npz(path)
        require(int(data['seed'])==seed and data['spins'].shape==(width,width) and np.isin(data['spins'],[-1,1]).all(),'Raw sample shape/seed/spins differ')
        samples.append(data['spins']);sample_hashes[path.name]=sha(path)
    generated=cached_statistics(folder/'statistics',256)
    validate_raw_scalars(np.stack(samples),generated,f'W{width}/generated')
    reference_path=e/f'references/W{width}/bank.npz';bank=load_npz(reference_path)
    reference_manifest=read(reference_path.parent/'manifest.json')
    require(sha(reference_path)==reference_manifest['bank_sha256'] and reference_manifest['reference_split']=='test','Frozen test reference differs')
    reference=cached_statistics(reference_path.parent/'statistics',2048)
    validate_raw_scalars(bank['spins'],reference,f'W{width}/reference')
    boot_identity=read(e/f'bootstrap/W{width}/identity.json')
    require(boot_identity['repeats']==2000 and boot_identity['preflight'] is False and boot_identity['arms']==['C'],'Bootstrap is not formal C-only/2000')
    require(boot_identity['generation_seeds']==seeds and boot_identity['arm_statistics_sha256']['C']==array_hash(generated)
            and boot_identity['reference_statistics_sha256']==array_hash(reference),'Bootstrap statistics are not bound to saved arrays')
    require(boot_identity['reference_bank_metadata_sha256']==array_hash({k:v for k,v in bank.items() if k!='spins'}),'Bootstrap reference metadata differs')
    point,ge,re=metrics(generated,reference,width)
    for key,value in point.items():close(result['arms']['C']['metrics'][key],value,f'W{width}/{key} saved point')
    for key in ('G_raw','G_connected','r'):
        close(result['arms']['C']['generated_ensemble'][key],ge[key],f'W{width}/{key} generated curve')
        close(result['reference_ensemble'][key],re[key],f'W{width}/{key} reference curve')
    return dict(root=root,seeds=seeds,bank=bank,generated=generated,reference=reference,result=result,
                point=point,generated_ensemble=ge,reference_ensemble=re,bootstrap_identity=boot_identity,
                provenance=dict(result_sha256=sha(e/f'results_W{width}.json'),generation_identity_sha256=sha(folder/'identity.json'),
                    checkpoint_sha256=expected_checkpoint,update=expected_update,reference_bank_sha256=sha(reference_path),
                    sample_files_sha256=sample_hashes,generated_statistics_sha256=array_hash(generated),reference_statistics_sha256=array_hash(reference)))


def compare_width(best,final,width,output):
    require(best['seeds']==final['seeds'],'Checkpoint generation seeds are not paired')
    require(array_hash(best['bank'])==array_hash(final['bank']),'Checkpoints do not share exactly the same test MC bank')
    require(array_hash(best['reference'])==array_hash(final['reference']),'Reference cached statistics differ')
    keys=sorted(best['point']);require(keys==sorted(final['point']),'Checkpoint metric schemas differ')
    rows_best=[];rows_final=[];curve_best=[];curve_final=[];curve_reference=[];source_chunks=[]
    for start in range(0,2000,25):
        name=f'draws_{start:05d}.npz'
        fp=final['root']/f'evaluation/bootstrap/W{width}'/name
        bp=best['root']/f'evaluation/bootstrap/W{width}'/name
        fc,bc=load_npz(fp),load_npz(bp)
        for label,chunk in [('final',fc),('best',bc)]:
            require(chunk['arms'].tolist()==['C'] and np.array_equal(chunk['draw_ids'],np.arange(start,start+25)),f'{label} bootstrap chunk order differs')
        require(np.array_equal(fc['generation_indices'],bc['generation_indices']) and np.array_equal(fc['reference_indices'],bc['reference_indices']),
                'Saved checkpoints use different bootstrap indices; cannot subtract unpaired confidence intervals')
        for j in range(25):
            gi,ri=fc['generation_indices'][j],fc['reference_indices'][j]
            require(gi.shape==(256,) and ri.shape==(2048,) and gi.min()>=0 and gi.max()<256 and ri.min()>=0 and ri.max()<2048,'Invalid bootstrap sample indices')
            bm,be,re=metrics(best['generated'],best['reference'],width,gi,ri)
            fm,fe,_=metrics(final['generated'],final['reference'],width,gi,ri)
            bv,fv=np.asarray([bm[k] for k in keys]),np.asarray([fm[k] for k in keys])
            for chunk,values,label in [(bc,bv,'best'),(fc,fv,'final')]:
                indices=[chunk['keys'].tolist().index(k) for k in keys]
                close(chunk['arm_metrics'][j,0,indices],values,f'W{width}/draw{start+j}/{label} recomputation')
            rows_best.append(bv);rows_final.append(fv)
            curve_best.append([be[k] for k in ('G_raw','G_connected')])
            curve_final.append([fe[k] for k in ('G_raw','G_connected')])
            curve_reference.append([re[k] for k in ('G_raw','G_connected')])
        source_chunks.append(dict(name=name,best_sha256=sha(bp),final_sha256=sha(fp)))
    rows_best,rows_final=np.asarray(rows_best),np.asarray(rows_final)
    differences=rows_best-rows_final;cb,cf,cr=np.asarray(curve_best),np.asarray(curve_final),np.asarray(curve_reference)
    contrasts={key:dict(estimate=best['point'][key]-final['point'][key],**interval(differences[:,i])) for i,key in enumerate(keys)}
    for tag,rows,source in [('best_45500',rows_best,best),('final_50000',rows_final,final)]:
        for i,key in enumerate(keys):
            wanted=interval(rows[:,i]);actual=source['result']['uncertainty']['arms']['C']['scalar_intervals'][key]
            close([actual['lower'],actual['upper']],[wanted['lower'],wanted['upper']],f'{tag}/{key} original CI')
    arrays=output/f'paired_bootstrap_W{width}.npz'
    np.savez_compressed(arrays,metric_keys=np.array(keys),best_metrics=rows_best,final_metrics=rows_final,
                        delta_best_minus_final=differences,curve_keys=np.array(['G_raw','G_connected']),
                        best_curves=cb,final_curves=cf,reference_curves=cr,r=best['generated']['r'])
    refbands={key:np.quantile(cr[:,i],[.025,.975],axis=0) for i,key in enumerate(('G_raw','G_connected'))}
    for key,band in refbands.items():
        close(best['result']['uncertainty']['reference_curve_intervals'][key],band,f'{key} best reference pointwise band')
        close(final['result']['uncertainty']['reference_curve_intervals'][key],band,f'{key} final reference pointwise band')
    return dict(width=width,comparison='best_45500_minus_final_50000',repeats=2000,generation_count_per_checkpoint=256,reference_count=2048,
                best=dict(update=45500,metrics=best['point'],ensemble=best['generated_ensemble'],provenance=best['provenance']),
                final=dict(update=50000,metrics=final['point'],ensemble=final['generated_ensemble'],provenance=final['provenance']),
                reference_ensemble=best['reference_ensemble'],paired_differences=contrasts,
                curve_difference_intervals={key:np.quantile((cb-cf)[:,i],[.025,.975],axis=0) for i,key in enumerate(('G_raw','G_connected'))},
                reference_curve_intervals=refbands,bootstrap_arrays_sha256=sha(arrays),bootstrap_source_chunks=source_chunks,
                paired_generation_seed_identities=True,shared_MC_draw=True,
                block_rule=final['result']['uncertainty']['block_rule'],
                uncertainty_scope='Fixed checkpoints on one training trajectory and shared test MC; no training-seed or validation-selection uncertainty.',
                engineering_gates={tag:{key:dict(point=source['point'][key],threshold=threshold,passed=bool(source['point'][key]<=threshold))
                                    for key,threshold in GATES.items()} for tag,source in [('best_45500',best),('final_50000',final)]})


def fmt(value,percent=False):
    if value is None or not math.isfinite(value):return '—'
    return f'{100*value:.2f}%' if percent else f'{value:.5f}'


def delta_text(row,percent=False):
    return f"{fmt(row['estimate'],percent)} [{fmt(row['lower'],percent)}, {fmt(row['upper'],percent)}]"


def cell(value):
    return str(value).replace('|','\\|').replace('\n',' ')


def interpretation(contrast):
    if contrast['upper'] is not None and contrast['upper']<0:return '45.5k 的该项误差较低，配对区间位于 0 以下'
    if contrast['lower'] is not None and contrast['lower']>0:return '45.5k 的该项误差较高，配对区间位于 0 以上'
    return '配对区间包含 0，这组样本未清楚区分该项误差'


def render_overlay(plot,data,width,title,output):
    """Use the frozen plot style, allowing room for the fourth legend item."""
    import matplotlib.figure
    original=matplotlib.figure.Figure.savefig
    def save_with_one_row_legend(fig,*args,**kwargs):
        handles,labels=fig.axes[0].get_legend_handles_labels()
        for legend in list(fig.legends):legend.remove()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.080),ncol=4,
                   fontsize=9,columnspacing=1.9,handlelength=2.8,frameon=False)
        return original(fig,*args,**kwargs)
    matplotlib.figure.Figure.savefig=save_with_one_row_legend
    try:plot['render'](data,width,title,output)
    finally:matplotlib.figure.Figure.savefig=original


def make_report(data,output):
    identity=data['best_checkpoint_identity'];widths=data['widths']
    main=widths['96']['paired_differences']['G_raw_main_relative_error']
    lines=['# Bridge：45.5k 最佳验证权重与 50k 最终权重','',
           '**这是补充探索性对照。原定 final-50k 实验及其报告仍然有效，本报告不替换原结论。**','',
           f"45,500 步由原始 λ=0.3 验证 loss 最小值选出：{identity['legacy_validation_loss']:.8f}；"
           f"50,000 步的同项 loss 为 {identity['final_legacy_validation_loss']:.8f}。这并不预先保证 λ=1 的生成质量更好。",'',
           f"W96 原始 G 主区间的配对差值（45.5k−50k）为 **{delta_text(main,True)}**：{interpretation(main)}。",'',
           '两权重在 W64/W96/W128 各生成 256 张，采用同一份采样 seed 列表、同一独立 test MC 参考。'
           '采样均为 λ=1、64 步 cosine absorbing、温度 1，未进行推断时对称化。', '',
           '## 主要结果','',
           'Δ 均定义为 45.5k−50k，方括号为 2,000 次配对重抽样的 95% 百分位区间。'
           '对误差及 Wasserstein 距离，负值表示 45.5k 较小；E[M²] 的有符号差值本身不代表优劣。','',
           '| 尺寸 | 指标 | 45.5k | 50k | Δ [95%区间] |',
           '| --- | --- | ---: | ---: | --- |']
    for w in WIDTHS:
        row=widths[str(w)]
        for key in ('G_raw_main_relative_error','G_raw_far_relative_error','W1_M','mean_M2','abs_delta_mean_M2','W1_energy','abs_mean_M'):
            percent=key.startswith('G_')
            lines.append(f"| W{w} | {cell(LABELS[key])} | {fmt(row['best']['metrics'][key],percent)} | {fmt(row['final']['metrics'][key],percent)} | {delta_text(row['paired_differences'][key],percent)} |")
    lines+=['','## 原工程门槛复查','',
            '沿用原来的 10 项点估计筛查，不修改阈值。通过数仅用于概览，完整逐项数值见 JSON。'
            'W128 是未见宽度；本次对验证最优权重的事后选择不能代替新样本或新训练重复确认。','',
            '| 尺寸 | 45.5k 通过项 | 50k 通过项 | 45.5k 未通过项 |','| --- | ---: | ---: | --- |']
    for w in WIDTHS:
        gates=widths[str(w)]['engineering_gates'];best=gates['best_45500'];final=gates['final_50000']
        bad='、'.join(LABELS[k] for k,v in best.items() if not v['passed']) or '无'
        lines.append(f"| W{w} | {sum(v['passed'] for v in best.values())}/10 | {sum(v['passed'] for v in final.values())}/10 | {cell(bad)} |")
    lines+=['','## 双对数关联叠图','',
            '橙色虚线为 45.5k，蓝色实线为 50k，黑线为同一 Wolff MC。左栏为原始径向 G，右栏为连通 Gc。'
            '灰带仅为 MC 的逐点 95% 区间；−1/4 灰色参考线只拟合幅度，不估计临界指数。非正值在 log 轴上留空，原数组保留符号。','']
    for w in WIDTHS:
        lines += [f'![W{w} 两权重与 MC](figures/paired_correlations_W{w}.png)','',f'[W{w} PDF](figures/paired_correlations_W{w}.pdf)','']
    lines+=['## 解释边界与复核','',
            '这是同一训练轨迹上两个固定 checkpoint 的比较。重抽样按共同生成身份配对，并共享完全相同的 MC 链/时间块索引；'
            '它不包含训练 seed 变异，也未校正验证集选择或多指标比较。不能把这次权重选择对照解释成 RoPE base 的因果消融。','',
            '[全部配对差值、区间、门槛和来源](paired_checkpoint_comparison.json)。'
            '三个 `paired_bootstrap_W*.npz` 保存逐次两权重指标、差值及关联曲线，来源 draw 文件哈希均记录在 JSON。','',
            f"最佳权重 SHA-256：`{identity['checkpoint_sha256']}`。",'',
            f"最终权重 SHA-256：`{identity['paired_final_checkpoint_sha256']}`。",'']
    if any(not row['block_rule']['interval_reliable'] for row in widths.values()):
        lines+=['MC 有效时间块未在所有宽度达到原规则建议数量，相应区间应谨慎解释；逐宽标记保留在 JSON。','']
    (output/'REPORT_ZH.md').write_text('\n'.join(lines),encoding='utf8')


def execute(best_root,final_root,repo,output):
    require(best_root!=final_root and not best_root.is_relative_to(final_root) and not final_root.is_relative_to(best_root),'Best and final evidence roots must be separate')
    require(not output.exists() and not output.is_relative_to(final_root),'Output must be a new directory outside the formal final run')
    for root,step in [(best_root,45500),(final_root,50000)]:
        status=read(root/'status.json');require(status['state']=='complete' and status['complete'] and status['update']==step and status['samples']==768,'Checkpoint evaluation is incomplete')
    identity=read(best_root/'best_checkpoint_identity.json');final_identity=read(final_root/'training/final_identity.json')
    require(identity['update']==45500 and identity['legacy_validation_rope_scale']==.3
            and identity['paired_final_checkpoint_sha256']==final_identity['sha256'],'Wrong best checkpoint selection/pair identity')
    require(sha(best_root/'checkpoint_best.pt')==identity['checkpoint_sha256']==sha(final_root/'training/checkpoint_best.pt'),'Best checkpoint copy/hash differs')
    final_checkpoint=(final_root/final_identity['checkpoint']).resolve()
    require(final_checkpoint.is_relative_to(final_root) and sha(final_checkpoint)==final_identity['sha256'],'Formal final checkpoint bytes/hash differ')
    history=read(final_root/'training/training_history.json');eligible=[row for row in history if row.get('val_loss') is not None]
    best=min(eligible,key=lambda row:(row['val_loss'],row['update']))
    require(best['update']==45500 and best['val_loss']==identity['legacy_validation_loss'],'45.5k is not the original legacy-validation minimum')
    close(next(row['val_loss'] for row in history if row['update']==50000),identity['final_legacy_validation_loss'],'final legacy validation loss')
    output.mkdir(parents=True)
    payload=dict(schema='bridge-best-final-paired-comparison-v1',supplementary_exploratory=True,
                 original_final50k_report_retained=True,created_utc=datetime.now(timezone.utc).isoformat(),
                 script_sha256=sha(Path(__file__)),best_checkpoint_identity=identity,final_checkpoint_identity=final_identity,widths={})
    plot=runpy.run_path(str(repo/'bridge/tools/plot_correlations.py'))
    shared_seeds=read(final_root/'evaluation/manifests/generation_seeds.json')['generation_seeds']
    for width in WIDTHS:
        print(f'Pairing W{width}: same 256 identities, same reference, recomputing 2000 paired draws',flush=True)
        b=read_inputs(best_root,width,45500,identity['checkpoint_sha256'])
        f=read_inputs(final_root,width,50000,final_identity['sha256'])
        require(b['seeds']==f['seeds']==shared_seeds,'Widths differ from the original shared seed manifest')
        result=compare_width(b,f,width,output);payload['widths'][str(width)]=result
        graph=dict(r=result['reference_ensemble']['r'],reference=result['reference_ensemble'],
                   models={'Best 45.5k':result['best']['ensemble'],'Final 50k':result['final']['ensemble']},
                   reference_intervals=result['reference_curve_intervals'])
        render_overlay(plot,graph,width,f'Bridge checkpoint comparison | W{width} | RoPE scale = 1',output/'figures'/f'paired_correlations_W{width}')
    save_json(output/'paired_checkpoint_comparison.json',payload)
    make_report(safe(payload),output)
    files={p.relative_to(output).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(output.rglob('*')) if p.is_file()}
    save_json(output/'OUTPUT_MANIFEST.json',dict(schema=payload['schema'],complete=True,supplementary_exploratory=True,files=files))
    return dict(complete=True,report=str(output/'REPORT_ZH.md'),data=str(output/'paired_checkpoint_comparison.json'))


def self_test(repo,fixture_output=None):
    rng=np.random.default_rng(737);r=np.arange(33,dtype=float);raw=np.ones(33);raw[1:]=.6*r[1:]**(-.25)
    m=rng.uniform(-.3,.3,12);g=np.tile(raw,(12,1))+rng.normal(0,.003,(12,33));g[:,0]=1
    stats=dict(r=r,pair_count_per_configuration=np.ones(33),M=m,abs_M=np.abs(m),M2=m*m,M4=m**4,
               energy=rng.uniform(-1.5,-1.3,12),G_raw=g,**{'G_'+d:g.copy() for d in DIRECTIONS})
    point,ge,re=metrics(stats,stats,64)
    require(point['W1_M']==point['W1_energy']==point['G_raw_main_relative_error']==0,'Identical-field point metrics differ')
    rows=[]
    for _ in range(30):
        gi=rng.integers(12,size=12);ri=rng.integers(12,size=12)
        a,_,_=metrics(stats,stats,64,gi,ri);b,_,_=metrics(stats,stats,64,gi,ri)
        rows.append([a[k]-b[k] for k in sorted(a)])
    close(rows,np.zeros_like(rows),'identical checkpoints have zero paired differences')
    require(interval(np.asarray(rows)[:,0])['lower']==interval(np.asarray(rows)[:,0])['upper']==0,'Paired interval did not collapse at zero')
    require(w1(np.array([0.,2.]),np.array([1.]))==1.,'Wasserstein formula failed')
    require(cell('|E[M]|')=='\\|E[M]\\|','Markdown table vertical bars were not escaped')
    plot=runpy.run_path(str(repo/'bridge/tools/plot_correlations.py'))
    def render(folder):
        candidate={**ge,'G_raw':np.asarray(ge['G_raw'])*.9,'G_connected':np.asarray(ge['G_raw'])*.9-.28}
        graph=dict(r=r,reference=re,models={'Best 45.5k':candidate,'Final 50k':ge},
                   reference_intervals={key:np.stack([np.asarray(re[key])*.98,np.asarray(re[key])*1.02]) for key in ('G_raw','G_connected')})
        render_overlay(plot,graph,64,'SYNTHETIC FIXTURE | Bridge checkpoint comparison',folder/'paired_fixture')
    if fixture_output is None:
        with tempfile.TemporaryDirectory(prefix='bridge_best_fixture_') as temporary:render(Path(temporary))
    else:
        fixture_output.mkdir(parents=True,exist_ok=False);render(fixture_output)
        save_json(fixture_output/'FIXTURE_ONLY.json',dict(fixture_only=True,formal_results=False))
    return dict(passed=True,fixture_only=True,checks=['scalar formulas','identical-checkpoint paired-zero','paired-zero-CI','unequal-count-W1','loglog-overlay-render'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--best-run',type=Path);parser.add_argument('--final-run',type=Path)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path);parser.add_argument('--self-test',action='store_true');parser.add_argument('--fixture-output',type=Path)
    args=parser.parse_args();repo=args.repo.resolve()
    if args.self_test:result=self_test(repo,args.fixture_output)
    else:
        if args.best_run is None or args.final_run is None:parser.error('--best-run and --final-run are required')
        best,final=args.best_run.resolve(),args.final_run.resolve()
        output=(args.output or best/'paired_checkpoint_comparison').resolve()
        result=execute(best,final,repo,output)
    print(json.dumps(safe(result),ensure_ascii=False,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
