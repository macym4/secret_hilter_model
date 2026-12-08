"""Two-policy initial-report experiment using the original inference and Memo code."""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import pickle
import platform
import experiment as ex

STAGES = ('before_enactment', 'after_enactment', 'after_daniel_report', 'after_jerry_response')
METRICS = ('kristof_suspicion_of_jerry', 'kristof_suspicion_of_daniel', 'kristof_exactly_one_fascist', 'daniel_credibility_of_jerry', 'mean_credibility_of_jerry')

def measures(cp):
    m = ex.measure_listeners(cp)
    return {**{k:m[k] for k in METRICS[:3]}, 'daniel_credibility_of_jerry':m['credibility_of_jerry']['Daniel'], 'mean_credibility_of_jerry':sum(m['credibility_of_jerry'].values())/5, **{f'credibility_{n}':v for n,v in m['credibility_of_jerry'].items()}}

def save_checkpoint(folder, name, cp):
    # Full state preserves RNGs, beliefs and credibility aliases. Load trusted pickles only.
    (folder/f'{name}.pkl').write_bytes(pickle.dumps(cp))
    ex.write_json(folder/f'{name}.json', dict(game=cp[0].research_snapshot(), credibility=cp[2].snapshot(), measurements=measures(cp), listener_posteriors={ex.NAMES[s]:[dict(roles=list(r), probability=w) for r,w in cp[1][s].mind.posterior.items()] for s in range(6) if s!=1}))

def actual_branches(config, personality, folder):
    shared=ex.build_checkpoint(config, personality, before_enactment=True)
    save_checkpoint(folder,'before_enactment',shared)
    checkpoints, updates = {}, []
    for policy in ('R','B'):
        cp=ex.restore_checkpoint(shared)
        stages=[measures(cp)]
        ex.step(cp,1,dict(type='enact',card=policy))
        stages.append(measures(cp))
        save_checkpoint(folder,f'{policy}_after_enactment',cp)
        ex.step(cp,0,dict(type='say',intent='hand_report',source=ex.SOURCE,drawn='RRB',passed='RB'))
        stages.append(measures(cp))
        save_checkpoint(folder,f'{policy}_after_daniel_report',cp)
        checkpoints[policy]=cp
        for response in ex.RESPONSES:
            branch=ex.restore_checkpoint(cp)
            ex.run_scripted_response(branch,response,policy)
            assert 'unanswered_accusation' not in branch[0].events[-1]['data']
            assert ex.SOURCE not in branch[0].project(4)['private'].get('observations',{})
            save_checkpoint(folder,f'{policy}_{response}',branch)
            values=stages+[measures(branch)]
            for i,(stage,current) in enumerate(zip(STAGES,values)):
                row=dict(enacted_policy=policy,response=response,checkpoint=stage,silence_was_accused=False,**current)
                for k,v in current.items():
                    row[k+'_change_from_previous_pp']=100*(v-values[max(0,i-1)][k])
                    row[k+'_change_from_pre_enactment_pp']=100*(v-values[0][k])
                    row[k+'_change_from_pre_report_pp']=100*(v-values[2][k]) if i>=2 else ''
                updates.append(row)
    return checkpoints,updates

def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def compare_baselines(rows,updates):
    result={}
    red={(round(float(r['q']),10),round(float(r['reputation_weight']),10),r['response']):r for r in rows if r['enacted_policy']=='R'}
    for name in ('disputed_hand_initial_report','disputed_hand_baseline'):
        folder=Path(ex.__file__).parent/'results'/name
        if not (folder/'action_scores.csv').exists():
            result[name]={'available':False}
            continue
        differences,maximum,compared=0,0.,0
        for row in read_csv(folder/'action_scores.csv'):
            new=red.get((round(float(row['q']),10),round(float(row['reputation_weight']),10),row['response']))
            if new is None: continue
            compared+=1
            differences+=row['selected_action']!=new['selected_action']
            for k,v in row.items():
                try: maximum=max(maximum,abs(float(v)-float(new[k])))
                except (ValueError,KeyError): pass
        actual_delta=0.
        for old in read_csv(folder/'listener_updates.csv'):
            new=next(r for r in updates if r['enacted_policy']=='R' and r['response']==old['response'] and r['checkpoint']=='after_jerry_response')
            for k in METRICS[:3]: actual_delta=max(actual_delta,abs(float(old['after_'+k])-new[k]))
            for n in ex.LISTENERS: actual_delta=max(actual_delta,abs(float(old['actual_after_'+n])-new['credibility_'+n]))
        result[name]=dict(compared_rows=compared,changed_choice_settings=differences//3,max_numeric_score_csv_difference=maximum,max_actual_outcome_difference=actual_delta,explanation=('Matching initial-report fixture; exact reproduction expected.' if name.endswith('initial_report') else 'Archived follow-up fixture starts after Jerry falsely claimed BB and Daniel repeated his report. Prior verification and accusation history differ; this is not the initial-report baseline.'))
    return result

def run_experiment(config,personality,out_dir):
    ex.validate_config(config)
    folder=Path(out_dir)
    folder.mkdir(parents=True,exist_ok=True)
    checkpoints_dir=folder/'checkpoints'
    checkpoints_dir.mkdir(exist_ok=True)
    checkpoints,updates=actual_branches(config,personality,checkpoints_dir)
    rows,conditional=[],{}
    for policy,cp in checkpoints.items():
        conditional[policy]={r:{k:ex.forecast_as_jerry(cp,r,v,config,policy) for k,v in (('unverified',False),('verified',True))} for r in ex.RESPONSES}
        for row in ex.score_grid(config,conditional[policy]):
            rows.append(dict(enacted_policy=policy,**row,**{'lambda':row['reputation_weight'],'selected_response':row['selected_action']}))
    groups=defaultdict(list)
    for row in rows: groups[row['enacted_policy'],row['q'],row['lambda']].append(row)
    assert len(groups)==2*len(config['q_values'])*len(config['lambda_values'])
    assert all(len(g)==3 and sum(r['chosen'] for r in g)==1 for g in groups.values())
    assert len(updates)==24
    ex.write_csv(folder/'action_scores.csv',rows)
    ex.write_csv(folder/'listener_updates.csv',updates)
    ex.write_json(folder/'conditional_forecasts.json',conditional)
    ex.write_json(folder/'resolved_configuration.json',dict(config=config,personality=personality,score_weights=dict(cover=.8,blame=.2,office_access=ex.policy_parameters()['office_access_weight'] if config.get('exposure_model') else 0,team_association=ex.policy_parameters()['team_association_weight'] if config.get('exposure_model') else 0),settings={**ex.capture_settings(), 'agents': {**ex.capture_settings()['agents'], 'EXPOSURE_MODEL':config.get('exposure_model',False), 'SILENCE_SUSPICION_INCREMENT':float(config.get('silence_suspicion_increment',0)), 'CONTEXTUAL_SILENCE':config.get('contextual_silence',False), 'OUTCOME_CARDS':config.get('outcome_cards',False)}},actual_kristof_can_verify=False))
    comparison=compare_baselines(rows,updates)
    if config.get('exposure_model'):
        for value in comparison.values():
            value['exposure_model_note'] = 'Intentional model change: hard RB/red exposure, bounded testing priority and teammate association costs; power allocation now compares expected outcomes, including rejection and passing chances. Original fixtures/results remain available in the parent folder.'
    if config.get('silence_suspicion_increment',0):
        for value in comparison.values():
            value['silence_model_note'] = ('Contextual silence: setup passes are neutral; initial refusal/dodging adds 20pp and initial refusal blocks reporting for the rest of the discussion.' if config.get('contextual_silence') else 'Uniform +20pp silence applies throughout, including all six setup silences; both the shared checkpoint beliefs and the final silence response differ from prior runs.')
    ex.write_json(folder/'baseline_comparison.json',comparison)
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(ex.__file__).parent.glob('*.py')}
    summary=render_outputs(folder)
    ex.write_json(folder/'manifest.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),code_hashes=hashes,config=config,personality=personality,actual_branch_count=6,setup_note=ex.setup_note(config),actual_simulations_per_branch=1,actual_outcomes_depend_on_grid=False,settings_per_policy=len(groups)//2,action_score_rows=len(rows),baseline_comparison=comparison,checkpoint_format='Full trusted-local Python pickle plus readable JSON snapshots',output_hashes={str(p.relative_to(folder)):sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file() and p.name!='manifest.json'}))
    return summary

def render_outputs(out_dir):
    """Rebuild figures, table and summary from the two CSVs, without simulation."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    import numpy as np
    folder=Path(out_dir)
    rows=read_csv(folder/'action_scores.csv')
    updates=read_csv(folder/'listener_updates.csv')
    groups=defaultdict(list)
    for row in rows: groups[row['enacted_policy'],float(row['q']),float(row['lambda'])].append(row)
    qs=sorted({k[1] for k in groups}); ls=sorted({k[2] for k in groups})
    colors=['#287a56','#cc6633','#627aaf']
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharex=True,sharey=True,layout='constrained')
    summary=dict(action_score_rows=len(rows),actual_branch_count=6,by_enacted_policy={})
    for policy,ax in zip(('R','B'),axes):
        selected={(q,l):groups[policy,q,l][0]['selected_response'] for q in qs for l in ls}
        counts=Counter(selected.values())
        closest=min((k for k in groups if k[0]==policy),key=lambda k:float(groups[k][0]['winning_margin']))
        comparison=[dict(response=r['response'],**{k:float(r[k]) for k in ('score','cover_contribution','blame_contribution','response_cost','reputation_contribution','mean_credibility_delta','office_access_contribution','team_association_contribution') if k in r}) for r in groups[closest]]
        summary['by_enacted_policy'][policy]=dict(settings_count=len(selected),response_counts={r:counts[r] for r in ex.RESPONSES},has_switch=len(counts)>1,closest_contest=dict(q=closest[1],**{'lambda':closest[2]},selected_response=selected[closest[1:]],winning_margin=float(groups[closest][0]['winning_margin']),scores=comparison))
        z=np.array([[ex.RESPONSES.index(selected[q,l]) for q in qs] for l in ls])
        ax.pcolormesh(qs,ls,z,shading='nearest',cmap=ListedColormap(colors),norm=BoundaryNorm([-.5,.5,1.5,2.5],3))
        ax.set(title='Red enacted' if policy=='R' else 'Blue enacted',xlabel='Estimated verification probability (q)',xlim=(0,1),ylim=(0,1))
    axes[0].set_ylabel('Mean credibility weight ($\\lambda$)')
    fig.legend(handles=[Patch(color=c,label=r.title()) for c,r in zip(colors,ex.RESPONSES)],loc='outside lower center',ncol=3)
    fig.suptitle("Jerry's best report conditional on the enacted policy")
    for ext in ('pdf','png'): fig.savefig(folder/f'strategy_map_2x3.{ext}',dpi=180)
    plt.close(fig)
    summary['different_choices']=[dict(q=q,**{'lambda':l},red=groups['R',q,l][0]['selected_response'],blue=groups['B',q,l][0]['selected_response']) for q in qs for l in ls if groups['R',q,l][0]['selected_response']!=groups['B',q,l][0]['selected_response']]
    summary['different_choice_count']=len(summary['different_choices'])
    summary['worked_score_comparison']=dict(enacted_policy='R',formula='cover + blame - cost + lambda*mean credibility delta + office_access_contribution + team_association_contribution (last two zero in legacy mode); changes relative to same-policy silence',**summary['by_enacted_policy']['R']['closest_contest'])
    ex.write_json(folder/'summary.json',summary)
    tex=[r'% Requires \usepackage{graphicx}.',r'\begin{table}[htbp]',r'\centering',r'\small',r'\caption{Actual listener outcomes. Levels are percentages; parenthesized changes are percentage points relative to immediately before Jerry reports. K denotes Kristof, D Daniel, and J Jerry; F includes Hitler.}',r'\label{tab:disputed-hand-2x3}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{llrrrrr}',r'\hline',r'Policy & Response & $P_K(J_F)$ & $P_K(D_F)$ & $P_K(\mathrm{exactly\ one})$ & $C_D(J)$ & $\bar C(J)$ \\',r'\hline']
    for row in updates:
        if row['checkpoint']!='after_jerry_response': continue
        tex.append(('Red' if row['enacted_policy']=='R' else 'Blue')+' & '+row['response'].title()+' & '+' & '.join(f"{100*float(row[k]):.2f} ({float(row[k+'_change_from_pre_report_pp']):+.2f})" for k in METRICS)+r' \\')
    tex += [r'\hline',r'\end{tabular}',r'}',r'\end{table}']
    (folder/'listener_updates_2x3.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    return summary
